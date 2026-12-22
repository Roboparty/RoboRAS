"""Six-joint optical chain with link, gravity and bracket perturbations."""
from collections import Counter
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ras.align.robot.solve._numeric import array, check_pose, pose, rank_info, json_value
from ras.align.robot.solve.camera import correspondences


MODELS = ("M1", "M2", "M3", "M4", "M5", "M5G", "M5B", "M5GB")
LEVELS = {"strong": (.002, .002, .0005),
          "medium": (.005, .005, .001), "weak": (.010, .010, .002)}


def layout(model, level="medium"):
    if model not in MODELS or level not in LEVELS:
        raise ValueError("Unsupported layered model or prior level")
    zero, base, link = LEVELS[level]
    d, scales, sigma = {}, [], []

    def add(name, s, prior):
        d[name] = slice(len(scales), len(scales) + len(s))
        scales.extend(s); sigma.extend(prior)

    add("mount", [.02]*3 + [.005]*3, [.02]*3 + [.005]*3)
    if model not in ("M1", "M2"):
        add("base", [.02]*3 + [.005]*3, [zero]*3 + [base]*3)
    if model not in ("M1", "M3"):
        add("zero", [.02]*len(zero_indices(model)), [zero]*len(zero_indices(model)))
    if model.startswith("M5"):
        add("link", [.001, .001, .005]*6, [link, link, zero]*6)
    if model in ("M5G", "M5GB"):
        add("gravity", [.005]*2, [.005]*2)
    if model in ("M5B", "M5GB"):
        add("bracket", ([.005]*3 + [.001]*3)*3, ([.005]*3 + [.001]*3)*3)
    return d, np.array(scales), np.array(sigma)


def zero_indices(model):
    return [0, 1, 2, 3, 4] if model == "M2" else [1, 2, 3, 4]


def _forward_jacobian(fun, y, h=1e-4):
    """Forward Jacobian in, in scaled parameter coordinates.

    The difference convention affects the initial SVD/nullspace. Do not use
    the shared central-difference helper for the reproduction path.
    """
    y = np.asarray(y, float)
    value = fun(y)
    eye = np.eye(len(y))
    return np.column_stack([(fun(y + eye[j]*h)-value)/h for j in range(len(y))])


def _project(T, points, K, D):
    """Keep the historical Rodrigues path, including its numerical behavior."""
    return cv2.projectPoints(points, cv2.Rodrigues(T[:3, :3])[0],
                             T[:3, 3], K, D)[0].reshape(-1, 2)


class Geometry:
    def __init__(self, baseline, boards, side):
        self.side = side
        self.error_model = None
        arm = baseline["arms"][side]
        self.base = check_pose(arm["base"])
        self.mount = check_pose(arm["mount"])
        self.offset = array(arm["offset"], (6,))
        self.posture = array(arm["posture"], (2,))
        joints = baseline["joints"][side]
        if len(joints) != 6:
            raise ValueError("Layered Piper geometry requires six joints")
        self.origins = np.array([check_pose(j["origin"]) for j in joints])
        self.axes = array([j["axis"] for j in joints], (6, 3))
        if not np.allclose(np.linalg.norm(self.axes, axis=1), 1):
            raise ValueError("Joint axes must be unit vectors")
        self.boards = {k: check_pose(v) for k, v in boards.items()}
        xx = []
        for O in self.origins:
            z0, z1 = np.array([0., 0., 1.]), O[:3, 2]
            x = np.cross(z0, z1)
            if np.linalg.norm(x) < 1e-4:
                x = O[:3, 3] - z0 * np.dot(z0, O[:3, 3])
                if np.linalg.norm(x) < 1e-8:
                    x = np.array([1., 0., 0.])
            xx.append(x / np.linalg.norm(x))
        self.link_x = np.array(xx)

    def predict(self, q, p):
        q = array(q).reshape(-1, 6).copy()
        d, _, _ = layout(p["model"], p.get("level", "medium"))
        x = array(p["x"])
        if x.shape != (len(layout(p["model"])[1]),):
            raise ValueError("Incorrect layered parameter vector length")
        # Gravity acts on raw angles, sequentially, before nominal zeros
        # and posture. J3 uses gravity-updated J2, using the updated preceding joint.
        if "gravity" in d:
            g = x[d["gravity"]]
            q[:, 1] += g[0] * np.sin(q[:, 1])
            q[:, 2] += g[1] * np.sin(q[:, 1] + q[:, 2])
        if "zero" in d:
            q[:, zero_indices(p["model"])] += x[d["zero"]]
        a = q + self.offset
        a[:, 1] += self.posture[0] * np.sin(a[:, 1])
        a[:, 2] += self.posture[1] * np.sin(a[:, 1] + a[:, 2])
        B = pose(x[d["base"]]) @ self.base if "base" in d else self.base
        T = np.broadcast_to(B, (len(q), 4, 4)).copy()
        links = [T.copy()]
        delta = x[d["link"]].reshape(6, 3) if "link" in d else np.zeros((6, 3))
        for j, (O0, axis) in enumerate(zip(self.origins, self.axes)):
            O = O0.copy(); da, dd, alpha = delta[j]
            O[:3, 3] += da*self.link_x[j] + dd*O0[:3, 2]
            O[:3, :3] = Rotation.from_rotvec(alpha*self.link_x[j]).as_matrix() @ O[:3, :3]
            U = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
            U[:, :3, :3] = Rotation.from_rotvec(a[:, j, None]*axis).as_matrix()
            T = T @ O @ U; links.append(T.copy())
        mount = self.mount @ pose(x[d["mount"]])
        cameras = T @ mount
        if "bracket" in d:
            gravity = np.einsum("nji,j->ni", T[:, :3, :3], [0., 0., -1.])
            flex = (gravity-array(p["gravity_center"], (3,))) @ x[d["bracket"]].reshape(3, 6)
            cameras = np.array([C @ pose(v) for C, v in zip(cameras, flex)])
        return cameras, np.stack(links, axis=1), mount

    def predict_record(self, q, p, record):
        if 'measurement' not in p:
            return self.predict([q], p)[0][0]
        from .measurement import predict
        row = dict(record, raw_q_rad=q, key=record.get('case_id', 'evaluation'))
        return predict(self, [row], p)[0][0]

    def corrected_boards(self, boards, p):
        from copy import deepcopy
        result = deepcopy(boards)
        for key, delta in p.get('measurement', {}).get('board_delta', {}).items():
            if key in result:
                result[key]['T_world_board'] = (check_pose(result[key]['T_world_board']) @ pose(delta)).tolist()
        return result


def prepare_wrist(rows, geometry):
    out = []
    for row in rows:
        r = dict(row)
        p, uv, K, D = correspondences(r["object_board"], r["image_points"], r["K"], r.get("D"))
        r["_data"] = (p, uv, K, D, geometry.boards[r["board"]])
        array(r["raw_q_rad"], (6,))
        out.append(r)
    return out


def fit_geometry(geometry, rows, marks, candidate, *, max_nfev=160, tag_corrections=None):
    if geometry.error_model is not None:
        from .measurement import fit
        return fit(geometry, rows, marks, candidate, max_nfev=max_nfev, tag_corrections=tag_corrections)
    model, level = candidate["model"], candidate.get("level", "medium")
    d, scales, sigma = layout(model, level)
    headscale = float(candidate.get("headscale_m", .003))
    if not np.isfinite(headscale) or headscale <= 0:
        raise ValueError("headscale_m must be positive")
    if len(rows) < 3:
        raise ValueError("At least three training wrist observations required per fold")
    q = np.array([r["raw_q_rad"] for r in rows])
    p0 = dict(model=model, level=level, x=np.zeros(len(scales)), gravity_center=[0., 0., 0.])
    _, links, _ = geometry.predict(q, p0)
    center = np.mean(np.einsum("nji,j->ni", links[:, -1, :3, :3], [0., 0., -1.]), axis=0)
    counts, mc = Counter(r["case_group"] for r in rows), Counter(r["case_group"] for r in marks)

    def parameters(y):
        return dict(model=model, level=level, x=y*scales, gravity_center=center)

    def raw(y):
        p = parameters(y)
        cams, _, _ = geometry.predict(q, p)
        residuals = []
        for cam, row in zip(cams, rows):
            op, uv, K, D, board = row["_data"]
            e = _project(np.linalg.inv(cam) @ board, op, K, D) - uv
            residuals.append(e.ravel() / np.sqrt(counts[row["case_group"]]*len(op)))
        if marks:
            _, ls, _ = geometry.predict([r["raw_q_rad"] for r in marks], p)
            for F, row in zip(ls[:, -1], marks):
                correction = (tag_corrections or {}).get(row.get("instance"), np.eye(4))
                T, A = F @ check_pose(row["T_local"]) @ check_pose(correction), check_pose(row["T_actual"])
                residuals.append(np.r_[(T[:3, 3]-A[:3, 3])/headscale,
                    Rotation.from_matrix(A[:3, :3].T @ T[:3, :3]).as_rotvec()/.1]
                    / np.sqrt(mc[row["case_group"]]))
        return np.concatenate(residuals)

    basis, rank = rank_info(_forward_jacobian(raw, np.zeros(len(scales))), rtol=1e-6)
    ndata = len(raw(np.zeros(len(scales))))

    def objective(z):
        y = basis @ z
        return np.r_[raw(y), y*scales/sigma]

    def loss(z):
        v = np.array([2*(np.sqrt(1+z)-1), 1/np.sqrt(1+z), -.5/(1+z)**1.5])
        v[0, ndata:] = z[ndata:]; v[1, ndata:] = 1; v[2, ndata:] = 0
        return v

    if not basis.shape[1]:
        raise ValueError("No observed layered parameter directions")
    sol = least_squares(objective, np.zeros(basis.shape[1]), loss=loss,
                        max_nfev=max_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-6)
    p = parameters(basis @ sol.x)
    p.update(layout={k: [v.start, v.stop] for k, v in d.items()}, sigma=sigma,
             headscale_m=headscale, optimizer=dict(rank, success=bool(sol.success),
             message=str(sol.message), nfev=int(sol.nfev), nullspace_fixed=True,
             priors_in_rank=False), training_wrist_keys=[r["key"] for r in rows],
             training_marker_keys=[r["key"] for r in marks])
    # Explicit runtime-ready fields, plus x/layout for historical comparisons.
    _, _, mount = geometry.predict(q[:1], p)
    zero = np.zeros(6)
    if "zero" in d:
        zero[zero_indices(model)] = p["x"][d["zero"]]
    p.update(T_world_base=pose(p["x"][d["base"]]) @ geometry.base if "base" in d else geometry.base,
             T_link_camera=mount, joint_zero_delta_rad=zero)
    return json_value(p)


def aggregate(rows):
    if not rows:
        return None
    groups = sorted({r["group"] for r in rows})
    out = dict(observations=len(rows), poses=len(groups))
    for key in ("corner_rms_px", "translation_mm", "rotation_deg"):
        if all(key in r for r in rows):
            out[key] = float(np.sqrt(np.mean([np.mean([r[key]**2 for r in rows
                            if r["group"] == g]) for g in groups])))
    return out


def score_geometry(geometry, rows, marks, p, tag_corrections=None):
    wr, mr = [], []
    if rows:
        if 'measurement' in p:
            from .measurement import predict
            cams, _, _ = predict(geometry, rows, p)
        else:
            cams, _, _ = geometry.predict([r["raw_q_rad"] for r in rows], p)
        for cam, row in zip(cams, rows):
            op, uv, K, D, board = row["_data"]
            if 'measurement' in p:
                from .measurement import board_pose, intrinsics
                board = board_pose(row, p)
                K, D = intrinsics(row, p)
            T = np.linalg.inv(cam) @ board
            e = _project(T, op, K, D)-uv
            r = dict(key=row["key"], group=row["case_group"], session=row["session"],
                     corner_rms_px=float(np.sqrt(np.mean(np.sum(e*e, axis=1)))),
                     positive_depth=bool(np.all((op @ T[:3, :3].T + T[:3, 3])[:, 2] > 0)))
            if "T_camera_board" in row:
                A = board @ np.linalg.inv(check_pose(row["T_camera_board"]))
                r.update(_pose_error(cam, A))
            wr.append(r)
    if marks:
        _, links, _ = geometry.predict([r["raw_q_rad"] for r in marks], p)
        for F, row in zip(links[:, -1], marks):
            correction = (tag_corrections or {}).get(row.get("instance"), np.eye(4))
            mr.append(dict(key=row["key"], group=row["case_group"], session=row["session"],
                           **_pose_error(F @ check_pose(row["T_local"]) @ check_pose(correction),
                                         check_pose(row["T_actual"]))))
    return dict(wrist=aggregate(wr), markers=aggregate(mr), rows=wr, marker_rows=mr,
                positive_depth=all(r["positive_depth"] for r in wr))


def _pose_error(T, A):
    return dict(translation_mm=float(np.linalg.norm(T[:3, 3]-A[:3, 3])*1000),
                rotation_deg=float(np.degrees(Rotation.from_matrix(A[:3, :3].T @ T[:3, :3]).magnitude())))
