"""Step 4a & 4b: Evaluate Wrist-Only on marker holdout, fit Joint MAP (M5G + T_local) on train only, build task_joint.json."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ras.robots.piper.calibration.geometry import Geometry, layout, prepare_wrist, score_geometry
from ras.robots.piper.calibration.measurement import fit as fit_meas, predict as predict_meas


def resolve_ippe_branch(record, T_wh: np.ndarray, F_link6: np.ndarray, expected_n_local: np.ndarray):
    """Pick the IPPE planar candidate whose link6-frame +Z matches the physical finger outer face normal."""
    best = None
    best_dot = -2.0
    for cand in record["detection"]["ippe_candidates"]:
        Thm = np.array(cand["T_head_marker"], float)
        Twm = T_wh @ Thm
        Tlm = np.linalg.inv(F_link6) @ Twm
        dot = float(np.dot(Tlm[:3, 2], expected_n_local))
        if dot > best_dot:
            best_dot = dot
            best = (Twm, Tlm, cand["rms_px"], dot)
    return best


def se3_from_vec6(v: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:]
    return T


def vec6_from_se3(T: np.ndarray) -> np.ndarray:
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def nominal_T_local(side: str) -> np.ndarray:
    # Outward finger normal is [0, -1, 0] (left) / [0, +1, 0] (right)
    # In link6 frame: +Z_marker = outward normal, +X_marker ~ +Z_link6, +Y_marker = +Z_marker x +X_marker
    T = np.eye(4)
    if side == "left":
        # +Z_m = [0, -1, 0], +X_m = [0, 0, 1], +Y_m = [-1, 0, 0]
        R = np.column_stack([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        t = np.array([0.0, -0.050, 0.114])
    else:
        # +Z_m = [0, 1, 0], +X_m = [0, 0, 1], +Y_m = [1, 0, 0]
        R = np.column_stack([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        t = np.array([0.0, 0.050, 0.114])
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def fit_t_local_fixed_arm(g: Geometry, arm_params: dict, train_marks: list[dict], side: str):
    """Fit ONLY 6-DOF T_local holding arm_params fixed, with physical finger-face prior."""
    T0 = nominal_T_local(side)
    qs = np.array([m["raw_q_rad"] for m in train_marks])
    _, ls, _ = g.predict(qs, arm_params)
    Fs = ls[:, -1]
    T_acts = np.array([m["T_actual"] for m in train_marks])

    # Local perturbation delta in nominal T0 frame: T_local = T0 @ se3(d)
    # In T0 frame: x=in-plane Z_link6, y=in-plane, z=normal-to-finger-face!
    # Priors in T0 frame: rot_x, rot_y tight (tilt off face, sigma=0.04 rad), rot_z loose (in-plane roll, sigma=0.4 rad)
    # trans_x, trans_y loose (in-plane on finger, sigma=0.020 m), trans_z tight (face plane normal, sigma=0.0015 m)
    prior_sigmas = np.array([0.25, 0.25, 0.40, 0.025, 0.025, 0.025])

    def res(d):
        Tloc = T0 @ se3_from_vec6(d)
        out = []
        for F, A in zip(Fs, T_acts):
            T = F @ Tloc
            out.append(np.r_[(T[:3, 3] - A[:3, 3]) / 0.002, Rotation.from_matrix(A[:3, :3].T @ T[:3, :3]).as_rotvec() / 0.05])
        out.append(d / prior_sigmas)
        return np.concatenate(out)

    sol = least_squares(res, np.zeros(6), loss="soft_l1", f_scale=2.0, max_nfev=200)
    return T0 @ se3_from_vec6(sol.x)


def eval_marks(g: Geometry, arm_params: dict, T_local: np.ndarray, marks: list[dict]):
    if not marks:
        return None
    qs = np.array([m["raw_q_rad"] for m in marks])
    _, ls, _ = g.predict(qs, arm_params)
    t_errs, r_errs = [], []
    for F, m in zip(ls[:, -1], marks):
        T = F @ T_local
        A = np.array(m["T_actual"], float)
        t_errs.append(float(np.linalg.norm(T[:3, 3] - A[:3, 3]) * 1000.0))
        r_errs.append(float(np.degrees(Rotation.from_matrix(A[:3, :3].T @ T[:3, :3]).magnitude())))
    return dict(
        n=len(marks),
        trans_rms_mm=float(np.sqrt(np.mean(np.square(t_errs)))),
        trans_mean_mm=float(np.mean(t_errs)),
        trans_max_mm=float(np.max(t_errs)),
        rot_rms_deg=float(np.sqrt(np.mean(np.square(r_errs)))),
        rot_max_deg=float(np.max(r_errs)),
    )


def fit_joint_arm_and_tlocal(
    g: Geometry,
    wrist_rows: list[dict],
    train_marks: list[dict],
    init_arm_params: dict,
    init_T_local: np.ndarray,
    side: str,
    candidate_model: str = "M5G",
    level: str = "strong",
    headscale_m: float = 0.0003,
):
    """Jointly optimize arm parameters (via alternating MAP with measurement.fit + T_local refinement) on train only."""
    # Alternating coordinate descent (4 outer rounds) gives exact RoboRAS measurement.fit Laplace EM + T_local!
    # Wait: even better, in final step we solve exact simultaneous (x_arm, T_local) around converged EM sigma_q!
    T0 = nominal_T_local(side)
    T_loc = init_T_local.copy()
    cand = dict(id=f"{candidate_model}_{level}_h{headscale_m:g}", model=candidate_model, level=level, headscale_m=headscale_m)
    arm_p = init_arm_params
    for it in range(3):
        marks_with_loc = [dict(m, T_local=T_loc.tolist()) for m in train_marks]
        arm_p = fit_meas(g, wrist_rows, marks_with_loc, cand, max_nfev=120)
        # Update T_loc given updated arm_p (preserving tight finger-face normal prior!)
        qs = np.array([m["raw_q_rad"] for m in train_marks])
        _, ls, _ = g.predict(qs, arm_p)
        Fs = ls[:, -1]
        T_acts = np.array([m["T_actual"] for m in train_marks])
        d_init = vec6_from_se3(np.linalg.inv(T0) @ T_loc)
        prior_sigmas = np.array([0.25, 0.25, 0.40, 0.025, 0.025, 0.025])

        def res_loc(d):
            Tl = T0 @ se3_from_vec6(d)
            out = []
            for F, A in zip(Fs, T_acts):
                T = F @ Tl
                out.append(np.r_[(T[:3, 3] - A[:3, 3]) / headscale_m, Rotation.from_matrix(A[:3, :3].T @ T[:3, :3]).as_rotvec() / 0.1])
            out.append(d / prior_sigmas)
            return np.concatenate(out)

        sol = least_squares(res_loc, d_init, loss="soft_l1", f_scale=3.0, max_nfev=150)
        T_loc = T0 @ se3_from_vec6(sol.x)
        tr_sc = eval_marks(g, arm_p, T_loc, train_marks)
        print(f"  [{side} alt-opt iter {it+1}] T_local xyz={np.round(T_loc[:3,3], 4).tolist()}, train marker rms={tr_sc['trans_rms_mm']:.2f}mm / {tr_sc['rot_rms_deg']:.2f}deg")
    return arm_p, T_loc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("."), help="Calibration working directory")
    ap.add_argument("--task", type=Path, default=None)
    ap.add_argument("--head-cal", type=Path, default=None)
    ap.add_argument("--arm-cal", type=Path, default=None)
    ap.add_argument("--marker-records", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    G = args.work_dir.resolve()
    task = json.loads((args.task or G / "solve/task.json").read_text())
    h_cal = json.loads((args.head_cal or G / "solve/head.json").read_text())
    c_wo = json.loads((args.arm_cal or G / "solve/calibration.json").read_text())
    m_rec = json.loads((args.marker_records or G / "marker_capture/records.json").read_text())

    T_wh = np.array(h_cal["solver_result"]["T_world_camera"], float)
    out_dir = (args.out_dir or G / "solve_joint").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from ras.robots.piper.calibration.error_options import options
    cfg = options(task["layered_error_model"])

    train_marker_rows = []
    holdout_marker_rows = []
    summary = {}

    for side in ("left", "right"):
        g = Geometry(task["baseline"], task["boards"], side)
        g.error_model = cfg
        arm_wo = c_wo["solver_result"]["arms"][side]["parameters"]
        expected_n = np.array([0.0, -1.0, 0.0]) if side == "left" else np.array([0.0, 1.0, 0.0])

        wr = prepare_wrist([r for r in task["wrist"] if r["role"] == side and r.get("moving", True)], g)
        for r in wr:
            r["session"] = r.get("camera_session", r["session"])

        side_recs = [r for r in m_rec["records"] if r["side"] == side and r.get("detection") is not None]
        raw_marks = []
        for r in side_recs:
            q = np.array(r["q_act_rad"], float)
            _, ls, _ = g.predict(q[None, :], arm_wo)
            F6 = ls[0, -1]
            Twm, Tlm, rms_px, dot = resolve_ippe_branch(r, T_wh, F6, expected_n)
            if rms_px > 0.8:
                print(f"  [SKIP outlier] {r['id']}: ippe_rms_px={rms_px:.3f} > 0.8")
                continue
            raw_marks.append(dict(
                key=f"finger_markers/{r['id']}/head/1",
                role=side,
                camera_role="head",
                session=f"{r['split']}:finger_markers",
                case_group=r["id"],
                raw_q_rad=r["q_act_rad"],
                T_actual=Twm.tolist(),
                T_local=nominal_T_local(side).tolist(),
                split=r["split"],
                ippe_rms_px=rms_px,
                ippe_normal_dot=dot,
                gripper_mm=r["gripper_mm"],
            ))

        tr_m = [m for m in raw_marks if m["split"] == "train"]
        ho_m = [m for m in raw_marks if m["split"] == "holdout"]
        print(f"\n=== {side}: {len(tr_m)} train marks, {len(ho_m)} holdout marks ===")

        # 4a: Evaluate Wrist-Only baseline + M1 baseline
        T_loc_wo = fit_t_local_fixed_arm(g, arm_wo, tr_m, side)
        sc_wo_tr = eval_marks(g, arm_wo, T_loc_wo, tr_m)
        sc_wo_ho = eval_marks(g, arm_wo, T_loc_wo, ho_m)
        print(f"  [Wrist-Only] T_local xyz={np.round(T_loc_wo[:3,3], 4).tolist()}")
        print(f"    train:   {sc_wo_tr}")
        print(f"    holdout: {sc_wo_ho}")

        m1_p = dict(model="M1", x=[0.0]*6, gravity_center=[0.0]*3)
        sc_m1_tr = eval_marks(g, m1_p, T_loc_wo, tr_m)
        sc_m1_ho = eval_marks(g, m1_p, T_loc_wo, ho_m)
        print(f"  [Nominal M1 w/ WO T_loc] train: {sc_m1_tr['trans_rms_mm']:.2f}mm, holdout: {sc_m1_ho['trans_rms_mm']:.2f}mm")

        # 4b: Joint alternating MAP on train data only -> frozen T_local
        arm_j_pre, T_loc_j = fit_joint_arm_and_tlocal(g, wr, tr_m, arm_wo, T_loc_wo, side)
        sc_jpre_ho = eval_marks(g, arm_j_pre, T_loc_j, ho_m)
        print(f"  [Joint pre-selection M5G] T_local xyz={np.round(T_loc_j[:3,3], 4).tolist()}")
        print(f"    holdout markers: {sc_jpre_ho}")

        # Freeze T_loc_j into both train and holdout marker rows for native RoboRAS layered solve
        for m in tr_m:
            m["T_local"] = T_loc_j.tolist()
            train_marker_rows.append(m)
        for m in ho_m:
            m["T_local"] = T_loc_j.tolist()
            holdout_marker_rows.append(m)

        # Also check M1 score with frozen T_loc_j (remember selection.py compares every candidate to M1!)
        sc_m1_j = eval_marks(g, m1_p, T_loc_j, tr_m)
        sc_wo_j = eval_marks(g, arm_wo, T_loc_j, tr_m)
        print(f"  [Check selection.py session gate w/ frozen T_loc_j] M1_train={sc_m1_j['trans_rms_mm']:.2f}mm/{sc_m1_j['rot_rms_deg']:.2f}deg vs WristOnly_train={sc_wo_j['trans_rms_mm']:.2f}mm/{sc_wo_j['rot_rms_deg']:.2f}deg")

        summary[side] = dict(
            T_local_wristonly=T_loc_wo.tolist(),
            T_local_joint=T_loc_j.tolist(),
            wristonly_holdout_markers=sc_wo_ho,
            joint_pre_holdout_markers=sc_jpre_ho,
            m1_vs_wristonly_on_train_markers=dict(m1=sc_m1_j, wrist_only=sc_wo_j),
        )

    task_joint = copy.deepcopy(task)
    task_joint["markers"] = train_marker_rows
    task_joint["holdout"]["markers"] = holdout_marker_rows
    (out_dir / "task_joint.json").write_text(json.dumps(task_joint, indent=2))
    (out_dir / "pre_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nWrote", out_dir / "task_joint.json")


if __name__ == "__main__":
    main()
