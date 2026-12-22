"""Training-only multi-frame board registration in a fixed measured head frame."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ..geometry import transform
from ..solve import project_points
from ..io import read, sha256


def _register(records, head_path):
    doc = read(head_path)
    head = transform(doc.get("solver_result", {}).get("T_world_camera",
                     doc.get("T_world_head")))
    boards, report = {}, {}
    for name in ("A", "B"):
        views = []
        for root, record in records:
            if record.get("split") != "train":
                continue
            for frame in record.get("frames", []):
                obs = (frame.get("detection") or {}).get("boards", {}).get(name, {})
                if frame.get("role") == "head" and obs.get("accepted") is True:
                    views.append((record["case_id"], frame["camera"], obs))
        if not views:
            raise ValueError(f"no accepted training head observations for board {name}")
        initial = head @ transform(views[0][2]["T_camera_board"])
        def pose(x):
            T = np.eye(4)
            T[:3,:3] = Rotation.from_rotvec(x[:3]).as_matrix()
            T[:3,3] = x[3:]
            return T
        def residual(x):
            T = np.linalg.inv(head) @ pose(x)
            return np.concatenate([(project_points(T, obs["object_points_m"], cam["K"], cam.get("D"))
                                    - np.asarray(obs["image_points_px"])).ravel()
                                   for _, cam, obs in views])
        x0 = np.r_[Rotation.from_matrix(initial[:3,:3]).as_rotvec(), initial[:3,3]]
        fit = least_squares(residual, x0, max_nfev=160)
        if not fit.success:
            raise ValueError(f"board {name} registration failed: {fit.message}")
        boards[name] = pose(fit.x).tolist()
        report[name] = dict(frames=len(views), corner_rms_px=float(np.sqrt(np.mean(
            np.sum(residual(fit.x).reshape(-1,2)**2,axis=1)))),
            train_cases=[v[0] for v in views], split="train", success=bool(fit.success))
    return boards, dict(head_sha256=sha256(head_path), head_path=str(head_path),
                        T_world_head=head.tolist(), boards=report, holdout_used=False)


def stable_segments(records, translation_jump_m=.03, rotation_jump_deg=10.):
    """Detect changes using TRAIN relative A/B only; bind holdout by acquisition order.

    Input roots retain acquisition order. Within each session timestamps, when
    present, order frames; holdout detections never enter boundary decisions.
    """
    sessions={}
    for index,(root,r) in enumerate(records):
        session=(str(root),r.get('session_id','capture'))
        sessions.setdefault(session,[]).append((index,r))
    bindings={}; segments={}
    for session,rows in sessions.items():
        def stamp(item):
            r=item[1]
            frames=r.get('frames',[])
            times=[f['monotonic_s'] for f in frames if f.get('monotonic_s') is not None]
            return min(times) if times else float(r.get('timestamp_ns',r.get('monotonic_ns',item[0])))
        rows=sorted(rows,key=stamp); boundaries=[]; previous=None
        for index,r in rows:
            if r.get('split')!='train': continue
            frame=next((f for f in r.get('frames',[]) if f.get('role')=='head'),{})
            obs=(frame.get('detection') or {}).get('boards',{})
            if not all(obs.get(n,{}).get('accepted') for n in ('A','B')): continue
            relative=np.linalg.inv(transform(obs['A']['T_camera_board']))@transform(obs['B']['T_camera_board'])
            jump=previous is None or np.linalg.norm(relative[:3,3]-previous[:3,3])>translation_jump_m or np.degrees(
                Rotation.from_matrix(relative[:3,:3]@previous[:3,:3].T).magnitude())>rotation_jump_deg
            if jump: boundaries.append((stamp((index,r)),f'B_segment_{len(segments)+len(boundaries):04d}'))
            previous=relative
        if not boundaries: raise ValueError(f'no TRAIN A/B relative reference for session {session}')
        for index,r in rows:
            eligible=[b for b in boundaries if b[0]<=stamp((index,r))]
            segment=(eligible[-1] if eligible else boundaries[0])[1]
            bindings[r['case_id']]=segment
            segments.setdefault(segment,[]).append((records[index][0],r))
    return bindings,segments


def register(records, head_path):
    bindings,segments=stable_segments(records)
    # A is fixed globally. B receives a separate training-only fit in each
    # physically stable interval, including boundaries inside a capture run.
    boards,audit=_register(records,head_path)
    reports={}
    for name,rows in segments.items():
        fitted,report=_register(rows,head_path)
        boards[name]=fitted['B'];reports[name]=report['boards']['B']
    audit.update(segments=reports,case_board_B=bindings,
                 segment_detection=dict(split='train',translation_jump_m=.03,rotation_jump_deg=10.,
                                        holdout_binding='session/acquisition-time interval; no holdout pose fit'))
    return boards,audit

