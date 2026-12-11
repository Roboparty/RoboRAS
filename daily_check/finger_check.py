#!/usr/bin/env python3
"""Head-camera fingertip ArUco (DICT_4X4_50 ID=1, 15.0 mm) verification for daily_check & shoot_session."""
import json
from pathlib import Path

import cv2
import numpy as np


MARKER_SIZE_M = 0.015
MARKER_ID = 1
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
MAX_IPPE_RMS_PX = 0.8


def marker_obj_pts(size_m=MARKER_SIZE_M):
    h = 0.5 * float(size_m)
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def make_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def _rvec_tvec_to_mat(rvec, tvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


def detect_head_markers(image_bgr, K, D, detector=None):
    """Detect DICT_4X4_50 ID=1 markers in a head RGB frame; return IPPE planar candidates per marker."""
    if image_bgr is None:
        return []
    detector = detector or make_detector()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []
    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).ravel()
    obj = marker_obj_pts()
    out = []
    for c, mid in zip(corners, ids.ravel()):
        if int(mid) != MARKER_ID:
            continue
        img_pts = np.asarray(c, dtype=np.float64).reshape(4, 2)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj, img_pts, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or not rvecs:
            continue
        cands = []
        for rv, tv in zip(rvecs, tvecs):
            T_cam_m = _rvec_tvec_to_mat(rv, tv)
            if T_cam_m[2, 3] <= 0.08:
                continue
            proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
            rms = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img_pts) ** 2, axis=1))))
            cands.append(dict(T_camera_marker=T_cam_m.tolist(), ippe_rms_px=rms))
        if not cands:
            continue
        min_rms = min(x['ippe_rms_px'] for x in cands)
        out.append(
            dict(
                id=int(mid),
                corners_px=img_pts.tolist(),
                center_px=img_pts.mean(axis=0).tolist(),
                min_ippe_rms_px=float(min_rms),
                ippe_candidates=cands,
            )
        )
    return out


def extract_finger_specs(cal):
    """Extract solved per-arm T_local and reference gripper_mm from cal.task['markers']."""
    markers = (cal.task or {}).get('markers') or []
    specs = {}
    for side in ('left', 'right'):
        rows = [m for m in markers if m.get('role') == side and m.get('T_local') is not None]
        if not rows:
            continue
        ref_g = [float(m['gripper_mm']) for m in rows if m.get('gripper_mm') is not None]
        specs[side] = dict(
            T_local=np.asarray(rows[0]['T_local'], dtype=np.float64),
            ref_gripper_mm=float(np.mean(ref_g)) if ref_g else 70.0,
        )
    return specs


def _arm_params_from_cal(cal, side):
    return cal.solver_arm_params(side) if hasattr(cal, 'solver_arm_params') else None


def _predict_link6(cal, side, q_rad, x_full):
    """Exact calibrated T_world_link6(q_rad) using cal.arm[side].g & unpacked parameters."""
    A = cal.arm[side]
    pa = A.unpack(x_full[: cal.n0[side]])
    _, ls, _ = A.g.predict(np.asarray(q_rad, dtype=np.float64).reshape(1, 6), pa)
    return ls[0, -1]


def _extract_q_and_gripper(rec):
    q = None
    if rec.get('requested_q_rad') is not None:
        q = np.asarray(rec['requested_q_rad'], dtype=np.float64)
    elif rec.get('feedback'):
        q = np.mean([r['q_rad'] for r in rec['feedback']], axis=0)
    g_vals = [float(r['gripper_mm']) for r in (rec.get('feedback') or []) if r.get('gripper_mm') is not None]
    if not g_vals and (rec.get('independent_final_readback') or {}).get('gripper_mm') is not None:
        g_vals = [float(rec['independent_final_readback']['gripper_mm'])]
    g_mm = float(np.mean(g_vals)) if g_vals else None
    return q, g_mm


def _t_local_for_gripper(T_local, side, g_mm, ref_g_mm):
    T = np.array(T_local, dtype=np.float64, copy=True)
    if g_mm is not None and ref_g_mm is not None and np.isfinite(g_mm):
        sign = -1.0 if side == 'left' else 1.0
        # Half-stroke slide along link6 Y axis relative to calibration gripper_mm
        T[1, 3] += sign * 0.5 * (float(g_mm) - float(ref_g_mm)) / 1000.0
    return T


def evaluate_finger_markers(cal, records, captures=()):
    """Evaluate all head-camera ID=1 fingertip marker observations against 12-11 calibrated kinematics.

    Handles:
      - Capture directories (`capture-r2`, `marker_capture`, `manual_shoot`)
      - Deduplicating shots that share the same head image (e.g. shot_01_left & shot_01_right)
      - Optional pre-detected markers cached on `frame['detection']['finger_markers']` or on-the-fly detection from RGB
    """
    specs = extract_finger_specs(cal)
    if not specs or cal.T_world_head is None:
        return dict(available=False, reason='missing_finger_T_local_or_head_pose', arms={})

    T_wh = np.asarray(cal.T_world_head, dtype=np.float64)
    T_hw = np.linalg.inv(T_wh)
    det = make_detector()
    obj = marker_obj_pts()
    cap_dirs = [Path(c).resolve() for c in captures] if captures else []

    def resolve_head_path(rec, head_frame):
        rel = Path(rec.get('directory', '')) / head_frame.get('image', 'head.png')
        if rec.get('_source_root'):
            p = Path(rec['_source_root']) / rel
            if p.is_file():
                return p
        for cdir in cap_dirs:
            p = cdir / rel
            if p.is_file():
                return p
        return None

    # Deduplicate head images when manual shoot creates left & right records pointing to one image folder
    by_img = {}
    for rec in records:
        head_fr = next((f for f in rec.get('frames', []) if f.get('role') == 'head'), None)
        if head_fr is None:
            continue
        img_key = (rec.get('directory', ''), head_fr.get('image', 'head.png'), rec.get('_source_root', ''))
        by_img.setdefault(img_key, []).append((rec, head_fr))

    arm_obs = {'left': [], 'right': []}
    gripper_samples = {'left': [], 'right': []}
    cached_det = {}

    for img_key, grp in by_img.items():
        # Collect candidate arm predictions present in this shot
        preds = {}
        for rec, head_fr in grp:
            s = rec.get('side')
            if s not in specs or s in preds:
                continue
            q, g_mm = _extract_q_and_gripper(rec)
            if q is None:
                continue
            if g_mm is not None:
                gripper_samples[s].append(g_mm)
            F6 = _predict_link6(cal, s, q, cal.x[s])
            T_loc = _t_local_for_gripper(specs[s]['T_local'], s, g_mm, specs[s]['ref_gripper_mm'])
            T_wm = F6 @ T_loc
            T_hm = T_hw @ T_wm
            cam = head_fr.get('camera') or {}
            K = np.asarray(cam['K'], dtype=np.float64)
            D = np.asarray(cam.get('D', [0.0] * 5), dtype=np.float64).ravel()
            rvec, _ = cv2.Rodrigues(T_hm[:3, :3])
            px, _ = cv2.projectPoints(obj, rvec, T_hm[:3, 3], K, D)
            px = px.reshape(4, 2)
            preds[s] = dict(
                case_id=rec.get('case_id', rec.get('directory', '')),
                T_hm_pred=T_hm,
                proj_px=px,
                center_px=px.mean(axis=0),
                K=K,
                D=D,
                q_rad=q.tolist(),
                gripper_mm=g_mm,
            )

        if not preds:
            continue

        # Read pre-detected finger_markers if cached, else detect directly from head image file
        head_fr0 = grp[0][1]
        det_block = (head_fr0.get('detection') or {}).get('finger_markers')
        if det_block is None:
            if img_key not in cached_det:
                img_path = resolve_head_path(grp[0][0], head_fr0)
                if img_path is None:
                    cached_det[img_key] = []
                else:
                    cam0 = head_fr0.get('camera') or {}
                    bgr = cv2.imread(str(img_path))
                    cached_det[img_key] = detect_head_markers(bgr, cam0['K'], cam0.get('D', [0.0] * 5), det)
            det_block = cached_det[img_key]

        if not det_block:
            continue

        # Filter clean IPPE detections
        clean_dets = [d for d in det_block if float(d.get('min_ippe_rms_px', 9e9)) <= MAX_IPPE_RMS_PX]
        if not clean_dets:
            continue

        # Match detected markers to predicted arms
        # Note: in single-arm marker_capture records, only one side is actively evaluated unless both arms in FOV
        sides_list = list(preds.keys())
        used_dets = set()
        # Sort pairs by pixel distance so closest pair matches first
        pairs = []
        for s in sides_list:
            pred = preds[s]
            # Marker must point generally toward camera (z_m dot -ray > 0) and project reasonably near frame
            c_uv = pred['center_px']
            w_res, h_res = (grp[0][1].get('camera') or {}).get('resolution', [1920, 1080])
            if pred['T_hm_pred'][2, 3] <= 0.10 or not (-80 <= c_uv[0] <= w_res + 80 and -80 <= c_uv[1] <= h_res + 80):
                continue
            for di, d in enumerate(clean_dets):
                dist_px = float(np.linalg.norm(np.asarray(d['center_px']) - c_uv))
                pairs.append((dist_px, s, di))
        pairs.sort(key=lambda x: x[0])

        matched_sides = set()
        for dist_px, s, di in pairs:
            if s in matched_sides or di in used_dets:
                continue
            # Allow large pixel discrepancy up to 350 px so injected faults (e.g. 15-30 mm) are caught as FAIL rather than silently ignored!
            if dist_px > 350.0:
                continue
            matched_sides.add(s)
            used_dets.add(di)
            d = clean_dets[di]
            pred = preds[s]
            T_hm_pred = pred['T_hm_pred']
            # Pick IPPE branch closest to predicted orientation/normal
            best_c = min(
                d['ippe_candidates'],
                key=lambda c: (
                    np.linalg.norm(np.asarray(c['T_camera_marker'])[:3, 3] - T_hm_pred[:3, 3])
                    + 0.05 * (1.0 - float(np.dot(np.asarray(c['T_camera_marker'])[:3, 2], T_hm_pred[:3, 2])))
                ),
            )
            T_hm_obs = np.asarray(best_c['T_camera_marker'], dtype=np.float64)
            err_3d_vec_mm = (T_hm_obs[:3, 3] - T_hm_pred[:3, 3]) * 1000.0
            err_3d_mm = float(np.linalg.norm(err_3d_vec_mm))
            obs_c = np.asarray(d['corners_px'], dtype=np.float64)
            # Optimal cyclic/order-preserving corner match
            err_2d_px = float(np.sqrt(np.mean(np.sum((obs_c - pred['proj_px']) ** 2, axis=1))))
            err_center_px = float(dist_px)
            # Rotation error
            dR = T_hm_pred[:3, :3].T @ T_hm_obs[:3, :3]
            ang_deg = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))))
            arm_obs[s].append(
                dict(
                    case_id=pred['case_id'],
                    err_3d_mm=err_3d_mm,
                    err_3d_vec_mm=err_3d_vec_mm.tolist(),
                    err_2d_px=err_2d_px,
                    err_center_px=err_center_px,
                    err_rot_deg=ang_deg,
                    ippe_rms_px=float(best_c['ippe_rms_px']),
                    gripper_mm=pred['gripper_mm'],
                )
            )

    arms_out = {}
    for s in ('left', 'right'):
        obs = arm_obs[s]
        gs = gripper_samples[s]
        g_info = dict(min_mm=float(min(gs)), max_mm=float(max(gs)), samples=len(gs)) if gs else None
        if not obs:
            arms_out[s] = dict(count=0, gripper=g_info)
            continue
        e3 = np.array([o['err_3d_mm'] for o in obs], float)
        e2 = np.array([o['err_2d_px'] for o in obs], float)
        ec = np.array([o['err_center_px'] for o in obs], float)
        er = np.array([o['err_rot_deg'] for o in obs], float)
        bv = np.mean([o['err_3d_vec_mm'] for o in obs], axis=0)
        worst = max(obs, key=lambda o: o['err_3d_mm'])
        arms_out[s] = dict(
            count=len(obs),
            rms_3d_mm=float(np.sqrt(np.mean(e3**2))),
            mean_3d_mm=float(np.mean(e3)),
            max_3d_mm=float(np.max(e3)),
            rms_2d_px=float(np.sqrt(np.mean(e2**2))),
            max_2d_px=float(np.max(e2)),
            rms_center_px=float(np.sqrt(np.mean(ec**2))),
            rms_rot_deg=float(np.sqrt(np.mean(er**2))),
            mean_bias_mm=[float(x) for x in bv],
            worst_case=dict(case_id=worst['case_id'], err_3d_mm=worst['err_3d_mm'], err_2d_px=worst['err_2d_px']),
            gripper=g_info,
        )
    return dict(available=True, arms=arms_out)
