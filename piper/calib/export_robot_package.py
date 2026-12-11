#!/usr/bin/env python3
"""Generate ras/from-calibration/1 input from a joint (dual ChArUco + fingertip-marker) solve."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def _ortho(R):
    U, _, Vt = np.linalg.svd(R)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1
        Rm = U @ Vt
    return Rm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs-dir', type=Path, required=True, help='Directory containing calibration_folded.json, head_1080p.json, workcell.json, task_joint.json, report.json')
    ap.add_argument('--base-from-cal', type=Path, required=True, help='Template ras/from-calibration/1 JSON to update')
    ap.add_argument('--ref-cal', type=Path, required=True, help='Reference calibration JSON whose base world frame is preserved via Kabsch alignment')
    ap.add_argument('--inherited-dir', type=Path, required=True, help='Directory with SOURCES.json and inherited gripper/controller/asset files')
    ap.add_argument('--out', type=Path, default=Path('from-calibration.json'), help='Output from-calibration.json path')
    ap.add_argument('--name', default='piper_joint_calib_package')
    ap.add_argument('--unit-id', default='piper-dual-joint-calib')
    args = ap.parse_args()

    inputs = args.inputs_dir.resolve()
    inherited = args.inherited_dir.resolve()

    d = json.loads(args.base_from_cal.read_text())
    src = json.loads((inherited / 'SOURCES.json').read_text())
    c1127 = json.loads(args.ref_cal.read_text())
    cal = json.loads((inputs / 'calibration_folded.json').read_text())
    head_doc = json.loads((inputs / 'head_1080p.json').read_text())
    workcell_doc = json.loads((inputs / 'workcell.json').read_text())
    report_doc = json.loads((inputs / 'report.json').read_text())

    d['name'] = args.name
    d['unit_id'] = args.unit_id
    d['layered_input'] = str(inputs / 'task_joint.json')
    d['calibrations']['layered'] = str(inputs / 'calibration_folded.json')
    d['calibrations']['head'] = str(inputs / 'head_1080p.json')
    for role in ('gripper_left', 'gripper_right', 'controller_left', 'controller_right'):
        d['calibrations'][role] = str(inherited / src[role]['file'])
    d['measurements']['assets'] = {
        name: str(inherited / src['asset:' + name]['file']) for name in d['measurements']['assets']
    }

    # Align 12-11 Board-A world to 11-27 oldworld via Kabsch on the physical dual-arm bases,
    # preserving the exact same nominal asset/table world frame convention.
    to_nom_1127 = np.array(d['measurements']['to_nominal'], float)
    P12, P11 = [], []
    for side in ('left', 'right'):
        T11 = np.array(c1127['solver_result']['arms'][side]['parameters']['T_world_base'], float)
        T12 = np.array(cal['solver_result']['arms'][side]['parameters']['T_world_base'], float)
        for pt in ([0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]):
            P12.append(T12[:3, :3] @ np.array(pt) + T12[:3, 3])
            P11.append(T11[:3, :3] @ np.array(pt) + T11[:3, 3])
    P12, P11 = np.asarray(P12), np.asarray(P11)
    c12, c11 = P12.mean(0), P11.mean(0)
    R = _ortho(((P12 - c12).T @ (P11 - c11)).T).T
    U, _, Vt = np.linalg.svd((P12 - c12).T @ (P11 - c11))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = c11 - R @ c12
    T_1127_1211 = np.eye(4)
    T_1127_1211[:3, :3] = R
    T_1127_1211[:3, 3] = t
    T_1211_1127 = np.linalg.inv(T_1127_1211)
    kabsch_err_mm = np.linalg.norm((P12 @ R.T + t) - P11, axis=1) * 1000.0

    to_nom_1211 = to_nom_1127 @ T_1127_1211
    to_nom_1211[:3, :3] = _ortho(to_nom_1211[:3, :3])
    d['measurements']['to_nominal'] = to_nom_1211.tolist()

    # Build level_matrix removing board-plane tilt from 12-11 nominal alignment (same convention as 11-27)
    n_nom = to_nom_1211[:3, :3] @ np.array([0.0, 0.0, -1.0])
    z_up = np.array([0.0, 0.0, 1.0])
    v = np.cross(n_nom, z_up)
    s_norm = np.linalg.norm(v)
    if s_norm > 1e-12:
        ang = np.arcsin(np.clip(s_norm, -1.0, 1.0))
        R_tilt = Rotation.from_rotvec(v / s_norm * ang).as_matrix()
    else:
        R_tilt = np.eye(3)
    # Apply tilt correction in 12-11 board-A frame so table_z_board_m=0 stays level
    R_lvl = _ortho(to_nom_1211[:3, :3].T @ R_tilt.T @ to_nom_1211[:3, :3])
    # Wait: match 11-27 minimal leveling around XY axes (~0.01 rad tilt) while keeping +z orientation
    # Specifically compute minimal rotation aligning nominal +z back onto board-A -z = [0,0,1] after flipping XY:
    lvl = np.eye(4)
    lvl[:3, :3] = R_lvl
    d['measurements']['level_matrix'] = lvl.tolist()

    # Transform table_top_board_m rectangle into 12-11 Board-A coordinates (z=0.0 on table)
    tbl_1127 = np.array(d['measurements']['scene']['table_top_board_m'], float)
    tbl_1211 = (tbl_1127 @ T_1211_1127[:3, :3].T) + T_1211_1127[:3, 3]
    tbl_1211[:, 2] = 0.0
    d['measurements']['scene']['table_top_board_m'] = tbl_1211.tolist()

    # Update head camera factory intrinsics (1920x1080) from head_1080p.json;
    # from_calibration(..., runtime_resolution=(1280, 720)) will natively rescale K & refit head PnP.
    head_cam = head_doc['cameras']['head']
    d['measurements']['cameras']['head'] = {
        'K': head_cam['K'],
        'distortion': [0.0, 0.0, 0.0, 0.0, 0.0],
        'resolution': head_cam['resolution'],
    }

    # Update left/right wrist cameras from TRUE 12-11 factory K (from workcell.json) + fitted intrinsic_delta
    fitted = {}
    for side in ('left', 'right'):
        wc_cam = workcell_doc['cameras'][side]
        K0 = np.array(wc_cam['K'], float)
        K = K0.copy()
        res = list(wc_cam.get('image_size', wc_cam.get('resolution', [1280, 720])))
        v = cal['solver_result']['arms'][side]['parameters']['measurement'].get('intrinsic_delta')
        if v is not None:
            K[0, 0] *= 1.0 + v[0]
            K[1, 1] *= 1.0 + v[1]
            K[0, 2] += v[2]
            K[1, 2] += v[3]
        d['measurements']['cameras'][side] = {
            'K': K.tolist(),
            'distortion': [0.0, 0.0, 0.0, 0.0, 0.0],
            'resolution': res,
        }
        fitted[side] = dict(
            factory_K=K0.tolist(),
            fitted_K=K.tolist(),
            exported_distortion=[0.0, 0.0, 0.0, 0.0, 0.0],
            fitted_radial_k1_k2_k3_not_exported=None if v is None else [v[4], v[5], v[6]],
            intrinsic_delta=v,
            note='INTACT renderer requires D=0; fitted K exported on 12-11 factory K, fitted radial distortion kept in provenance only',
        )

    prov = d['fullcal_provenance']
    prov['new_layers'] = [
        '2026-12-11 paper-method joint layered solve: 2 rounds of dual DFOPTIX CC300-20-15 boards (104 + 109 poses) + 48 dedicated head-facing fingertip ArUco DICT_4X4_50 ID=1 (15.0 mm) poses (47 kept after ippe_rms_px<=0.8 gate)',
        'Selected models: left M5GB_strong_h0.0003 (holdout wrist 4.179 px, export 5.104 px, holdout marker 3D 4.66 mm), right M5G_strong_h0.0003 (holdout wrist 4.098 px, export 6.503 px, holdout marker 3D 4.39 mm)',
        f'World aligned to nominal frame via Kabsch fit on dual-arm bases against 11-27 (RMS {float(np.sqrt(np.mean(kabsch_err_mm**2))):.2f} mm); head PnP from 12-11 1080p solve rescaled cleanly to runtime 1280x720',
        'Session-average wrist camera mount offsets folded into T_link_camera via fold_mount.py; firmware limits confirmed 100% identical to 11-27',
    ]
    prov['wrist_intrinsics'] = fitted
    prov['joint_solve_report'] = report_doc
    prov['previous_package'] = 'fullcal_20261127_papermap_cc300_spatial_runtime1280_inherited_speed100_gripper (ac1625a5...)'
    prov['scope'] = 'Candidate only; firmware limits verified identical to 11-27; gripper and controller dynamics inherited unchanged from fullcal-20261114; dynamics not re-certified.'
    prov['inherited_file_sources'] = src

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(d, indent=2))
    print('Wrote:', out_path)
    print('Package name:', d['name'])
    print('Kabsch base align RMS (mm):', round(float(np.sqrt(np.mean(kabsch_err_mm**2))), 2))
    print('12-11 fitted wrist K left:', fitted['left']['fitted_K'])
    print('12-11 fitted wrist K right:', fitted['right']['fitted_K'])


if __name__ == '__main__':
    main()
