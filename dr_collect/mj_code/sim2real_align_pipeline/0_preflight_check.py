"""Pre-flight obstacle clearance and head-FOV safety verifier for single-pass Piper capture."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from pxr import Usd


def _dist_to_box_xy(p_xy: np.ndarray, lo_xy: np.ndarray, hi_xy: np.ndarray) -> float:
    dx = max(float(lo_xy[0] - p_xy[0]), 0.0, float(p_xy[0] - hi_xy[0]))
    dy = max(float(lo_xy[1] - p_xy[1]), 0.0, float(p_xy[1] - hi_xy[1]))
    return float(np.hypot(dx, dy))


def main() -> int:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument('--poses', type=Path, default=here / 'poses_default.json')
    ap.add_argument('--workcell', type=Path, default=here / 'workcell_default.json')
    _bundle_root = Path(__file__).resolve().parents[2]
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    args = ap.parse_args()

    pkg = args.pkg.resolve()
    for p in (pkg / 'code/v3_helpers', pkg / 'code', pkg / 'scene'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from package_runtime import CV_TO_GL, PackageRuntime

    stage = Usd.Stage.Open(str(pkg / 'scene/scene.usdc'))
    rt = PackageRuntime(stage, pkg / 'scene', allow_unaccepted=True)
    wc = json.loads(args.workcell.read_text(encoding='utf-8'))
    poses_cfg = json.loads(args.poses.read_text(encoding='utf-8'))
    wps = poses_cfg['waypoints']

    T_ba_baseL = np.asarray(wc['arms']['left']['T_world_base'], dtype=np.float64)
    T_ba_usd = T_ba_baseL @ np.linalg.inv(rt.predict_links('left', np.zeros(6))[0])
    col_obs = next(o for o in wc['obstacles'] if o['name'] == 'head_column')
    col_lo, col_hi = np.asarray(col_obs['lower_m']), np.asarray(col_obs['upper_m'])

    K_head = np.asarray(rt.cameras['high']['authored_pinhole']['pinhole_K'], dtype=np.float64) / 2.0
    K_head[2, 2] = 1.0
    T_cw_usd = np.linalg.inv(np.asarray(rt.cameras['high']['T_world_camera_gl'], dtype=np.float64) @ CV_TO_GL)

    def inspect_cfg(qL, qR):
        linksL = rt.predict_links('left', np.asarray(qL, dtype=np.float64))
        linksR = rt.predict_links('right', np.asarray(qR, dtype=np.float64))
        min_z_link, min_z_tip, min_col, min_boardB, min_left_x = 1e9, 1e9, 1e9, 1e9, 1e9
        tips_ba, uvs_all = {}, []
        for side, links in (('left', linksL), ('right', linksR)):
            for idx in range(3, 7):
                p_ba = (T_ba_usd @ links[idx])[:3, 3]
                min_z_link = min(min_z_link, float(-p_ba[2]))
                min_col = min(min_col, _dist_to_box_xy(p_ba[:2], col_lo[:2], col_hi[:2]))
                min_boardB = min(min_boardB, float(p_ba[1] - (-0.173)))
                if side == 'left':
                    min_left_x = min(min_left_x, float(p_ba[0]))
            T_l6_ba = T_ba_usd @ links[6]
            tip_ba = T_l6_ba[:3, :3] @ np.array([0.0, 0.0, 0.140]) + T_l6_ba[:3, 3]
            tips_ba[side] = tip_ba
            min_z_tip = min(min_z_tip, float(-tip_ba[2]))
            min_col = min(min_col, _dist_to_box_xy(tip_ba[:2], col_lo[:2], col_hi[:2]))
            min_boardB = min(min_boardB, float(tip_ba[1] - (-0.173)))
            if side == 'left':
                min_left_x = min(min_left_x, float(tip_ba[0]))

            for off in (np.zeros(3), np.array([0.0, 0.0, 0.140]), np.array([-0.05, 0.0, 0.0])):
                pu = links[6][:3, :3] @ off + links[6][:3, 3]
                pc = T_cw_usd[:3, :3] @ pu + T_cw_usd[:3, 3]
                uvs_all.append(K_head[:2, :2] @ (pc[:2] / pc[2]) + K_head[:2, 2])
        uvs = np.asarray(uvs_all)
        lr_sep = float(np.linalg.norm(tips_ba['left'] - tips_ba['right']))
        margin = float(min(uvs[:, 0].min(), 640.0 - uvs[:, 0].max(), uvs[:, 1].min(), 360.0 - uvs[:, 1].max()))
        return {
            'z_link_mm': round(min_z_link * 1000.0, 1),
            'z_tip_mm': round(min_z_tip * 1000.0, 1),
            'col_mm': round(min_col * 1000.0, 1),
            'boardB_mm': round(min_boardB * 1000.0, 1),
            'left_x_mm': round(min_left_x * 1000.0, 1),
            'lr_sep_mm': round(lr_sep * 1000.0, 1),
            'fov_margin_px': round(margin, 1),
        }

    if not wps:
        raise ValueError('Empty waypoint set')
    all_ok = True
    for wp in wps:
        st = inspect_cfg(wp['q_left'], wp['q_right'])
        if wp['split'] == 'home':
            ok = st['z_link_mm'] >= 145.0 and st['z_tip_mm'] >= 130.0 and st['col_mm'] >= 180.0 and st['lr_sep_mm'] >= 220.0
        else:
            ok = (
                st['z_link_mm'] >= 150.0 and st['z_tip_mm'] >= 130.0 and st['col_mm'] >= 180.0
                and st['boardB_mm'] >= 120.0 and st['left_x_mm'] > -220.0 and st['lr_sep_mm'] >= 220.0
                and st['fov_margin_px'] >= 35.0
            )
        all_ok = all_ok and ok
        print(f"{wp['name']:22s} [{wp['split']:7s}] ok={ok} {st}")

    home = {'name': 'home', 'q_left': [0.] * 6, 'q_right': [0.] * 6}
    seq = [home, *wps, home]
    worst = {'z_link_mm': 1e9, 'z_tip_mm': 1e9, 'col_mm': 1e9, 'boardB_mm': 1e9, 'lr_sep_mm': 1e9}
    for i in range(len(seq) - 1):
        qL0, qR0 = np.asarray(seq[i]['q_left']), np.asarray(seq[i]['q_right'])
        qL1, qR1 = np.asarray(seq[i + 1]['q_left']), np.asarray(seq[i + 1]['q_right'])
        for t in np.linspace(0.0, 1.0, 31):
            a = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
            st = inspect_cfg(qL0 + a * (qL1 - qL0), qR0 + a * (qR1 - qR0))
            for k in worst:
                worst[k] = min(worst[k], st[k])
            if not (st['z_link_mm'] >= 145.0 and st['z_tip_mm'] >= 125.0 and st['col_mm'] >= 175.0 and st['boardB_mm'] >= 115.0 and st['lr_sep_mm'] >= 215.0):
                all_ok = False
                print(f"TRANSITION FAIL: {seq[i]['name']} -> {seq[i+1]['name']} at t={t:.2f}: {st}")
    print('Single-pass worst transition:', worst, 'ALL_OK=', all_ok)
    return 0 if all_ok else 2


if __name__ == '__main__':
    raise SystemExit(main())
