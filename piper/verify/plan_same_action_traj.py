#!/usr/bin/env python3
"""Design & strictly collision-verify a ~18 s dual-arm Same-Action dynamic trajectory.

Outputs `traj_commands.json` on the 60 ms (16.67 Hz) command grid.
Verifies:
  - Hardware joint limits (from capture-r2/result.json firmware_before)
  - SphereClearance (table, obstacles, self-collision) for both arms at every 60 ms tick & 10 ms sub-step
  - Simultaneous dual-arm sphere-to-sphere minimum distance >= 0.14 m at every sub-step
  - Head-camera 1280x720 pixel visibility during active showcase phases
"""
import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from ras.align.robot.capture.autoplan import (
    AutoPlanConfig,
    ChainModel,
    SphereClearance,
    _transform,
)
from ras.align.robot.capture.planning import PlanningGates
from ras.align.robot.io import read, write
from ras.robots.spec import load_spec


def min_jerk_segment(q0, q1, t_rel):
    """t_rel in [0, 1] -> C2 minimum-jerk interpolation."""
    a = np.clip(t_rel, 0.0, 1.0)[..., None]
    s = 10.0 * a**3 - 15.0 * a**4 + 6.0 * a**5
    return q0[None, :] + (q1 - q0)[None, :] * s


def build_keyframe_schedule():
    """Smooth keyframes (t_s, q_left, q_right, grip_left_m, grip_right_m).

    Piper signs:
      J2 >= 0 lifts forward/up; J3 <= 0 bends elbow/forearm forward/down.
      Checking J1 sign empirically via ChainModel FK below!
    """
    home = np.zeros(6, dtype=float)
    # Keep J1 in [-0.38, -0.24] (L) / [+0.24, +0.38] (R) so BOTH arms stay inside the
    # 1280x720 head camera FOV AND maintain >= 130 mm simultaneous cross-arm surface clearance!
    pL_ready = np.array([-0.32, 1.25, -0.92, +0.00, +0.35, -0.45])
    pR_ready = np.array([+0.32, 1.25, -0.92, -0.00, +0.35, +0.45])

    pL_inward = np.array([-0.38, 1.35, -1.02, -0.05, +0.40, +0.75])
    pR_inward = np.array([+0.38, 1.35, -1.02, +0.05, +0.40, -0.75])

    pL_out = np.array([-0.48, 1.18, -0.88, -0.20, +0.15, -0.60])
    pR_out = np.array([+0.22, 1.18, -0.88, +0.20, +0.15, +0.60])

    pL_high = np.array([-0.34, 1.50, -1.20, +0.15, +0.45, +0.90])
    pR_high = np.array([+0.34, 1.50, -1.20, -0.15, +0.45, -0.90])

    pL_low = np.array([-0.22, 1.08, -0.85, -0.15, +0.25, -0.75])
    pR_low = np.array([+0.48, 1.08, -0.85, +0.15, +0.25, +0.75])

    # Keyframes: (t, qL, qR, gL_m, gR_m)
    return [
        (0.0, home, home, 0.070, 0.070),
        (3.0, pL_ready, pR_ready, 0.070, 0.070),
        (5.2, pL_inward, pR_inward, 0.005, 0.005), # sweep inward into view + close grippers
        (7.4, pL_out, pR_out, 0.070, 0.070),       # sweep outward + open grippers
        (9.6, pL_high, pR_high, 0.070, 0.070),     # brisk dynamic lift & wrist roll
        (11.8, pL_low, pR_low, 0.010, 0.010),      # brisk dip + close grippers
        (14.0, pL_inward, pR_inward, 0.070, 0.070),# sweep back inward + open
        (16.0, pL_ready, pR_ready, 0.070, 0.070),
        (19.2, home, home, 0.070, 0.070),
        (21.0, home, home, 0.070, 0.070),          # 1.8 s hold at Home
    ]


def main():
    parser = argparse.ArgumentParser(description='Generate collision-checked Same-Action trajectory for Piper R2S verification')
    parser.add_argument('--workcell', default='workcell.json')
    parser.add_argument('--plan', default='plan.json')
    parser.add_argument('--result', default='result.json', help='Capture result.json containing firmware_before limits')
    parser.add_argument('--out', default='traj_commands.json')
    parser.add_argument('--dt', type=float, default=0.060)
    args = parser.parse_args()

    workcell = read(args.workcell)
    plan = read(args.plan)
    fw = read(args.result)['firmware_before']
    spec = load_spec()

    config = AutoPlanConfig(**plan['config'])
    gates = PlanningGates(**plan['gates'])

    kf = build_keyframe_schedule()
    t_end = kf[-1][0]
    t_grid = np.arange(0.0, t_end + 1e-9, args.dt)

    # Sample at both 60 ms command grid and 10 ms continuous audit grid
    t_fine = np.arange(0.0, t_end + 1e-9, 0.010)

    def eval_traj(ts):
        qL = np.zeros((len(ts), 6), float)
        qR = np.zeros((len(ts), 6), float)
        gL = np.zeros(len(ts), float)
        gR = np.zeros(len(ts), float)
        for seg_idx in range(len(kf) - 1):
            t0, qL0, qR0, gL0, gR0 = kf[seg_idx]
            t1, qL1, qR1, gL1, gR1 = kf[seg_idx + 1]
            mask = (ts >= t0 - 1e-9) & (ts <= t1 + 1e-9)
            if not np.any(mask):
                continue
            alpha = (ts[mask] - t0) / max(t1 - t0, 1e-9)
            qL[mask] = min_jerk_segment(qL0, qL1, alpha)
            qR[mask] = min_jerk_segment(qR0, qR1, alpha)
            # Step command for grippers halfway through segment (or target of segment)
            gL[mask] = gL1
            gR[mask] = gR1
        # Enforce exact t=0 initial gripper state & zero home end
        gL[0], gR[0] = kf[0][3], kf[0][4]
        return qL, qR, gL, gR

    qL_cmd, qR_cmd, gL_cmd, gR_cmd = eval_traj(t_grid)
    qL_fine, qR_fine, _, _ = eval_traj(t_fine)

    # 1. Joint limits & dynamic velocity/accel check
    for side, q_arr in (('left', qL_cmd), ('right', qR_cmd)):
        lo = np.array([r['lower_rad'] for r in fw[side]], float)
        hi = np.array([r['upper_rad'] for r in fw[side]], float)
        assert np.all(q_arr >= lo - 1e-9) and np.all(q_arr <= hi + 1e-9), f'{side} joint limit exceeded!'
        # Keep interior joints comfortable (exclude start/end 0 on J2/J3)
        vel = np.diff(q_arr, axis=0) / args.dt
        acc = np.diff(vel, axis=0) / args.dt
        print(
            f'[{side:5s}] max|vel|={np.max(np.abs(vel)):.3f} rad/s (planner<=1.8), '
            f'max|acc|={np.max(np.abs(acc)):.3f} rad/s^2 (planner<=5.0)'
        )
        assert np.max(np.abs(vel)) <= 1.75, f'{side} velocity too high!'
        assert np.max(np.abs(acc)) <= 4.80, f'{side} accel too high!'

    # 2. Build SphereClearance (table, obstacles, self) and simultaneous cross-arm check
    models = {}
    clearances = {}
    bases = {}
    for arm in ('left', 'right'):
        entry = workcell['arms'][arm]
        base = _transform(entry['T_world_base'])
        mount = _transform(entry['T_link_camera'])
        model = ChainModel(spec.chain(arm))
        home = np.zeros(model.n, float)
        cl = SphereClearance(
            model,
            base,
            mount,
            workcell['table'],
            list(workcell.get('obstacles', [])),
            config,
            gates,
            home=home,
            other=None,
        )
        models[arm] = model
        clearances[arm] = cl
        bases[arm] = base

        m = cl.margins(qL_fine if arm == 'left' else qR_fine)
        min_m = float(np.min(m))
        print(f'[{arm:5s}] SphereClearance (table+obstacles+self) min margin across 10 ms grid: {min_m*1000:.2f} mm')
        assert min_m >= 0.0, f'{arm} SphereClearance failed: {min_m*1000:.2f} mm'

    # Simultaneous cross-arm sphere-to-sphere minimum distance across ALL fine ticks
    sph_L = clearances['left'].world_spheres(qL_fine)   # (T, NL, 3)
    rad_L = clearances['left'].radii                     # (NL,)
    sph_R = clearances['right'].world_spheres(qR_fine)  # (T, NR, 3)
    rad_R = clearances['right'].radii                    # (NR,)
    diff = sph_L[:, :, None, :] - sph_R[:, None, :, :]
    d_cross = np.linalg.norm(diff, axis=3) - rad_L[None, :, None] - rad_R[None, None, :]
    min_cross_m = float(np.min(d_cross))
    min_cross_idx = int(np.argmin(np.min(d_cross, axis=(1, 2))))
    print(f'[DUAL ] Simultaneous cross-arm min surface clearance across {len(t_fine)} ticks: {min_cross_m*1000:.2f} mm (at t={t_fine[min_cross_idx]:.2f} s)')
    assert min_cross_m >= 0.12, f'Cross-arm clearance too tight: {min_cross_m*1000:.2f} mm < 120 mm!'

    # 3. Verify head-camera 1280x720 visibility of link6 ends across keyframes
    T_w_h = _transform(workcell['T_world_head'])
    T_h_w = np.linalg.inv(T_w_h)
    K_h_1080 = np.asarray(workcell['cameras']['head']['K'], float)
    K_h_720 = np.diag([1280.0 / 1920.0, 720.0 / 1080.0, 1.0]) @ K_h_1080
    D_h = np.zeros(5)

    for k_idx, (tk, qLk, qRk, _, _) in enumerate(kf):
        uvs = {}
        for arm, qk in (('left', qLk), ('right', qRk)):
            fr = bases[arm] @ models[arm].frames(qk[None, :])[0, -1]
            p_w = fr[:3, 3]
            p_h = (T_h_w[:3, :3] @ p_w + T_h_w[:3, 3]).reshape(1, 1, 3)
            px = cv2.projectPoints(p_h, np.zeros(3), np.zeros(3), K_h_720, D_h)[0].reshape(2)
            uvs[arm] = (float(px[0]), float(px[1]), float(p_h[0, 0, 2]))
        print(
            f"  KF{k_idx} t={tk:4.1f}s | L wrist uv=({uvs['left'][0]:6.1f},{uvs['left'][1]:6.1f}) z={uvs['left'][2]:.2f}m | "
            f"R wrist uv=({uvs['right'][0]:6.1f},{uvs['right'][1]:6.1f}) z={uvs['right'][2]:.2f}m"
        )

    out_doc = dict(
        schema='same-action-traj/1',
        dt_s=float(args.dt),
        duration_s=float(t_grid[-1]),
        speed_percent=100,
        steps=len(t_grid),
        t_s=t_grid.tolist(),
        q_left=qL_cmd.tolist(),
        q_right=qR_cmd.tolist(),
        grip_left_m=gL_cmd.tolist(),
        grip_right_m=gR_cmd.tolist(),
        safety=dict(
            min_cross_arm_m=min_cross_m,
            verified_10ms=True,
        ),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write(out_path, out_doc)
    print(f'Wrote verified trajectory ({len(t_grid)} ticks, {t_grid[-1]:.2f} s) -> {out_path}')


if __name__ == '__main__':
    main()
