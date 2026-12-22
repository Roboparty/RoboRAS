#!/usr/bin/env python3
"""Execute the collision-verified Same-Action trajectory on real dual Piper arms.

Synchronously records:
  - 60 ms (16.67 Hz) joint & gripper commands at speed_percent=100
  - ~200 Hz passive SocketCAN joint + gripper feedback (via left/right_feedback.jsonl)

Safety:
  - Verifies CAN USB adapter serials before connecting
  - Uses native RoboRAS session(...) (ESTOP env guard, CAN locks, non-teach check, target limit check)
  - Guarantees safe auto-home on entry and exit (via try/finally)
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from ras.align.robot.io import read, write
from ras.robots.piper.runtime import config_from, session


def verify_can_serials(buses, expected_serials=None):
    for side, iface in buses.items():
        dev = Path('/sys/class/net') / iface / 'device'
        serial_path = dev.resolve().parent / 'serial'
        serial = serial_path.read_text().strip() if serial_path.is_file() else None
        expected = (expected_serials or {}).get(side) or (expected_serials or {}).get(iface)
        if expected and serial != expected:
            raise RuntimeError(f'CAN serial mismatch on {iface} ({side}): got {serial}, expected {expected}')
        state = (Path('/sys/class/net') / iface / 'operstate').read_text().strip()
        if state != 'up':
            raise RuntimeError(f'CAN interface {iface} ({side}) state={state} != up')


def load_jsonl(path):
    rows = []
    if Path(path).exists():
        with Path(path).open('r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traj', default='traj_commands.json')
    parser.add_argument('--config', default='hardware.json')
    parser.add_argument('--adapters', default=None, help='Optional arm_adapters.json mapping side -> USB serial')
    parser.add_argument('--out-root', default='.')
    args = parser.parse_args()

    if os.environ.get('PIPER_OPERATOR_AT_ESTOP') != 'CONFIRMED':
        raise RuntimeError('Set PIPER_OPERATOR_AT_ESTOP=CONFIRMED before hardware execution!')

    traj = read(args.traj)
    cfg = config_from(read(args.config))
    expected_serials = json.loads(Path(args.adapters).read_text()) if args.adapters else None
    verify_can_serials(cfg['buses'], expected_serials)

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.out_root) / f'real_run_{stamp}'

    qL = np.asarray(traj['q_left'], float)
    qR = np.asarray(traj['q_right'], float)
    gL = np.asarray(traj['grip_left_m'], float)
    gR = np.asarray(traj['grip_right_m'], float)
    dt = float(traj['dt_s'])
    steps = len(qL)

    print(f'Opening session, out_dir={out_dir}', flush=True)

    commands_arm = []
    commands_grip = []
    t_zero = None

    with session(out_dir, cfg, cameras=False) as s:
        for arm in s.arms.values():
            arm.gripper_max_opening_m = float(cfg.get('gripper_max_opening_m', 0.1))

        # Validate every single command target before moving
        for k in range(steps):
            s.arms['left'].validate(qL[k])
            s.arms['right'].validate(qR[k])

        s.home()

        # Enable arms cleanly and command initial gripper opening
        for side in ('left', 'right'):
            if not s.arms[side].enabled:
                s.arms[side].enable()
            s.arms[side].move_gripper(float(gL[0] if side == 'left' else gR[0]), effort=1.0)
        time.sleep(0.8)

        t_zero = time.monotonic()
        prev_gL, prev_gR = float(gL[0]), float(gR[0])
        commands_grip.append(dict(command_t=t_zero, side='left', opening_m=prev_gL, tick=0))
        commands_grip.append(dict(command_t=t_zero, side='right', opening_m=prev_gR, tick=0))

        for k in range(steps):
            t_due = t_zero + k * dt
            now = time.monotonic()
            if t_due > now:
                time.sleep(t_due - now)

            row_L = s.send('left', qL[k], int(traj['speed_percent']), f'sa_{k:03d}')
            row_R = s.send('right', qR[k], int(traj['speed_percent']), f'sa_{k:03d}')
            commands_arm.append(dict(tick=k, t_rel_planned=k * dt, left=row_L, right=row_R))

            if abs(float(gL[k]) - prev_gL) > 1e-6:
                tg = time.monotonic()
                s.arms['left'].move_gripper(float(gL[k]), effort=1.0)
                prev_gL = float(gL[k])
                commands_grip.append(dict(command_t=tg, side='left', opening_m=prev_gL, tick=k))
            if abs(float(gR[k]) - prev_gR) > 1e-6:
                tg = time.monotonic()
                s.arms['right'].move_gripper(float(gR[k]), effort=1.0)
                prev_gR = float(gR[k])
                commands_grip.append(dict(command_t=tg, side='right', opening_m=prev_gR, tick=k))

        # 0.8 s post-roll settle at Home
        time.sleep(0.8)
        s.home()

    fb_L = load_jsonl(out_dir / 'left_feedback.jsonl')
    fb_R = load_jsonl(out_dir / 'right_feedback.jsonl')

    # Filter feedback window to [t_zero - 0.6, t_zero + duration + 1.0]
    t_win0 = t_zero - 0.6
    t_win1 = t_zero + float(traj['duration_s']) + 1.0
    fb_L_win = [
        dict(t_rel_s=r['monotonic_s'] - t_zero, monotonic_s=r['monotonic_s'], q_rad=r['q_rad'], gripper_mm=r['gripper_mm'])
        for r in fb_L
        if t_win0 <= r['monotonic_s'] <= t_win1
    ]
    fb_R_win = [
        dict(t_rel_s=r['monotonic_s'] - t_zero, monotonic_s=r['monotonic_s'], q_rad=r['q_rad'], gripper_mm=r['gripper_mm'])
        for r in fb_R
        if t_win0 <= r['monotonic_s'] <= t_win1
    ]

    bundle = dict(
        schema='same-action-real/1',
        out_dir=str(out_dir),
        t_zero_monotonic_s=t_zero,
        dt_s=dt,
        duration_s=float(traj['duration_s']),
        speed_percent=int(traj['speed_percent']),
        commands_arm=[
            dict(
                tick=c['tick'],
                t_rel_planned=c['t_rel_planned'],
                command_t_left_rel=c['left']['command_t'] - t_zero,
                command_t_right_rel=c['right']['command_t'] - t_zero,
                q_left=c['left']['command_q'],
                q_right=c['right']['command_q'],
            )
            for c in commands_arm
        ],
        commands_grip=[
            dict(t_rel_s=g['command_t'] - t_zero, side=g['side'], opening_m=g['opening_m'], tick=g['tick'])
            for g in commands_grip
        ],
        feedback_left=fb_L_win,
        feedback_right=fb_R_win,
    )
    write(out_dir / 'rollout_real.json', bundle)

    res = read(out_dir / 'result.json')
    final_ok = res.get('independent_final', {}).get('zero_confirmed', False)
    print(
        f'=== Real Rollout Complete -> {out_dir} ===\n'
        f'  fb_left={len(fb_L_win)}, fb_right={len(fb_R_win)}, '
        f'cmds={len(commands_arm)}, zero_confirmed={final_ok}'
    )
    # Create symlink 'latest_real' for convenience
    latest = Path(args.out_root) / 'latest_real'
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out_dir)


if __name__ == '__main__':
    main()
