#!/usr/bin/env python3
"""Execute the collision-verified Same-Action trajectory on real dual Piper arms.

Synchronously records:
  - 60 ms (16.67 Hz) joint & gripper commands at speed_percent=100
  - ~200 Hz passive SocketCAN joint + gripper feedback (via left/right_feedback.jsonl)
  - 30 fps 1280x720 head camera RGB frames + monotonic_s timestamps (held in RAM, flushed after park)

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
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs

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


class HeadRecorder:
    """Dedicated 30 fps 1280x720 RealSense head recorder holding JPEG frames in RAM during motion."""

    def __init__(self, serial, width=1280, height=720, fps=30):
        self.serial, self.width, self.height, self.fps = serial, width, height, fps
        self.pipe = rs.pipeline()
        self.cfg = rs.config()
        self.cfg.enable_device(serial)
        self.cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.recording = threading.Event()
        self.stop_event = threading.Event()
        self.frames = []
        self.error = None
        self.intrinsics = None
        self.thread = None

    def start(self, warmup=35):
        prof = self.pipe.start(self.cfg)
        vsp = prof.get_stream(rs.stream.color).as_video_stream_profile()
        intr = vsp.get_intrinsics()
        self.intrinsics = dict(
            serial=self.serial,
            width=intr.width,
            height=intr.height,
            K=[[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            D=list(intr.coeffs),
        )
        # Warm up AE/AWB smoothly before freezing / starting recording
        for _ in range(warmup):
            fs = self.pipe.wait_for_frames(3000)
            cf = fs.get_color_frame()
            if not cf:
                raise RuntimeError('Missing color frame during warmup')
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        try:
            while not self.stop_event.is_set():
                fs = self.pipe.wait_for_frames(3000)
                cf = fs.get_color_frame()
                mono = time.monotonic()
                if not cf:
                    continue
                if self.recording.is_set():
                    bgr = np.asanyarray(cf.get_data())
                    ok, buf = cv2.imencode('.jpg', bgr, encode_params)
                    if not ok:
                        raise RuntimeError('cv2.imencode failed')
                    self.frames.append((len(self.frames), mono, float(cf.get_timestamp()), int(cf.get_frame_number()), buf.tobytes()))
        except BaseException as exc:
            self.error = repr(exc)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        try:
            self.pipe.stop()
        except Exception:
            pass
        if self.error:
            raise RuntimeError('HeadRecorder error: ' + self.error)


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

    cam = HeadRecorder(serial=cfg['cameras']['head']['serial'])
    print(f'Opening session, out_dir={out_dir}', flush=True)

    commands_arm = []
    commands_grip = []
    t_zero = None

    try:
        with session(out_dir, cfg, cameras=False) as s:
            for arm in s.arms.values():
                arm.gripper_max_opening_m = float(cfg.get('gripper_max_opening_m', 0.1))

            # Validate every single command target before moving
            for k in range(steps):
                s.arms['left'].validate(qL[k])
                s.arms['right'].validate(qR[k])

            s.home()
            cam.start(warmup=35)
            print(f'HeadRecorder started ({cam.width}x{cam.height})', flush=True)

            # Enable arms cleanly and command initial 70 mm gripper opening
            for side in ('left', 'right'):
                if not s.arms[side].enabled:
                    s.arms[side].enable()
                s.arms[side].move_gripper(float(gL[0] if side == 'left' else gR[0]), effort=1.0)
            time.sleep(0.8)

            # Begin synchronous video recording (0.5 s pre-roll at Home)
            cam.recording.set()
            time.sleep(0.5)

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

            # 0.8 s post-roll settle at Home while still recording
            time.sleep(0.8)
            cam.recording.clear()
            s.home()
            cam.stop()
    finally:
        cam.recording.clear()
        cam.stop()

    # Flush JPEG frames & bundle complete rollout_real.json
    frames_dir = out_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_meta = []
    for idx, mono, cam_ts_ms, fnum, jpg in cam.frames:
        fname = f'frame_{idx:04d}.jpg'
        (frames_dir / fname).write_bytes(jpg)
        frame_meta.append(
            dict(
                index=idx,
                file=f'frames/{fname}',
                monotonic_s=mono,
                t_rel_s=None if t_zero is None else (mono - t_zero),
                camera_timestamp_ms=cam_ts_ms,
                frame_number=fnum,
            )
        )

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
        head_intrinsics=cam.intrinsics,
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
        frames=frame_meta,
    )
    write(out_dir / 'rollout_real.json', bundle)

    res = read(out_dir / 'result.json')
    final_ok = res.get('independent_final', {}).get('zero_confirmed', False)
    print(
        f'=== Real Rollout Complete -> {out_dir} ===\n'
        f'  frames={len(frame_meta)}, fb_left={len(fb_L_win)}, fb_right={len(fb_R_win)}, '
        f'cmds={len(commands_arm)}, zero_confirmed={final_ok}'
    )
    # Create symlink 'latest_real' for convenience
    latest = Path(args.out_root) / 'latest_real'
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out_dir)


if __name__ == '__main__':
    main()
