"""Single-pass safe real Piper multi-pose capture (head + left_wrist + right_wrist).

Moves both arms in ONE continuous pass (Home -> W1 -> ... -> WN -> Home) without
returning home between poses. Supports:
  - `--passive-snap`: read current joints + capture 1 head frame without enabling motors
  - `--capture-mode brief_pause` (default): smooth quintic arrival + brief settle snap
  - `--capture-mode on_the_fly`: continuous sweep snapping synchronously when passing waypoints
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

LOCK_DIR = os.environ.get('PIPER_LOCK_DIR', '/opt/intact_piper/artifacts/system_identification_locks')
LEFT_CAN_SERIAL = '002D002C5246571120393733'
RIGHT_CAN_SERIAL = '001A00325631511920313857'
CAM_SERIALS = {
    'head': '213522071673',
    'left_wrist': '262522070080',
    'right_wrist': '262522070495',
}


def decode_realsense_color_frame(frame, expected_format, width, height):
    fmt = str(expected_format).lower().split('.')[-1]
    if (width,height) != (640,360) or fmt not in ('yuyv','bgr8'):
        raise ValueError('Expected 640x360 YUYV or BGR8')
    bpp = 2 if fmt == 'yuyv' else 3
    stride = None
    if hasattr(frame,'get_data'):
        prof = frame.get_profile() if hasattr(frame,'get_profile') else frame.profile
        if (str(prof.format()).lower().split('.')[-1],frame.get_width(),frame.get_height(),frame.get_bytes_per_pixel()) != (fmt,width,height,bpp):
            raise ValueError('Negotiated format or geometry mismatch')
        stride = frame.get_stride_in_bytes()
        frame = frame.get_data()
    buf = np.asarray(memoryview(frame))
    if buf.dtype != np.uint8:
        if buf.dtype.itemsize != bpp or (buf.ndim > 1 and buf.shape[0] != height) or (buf.ndim == 3 and buf.shape[1:] != (width, 1)) or buf.strides[-1] != bpp:
            raise ValueError('Invalid pixel layout')
        if stride is None:
            stride = buf.strides[0] if buf.ndim > 1 else buf.size * bpp // height
        buf = buf.view(np.uint8)
    elif (buf.ndim>1 and buf.shape[0]!=height) or (buf.ndim==3 and buf.shape[1:]!=(width,bpp)):
        raise ValueError('Invalid pixel layout')
    if stride is None:
        stride = buf.strides[0] if buf.ndim>1 else buf.size//height
    if stride < width*bpp:
        raise ValueError('Short stride')
    if buf.ndim>=2 and buf.size==height*width*bpp and buf.strides[0]==stride:
        pixels = buf.reshape(height,width,bpp)
    elif buf.ndim >= 2 and buf.strides[0] == stride:
        pixels = buf[:, :width*bpp].reshape(height,width,bpp)
    else:
        pixels = buf.reshape(height,stride)[:, :width*bpp].reshape(height,width,bpp)
    if fmt=='yuyv':
        import cv2
        pixels = cv2.cvtColor(pixels, cv2.COLOR_YUV2BGR_YUY2)
    assert pixels.shape==(height,width,3) and pixels.dtype==np.uint8
    return np.ascontiguousarray(pixels)


def resolve_can_map(serials=None) -> dict[str, str]:
    serials = serials or {'left': LEFT_CAN_SERIAL, 'right': RIGHT_CAN_SERIAL}
    serial_to_can = {}
    for p in Path('/sys/class/net').glob('can*'):
        sp = p / 'device/../serial'
        if sp.exists():
            serial_to_can[sp.read_text().strip()] = p.name
    for req, ser in serials.items():
        if ser not in serial_to_can:
            raise RuntimeError(f'Missing {req} CAN adapter serial {ser}; found={serial_to_can}')
    return {side: serial_to_can[serials[side]] for side in ('left', 'right')}


def read_joints(sdk) -> np.ndarray:
    return joint_angles(sdk.GetArmJointMsgs())


def joint_angles(msg):
    s = msg.joint_state
    return np.array([s.joint_1, s.joint_2, s.joint_3, s.joint_4, s.joint_5, s.joint_6], dtype=np.float64) * math.pi / 180000.0


def read_end_pose(sdk) -> dict:
    e = sdk.GetArmEndPoseMsgs().end_pose
    return {
        'x_mm': round(float(e.X_axis) * 1e-3, 3),
        'y_mm': round(float(e.Y_axis) * 1e-3, 3),
        'z_mm': round(float(e.Z_axis) * 1e-3, 3),
        'rx_deg': round(float(e.RX_axis) * 1e-3, 3),
        'ry_deg': round(float(e.RY_axis) * 1e-3, 3),
        'rz_deg': round(float(e.RZ_axis) * 1e-3, 3),
    }


def read_status(sdk) -> tuple[int, int, int]:
    s = sdk.GetArmStatus().arm_status
    return int(s.ctrl_mode), int(s.arm_status), int(s.err_code)


def read_full_arm_status(sdk) -> dict[str, int]:
    s = sdk.GetArmStatus().arm_status
    mf = getattr(s, 'mode_feed', None)
    ts = getattr(s, 'teach_status', None)
    return {
        'ctrl_mode': int(s.ctrl_mode),
        'arm_status': int(s.arm_status),
        'mode_feed': int(mf) if mf is not None else -1,
        'teach_status': int(ts) if ts is not None else -1,
        'err_code': int(s.err_code),
    }


def assert_motion_entry_safe(status: dict[str, int], side: str) -> None:
    cm = int(status.get('ctrl_mode', -1))
    mf = int(status.get('mode_feed', -1))
    ts = int(status.get('teach_status', -1))
    ast = int(status.get('arm_status', -1))
    if cm not in (0, 1) or mf < 0 or mf in (4, 6) or ts < 0 or ts in (1, 3, 4, 5, 7) or ast in (11, 12, 13):
        raise RuntimeError(
            f'{side}: motion blocked in teaching/MIT/unknown mode ({status}); '
            'exit physical teach mode safely and switch back to CAN/standby before active capture'
        )
    if ast != 0 or int(status.get('err_code', 0)) != 0:
        raise RuntimeError(f'{side}: unsafe arm status before enable: {status}')


def is_enabled(sdk) -> bool:
    low = sdk.GetArmLowSpdInfoMsgs()
    return all(bool(getattr(low, f'motor_{i}').foc_status.driver_enable_status) for i in range(1, 7))


def send_cmd(sdk, q: np.ndarray, grip_mm: float | None = None, speed: int = 40) -> None:
    enc = [int(v) for v in np.rint(np.asarray(q, dtype=np.float64) * 180000.0 / math.pi)]
    sdk.MotionCtrl_2(ctrl_mode=1, move_mode=1, move_spd_rate_ctrl=speed)
    sdk.JointCtrl(*enc)
    if grip_mm is not None:
        sdk.GripperCtrl(abs(round(float(grip_mm) * 1000.0)), 1000, 0x01, 0)


def move_quintic(sdks: dict, qL_t, qR_t, grip_mm: float, *, peak_vel: float, speed: int) -> None:
    q0_L, q0_R = read_joints(sdks['left']), read_joints(sdks['right'])
    q1_L, q1_R = np.asarray(qL_t, dtype=np.float64), np.asarray(qR_t, dtype=np.float64)
    dist = float(max(np.max(np.abs(q1_L - q0_L)), np.max(np.abs(q1_R - q0_R))))
    dur = max(0.8, 1.875 * dist / max(0.05, peak_vel), math.sqrt(5.78 * dist / max(0.05, peak_vel)))
    t0 = time.monotonic()
    while True:
        a = min(1.0, (time.monotonic() - t0) / dur)
        s = 10.0 * a**3 - 15.0 * a**4 + 6.0 * a**5
        for side, qc in (('left', q0_L + s * (q1_L - q0_L)), ('right', q0_R + s * (q1_R - q0_R))):
            assert_motion_entry_safe(read_full_arm_status(sdks[side]), side)
            qf = read_joints(sdks[side])
            if np.max(np.abs(qf - qc)) > 0.25:
                send_cmd(sdks[side], qf, speed=speed)
                raise RuntimeError(f'{side} tracking error > 0.25 rad')
            send_cmd(sdks[side], qc, grip_mm if a > 0.5 else None, speed=speed)
        if a >= 1.0:
            break
        time.sleep(0.03)


def run_passive_snap(out_dir: Path, can_map: dict[str, str], head_serial=None, lock_dir: str = LOCK_DIR) -> int:
    from ras.robots.piper.ownership import DeviceLocks
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = head_serial or CAM_SERIALS['head']
    locks = DeviceLocks(lock_dir, ['camera_' + hs, 'camera_head'])
    locks.acquire()
    try:
        arms = {}
        for side, bus in can_map.items():
            p = C_PiperInterface_V2(bus, judge_flag=False)
            p.ConnectPort()
            try:
                time.sleep(0.2)
                q = read_joints(p)
                st = read_status(p)
                arms[side] = {'bus': bus, 'q_rad': q.tolist(), 'max_abs_q': round(float(np.max(np.abs(q))), 5), 'status': st}
            finally:
                p.DisconnectPort()
        ctx = rs.context()
        pipe = rs.pipeline(ctx)
        cfg = rs.config()
        cfg.enable_device(hs)
        cfg.enable_stream(rs.stream.color, 640, 360, rs.format.bgr8, 30)
        pipe.start(cfg)
        try:
            for _ in range(20):
                fs = pipe.wait_for_frames()
            snap = out_dir / 'passive_head.png'
            if not cv2.imwrite(str(snap), np.asanyarray(fs.get_color_frame().get_data())):
                raise OSError(f'Cannot write passive snapshot: {snap}')
        finally:
            pipe.stop()
        print('PASSIVE_CHECK:', json.dumps({'can_map': can_map, 'arms': arms, 'snapshot': str(snap)}))
        return 0
    finally:
        locks.close()


def snap_waypoint(
    pname: str,
    split: str,
    pipes: dict,
    sdks: dict,
    can_map: dict,
    out_dir: Path,
    drain: int,
    commands: dict,
    stream_format: str,
    max_steady_err_rad: float,
    luts: dict | None = None,
) -> tuple[dict, np.ndarray]:
    for _ in range(drain):
        for pipe in pipes.values():
            pipe.wait_for_frames()
    cam_meta = {}
    head_320 = None
    for cname, pipe in pipes.items():
        frame = pipe.wait_for_frames().get_color_frame()
        img = decode_realsense_color_frame(frame, stream_format, 640, 360)
        if luts and luts.get(cname) is not None:
            from robot.controller.piper import camera_color as color

            rgb_chw = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))
            rgb_trim = color.apply_trim(rgb_chw, luts[cname])
            img = np.ascontiguousarray(rgb_trim.transpose(1, 2, 0)[:, :, ::-1])
        cv2.imwrite(str(out_dir / f'{pname}_{cname}.png'), img)
        img320 = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f'{pname}_{cname}_320x240.png'), img320)
        cam_meta[cname] = {'frame_number': frame.get_frame_number(), 'frame_timestamp_ms': frame.get_timestamp(), 'mean_bgr': np.round(img.mean(axis=(0, 1)), 2).tolist()}
        if cname == 'head':
            head_320 = img320.copy()
            cv2.putText(head_320, f'{pname} [{split}]', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    arm_meta = {}
    for side, sdk in sdks.items():
        msg = sdk.GetArmJointMsgs()
        q_m = joint_angles(msg)
        err = float(np.max(np.abs(q_m - commands[side])))
        if not np.isfinite(err) or err > max_steady_err_rad:
            raise RuntimeError(f'{pname}/{side}: steady error {err} rad')
        g_m = float(sdk.GetArmGripperMsgs().gripper_state.grippers_angle) * 1e-6
        st = read_status(sdk)
        arm_meta[side] = {
            'bus': can_map[side],
            'joint_timestamp_ms': float(msg.time_stamp)*1000., 'steady_error_rad': err,
            'q_rad': q_m.tolist(),
            'end_pose': read_end_pose(sdk),
            'gripper_m': round(g_m, 5),
            'status': {'ctrl_mode': st[0], 'arm_status': st[1], 'err_code': st[2]},
        }
    return {'split': split, 'arms': arm_meta, 'cameras': cam_meta}, head_320


_DEFAULT_COLOR_CFG = {
    'cam_high': {
        'startup_color_lock': {
            'white_roi': {'x_min': 0.05, 'y_min': 0.55, 'x_max': 0.35, 'y_max': 0.85},
            'automatic_seed': {'exposure': 101, 'gain': 0},
            'discard_frames': 30,
            'stable_frames': 30,
            'post_lock_discard_frames': 5,
            'adaptive_exposure': {
                'enabled': True, 'exposure_min': 40, 'exposure_max': 105,
                'target_metric': 'roi_median', 'target_value': 215.0, 'tolerance': 5.0,
                'dim_hold_threshold': 175.0, 'max_clip253_pct': 2.0, 'max_post_lock_clip253_pct': 5.0,
                'settle_frames': 8, 'max_steps': 7,
            },
            'software_wb': {
                'enabled': True, 'mode': 'roi_neutral', 'deadband': 0.02,
                'min_gain': 0.92, 'max_gain': 1.08, 'max_input_deviation': 0.15, 'soft_shoulder_start': 230.0,
            },
        }
    },
    'cam_left_wrist': {
        'startup_color_lock': {
            'white_roi': {'x_min': 0.05, 'y_min': 0.55, 'x_max': 0.35, 'y_max': 0.85},
            'automatic_seed': {'exposure': 101, 'gain': 0},
            'discard_frames': 30,
            'stable_frames': 30,
            'post_lock_discard_frames': 5,
            'adaptive_exposure': {
                'enabled': True, 'exposure_min': 40, 'exposure_max': 101,
                'target_metric': 'full_luma', 'target_value': 160.0, 'tolerance': 6.0,
                'dim_hold_threshold': 120.0, 'max_clip253_pct': 1.5, 'max_post_lock_clip253_pct': 5.0,
                'settle_frames': 8, 'max_steps': 7,
            },
            'software_wb': {
                'enabled': True, 'mode': 'bright_neutral', 'deadband': 0.02,
                'min_gain': 0.92, 'max_gain': 1.08, 'max_input_deviation': 0.15, 'soft_shoulder_start': 230.0,
            },
        }
    },
    'cam_right_wrist': {
        'startup_color_lock': {
            'white_roi': {'x_min': 0.05, 'y_min': 0.55, 'x_max': 0.35, 'y_max': 0.85},
            'automatic_seed': {'exposure': 101, 'gain': 0},
            'discard_frames': 30,
            'stable_frames': 30,
            'post_lock_discard_frames': 5,
            'adaptive_exposure': {
                'enabled': True, 'exposure_min': 45, 'exposure_max': 118,
                'target_metric': 'full_luma', 'target_value': 138.0, 'tolerance': 5.0,
                'dim_hold_threshold': 115.0, 'max_clip253_pct': 1.5, 'max_post_lock_clip253_pct': 5.0,
                'settle_frames': 8, 'max_steps': 7,
            },
            'software_wb': {
                'enabled': True, 'mode': 'bright_neutral', 'deadband': 0.02,
                'min_gain': 0.92, 'max_gain': 1.08, 'max_input_deviation': 0.15, 'soft_shoulder_start': 230.0,
            },
        }
    },
}


def apply_deploy_color_lock(pipes: dict, profiles: dict, color_profile_path: Path, stream_format, strict, allow_default) -> tuple[dict, dict]:
    """Run exact intact_piper bounded_exposure_freeze_awb + SoftwareWB startup lock on open cameras."""
    from robot.controller.piper import camera_color as color

    cam_cfg_map = _DEFAULT_COLOR_CFG
    if color_profile_path.is_file():
        import yaml
        cam_cfg_map = yaml.safe_load(color_profile_path.read_text(encoding='utf-8'))['observation']['cameras']
    elif not allow_default:
        raise FileNotFoundError(color_profile_path)

    luts, meta = {}, {}
    name_to_key = (('head', 'cam_high'), ('left_wrist', 'cam_left_wrist'), ('right_wrist', 'cam_right_wrist'))
    for cname, cfg_key in name_to_key:
        pipe = pipes[cname]
        scl = cam_cfg_map[cfg_key]['startup_color_lock']
        roi_d = scl['white_roi']
        roi_bounds = (float(roi_d['x_min']), float(roi_d['y_min']), float(roi_d['x_max']), float(roi_d['y_max']))
        seed_exp = int(scl['automatic_seed']['exposure'])
        seed_gain = int(scl['automatic_seed']['gain'])
        adaptive_cfg = color.AdaptiveExposure(**{k: v for k, v in scl['adaptive_exposure'].items() if k in color.AdaptiveExposure.__dataclass_fields__})
        swb_cfg = color.SoftwareWB(**{k: v for k, v in scl['software_wb'].items() if k in color.SoftwareWB.__dataclass_fields__})

        cs = profiles[cname].get_device().first_color_sensor()
        cs.set_option(rs.option.enable_auto_exposure, 0.0)
        cs.set_option(rs.option.gain, float(seed_gain))
        cs.set_option(rs.option.exposure, float(seed_exp))
        cs.set_option(rs.option.enable_auto_white_balance, 1.0)
        for _ in range(int(scl.get('discard_frames', 30))):
            pipe.wait_for_frames()

        cur_exp = [seed_exp]

        def probe(exp_val: int) -> dict:
            if cur_exp[0] != int(exp_val):
                cs.set_option(rs.option.exposure, float(exp_val))
                cur_exp[0] = int(exp_val)
            for _ in range(int(adaptive_cfg.settle_frames) + 1):
                fs = pipe.wait_for_frames()
            bgr = decode_realsense_color_frame(fs.get_color_frame(), stream_format, 640, 360)
            rgb_chw = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
            return color.metrics(rgb_chw, roi_bounds)

        sel = color.select_exposure(adaptive_cfg, seed_exp, probe)
        chosen_exp = int(sel['chosen_exposure'])
        if cur_exp[0] != chosen_exp:
            cs.set_option(rs.option.exposure, float(chosen_exp))

        for _ in range(int(scl.get('stable_frames', 30))):
            pipe.wait_for_frames()
        cs.set_option(rs.option.enable_auto_white_balance, 0.0)
        for _ in range(int(scl.get('post_lock_discard_frames', 5))):
            fs = pipe.wait_for_frames()

        bgr_after = decode_realsense_color_frame(pipe.wait_for_frames().get_color_frame(), stream_format, 640, 360)
        rgb_chw = np.ascontiguousarray(bgr_after[:, :, ::-1].transpose(2, 0, 1))
        gains, deviation, lut = color.calibrate(rgb_chw, roi_bounds, swb_cfg)
        rgb_trim = color.apply_trim(rgb_chw, lut) if lut is not None else rgb_chw
        raw_clip = float(color.metrics(rgb_chw, roi_bounds)['clip253_pct'])
        post_clip = float(color.metrics(rgb_trim, roi_bounds)['clip253_pct'])
        limit_pct = min(5.0, adaptive_cfg.max_post_lock_clip253_pct)
        if not (0 <= raw_clip <= limit_pct and 0 <= post_clip <= limit_pct):
            raise RuntimeError(f'{cname}: clipping after lock: raw={raw_clip}, trimmed={post_clip}')
        if strict and swb_cfg.enabled and (deviation is None or not 0 <= deviation <= swb_cfg.max_input_deviation):
            raise RuntimeError(f'{cname}: insufficient neutral pixels or excessive deviation')
        luts[cname] = lut
        wb_val = float(cs.get_option(rs.option.white_balance)) if cs.supports(rs.option.white_balance) else None
        meta[cname] = {
            'chosen_exposure': chosen_exp,
            'regime': sel['regime'],
            'locked_wb': wb_val,
            'software_wb_gains': [round(float(x), 4) for x in gains],
            'raw_clip253_pct': raw_clip, 'raw_clip253_pct_rounded': round(raw_clip,3),
            'post_trim_clip253_pct': post_clip, 'post_trim_clip253_pct_rounded': round(post_clip,3),
            'deviation': float(deviation) if deviation is not None else None,
            'roi_metrics_after': {k: round(float(v), 3) for k, v in color.metrics(rgb_trim, roi_bounds).items()},
        }
        print(f'COLOR_LOCK {cname}: {meta[cname]}', flush=True)
    return luts, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument('--poses', type=Path, default=here / 'poses_default.json')
    ap.add_argument('--hardware-config', type=Path, help='JSON: camera_serials, can_serials or can_interfaces, lock_dir, color_profile')
    ap.add_argument('--disable-on-home-exit', action='store_true')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--passive-snap', action='store_true')
    ap.add_argument('--capture-mode', choices=('brief_pause', 'on_the_fly'), default='brief_pause')
    ap.add_argument('--exposure-mode', choices=('deploy_lock', 'raw'), default='deploy_lock')
    ap.add_argument('--color-profile', type=Path)
    ap.add_argument('--peak-vel', type=float, default=None)
    ap.add_argument('--settle-s', type=float, default=0.45)
    ap.add_argument('--speed-rate', type=int, default=40)
    ap.add_argument('--color-lock-only', action='store_true')
    ap.add_argument('--passive-joints', action='store_true')
    ap.add_argument('--stream-format', choices=('yuyv','bgr8'), default='yuyv')
    ap.add_argument('--stream-fps', type=int, default=60)
    ap.add_argument('--min-fps', type=float)
    ap.add_argument('--strict-color-lock', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--allow-default-color-cfg', action='store_true')
    ap.add_argument('--max-steady-err-rad', type=float, default=.025)
    args = ap.parse_args()
    hw = json.loads(args.hardware_config.read_bytes()) if args.hardware_config else {}
    cameras = hw.get('camera_serials', CAM_SERIALS)
    if set(cameras) != set(CAM_SERIALS) or len(set(cameras.values())) != 3:
        ap.error('camera_serials must identify three distinct head/left_wrist/right_wrist devices')
    if args.color_profile is None:
        args.color_profile = (args.hardware_config.parent / hw['color_profile'] if 'color_profile' in hw else
            Path(os.environ.get('PIPER_CAMERA_PROFILE', '/opt/intact_piper/config/cameras/profiles/d435-three-ablation-1206-00-base-td-640x360.yaml')))
    if args.exposure_mode == 'deploy_lock' and not args.passive_snap and args.color_profile.is_file():
        import yaml
        cfgs = yaml.safe_load(args.color_profile.read_text())['observation']['cameras']
        modes = {(cfgs[k]['pixel_format'].lower(), cfgs[k]['fps']) for k in ('cam_high','cam_left_wrist','cam_right_wrist')}
        if len(modes) != 1 or not modes <= {('yuyv',60), ('bgr8',30)}:
            ap.error('color profile must specify one common YUYV/60 or BGR8/30 stream')
        args.stream_format, args.stream_fps = modes.pop()
    if args.min_fps is None:
        args.min_fps = args.stream_fps * 55/60
    if args.color_lock_only and args.passive_snap:
        ap.error('Choose one passive mode')
    if args.passive_joints and not args.color_lock_only:
        ap.error('--passive-joints requires --color-lock-only')
    if not (0 < args.min_fps <= args.stream_fps and np.isfinite(args.max_steady_err_rad) and args.max_steady_err_rad >= 0):
        ap.error('Invalid fps or steady error limit')
    if args.exposure_mode == 'raw' and not args.passive_snap:
        ap.error('Active capture and color-lock checks require deploy_lock')
    global cv2, rs, C_PiperInterface_V2
    import cv2
    import pyrealsense2 as rs
    if not args.color_lock_only or args.passive_joints:
        from piper_sdk import C_PiperInterface_V2
        from ras.robots.piper.ownership import DeviceLocks, assert_idle
    else:
        from ras.robots.piper.ownership import DeviceLocks

    can_map = {}
    if not args.color_lock_only or args.passive_joints:
        can_map = hw.get('can_interfaces') or resolve_can_map(hw.get('can_serials'))
        if set(can_map) != {'left','right'} or len(set(can_map.values())) != 2:
            ap.error('Expected two distinct CAN interfaces')
    if args.passive_snap:
        return run_passive_snap(args.out_dir, can_map, cameras['head'], hw.get('lock_dir', LOCK_DIR))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wps = json.loads(args.poses.read_text(encoding='utf-8'))['waypoints']
    peak_vel = args.peak_vel if args.peak_vel is not None else (0.25 if args.capture_mode == 'brief_pause' else 0.14)

    if not args.color_lock_only and not wps:
        raise ValueError('Empty waypoint set')
    buses = list(can_map.values())
    cam_lock_names = ['camera_' + s for s in cameras.values()] + [
        'camera_' + rk for rk in ('head', 'left_wrist', 'right_wrist')
    ]
    lock_names = buses + cam_lock_names
    locks = None
    if lock_names:
        if buses:
            assert_idle(buses)
        locks = DeviceLocks(hw.get('lock_dir', LOCK_DIR), lock_names)
        locks.acquire()
    enabled = set()
    home_confirmed = False
    sdks, pipes = {}, {}
    try:
        ctx = rs.context()
        intrinsics, profiles = {}, {}
        for cname, serial in cameras.items():
            pipe = rs.pipeline(ctx)
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 360, getattr(rs.format,args.stream_format), args.stream_fps)
            prof = pipe.start(cfg)
            pipes[cname] = pipe
            actual = prof.get_device().get_info(rs.camera_info.serial_number)
            if actual != serial or prof.get_stream(rs.stream.color).fps() != args.stream_fps:
                raise RuntimeError(f'{cname}: negotiated serial or frame rate mismatch')
            intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            intrinsics[cname] = {
                'serial': actual, 'width': intr.width, 'height': intr.height,
                'fx': intr.fx, 'fy': intr.fy, 'ppx': intr.ppx, 'ppy': intr.ppy, 'coeffs': list(intr.coeffs),
            }
            profiles[cname] = prof

        luts, color_lock_meta = apply_deploy_color_lock(
            pipes, profiles, args.color_profile, args.stream_format, args.strict_color_lock, args.allow_default_color_cfg)

        measured = {}
        for name, pipe in pipes.items():
            pipe.wait_for_frames()
            start = time.monotonic()
            for _ in range(args.stream_fps):
                frame = pipe.wait_for_frames().get_color_frame()
            measured[name] = args.stream_fps / (time.monotonic() - start)
            decode_realsense_color_frame(frame, args.stream_format, 640, 360)
            if measured[name] < args.min_fps:
                raise RuntimeError(f'{name}: only {measured[name]:.2f} fps')
        record = {
            'stream_format': args.stream_format, 'stream_fps': args.stream_fps,
            'measured_fps': measured, 'strict_color_lock': args.strict_color_lock,
            'sdk_serials': {k:v['serial'] for k,v in intrinsics.items()},
            'timestamp': time.time(),
            'capture_mode': args.capture_mode,
            'exposure_mode': args.exposure_mode,
            'can_map': can_map,
            'intrinsics': intrinsics,
            'camera_color_lock': color_lock_meta,
            'poses': {},
        }
        for side, bus in can_map.items():
            sdk = C_PiperInterface_V2(can_name=bus, start_sdk_joint_limit=False, start_sdk_gripper_limit=False)
            sdk.ConnectPort(can_init=False, piper_init=False)
            sdks[side] = sdk
        time.sleep(1.2)
        if args.color_lock_only:
            record['passive_joints'] = {s:read_joints(sdk).tolist() for s,sdk in sdks.items()}
            if all(hasattr(sdk, 'GetArmStatus') for sdk in sdks.values()):
                record['passive_arm_status'] = {s: read_full_arm_status(sdk) for s, sdk in sdks.items()}
            (args.out_dir/'color_lock_only.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
            print('Color lock passed:', measured)
            return 0
        statuses = {side: read_full_arm_status(sdk) for side, sdk in sdks.items()}
        for side, st in statuses.items():
            assert_motion_entry_safe(st, side)
        for side, sdk in sdks.items():
            q_cur = read_joints(sdk)
            send_cmd(sdk, q_cur, 70.0, speed=args.speed_rate)
            sdk.EnableArm(7, 2)
            enabled.add(side)
            t_end = time.monotonic() + 3.0
            while not is_enabled(sdk):
                if time.monotonic() > t_end:
                    raise RuntimeError(f'{side} enable timeout')
                send_cmd(sdk, q_cur, 70.0, speed=args.speed_rate)
                time.sleep(0.03)
        if max(np.max(np.abs(read_joints(sdks['left']))), np.max(np.abs(read_joints(sdks['right'])))) > 0.01:
            move_quintic(sdks, [0.0] * 6, [0.0] * 6, 70.0, peak_vel=0.22, speed=args.speed_rate)

        tiles = []
        for wp in wps:
            pname, split, qL, qR, g_mm = wp['name'], wp['split'], wp['q_left'], wp['q_right'], float(wp['gripper_mm'])
            move_quintic(sdks, qL, qR, g_mm, peak_vel=peak_vel, speed=args.speed_rate)
            if args.capture_mode == 'brief_pause':
                for _ in range(max(1, int(args.settle_s / 0.03))):
                    for side, q_wp in (('left', qL), ('right', qR)):
                        assert_motion_entry_safe(read_full_arm_status(sdks[side]), side)
                        send_cmd(sdks[side], q_wp, g_mm, speed=args.speed_rate)
                    time.sleep(0.03)
                drain = 5
            else:
                # Continuous pass: single settle step on target command + 1 fresh frame read
                for side, q_wp in (('left', qL), ('right', qR)):
                    assert_motion_entry_safe(read_full_arm_status(sdks[side]), side)
                    send_cmd(sdks[side], q_wp, g_mm, speed=args.speed_rate)
                drain = 1
            entry, tile = snap_waypoint(pname, split, pipes, sdks, can_map, args.out_dir, drain=drain, luts=luts,
                                        commands={'left':qL,'right':qR}, stream_format=args.stream_format,
                                        max_steady_err_rad=args.max_steady_err_rad)
            record['poses'][pname] = entry
            tiles.append(tile)
            print(f'Captured {pname} [{split}]', flush=True)

        # Single final return to Home at end of sweep
        move_quintic(sdks, [0.0] * 6, [0.0] * 6, 70.0, peak_vel=0.25, speed=args.speed_rate)
        for _ in range(25):
            for side in ('left', 'right'):
                assert_motion_entry_safe(read_full_arm_status(sdks[side]), side)
                send_cmd(sdks[side], np.zeros(6), 70.0, speed=args.speed_rate)
            time.sleep(0.03)
        record['home_after'] = {
            side: {
                'q_rad': read_joints(sdks[side]).tolist(),
                'max_abs_q': float(np.max(np.abs(read_joints(sdks[side])))),
                'status': read_status(sdks[side]),
            }
            for side in ('left', 'right')
        }
        home_confirmed = all(v['max_abs_q'] <= .01 and v['status'][1:] == (0, 0)
                             for v in record['home_after'].values())
        (args.out_dir / 'real_capture.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        cols = 3
        rows_n = math.ceil(len(tiles) / cols)
        blank = np.zeros_like(tiles[0])
        while len(tiles) < rows_n * cols:
            tiles.append(blank)
        sheet = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows_n)])
        cv2.imwrite(str(args.out_dir / 'contact_sheet.png'), sheet)
        print('HOME_AFTER:', record['home_after'], flush=True)
    finally:
        for pipe in pipes.values():
            try:
                pipe.stop()
            except Exception:
                pass
        for side, sdk in sdks.items():
            try:
                if side in enabled:
                    st = read_full_arm_status(sdk)
                    assert_motion_entry_safe(st, side)
                    q = read_joints(sdk)
                    if args.disable_on_home_exit and home_confirmed and np.max(np.abs(q)) <= .01:
                        sdk.DisableArm(7)
                    else:
                        send_cmd(sdk, q, speed=args.speed_rate)
            except Exception as exc:
                print(f'{side}: hold failed: {exc}', file=sys.stderr)
            try:
                sdk.DisconnectPort(thread_timeout=1.0)
            except Exception:
                pass
        if locks is not None:
            locks.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
