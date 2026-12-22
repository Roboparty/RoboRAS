#!/usr/bin/env python3
"""Passive live 3-camera RealSense D435 reference capture for RobotDLSS (zero CAN/motor motion).

Runs the D435 live-stream AE/AWB warmup -> freeze_awb sequence and ALWAYS restores
`enable_auto_white_balance=1.0` and `enable_auto_exposure=1.0` before stopping each
camera so subsequent sessions never inherit a locked manual WB state (red/magenta cast).
"""
import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

av = None
rs = None

TRACKED_OPTIONS = (
    "enable_auto_white_balance",
    "white_balance",
    "enable_auto_exposure",
    "exposure",
    "gain",
    "auto_exposure_priority",
    "power_line_frequency",
    "backlight_compensation",
)


def read_options(sensor):
    out = {}
    for name in TRACKED_OPTIONS:
        opt = getattr(rs.option, name, None)
        if opt is not None and sensor.supports(opt):
            out[name] = float(sensor.get_option(opt))
    return out


def compute_diagnostics(bgr: np.ndarray) -> dict:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    full_mean = rgb.mean(axis=(0, 1))
    neutral_mask = (gray > 140) & (hsv[:, :, 1] < 60)
    bright_mean = rgb[neutral_mask].mean(axis=0) if int(neutral_mask.sum()) >= 100 else full_mean
    spread = float(bright_mean.max() - bright_mean.min())
    return {
        "full_mean_rgb": [round(float(x), 2) for x in full_mean],
        "bright_neutral_mean_rgb": [round(float(x), 2) for x in bright_mean],
        "bright_neutral_pixel_count": int(neutral_mask.sum()),
        "bright_rgb_spread": round(spread, 2),
        "full_mean_gray": round(float(gray.mean()), 2),
        "color_cast_warning": spread > 15.0,
    }


def configure_freeze_awb(pipe, sensor, warmup_frames=45, exposure=None, gain=None):
    before_opts = read_options(sensor)
    if sensor.supports(rs.option.auto_exposure_priority):
        sensor.set_option(rs.option.auto_exposure_priority, 0.0)
    if sensor.supports(rs.option.power_line_frequency):
        sensor.set_option(rs.option.power_line_frequency, 1.0)
    if exposure is not None:
        if sensor.supports(rs.option.enable_auto_exposure):
            sensor.set_option(rs.option.enable_auto_exposure, 0.0)
        if sensor.supports(rs.option.exposure):
            sensor.set_option(rs.option.exposure, float(exposure))
        if gain is not None and sensor.supports(rs.option.gain):
            sensor.set_option(rs.option.gain, float(gain))
    elif sensor.supports(rs.option.enable_auto_exposure):
        sensor.set_option(rs.option.enable_auto_exposure, 1.0)

    if sensor.supports(rs.option.enable_auto_white_balance):
        sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
    for _ in range(max(1, warmup_frames)):
        pipe.wait_for_frames(5000)

    if sensor.supports(rs.option.enable_auto_white_balance):
        sensor.set_option(rs.option.enable_auto_white_balance, 0.0)
    if sensor.supports(rs.option.enable_auto_exposure):
        sensor.set_option(rs.option.enable_auto_exposure, 0.0)
    for _ in range(8):
        pipe.wait_for_frames(5000)
    return before_opts, read_options(sensor)


def restore_auto_isp(sensor):
    if sensor is None:
        return
    try:
        if sensor.supports(rs.option.enable_auto_white_balance):
            sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
        if sensor.supports(rs.option.enable_auto_exposure):
            sensor.set_option(rs.option.enable_auto_exposure, 1.0)
    except Exception:
        pass


def write_mp4_av(frames_bgr: list[np.ndarray], out_path: Path, fps: int = 30):
    h, w = frames_bgr[0].shape[:2]
    c = av.open(str(out_path), mode="w")
    stream = c.add_stream("libx264", rate=Fraction(fps, 1))
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "fast"}
    for bgr in frames_bgr:
        vf = av.VideoFrame.from_ndarray(bgr[..., ::-1], format="rgb24")
        for pkt in stream.encode(vf):
            c.mux(pkt)
    for pkt in stream.encode():
        c.mux(pkt)
    c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True, help="hardware.json with cameras.{head,left,right}.serial")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for reference stills and optional clips")
    ap.add_argument("--frames", type=int, default=60, help="Frames per camera at 640x360 (default: 60)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--exposure", type=float, default=None, help="Optional fixed exposure (default: AE warmup then lock)")
    ap.add_argument("--gain", type=float, default=None)
    args = ap.parse_args()

    global av, rs
    try:
        import av as _av
        import pyrealsense2 as _rs
    except ImportError as exc:
        raise ImportError("Requires hardware extras: pip install -e '.[hardware]'") from exc
    av = _av
    rs = _rs

    hw = json.loads(args.config.read_text(encoding="utf-8"))
    cams_cfg = hw["cameras"]
    cam_list = [
        ("head", cams_cfg["head"]["serial"], 640, 360),
        ("left_wrist", cams_cfg["left"]["serial"], 640, 360),
        ("right_wrist", cams_cfg["right"]["serial"], 640, 360),
    ]

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pipes, sensors, meta_cams = {}, {}, {}
    frames = {name: [] for name, _, _, _ in cam_list}

    try:
        for name, serial, w, h in cam_list:
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, args.fps)
            prof = pipe.start(cfg)
            sens = prof.get_device().first_color_sensor()
            pipes[name] = pipe
            sensors[name] = sens
            intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            before_opts, after_opts = configure_freeze_awb(pipe, sens, exposure=args.exposure, gain=args.gain)
            meta_cams[name] = {
                "serial": serial,
                "width": int(intr.width),
                "height": int(intr.height),
                "K": [[float(intr.fx), 0.0, float(intr.ppx)], [0.0, float(intr.fy), float(intr.ppy)], [0.0, 0.0, 1.0]],
                "before_options": before_opts,
                "after_options": after_opts,
            }

        t0 = time.monotonic()
        for _ in range(args.frames):
            for name, _, _, _ in cam_list:
                fs = pipes[name].wait_for_frames(5000)
                cf = fs.get_color_frame()
                if not cf:
                    raise RuntimeError(f"Missing color frame for {name}")
                frames[name].append(np.asanyarray(cf.get_data()).copy())
        elapsed = time.monotonic() - t0
    finally:
        for name, pipe in pipes.items():
            restore_auto_isp(sensors.get(name))
            try:
                pipe.stop()
            except Exception:
                pass

    # Capture 1080p head still
    h_pipe, h_sens, head_1080 = rs.pipeline(), None, None
    h_cfg = rs.config()
    h_cfg.enable_device(cams_cfg["head"]["serial"])
    h_cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, args.fps)
    try:
        h_prof = h_pipe.start(h_cfg)
        h_sens = h_prof.get_device().first_color_sensor()
        h_before, h_after = configure_freeze_awb(h_pipe, h_sens, exposure=args.exposure, gain=args.gain)
        for _ in range(5):
            fs = h_pipe.wait_for_frames(5000)
            cf = fs.get_color_frame()
            if cf:
                head_1080 = np.asanyarray(cf.get_data()).copy()
                break
        if head_1080 is None:
            raise RuntimeError("Missing 1080p head frame")
        h_intr = h_prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        meta_cams["head_1080p"] = {
            "serial": cams_cfg["head"]["serial"],
            "width": int(h_intr.width),
            "height": int(h_intr.height),
            "K": [[float(h_intr.fx), 0.0, float(h_intr.ppx)], [0.0, float(h_intr.fy), float(h_intr.ppy)], [0.0, 0.0, 1.0]],
            "before_options": h_before,
            "after_options": h_after,
            "diagnostics": compute_diagnostics(head_1080),
        }
    finally:
        restore_auto_isp(h_sens)
        h_pipe.stop()

    cv2.imwrite(str(out_dir / "head_1080p.png"), head_1080)
    mid = args.frames // 2
    for name, _, _, _ in cam_list:
        write_mp4_av(frames[name], out_dir / f"{name}.mp4", fps=args.fps)
        mid_im = frames[name][mid]
        cv2.imwrite(str(out_dir / f"{name}_mid.png"), mid_im)
        meta_cams[name]["diagnostics"] = compute_diagnostics(mid_im)

    meta = {
        "schema": "robotdlss-live-scene-refs/1",
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "frames": args.frames,
        "duration_s": round(elapsed, 3),
        "cameras": meta_cams,
    }
    (out_dir / "capture_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Saved scene references to", out_dir)


if __name__ == "__main__":
    main()
