#!/usr/bin/env python3
"""Hardened head-camera capture for RoboRAS workcell scene reconstruction.

Fixes the Intel RealSense D435 ISP magenta/pink color-cast bug that occurs when
setting manual white_balance_temperature cold (or starting a stream with AWB
already disabled). Instead, this script runs `freeze_awb` on the active stream:
  1. Lock manual exposure (preserving existing manual exposure/gain or defaulting
     to 101 / 0 if auto-exposure was active), disable auto_exposure_priority, and
     lock power_line_frequency=50Hz.
  2. Enable AWB (`enable_auto_white_balance=1`) on the live stream for `--awb-warmup`
     frames so the ISP calibrates all R/G/B gains under current room lighting.
  3. Freeze AWB (`enable_auto_white_balance=0`) WITHOUT writing `white_balance`
     afterwards, discard `--post-freeze-frames`, and capture `head_0.png` +
     factory `intrinsics.json` + `capture_meta.json`.

Read-only on CAN/motors and wrist cameras.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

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


def compute_diagnostics(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    full_mean = rgb.mean(axis=(0, 1))

    # Bright, low-saturation region (e.g., white tablecloth / white board squares)
    neutral_mask = (gray > 140) & (hsv[:, :, 1] < 60)
    if int(neutral_mask.sum()) >= 100:
        bright_mean = rgb[neutral_mask].mean(axis=0)
    else:
        bright_mean = full_mean
    spread = float(bright_mean.max() - bright_mean.min())

    diag = {
        "full_mean_rgb": [round(float(x), 2) for x in full_mean],
        "bright_neutral_mean_rgb": [round(float(x), 2) for x in bright_mean],
        "bright_neutral_pixel_count": int(neutral_mask.sum()),
        "bright_rgb_spread": round(spread, 2),
        "full_mean_gray": round(float(gray.mean()), 2),
        "pct_ge_250": round(float((gray >= 250).mean() * 100.0), 3),
        "pct_le_10": round(float((gray <= 10).mean() * 100.0), 3),
        "color_cast_warning": spread > 15.0,
    }
    return diag


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--serial", required=True, help="Head D435 serial number")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--awb-warmup", type=int, default=30)
    ap.add_argument("--post-freeze-frames", type=int, default=8)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--gain", type=float, default=None)
    args = ap.parse_args()

    global rs
    try:
        import pyrealsense2 as _rs
    except ImportError as exc:
        raise ImportError("Requires hardware extras: pip install -e '.[hardware]'") from exc
    rs = _rs

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    frame_img = None
    before_opts = {}
    after_opts = {}
    intr_dict = {}
    sensor = None

    try:
        profile = pipe.start(cfg)
        vsp = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = vsp.get_intrinsics()
        intr_dict = {
            "K": [
                [float(intr.fx), 0.0, float(intr.ppx)],
                [0.0, float(intr.fy), float(intr.ppy)],
                [0.0, 0.0, 1.0],
            ],
            "D": [float(x) for x in intr.coeffs],
            "image_size": [int(intr.width), int(intr.height)],
            "model": str(intr.model),
            "serial": args.serial,
        }

        sensor = profile.get_device().first_color_sensor()
        before_opts = read_options(sensor)

        if sensor.supports(rs.option.auto_exposure_priority):
            sensor.set_option(rs.option.auto_exposure_priority, 0.0)
        if sensor.supports(rs.option.power_line_frequency):
            sensor.set_option(rs.option.power_line_frequency, 1.0)  # 50 Hz

        was_auto_exp = before_opts.get("enable_auto_exposure", 1.0) > 0.5
        if sensor.supports(rs.option.enable_auto_exposure):
            sensor.set_option(rs.option.enable_auto_exposure, 0.0)

        target_exp = (
            float(args.exposure)
            if args.exposure is not None
            else (101.0 if was_auto_exp else before_opts.get("exposure", 101.0))
        )
        if sensor.supports(rs.option.exposure):
            sensor.set_option(rs.option.exposure, float(target_exp))

        target_gain = (
            float(args.gain)
            if args.gain is not None
            else (0.0 if was_auto_exp else before_opts.get("gain", 0.0))
        )
        if sensor.supports(rs.option.gain):
            sensor.set_option(rs.option.gain, float(target_gain))

        # Freeze AWB on the active stream without ever writing white_balance temperature
        if sensor.supports(rs.option.enable_auto_white_balance):
            sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
        for _ in range(max(1, args.awb_warmup)):
            pipe.wait_for_frames(5000)

        if sensor.supports(rs.option.enable_auto_white_balance):
            sensor.set_option(rs.option.enable_auto_white_balance, 0.0)
        for _ in range(max(0, args.post_freeze_frames)):
            pipe.wait_for_frames(5000)

        for _ in range(5):
            frames = pipe.wait_for_frames(5000)
            cf = frames.get_color_frame()
            if cf:
                frame_img = np.asanyarray(cf.get_data()).copy()
                break
        if frame_img is None:
            raise RuntimeError("No color frame received after AWB freeze")

        after_opts = read_options(sensor)
    finally:
        if sensor is not None:
            try:
                if sensor.supports(rs.option.enable_auto_white_balance):
                    sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
            except Exception:
                pass
        pipe.stop()

    cv2.imwrite(str(out / "head_0.png"), frame_img)
    (out / "intrinsics.json").write_text(json.dumps(intr_dict, indent=2) + "\n", encoding="utf-8")

    diag = compute_diagnostics(frame_img)
    meta = {
        "serial": args.serial,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "awb_warmup": args.awb_warmup,
        "post_freeze_frames": args.post_freeze_frames,
        "before_options": before_opts,
        "after_options": after_opts,
        "diagnostics": diag,
    }
    (out / "capture_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
