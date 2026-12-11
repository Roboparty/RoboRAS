#!/usr/bin/env python3
"""Compose aspect-ratio-matched 4-panel (Real | Isaac Sim | RobotDLSS | Real + RobotDLSS) comparison video & keyframes.

Matches RobotDLSS's bucket aspect ratio by center-cropping Real and Sim frames
before resizing, eliminating false symmetric stretch offsets during visual overlay
and verifying sub-pixel alignment via phase correlation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def _grad_mag(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _shift_on_roi(a: np.ndarray, b: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> tuple[float, float, float]:
    ma, mb = _grad_mag(a[y0:y1, x0:x1]), _grad_mag(b[y0:y1, x0:x1])
    win = cv2.createHanningWindow((ma.shape[1], ma.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ma * win, mb * win)
    return float(dx), float(dy), float(resp)


def compute_center_crop(panel_w: int, panel_h: int, dlss_w: int, dlss_h: int) -> tuple[int, int, int, int]:
    """Compute exact center-crop box (x0, y0, crop_w, crop_h) matching RobotDLSS aspect ratio."""
    ab = dlss_w / float(dlss_h)
    an = panel_w / float(panel_h)
    if abs(ab - an) < 1e-4:
        return 0, 0, panel_w, panel_h
    if ab < an:
        crop_h = panel_h
        crop_w = int(round(panel_h * ab))
        if crop_w % 2 == 1:
            crop_w -= 1
        return (panel_w - crop_w) // 2, 0, crop_w, crop_h
    crop_w = panel_w
    crop_h = int(round(panel_w / ab))
    if crop_h % 2 == 1:
        crop_h -= 1
    return 0, (panel_h - crop_h) // 2, crop_w, crop_h


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real-dir", type=Path, required=True, help="Directory containing rollout_real.json and real frames")
    ap.add_argument("--clip-dir", type=Path, required=True, help="RobotDLSS clip directory (cameras/head/rgb + dlss_index_map.json + clip.json)")
    ap.add_argument("--dlss-video", type=Path, required=True, help="Rendered RobotDLSS head.mp4")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for 4-panel video and keyframe sheet")
    ap.add_argument("--keyframes", type=float, nargs="+", default=[3.0, 5.2, 9.6], help="Timestamps (s) for keyframe sheet")
    return ap.parse_args()


def main():
    args = parse_args()
    real_dir = args.real_dir.resolve()
    clip_dir = args.clip_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_map = json.loads((clip_dir / "dlss_index_map.json").read_text(encoding="utf-8"))
    real_doc = json.loads((real_dir / "rollout_real.json").read_text(encoding="utf-8"))
    vframes = [f for f in real_doc["frames"] if -0.15 <= f["t_rel_s"] <= float(real_doc["duration_s"]) + 0.15]
    real_indices = idx_map["real_frame_indices"]
    times_s = idx_map["t_rel_s"]
    fps = float(json.loads((clip_dir / "clip.json").read_text(encoding="utf-8"))["fps"])

    cap = cv2.VideoCapture(str(args.dlss_video.resolve()))
    dlss_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dlss_frames.append(frame)
    cap.release()
    if not dlss_frames:
        raise RuntimeError(f"Empty RobotDLSS video: {args.dlss_video}")
    dh, dw = dlss_frames[0].shape[:2]

    sim0 = cv2.imread(str(clip_dir / "cameras/head/rgb/000000.png"))
    ph, pw = sim0.shape[:2]
    x0, y0, crop_w, crop_h = compute_center_crop(pw, ph, dw, dh)
    print(f"RobotDLSS {dw}x{dh} (aspect={dw/dh:.4f}) -> center-crop {pw}x{ph} to [{x0}:{x0+crop_w}, {y0}:{y0+crop_h}] = {crop_w}x{crop_h}")

    n = min(len(dlss_frames), len(real_indices))
    hdr_h = 40
    raw_mp4 = out_dir / "_tmp_4panel.mp4"
    out_mp4 = out_dir / "same_action_4panel_real_sim_dlss_overlay.mp4"
    vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (crop_w * 2, (crop_h + hdr_h) * 2))

    kf_rows = {}
    sim_dlss_l, sim_dlss_r = [], []

    for k in range(n):
        t_s = float(times_s[k])
        real_full = cv2.imread(str(real_dir / vframes[real_indices[k]]["file"]))
        real_scaled = cv2.resize(real_full, (pw, ph), interpolation=cv2.INTER_AREA)
        sim_scaled = cv2.imread(str(clip_dir / f"cameras/head/rgb/{k:06d}.png"))

        real_p = real_scaled[y0 : y0 + crop_h, x0 : x0 + crop_w]
        sim_p = sim_scaled[y0 : y0 + crop_h, x0 : x0 + crop_w]
        dlss_p = cv2.resize(dlss_frames[k], (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
        ovl_p = cv2.addWeighted(real_p, 0.50, dlss_p, 0.50, 0.0)

        if 30 <= k < n - 30 and k % 4 == 0:
            dx_l, dy_l, r_l = _shift_on_roi(sim_p, dlss_p, 0, crop_w // 2, 10, crop_h - 10)
            dx_r, dy_r, r_r = _shift_on_roi(sim_p, dlss_p, crop_w // 2, crop_w, 10, crop_h - 10)
            if r_l > 0.05:
                sim_dlss_l.append((dx_l, dy_l, r_l))
            if r_r > 0.05:
                sim_dlss_r.append((dx_r, dy_r, r_r))

        canvas = np.full(((crop_h + hdr_h) * 2, crop_w * 2, 3), 24, dtype=np.uint8)
        canvas[hdr_h : hdr_h + crop_h, 0:crop_w] = real_p
        canvas[hdr_h : hdr_h + crop_h, crop_w : 2 * crop_w] = sim_p
        canvas[crop_h + 2 * hdr_h : 2 * (crop_h + hdr_h), 0:crop_w] = dlss_p
        canvas[crop_h + 2 * hdr_h : 2 * (crop_h + hdr_h), crop_w : 2 * crop_w] = ovl_p

        cv2.putText(canvas, f"Real | t={t_s:.1f}s", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Isaac Sim (Calibrated)", (crop_w + 12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 200, 90), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"RobotDLSS ({dw}x{dh})", (12, crop_h + hdr_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 190, 90), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Real + RobotDLSS (Aspect-Matched)", (crop_w + 12, crop_h + hdr_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (130, 255, 130), 2, cv2.LINE_AA)
        cv2.line(canvas, (crop_w, 0), (crop_w, (crop_h + hdr_h) * 2), (70, 70, 70), 2)
        cv2.line(canvas, (0, crop_h + hdr_h), (crop_w * 2, crop_h + hdr_h), (70, 70, 70), 2)
        vw.write(canvas)

        for kt in args.keyframes:
            if kt not in kf_rows or abs(t_s - kt) < abs(kf_rows[kt][0] - kt):
                kw, kh, khdr = 480, int(round(480 * crop_h / crop_w)), 28
                row = np.full((kh + khdr, kw * 4, 3), 24, dtype=np.uint8)
                for ci, (im, lbl, col) in enumerate([
                    (real_p, f"Real | t={kt:.1f}s", (235, 235, 235)),
                    (sim_p, "Isaac Sim", (80, 200, 255)),
                    (dlss_p, f"RobotDLSS ({dw}x{dh})", (255, 180, 90)),
                    (ovl_p, "Real + RobotDLSS", (130, 255, 130)),
                ]):
                    row[khdr:, ci * kw : (ci + 1) * kw] = cv2.resize(im, (kw, kh), interpolation=cv2.INTER_AREA)
                    cv2.putText(row, lbl, (ci * kw + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
                kf_rows[kt] = (t_s, row)

    vw.release()
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    raw_mp4.unlink(missing_ok=True)

    if kf_rows:
        sheet = np.vstack([kf_rows[kt][1] for kt in args.keyframes if kt in kf_rows])
        cv2.imwrite(str(out_dir / "same_action_4panel_keyframes.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    if sim_dlss_l and sim_dlss_r:
        sl, sr = np.array(sim_dlss_l), np.array(sim_dlss_r)
        print(
            f"Sim -> RobotDLSS phaseCorrelate: "
            f"Left med=({np.median(sl[:,0]):+.2f}, {np.median(sl[:,1]):+.2f}) px (resp={sl[:,2].mean():.3f}) | "
            f"Right med=({np.median(sr[:,0]):+.2f}, {np.median(sr[:,1]):+.2f}) px (resp={sr[:,2].mean():.3f})"
        )
    print("Saved:", out_mp4)


if __name__ == "__main__":
    main()
