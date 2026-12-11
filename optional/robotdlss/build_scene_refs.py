#!/usr/bin/env python3
"""Build scene+robot RobotDLSS `refs/` directory & `refs.json` from live camera captures."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def fill_dark_contours(gray: np.ndarray, roi_mask: np.ndarray, thresh: int) -> np.ndarray:
    cand = ((gray < thresh) & roi_mask).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(cand)
    for c in cs:
        if cv2.contourArea(c) >= 150:
            cv2.drawContours(out, [c], -1, 255, thickness=-1)
    return out > 0


def grabcut_mask(
    bgr: np.ndarray,
    fg_rect: tuple[int, int, int, int],
    sure_fg: np.ndarray | None = None,
    sure_bg: np.ndarray | None = None,
    iters: int = 7,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    x, y, rw, rh = fg_rect
    mask[y : y + rh, x : x + rw] = cv2.GC_PR_FGD
    if sure_bg is not None:
        mask[sure_bg > 0] = cv2.GC_BGD
    if sure_fg is not None:
        mask[sure_fg > 0] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(lbl == best, 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    return fg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live-dir", type=Path, required=True, help="Output directory of record_scene_refs.py")
    ap.add_argument("--clip-dir", type=Path, required=True, help="RobotDLSS clip directory whose refs/ will be populated")
    ap.add_argument("--arm-pose-head", type=Path, default=None, help="Optional head image with raised robot arm for crop ref")
    ap.add_argument("--aligned-arm-frame", type=Path, default=None, help="Optional aligned real head frame showing arms (e.g. from calibrated rollout)")
    ap.add_argument("--aligned-arm-idx", type=int, default=-1, help="Frame index in clip_dir/cameras/head/ids.npz matching --aligned-arm-frame")
    args = ap.parse_args()

    live_dir = args.live_dir.resolve()
    clip_dir = args.clip_dir.resolve()
    out_refs = clip_dir / "refs"
    out_refs.mkdir(parents=True, exist_ok=True)

    refs_entries = []

    head_1080 = cv2.imread(str(live_dir / "head_1080p.png"))
    if head_1080 is None:
        raise FileNotFoundError(f"Missing {live_dir / 'head_1080p.png'}")
    gh = cv2.cvtColor(head_1080, cv2.COLOR_BGR2GRAY)
    roi_h = np.zeros_like(gh, dtype=bool)
    roi_h[int(0.70 * gh.shape[0]) :, : int(0.12 * gh.shape[1])] = True
    roi_h[int(0.72 * gh.shape[0]) :, int(0.88 * gh.shape[1]) :] = True
    head_iid = np.zeros(head_1080.shape[:2], dtype=np.uint8)
    head_iid[fill_dark_contours(gh, roi_h, thresh=115)] = 1
    cv2.imwrite(str(out_refs / "head_env.png"), head_1080)
    cv2.imwrite(str(out_refs / "head_env_iid.png"), head_iid)
    refs_entries.append({"file": "head_env.png", "kind": "frame", "iid_map": "head_env_iid.png", "camera_of": "head"})

    for cam_name in ("left_wrist", "right_wrist"):
        img_p = live_dir / f"{cam_name}_mid.png"
        if not img_p.is_file():
            continue
        im = cv2.imread(str(img_p))
        gim = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        roi = np.zeros_like(gim, dtype=bool)
        roi[int(0.72 * gim.shape[0]) :, : int(0.32 * gim.shape[1])] = True
        roi[int(0.70 * gim.shape[0]) :, int(0.76 * gim.shape[1]) :] = True
        iid = np.zeros(im.shape[:2], dtype=np.uint8)
        iid[fill_dark_contours(gim, roi, thresh=95)] = 1
        cv2.imwrite(str(out_refs / f"{cam_name}_env.png"), im)
        cv2.imwrite(str(out_refs / f"{cam_name}_env_iid.png"), iid)
        refs_entries.append({"file": f"{cam_name}_env.png", "kind": "overview", "iid_map": f"{cam_name}_env_iid.png"})

    if args.arm_pose_head is not None and args.arm_pose_head.is_file():
        real_head = cv2.imread(str(args.arm_pose_head))
        if real_head is not None and real_head.shape[:2] == head_1080.shape[:2]:
            h, w = real_head.shape[:2]
            y0, y1, x0, x1 = int(0.02 * h), int(0.50 * h), 0, int(0.46 * w)
            arm_crop = real_head[y0:y1, x0:x1].copy()
            he_crop = head_1080[y0:y1, x0:x1]
            diff = np.max(np.abs(arm_crop.astype(np.int16) - he_crop.astype(np.int16)), axis=2)
            ag = cv2.cvtColor(arm_crop, cv2.COLOR_BGR2GRAY)
            ahsv = cv2.cvtColor(arm_crop, cv2.COLOR_BGR2HSV)
            sure_fg = ((ag < 65) | ((ag > 195) & (diff > 25)) | (ahsv[:, :, 1] > 75)).astype(np.uint8) * 255
            sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            sure_bg = np.where(diff < 20, 255, 0).astype(np.uint8)
            arm_mask = grabcut_mask(arm_crop, (0, 20, arm_crop.shape[1] - 40, arm_crop.shape[0] - 40), sure_fg=sure_fg, sure_bg=sure_bg)
            arm_crop_s = cv2.resize(arm_crop, (560, 330), interpolation=cv2.INTER_AREA)
            arm_mask_s = cv2.resize(arm_mask, (560, 330), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_refs / "robot_arms_env.png"), arm_crop_s)
            cv2.imwrite(str(out_refs / "robot_arms_env_mask.png"), arm_mask_s)
            refs_entries.append({"file": "robot_arms_env.png", "kind": "crop", "mask": "robot_arms_env_mask.png", "iid": 1})

    if args.aligned_arm_frame is not None and args.aligned_arm_frame.is_file():
        arm_frame = cv2.imread(str(args.aligned_arm_frame))
        ids_path = clip_dir / "cameras/head/ids.npz"
        if arm_frame is not None and ids_path.is_file() and int(args.aligned_arm_idx) >= 0:
            ids_arr = np.load(ids_path)["ids"]
            idx = int(args.aligned_arm_idx)
            if not (0 <= idx < len(ids_arr)):
                raise IndexError(f"--aligned-arm-idx {idx} out of range [0, {len(ids_arr)})")
            iid_map = cv2.resize(ids_arr[idx], (arm_frame.shape[1], arm_frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_refs / "robot_arms_env.png"), arm_frame)
            cv2.imwrite(str(out_refs / "robot_arms_env_iid.png"), iid_map)
            refs_entries.append({"file": "robot_arms_env.png", "kind": "frame", "iid_map": "robot_arms_env_iid.png", "camera_of": "head"})

    (out_refs / "refs.json").write_text(json.dumps({"refs": refs_entries}, indent=2) + "\n", encoding="utf-8")
    print("Wrote", out_refs / "refs.json", "entries:", len(refs_entries))


if __name__ == "__main__":
    main()
