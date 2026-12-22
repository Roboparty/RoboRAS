#!/usr/bin/env python3
"""Zero-hardware synthetic smoke test for workcell scene reconstruction.

Generates a distorted 1280x720 RGB image of ChArUco Board A on a tabletop using
nominal pinhole + Brown-Conrady intrinsics, runs `scene.build_workcell.build()`,
and verifies PnP accuracy, overlay rendering, OpenUSD output, and manifest hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ras.align.robot.targets import make_board, resolve_spec  # noqa: E402
from scene.build_workcell import build  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_smoke_input(demo_in: Path) -> Path:
    demo_in.mkdir(parents=True, exist_ok=True)
    w_img, h_img = 1280, 720
    K = np.array(
        [
            [915.0, 0.0, 642.5],
            [0.0, 914.2, 358.8],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    D = np.array([-0.035, 0.042, -0.0004, 0.0005, -0.012], dtype=float)
    (demo_in / "intrinsics.json").write_text(
        json.dumps({"K": K.tolist(), "D": D.tolist(), "image_size": [w_img, h_img]}, indent=2) + "\n",
        encoding="utf-8",
    )

    targets_cfg = json.loads(
        (REPO_ROOT / "scene/templates/targets.template.json").read_text(encoding="utf-8")
    )
    (demo_in / "targets.json").write_text(json.dumps(targets_cfg, indent=2) + "\n", encoding="utf-8")
    spec = resolve_spec(targets_cfg)
    bspec = spec["boards"]["A"]
    bw = bspec["cols"] * bspec["square_mm"] / 1000.0
    bh = bspec["rows"] * bspec["square_mm"] / 1000.0

    pw, ph = 1400, 1000
    pad_x, pad_y = 120, 120
    pat = make_board("A", spec).generateImage((pw, ph), marginSize=0)
    pat_pad = np.full((ph + 2 * pad_y, pw + 2 * pad_x), 255, dtype=np.uint8)
    pat_pad[pad_y : pad_y + ph, pad_x : pad_x + pw] = pat
    pat_bgr = cv2.cvtColor(pat_pad, cv2.COLOR_GRAY2BGR)

    cx_b, cy_b = bw / 2.0, bh / 2.0
    cam_pos_b = np.array([cx_b, cy_b + 0.55, -0.70])
    target_b = np.array([cx_b, cy_b, 0.0])
    z_cam_b = target_b - cam_pos_b
    z_cam_b /= np.linalg.norm(z_cam_b)
    up_b = np.array([0.0, -1.0, 0.0])
    x_cam_b = np.cross(up_b, z_cam_b)
    x_cam_b /= np.linalg.norm(x_cam_b)
    y_cam_b = np.cross(z_cam_b, x_cam_b)
    R_b_c = np.column_stack([x_cam_b, y_cam_b, z_cam_b])
    R_c_b = R_b_c.T

    dx_m = bw / pw
    dy_m = bh / ph
    u_grid, v_grid = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32))
    uv_all = np.stack([u_grid.ravel(), v_grid.ravel()], axis=1).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(uv_all, K, D).reshape(-1, 2)
    dirs_c = np.column_stack([rays, np.ones(len(rays))])
    dirs_b = dirs_c @ R_c_b
    t_hit = -cam_pos_b[2] / dirs_b[:, 2]
    valid = t_hit > 0
    hit_b = cam_pos_b[None, :] + t_hit[:, None] * dirs_b
    map_x = (hit_b[:, 0] / dx_m + pad_x).reshape(h_img, w_img).astype(np.float32)
    map_y = (hit_b[:, 1] / dy_m + pad_y).reshape(h_img, w_img).astype(np.float32)
    map_x[~valid.reshape(h_img, w_img)] = -1.0
    map_y[~valid.reshape(h_img, w_img)] = -1.0

    canvas = np.full((h_img, w_img, 3), 185, dtype=np.uint8)
    warped = cv2.remap(
        pat_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(185, 185, 185),
    )
    mask = (map_x >= 0) & (map_x < pat_pad.shape[1]) & (map_y >= 0) & (map_y < pat_pad.shape[0])
    canvas[mask] = warped[mask]
    cv2.imwrite(str(demo_in / "head_0.png"), canvas)

    measurements = {
        "schema": "rp-workcell-measurements/1",
        "id": "smoke_workcell_demo",
        "units": "m",
        "targets": "targets.json",
        "intrinsics": "intrinsics.json",
        "scale_evidence": "Synthetic smoke test generated from nominal pinhole+Brown-Conrady intrinsics and 36 mm ChArUco Board A.",
        "level_table": True,
        "images": [{"path": "head_0.png"}],
        "table": {
            "top_corners_board_m": [
                [-0.60, 0.45, 0.0],
                [0.85, 0.45, 0.0],
                [0.85, -0.35, 0.0],
                [-0.60, -0.35, 0.0],
            ],
            "thickness_m": 0.03,
        },
        "objects": [
            {
                "name": "bell",
                "category": "bell",
                "dimensions_m": [0.085, 0.085, 0.045],
                "base_center_board_m": [0.037, -0.142, 0.0],
                "yaw_deg": 0.0,
                "graspable": False,
            }
        ],
    }
    mpath = demo_in / "measurements.json"
    mpath.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")
    return mpath


def run_smoke_test(out_root: Path) -> dict:
    mpath = generate_smoke_input(out_root / "input")
    workcell_dir = build(mpath, out_root / "workcell")
    reproj = json.loads((workcell_dir / "reprojection.json").read_text(encoding="utf-8"))
    rms_px = reproj["frames"][0]["board_A_fit"]["rms_px"]
    assert rms_px < 0.5, f"Expected PnP RMS < 0.5 px, got {rms_px}"
    overlay = workcell_dir / "overlay_000.png"
    assert overlay.is_file() and overlay.stat().st_size > 1024, "overlay_000.png missing or empty"
    manifest = json.loads((workcell_dir / "manifest.json").read_text(encoding="utf-8"))
    usd_entry = workcell_dir / manifest["entry"]
    assert usd_entry.is_file() and usd_entry.stat().st_size > 100, f"USD entry missing: {usd_entry}"
    for rec in manifest["files"]:
        fp = workcell_dir / rec["path"]
        assert fp.is_file(), f"Missing manifest file: {fp}"
        assert _sha256(fp) == rec["sha256"], f"SHA256 mismatch for {rec['path']}"
    return {
        "entry": manifest["entry"],
        "rms_px": round(rms_px, 4),
        "corners": reproj["frames"][0]["board_A_fit"]["count"],
        "files": len(manifest["files"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="Output directory (uses a temp dir if omitted)")
    args = ap.parse_args()
    if args.out:
        summary = run_smoke_test(Path(args.out).resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="roboras_scene_smoke_") as td:
            summary = run_smoke_test(Path(td))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
