#!/usr/bin/env python3
"""Optional Isaac Sim RTX preview renderer for a reconstructed workcell USD stage.

Renders `/World/Cameras/head_000` with neutral DomeLight + DistantLight lighting and
saves `isaac_head_000.png` plus an optional 50/50 blend (`overlay_50blend.png`) against
the real captured head photo.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workcell-usd", required=True, help="Path to workcell.usdc or workcell.usda")
    ap.add_argument("--out-dir", required=True, help="Directory to save rendered preview PNGs")
    ap.add_argument("--real-image", default=None, help="Optional real head RGB image for 50% overlay")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--camera-prim", default="/World/Cameras/head_000")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-dir", default="/tmp/roboras_kit_cache")
    ap.add_argument("--dome-intensity", type=float, default=700.0)
    ap.add_argument("--distant-intensity", type=float, default=1200.0)
    args = ap.parse_args()

    from isaacsim import SimulationApp  # type: ignore

    t0 = time.time()
    cache_root = Path(args.cache_dir).resolve()
    for name in ("kit", "ujitso", "cache", "config", "data"):
        (cache_root / name).mkdir(parents=True, exist_ok=True)

    app = SimulationApp(
        {
            "headless": True,
            "disable_viewport_updates": True,
            "multi_gpu": False,
            "active_gpu": args.gpu,
            "physics_gpu": args.gpu,
            "width": min(args.width, 1280),
            "height": min(args.height, 720),
            "renderer": "RaytracedLighting",
            "limit_cpu_threads": 16,
            "extra_args": [
                "--/app/file/ignoreUnsavedOnExit=true",
                "--/crashreporter/enabled=false",
                "--/renderer/scenePartitioning/enabled=true",
                "--/log/file=" + str(cache_root / "preview-kit.log"),
                "--portable-root",
                str(cache_root / "kit"),
                "--/app/cachePath=" + str(cache_root / "cache"),
                "--/app/userConfigPath=" + str(cache_root / "config" / "user.config.json"),
                "--/app/userDataPath=" + str(cache_root / "data"),
                "--/UJITSO/datastore/localCachePath=" + str(cache_root / "ujitso"),
                "--/UJITSO/datastore/localDataStore/largeChunkDiskBudgetMB=2048",
            ],
        }
    )

    try:
        import omni.physx  # type: ignore
        import omni.replicator.core as rep  # type: ignore
        import omni.usd  # type: ignore
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # type: ignore

        usd_path = Path(args.workcell_usd).resolve()
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        ctx = omni.usd.get_context()
        ctx.open_stage(str(usd_path))
        for _ in range(15):
            app.update()

        stage = ctx.get_stage()
        cam_prim = stage.GetPrimAtPath(args.camera_prim)
        if not cam_prim.IsValid():
            raise RuntimeError(f"Camera prim not found: {args.camera_prim}")

        stage.SetEditTarget(stage.GetSessionLayer())
        dome = UsdLux.DomeLight.Define(stage, "/World/PreviewDomeLight")
        dome.CreateIntensityAttr(float(args.dome_intensity))
        distant = UsdLux.DistantLight.Define(stage, "/World/PreviewDistantLight")
        distant.CreateIntensityAttr(float(args.distant_intensity))
        UsdGeom.Xformable(distant).AddRotateXYZOp().Set(Gf.Vec3f(35.0, -25.0, 0.0))
        UsdPhysics.Scene.Define(stage, "/World/PreviewPhysicsScene")

        rp = rep.create.render_product(args.camera_prim, (args.width, args.height))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_ann.attach([rp])
        for _ in range(20):
            app.update()
        omni.physx.get_physx_interface().start_simulation()

        rgb = None
        valid_frames = 0
        deadline = time.time() + 90.0
        while time.time() < deadline:
            rep.orchestrator.step(
                rt_subframes=4 if valid_frames == 0 else 2,
                delta_time=0.0,
                pause_timeline=True,
                wait_for_render=True,
            )
            data = rgb_ann.get_data()
            if isinstance(data, dict) and "data" in data:
                data = data["data"]
            arr = np.asarray(data)
            if arr.ndim == 3 and arr.shape[0] > 0 and arr.shape[1] > 0 and arr.shape[2] >= 3:
                rgb = arr[:, :, :3].copy()
                valid_frames += 1
                if valid_frames >= 3:
                    break
            else:
                time.sleep(0.5)

        if rgb is None:
            raise RuntimeError("Replicator rgb annotator returned no valid frames within 90s")
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sim_out = out_dir / "isaac_head_000.png"
        cv2.imwrite(str(sim_out), bgr)
        print(f"[{time.time() - t0:.1f}s] Saved {sim_out}")

        if args.real_image:
            real_img = cv2.imread(str(Path(args.real_image).resolve()), cv2.IMREAD_COLOR)
            if real_img is None:
                raise FileNotFoundError(args.real_image)
            if real_img.shape[:2] != bgr.shape[:2]:
                real_img = cv2.resize(real_img, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
            blend = cv2.addWeighted(real_img, 0.5, bgr, 0.5, 0.0)
            blend_out = out_dir / "overlay_50blend.png"
            cv2.imwrite(str(blend_out), blend)
            print(f"[{time.time() - t0:.1f}s] Saved {blend_out}")
    finally:
        app.close()


if __name__ == "__main__":
    main()
