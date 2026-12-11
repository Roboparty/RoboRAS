#!/usr/bin/env python3
"""Export a USD replay + Replicator stream into a `robotdlss-clip-v1` clip folder for RobotDLSS."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def map_instance_ids(seg_out: dict, robot_prefixes: tuple[str, ...], object_prefixes: dict[str, int]) -> np.ndarray:
    raw = np.asarray(seg_out["data"], dtype=np.int32)
    id_to_labels = seg_out.get("info", {}).get("idToLabels", {})
    lut = {}
    for k, lbl in id_to_labels.items():
        sid = int(k)
        s = str(lbl)
        if any(s == p or s.startswith(p + "/") for p in robot_prefixes):
            lut[sid] = 1
            continue
        mapped = 0
        for pref, oid in object_prefixes.items():
            if s == pref or s.startswith(pref + "/"):
                mapped = int(oid)
                break
        lut[sid] = mapped
    out = np.zeros(raw.shape[:2], dtype=np.uint8)
    for sid in np.unique(raw):
        m = lut.get(int(sid), 0)
        if m:
            out[raw == sid] = m
    return out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-usda", type=Path, required=True, help="Workcell USD/USDA stage")
    ap.add_argument("--poses-npz", type=Path, required=True, help="NPZ containing obs_times, link_names, link_mats")
    ap.add_argument("--out", type=Path, required=True, help="Output RobotDLSS clip folder")
    ap.add_argument("--cameras", nargs="+", default=["head=/World/Visual/cam_high/cam_high"], help="name=prim_path entries")
    ap.add_argument("--robot-prefix", nargs="+", default=["/World/Robots"], help="USD prim path prefixes assigned iid=1")
    ap.add_argument("--object-map", nargs="*", default=[], help="Optional prim_prefix=iid entries (e.g. /World/Objects/bottle=11)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--subframes", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--calib-compact", type=Path, default=None, help="Optional refined compact calibration JSON (e.g. calib_refined_compact.json) to apply boardless base deltas")
    ap.add_argument("--head-prim", type=str, default="/World/Cameras/head_000", help="Head camera USD prim path used to compute T_isaac_cal when --calib-compact is set")
    return ap.parse_args()


def main():
    args = parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": int(args.gpu),
            "multi_gpu": False,
            "renderer": "RaytracedLighting",
            "width": int(args.width),
            "height": int(args.height),
        }
    )

    import cv2
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom

    CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])
    cam_map = dict(item.split("=", 1) for item in args.cameras)
    obj_map = {k: int(v) for item in args.object_map for k, v in [item.split("=", 1)]}
    robot_prefixes = tuple(p.rstrip("/") for p in args.robot_prefix)
    wh = (int(args.width), int(args.height))

    try:
        ctx = omni.usd.get_context()
        ctx.open_stage(str(args.scene_usda.resolve()))
        for _ in range(10):
            app.update()
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())

        rep.orchestrator.set_capture_on_play(False)
        products, sensors = {}, {}
        for name, path in cam_map.items():
            prod = rep.create.render_product(path, wh)
            products[name] = prod
            sensors[name] = {
                "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
                "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
                "ids": rep.AnnotatorRegistry.get_annotator("instance_id_segmentation"),
                "CameraParams": rep.AnnotatorRegistry.get_annotator("CameraParams"),
            }
            for ann in sensors[name].values():
                ann.attach([prod])
        for _ in range(8):
            app.update()
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=True, wait_for_render=True)

        poses = np.load(args.poses_npz.resolve(), allow_pickle=False)
        obs_times = poses["obs_times"]
        link_names = [str(x) for x in poses["link_names"]]
        link_mats = poses["link_mats"]
        n_frames = min(len(obs_times), int(args.max_frames)) if args.max_frames > 0 else len(obs_times)

        base_deltas = {}
        if args.calib_compact is not None:
            compact = json.loads(args.calib_compact.read_text(encoding="utf-8"))
            head_prim = stage.GetPrimAtPath(args.head_prim)
            if not head_prim.IsValid():
                raise RuntimeError(f"Missing head camera prim for --calib-compact alignment: {args.head_prim}")
            head_gl = np.asarray(UsdGeom.Xformable(head_prim).ComputeLocalToWorldTransform(0.0), dtype=float).T
            T_cal_head = np.asarray(compact["head_T"], dtype=float)
            T_isaac_cal = (head_gl @ CV_TO_GL) @ np.linalg.inv(T_cal_head)
            for side in ("left", "right"):
                b_prim = stage.GetPrimAtPath(f"/World/Robots/{side}/base_link")
                if not b_prim.IsValid() or side not in compact.get("arms", {}):
                    continue
                b_stage = np.asarray(UsdGeom.Xformable(b_prim).ComputeLocalToWorldTransform(0.0), dtype=float).T
                b_target = T_isaac_cal @ np.asarray(compact["arms"][side]["base"], dtype=float)
                T_d = b_target @ np.linalg.inv(b_stage)
                d_mm = float(np.linalg.norm(b_target[:3, 3] - b_stage[:3, 3]) * 1000.0)
                d_deg = float(math.degrees(math.acos(np.clip((np.trace(T_d[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
                if d_deg > 10.0 or d_mm > 50.0:
                    raise RuntimeError(f"Unexpectedly large base delta on {side}: shift={d_mm:.2f} mm, rot={d_deg:.2f} deg")
                base_deltas[side] = T_d
                print(f"Applied base delta [{side}]: base_shift={d_mm:.2f} mm, rot={d_deg:.3f} deg", flush=True)

        xform_ops, parent_inv, link_side = {}, {}, {}
        xc0 = UsdGeom.XformCache()
        link_paths = [f"/World/Robots/{ln.split('_', 1)[0]}/{ln.split('_', 1)[1]}" if "/" not in ln and "_" in ln else ln for ln in link_names]
        for p in link_paths:
            prim = stage.GetPrimAtPath(p)
            if not prim.IsValid():
                continue
            pinv = np.linalg.inv(np.asarray(xc0.GetLocalToWorldTransform(prim.GetParent()), dtype=float).T)
            xf = UsdGeom.Xformable(prim)
            op = xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, opSuffix="dlssReplay")
            xf.SetXformOpOrder([op])
            xform_ops[p] = op
            parent_inv[p] = pinv
            for side in ("left", "right"):
                if p.startswith(f"/World/Robots/{side}/"):
                    link_side[p] = side
                    break

        out_dir = args.out.resolve()
        for cname in cam_map:
            (out_dir / "cameras" / cname / "rgb").mkdir(parents=True, exist_ok=True)
        (out_dir / "refs").mkdir(parents=True, exist_ok=True)

        depths = {k: [] for k in cam_map}
        ids_all = {k: [] for k in cam_map}
        c2ws = {k: [] for k in cam_map}
        focals = {}

        t0 = time.time()
        for idx in range(n_frames):
            with Sdf.ChangeBlock():
                for p, T in zip(link_paths, link_mats[idx]):
                    if p in xform_ops:
                        s_link = link_side.get(p)
                        T_eff = base_deltas[s_link] @ T if s_link in base_deltas else T
                        xform_ops[p].Set(Gf.Matrix4d((parent_inv[p] @ T_eff).T.tolist()))
            rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=True, wait_for_render=True)
            xc = UsdGeom.XformCache()
            for cname, path in cam_map.items():
                rgba = np.asarray(sensors[cname]["rgb"].get_data())
                rgb = (rgba[:, :, :3] if rgba.dtype == np.uint8 else np.clip(rgba[:, :, :3] * 255.0, 0, 255).astype(np.uint8))
                cv2.imwrite(str(out_dir / "cameras" / cname / "rgb" / f"{idx:06d}.png"), rgb[..., ::-1])

                dep = np.asarray(sensors[cname]["depth"].get_data(), dtype=np.float32)
                if dep.ndim == 3:
                    dep = dep[:, :, 0]
                dep[~np.isfinite(dep) | (dep <= 0.0)] = 0.0
                depths[cname].append(dep)

                ids_all[cname].append(map_instance_ids(sensors[cname]["ids"].get_data(), robot_prefixes, obj_map))
                c2ws[cname].append((np.asarray(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=float).T @ CV_TO_GL).astype(np.float32))
                if idx == 0:
                    proj = np.asarray(sensors[cname]["CameraParams"].get_data()["cameraProjection"], dtype=float).reshape(4, 4)
                    focals[cname] = float(abs(wh[0] * 0.5 * proj[0, 0]))

        for cname in cam_map:
            cdir = out_dir / "cameras" / cname
            np.savez_compressed(cdir / "depth.npz", depth=np.stack(depths[cname], axis=0))
            np.savez_compressed(cdir / "ids.npz", ids=np.stack(ids_all[cname], axis=0))
            np.save(cdir / "cam_to_world.npy", c2ws[cname][0] if cname == "head" else np.stack(c2ws[cname], axis=0))

        dt = np.diff(obs_times[:n_frames])
        fps = float(1.0 / np.median(dt)) if len(dt) else 30.0
        clip_json = {
            "format": "robotdlss-clip-v1",
            "fps": round(fps, 4),
            "convention": "opencv",
            "cameras": [{"name": cname, "static": (cname == "head"), "focal": round(focals[cname], 4)} for cname in cam_map],
        }
        (out_dir / "clip.json").write_text(json.dumps(clip_json, indent=2) + "\n", encoding="utf-8")
        print(f"Exported {n_frames} frames in {time.time() - t0:.1f}s to {out_dir}")
    finally:
        app.close()


if __name__ == "__main__":
    main()
