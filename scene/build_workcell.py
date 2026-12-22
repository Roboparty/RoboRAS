#!/usr/bin/env python3
"""Offline measured workcell reconstruction: RGB photo + ChArUco Board A -> OpenUSD workcell.

No devices, Blender, network, or language models required.
- If `pxr` (usd-core or Isaac Sim Python) is installed, writes binary `workcell.usdc`
  (and supports bundling external `.usdz`/`.usd` object assets) and reopens the stage
  to verify the delivered USD camera extrinsics for reprojection overlays.
- If `pxr` is not installed, writes a standards-compliant ASCII OpenUSD `workcell.usda`
  with identical geometry, UVs, collision APIs, and pinhole camera parameters, plus
  `overlay_*.png`, `calibration.json`, `geometry_board.json`, `reprojection.json`,
  and `manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scene.scene_package import file_record, write_manifest  # noqa: E402

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils  # type: ignore

    HAS_PXR = True
except ImportError:
    HAS_PXR = False

FACES = [
    [0, 1, 2, 3],
    [4, 7, 6, 5],
    [0, 4, 5, 1],
    [1, 5, 6, 2],
    [2, 6, 7, 3],
    [3, 7, 4, 0],
]
CV_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data(path: str | Path):
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: str | Path, data) -> None:
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def points(value, shape: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(value, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {shape} measurements")
    return a


def apply_transform(p, T: np.ndarray) -> np.ndarray:
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def _pxr_mesh(stage, path, p, faces, color, collision=False, invisible=False):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreatePointsAttr(np.asarray(p).tolist())
    obj.CreateFaceVertexCountsAttr([len(f) for f in faces])
    obj.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    obj.CreateSubdivisionSchemeAttr("none")
    obj.CreateDoubleSidedAttr(True)
    obj.CreateDisplayColorAttr([color])
    if collision:
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr("convexHull")
    if invisible:
        obj.CreatePurposeAttr(UsdGeom.Tokens.proxy)
    return obj


def _pxr_camera(stage, path, T, K, size):
    """USD apertures in tenths of stage units; preserve fx != fy and pixel centres."""
    c = UsdGeom.Camera.Define(stage, path)
    UsdGeom.Xformable(c).AddTransformOp().Set(Gf.Matrix4d((T @ CV_GL).T.tolist()))
    w, h = size
    f = 0.18
    c.CreateFocalLengthAttr(f)
    c.CreateHorizontalApertureAttr(f * w / K[0, 0])
    c.CreateVerticalApertureAttr(f * h / K[1, 1])
    c.CreateHorizontalApertureOffsetAttr(f * (w / 2 - K[0, 2] - 0.5) / K[0, 0])
    c.CreateVerticalApertureOffsetAttr(f * (K[1, 2] + 0.5 - h / 2) / K[1, 1])
    c.CreateClippingRangeAttr(Gf.Vec2f(0.001, 100.0))
    return c


def _fmt_vec3_list(pts) -> str:
    return ", ".join(f"({float(x):.8f}, {float(y):.8f}, {float(z):.8f})" for x, y, z in pts)


def _fmt_mat4d(mat_row_major: np.ndarray) -> str:
    rows = [
        "(" + ", ".join(f"{float(v):.10f}" for v in row) + ")"
        for row in mat_row_major
    ]
    return "(" + ", ".join(rows) + ")"


def _write_usda_fallback(
    out_path: Path,
    W: np.ndarray,
    table_volume: np.ndarray,
    board_pts: np.ndarray,
    object_boxes: list[dict],
    poses: list[np.ndarray],
    K: np.ndarray,
    size: list[int],
) -> None:
    """Write a standards-compliant ASCII OpenUSD 1.0 stage when `pxr` is unavailable."""
    w, h = size
    f = 0.18
    h_ap = f * w / K[0, 0]
    v_ap = f * h / K[1, 1]
    h_off = f * (w / 2 - K[0, 2] - 0.5) / K[0, 0]
    v_off = f * (K[1, 2] + 0.5 - h / 2) / K[1, 1]
    fvc_box = [len(fc) for fc in FACES]
    fvi_box = [idx for fc in FACES for idx in fc]

    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World" (',
        "    customData = {",
        f'        string T_world_board = "{W.tolist()}"',
        "    }",
        ")",
        "{",
        '    def Xform "Workcell"',
        "    {",
        '        def Mesh "Table"',
        "        {",
        "            bool doubleSided = 1",
        f"            int[] faceVertexCounts = {fvc_box}",
        f"            int[] faceVertexIndices = {fvi_box}",
        f"            point3f[] points = [{_fmt_vec3_list(table_volume)}]",
        '            color3f[] primvars:displayColor = [(0.73, 0.72, 0.69)]',
        '            uniform token subdivisionScheme = "none"',
        "        }",
        "",
        '        def Mesh "BoardA" (',
        '            prepend apiSchemas = ["MaterialBindingAPI"]',
        "        )",
        "        {",
        "            bool doubleSided = 1",
        "            int[] faceVertexCounts = [4]",
        "            int[] faceVertexIndices = [0, 1, 2, 3]",
        '            rel material:binding = </World/Looks/Board>',
        f"            point3f[] points = [{_fmt_vec3_list(board_pts)}]",
        '            color3f[] primvars:displayColor = [(1, 1, 1)]',
        '            texCoord2f[] primvars:st = [(0, 1), (1, 1), (1, 0), (0, 0)] (',
        '                interpolation = "vertex"',
        "            )",
        '            uniform token subdivisionScheme = "none"',
        "        }",
        "    }",
        "",
        '    def Xform "Colliders"',
        "    {",
        '        def Mesh "Table" (',
        '            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
        "        )",
        "        {",
        "            bool doubleSided = 1",
        f"            int[] faceVertexCounts = {fvc_box}",
        f"            int[] faceVertexIndices = {fvi_box}",
        '            uniform token physics:approximation = "convexHull"',
        "            bool physics:collisionEnabled = 1",
        f"            point3f[] points = [{_fmt_vec3_list(table_volume)}]",
        '            color3f[] primvars:displayColor = [(0.73, 0.72, 0.69)]',
        '            uniform token purpose = "proxy"',
        '            uniform token subdivisionScheme = "none"',
        "        }",
    ]

    for obj in object_boxes:
        c = obj["color"]
        lines.extend(
            [
                f'        def Mesh "{obj["name"]}" (',
                '            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
                "        )",
                "        {",
                "            bool doubleSided = 1",
                f"            int[] faceVertexCounts = {fvc_box}",
                f"            int[] faceVertexIndices = {fvi_box}",
                '            uniform token physics:approximation = "convexHull"',
                "            bool physics:collisionEnabled = 1",
                f"            point3f[] points = [{_fmt_vec3_list(obj['points_world'])}]",
                f"            color3f[] primvars:displayColor = [({c[0]}, {c[1]}, {c[2]})]",
                '            uniform token purpose = "proxy"',
                '            uniform token subdivisionScheme = "none"',
                "        }",
            ]
        )

    lines.extend(["    }", ""])

    lines.extend(
        [
            '    def Scope "Looks"',
            "    {",
            '        def Material "Board"',
            "        {",
            "            token outputs:surface.connect = </World/Looks/Board/Surface.outputs:surface>",
            '            def Shader "Surface"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            "                color3f inputs:diffuseColor.connect = </World/Looks/Board/Texture.outputs:rgb>",
            "                token outputs:surface",
            "            }",
            '            def Shader "Texture"',
            "            {",
            '                uniform token info:id = "UsdUVTexture"',
            "                asset inputs:file = @./board_A.png@",
            "                float2 inputs:st.connect = </World/Looks/Board/UV.outputs:result>",
            "                float3 outputs:rgb",
            "            }",
            '            def Shader "UV"',
            "            {",
            '                uniform token info:id = "UsdPrimvarReader_float2"',
            '                token inputs:varname = "st"',
            "                float2 outputs:result",
            "            }",
            "        }",
            "    }",
            "",
        ]
    )

    if object_boxes:
        lines.append('    def Xform "Objects"')
        lines.append("    {")
        for obj in object_boxes:
            c = obj["color"]
            lines.extend(
                [
                    f'        def Mesh "{obj["name"]}" (',
                    '            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
                    "        )",
                    "        {",
                    "            bool doubleSided = 1",
                    f"            int[] faceVertexCounts = {fvc_box}",
                    f"            int[] faceVertexIndices = {fvi_box}",
                    '            uniform token physics:approximation = "convexHull"',
                    "            bool physics:collisionEnabled = 1",
                    f"            point3f[] points = [{_fmt_vec3_list(obj['points_world'])}]",
                    f"            color3f[] primvars:displayColor = [({c[0]}, {c[1]}, {c[2]})]",
                    '            uniform token subdivisionScheme = "none"',
                    "        }",
                ]
            )
        lines.append("    }")
        lines.append("")

    lines.append('    def Xform "Cameras"')
    lines.append("    {")
    for i, T in enumerate(poses):
        mat_row = (T @ CV_GL).T
        lines.extend(
            [
                f'        def Camera "head_{i:03d}"',
                "        {",
                "            float2 clippingRange = (0.001, 100)",
                f"            float focalLength = {f:.8f}",
                f"            float horizontalAperture = {h_ap:.8f}",
                f"            float horizontalApertureOffset = {h_off:.8f}",
                f"            float verticalAperture = {v_ap:.8f}",
                f"            float verticalApertureOffset = {v_off:.8f}",
                f"            matrix4d xformOp:transform = {_fmt_mat4d(mat_row)}",
                '            uniform token[] xformOpOrder = ["xformOp:transform"]',
                "        }",
            ]
        )
    lines.extend(["    }", "}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def perimeter(poly, step: float = 1.0) -> np.ndarray:
    poly = np.asarray(poly, float)
    return np.concatenate(
        [
            np.linspace(a, b, max(2, int(np.linalg.norm(a - b) / step) + 1))
            for a, b in zip(poly, np.roll(poly, -1, axis=0))
        ]
    )


def contour_error(predicted, observed) -> dict:
    """Symmetric boundary distance; not a corner correspondence or PnP score."""
    from scipy.spatial import cKDTree

    a, b = perimeter(predicted), perimeter(observed)
    d = np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]
    return {
        "mean_px": float(d.mean()),
        "rms_px": float(np.sqrt(np.mean(d * d))),
        "p95_px": float(np.percentile(d, 95)),
        "max_px": float(d.max()),
        "metric": "symmetric sampled boundary distance, 1px spacing",
    }


def build(measurements_path: str | Path, out: str | Path, *, robot_package: str | Path | None = None) -> Path:
    from ras.align.robot.detect import detect_board
    from ras.align.robot.solve import project_points, solve_head_pnp
    from ras.align.robot.targets import make_board, resolve_spec

    measurements_path = Path(measurements_path).resolve()
    root, cfg = measurements_path.parent, load_data(measurements_path)
    if cfg.get("schema") != "rp-workcell-measurements/1":
        raise ValueError("Expected rp-workcell-measurements/1")
    if cfg.get("units") != "m":
        raise ValueError("Measurements must explicitly use metres")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", cfg["id"]):
        raise ValueError("Invalid package id")

    targets_path = (root / cfg["targets"]).resolve()
    target_config = load_data(targets_path)
    spec = resolve_spec(target_config)
    intrinsics_path = (root / cfg["intrinsics"]).resolve()
    intr = load_data(intrinsics_path)
    head = None
    pkg_cam_source = None
    pkg_path = None
    if robot_package:
        pkg_path = Path(robot_package)
        calibration = pkg_path / "calibration.json"
        if calibration.is_file():
            head = load_data(calibration)["cameras"]["head"]
        else:
            manifest = load_data(pkg_path / "manifest.json")
            relative = manifest["parameters"]["cameras"]["file"]
            pkg_cam_source = (pkg_path / relative).resolve()
            registered = {f["path"]: f["sha256"] for f in manifest["files"]}
            if not pkg_cam_source.is_relative_to(pkg_path.resolve()) or _digest(pkg_cam_source) != registered.get(relative):
                raise ValueError("Unverified selected-package camera model")
            camera_data = load_data(pkg_cam_source)["layer_frozen"]["intrinsics"]["head"]
            head = {
                "K": camera_data["K"],
                "distortion": camera_data.get("D", [0.0] * 5),
                "resolution": [camera_data["width"], camera_data["height"]],
            }
        intr = {"K": head["K"], "D": head.get("distortion", [0.0] * 5), "image_size": head["resolution"]}

    K = points(intr["K"], (3, 3))
    D = np.asarray(intr.get("D", [0.0] * 5), float)
    size = intr["image_size"]
    if len(size) != 2 or any(not isinstance(v, int) or v <= 0 for v in size):
        raise ValueError("image_size must be positive integer [width,height]")

    top = points(cfg["table"]["top_corners_board_m"], (4, 3))
    thickness = float(cfg["table"]["thickness_m"])
    if not np.isfinite(thickness) or thickness <= 0:
        raise ValueError("Table thickness must be positive")
    _, _, vh = np.linalg.svd(top - top.mean(0))
    n = vh[-1]
    if n[2] < 0:
        n = -n
    if abs(n[2]) < 0.5 or np.linalg.matrix_rank(top - top.mean(0), tol=1e-8) < 2:
        raise ValueError("Measured tabletop must span a plane near board A")

    warnings: list[str] = []
    flatness = float(np.max(abs((top - top.mean(0)) @ n)))
    if flatness > 0.001:
        warnings.append(f"Table nonplanarity {flatness * 1000:.3f} mm; measured corners retained")
    if abs(top.mean(0) @ n) > 0.001:
        warnings.append("Measured table plane differs from board A z=0; no hidden height correction")

    # World origin stays at Board A. Flip y/z together so outward normal becomes +Z.
    W = CV_GL.copy()
    if cfg.get("level_table", False):
        a, b = W[:3, :3] @ (-n), np.array([0.0, 0.0, 1.0])
        v, cosine = np.cross(a, b), float(a @ b)
        cross = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        W[:3, :3] = (np.eye(3) + cross + cross @ cross / (1.0 + cosine)) @ W[:3, :3]

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs").mkdir()
    input_records = []

    def retain(path: Path, name: str) -> str:
        dst = out / "inputs" / name
        shutil.copyfile(path, dst)
        input_records.append(file_record(dst, out, "measurement_evidence"))
        return dst.relative_to(out).as_posix()

    retain(measurements_path, "measurements" + measurements_path.suffix)
    retain(targets_path, "targets" + targets_path.suffix)
    retain(intrinsics_path, "intrinsics" + intrinsics_path.suffix)
    if robot_package and pkg_path is not None:
        if (pkg_path / "calibration.json").is_file():
            retain(pkg_path / "calibration.json", "robot_calibration.json")
        elif pkg_cam_source is not None:
            camera_receipt = out / "inputs/robot_camera.json"
            save_json(
                camera_receipt,
                {
                    "head": head,
                    "model_sha256": _digest(pkg_cam_source),
                    "manifest_sha256": _digest(pkg_path / "manifest.json"),
                },
            )
            input_records.append(file_record(camera_receipt, out, "measurement_evidence"))

    frames = list(cfg["images"])
    if not frames:
        raise ValueError("At least one head RGB image is required")

    receipts, poses, images = [], [], []
    for i, frame in enumerate(frames):
        src = (root / frame["path"]).resolve()
        img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        source_size = [img.shape[1], img.shape[0]] if img is not None else None
        if robot_package and img is not None and source_size != size:
            from ras.align.robot.resolution import resize_intrinsics

            resize_intrinsics({"K": K}, source_size, size)
            scale = np.asarray(size) / source_size
            frame = deepcopy(frame)
            for mark in frame.get("landmarks", []):
                mark["pixel"] = (np.asarray(mark["pixel"]) * scale).tolist()
            frame["object_contours_px"] = {
                k: (np.asarray(v) * scale).tolist() for k, v in frame.get("object_contours_px", {}).items()
            }
            frames[i] = frame
            img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
        if img is None or [img.shape[1], img.shape[0]] != size:
            raise ValueError(f"Image and calibrated resolution differ: {src.name}")
        rel = retain(src, f"head_{i:03d}" + src.suffix)
        obs = detect_board(
            img,
            "A",
            spec,
            K=K,
            D=D,
            gates={"require_pose": True, "allow_board_marker_fallback": False},
        )
        save_json(out / f"detection_{i:03d}.json", obs)
        if not obs.get("object_points_m") or obs.get("T_camera_board") is None:
            raise ValueError(f"No readable board A pose in {src.name}; retained detection diagnostics")
        if not obs["accepted"]:
            warnings.append(f"{src.name}: detection diagnostics {obs['reasons']}")
        pnp = solve_head_pnp(obs["object_points_m"], obs["image_points_px"], K, D)
        if not pnp.success:
            raise ValueError(f"No valid head_pnp solution: {src.name}")
        if pnp.rms_px > cfg.get("warning_rms_px", 1.5):
            warnings.append(f"{src.name}: PnP RMS {pnp.rms_px:.3f}px")
        poses.append(W @ pnp.T_world_camera)
        images.append(img)
        receipts.append(
            {
                "frame_id": f"head_{i:03d}",
                "image": rel,
                "image_size": size,
                "source_image_size": source_size,
                "source_image_sha256": file_record(src, src.parent, "raw")["sha256"],
                "K": K.tolist(),
                "D": D.tolist(),
                "detected_corner_count": len(obs["ids"]),
                "corners_board_m": obs["object_points_m"],
                "detected_px": obs["image_points_px"],
                "T_board_camera_cv": pnp.T_world_camera.tolist(),
                "T_world_camera_cv": poses[-1].tolist(),
                "head_pnp": pnp.to_dict(),
            }
        )

    volume = np.vstack([top, top + thickness * n])
    table_world = apply_transform(volume, W)
    bspec = spec["boards"]["A"]
    bw, bh = bspec["cols"] * bspec["square_mm"] / 1000.0, bspec["rows"] * bspec["square_mm"] / 1000.0
    board_corners = np.array([[0.0, 0.0, 0.0], [bw, 0.0, 0.0], [bw, bh, 0.0], [0.0, bh, 0.0]])
    board_world = apply_transform(board_corners + [0.0, 0.0, -0.0001], W)

    pattern = make_board("A", spec).generateImage((1400, 1000), marginSize=0)
    cv2.imwrite(str(out / "board_A.png"), pattern)

    geometry = {"table_top": top.tolist(), "board_A": board_corners.tolist()}
    objects = [
        {"name": "table", "prim_path": "/World/Workcell/Table", "category": "table", "graspable": False},
        {"name": "board_A", "prim_path": "/World/Workcell/BoardA", "category": "calibration_paper", "graspable": False},
    ]
    seen = set(geometry)
    object_boxes: list[dict] = []
    for obj in cfg.get("objects", []):
        name = obj["name"]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name in seen:
            raise ValueError("Object names must be unique USD identifiers")
        seen.add(name)
        d = points(obj["dimensions_m"], (3,))
        base = points(obj["base_center_board_m"], (3,))
        if np.any(d <= 0):
            raise ValueError("Object dimensions must be positive")
        yaw = np.deg2rad(float(obj.get("yaw_deg", 0.0)))
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        foot = np.array(
            [
                [-d[0] / 2, -d[1] / 2, 0.0],
                [d[0] / 2, -d[1] / 2, 0.0],
                [d[0] / 2, d[1] / 2, 0.0],
                [-d[0] / 2, d[1] / 2, 0.0],
            ]
        )
        box = np.vstack([foot, foot - [0.0, 0.0, d[2]]]) @ R.T + base
        geometry[name] = box.tolist()
        object_boxes.append(
            {
                "name": name,
                "obj": obj,
                "R": R,
                "d": d,
                "base": base,
                "box_board": box,
                "points_world": apply_transform(box, W),
                "color": list(obj.get("color", [0.75, 0.62, 0.25])),
            }
        )
        objects.append(
            {
                "name": name,
                "prim_path": f"/World/Objects/{name}",
                "category": obj.get("category", "measured_proxy"),
                "graspable": bool(obj.get("graspable", False)),
            }
        )

    camera_records = [
        {"name": f"head_{i:03d}", "prim_path": f"/World/Cameras/head_{i:03d}", "observed": True}
        for i in range(len(poses))
    ]

    if HAS_PXR:
        entry_name = "workcell.usdc"
        stage = Usd.Stage.CreateNew(str(out / entry_name))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        stage.GetDefaultPrim().SetCustomDataByKey("T_world_board", str(W.tolist()))
        _pxr_mesh(stage, "/World/Workcell/Table", table_world, FACES, [0.73, 0.72, 0.69])
        _pxr_mesh(stage, "/World/Colliders/Table", table_world, FACES, [0.73, 0.72, 0.69], True, True)
        board = _pxr_mesh(stage, "/World/Workcell/BoardA", board_world, [[0, 1, 2, 3]], [1.0, 1.0, 1.0])
        mat = UsdShade.Material.Define(stage, "/World/Looks/Board")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/Board/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        tex = UsdShade.Shader.Define(stage, "/World/Looks/Board/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./board_A.png"))
        uv = UsdShade.Shader.Define(stage, "/World/Looks/Board/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(board.GetPrim()).Bind(mat)
        UsdGeom.PrimvarsAPI(board).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        ).Set([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])

        for item in object_boxes:
            name, obj = item["name"], item["obj"]
            path = f"/World/Objects/{name}"
            if obj.get("asset"):
                asset = (root / obj["asset"]).resolve()
                packed = out / f"{name}.usdz"
                if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(asset)), str(packed)):
                    raise ValueError(f"Unable to package asset {asset.name}")
                asset_stage = Usd.Stage.Open(str(packed))
                prim = asset_stage.GetDefaultPrim()
                if not prim or UsdGeom.GetStageUpAxis(asset_stage) != "Z":
                    raise ValueError("Asset must have defaultPrim and Z up")
                bounds = (
                    UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
                    .ComputeWorldBound(prim)
                    .ComputeAlignedRange()
                )
                lo, hi = np.array(bounds.GetMin()), np.array(bounds.GetMax())
                if np.any(hi <= lo):
                    raise ValueError("Asset must have nonzero 3D bounds")
                A = np.eye(4)
                A[:3, :3] = item["R"] @ np.diag([1.0, -1.0, -1.0]) @ np.diag(item["d"] / (hi - lo))
                A[:3, 3] = item["base"] - A[:3, :3] @ np.r_[(lo[:2] + hi[:2]) / 2.0, lo[2]]
                visual = UsdGeom.Xform.Define(stage, path)
                stage.OverridePrim(path + "/Visual").GetReferences().AddReference("./" + packed.name)
                UsdGeom.Xformable(visual).MakeMatrixXform().Set(Gf.Matrix4d((W @ A).T.tolist()))
                _pxr_mesh(stage, f"/World/Colliders/{name}", item["points_world"], FACES, [0.7, 0.6, 0.2], True, True)
            else:
                _pxr_mesh(stage, path, item["points_world"], FACES, item["color"], True)

        for i, T in enumerate(poses):
            _pxr_camera(stage, camera_records[i]["prim_path"], T, K, size)
        stage.GetRootLayer().Save()
        reopened_stage = Usd.Stage.Open(str(out / entry_name))
    else:
        entry_name = "workcell.usda"
        reopened_stage = None
        if any(item["obj"].get("asset") for item in object_boxes):
            warnings.append("pxr not installed: external USD asset references skipped; proxy boxes written to workcell.usda")
        else:
            warnings.append("pxr not installed: wrote ASCII OpenUSD workcell.usda (install usd-core for binary .usdc)")
        _write_usda_fallback(out / entry_name, W, table_world, board_world, object_boxes, poses, K, size)

    reprojection = []
    for i, (frame, receipt, img) in enumerate(zip(frames, receipts, images)):
        if reopened_stage is not None:
            Tc = (
                np.asarray(
                    UsdGeom.Xformable(reopened_stage.GetPrimAtPath(camera_records[i]["prim_path"]))
                    .ComputeLocalToWorldTransform(0.0)
                ).T
                @ CV_GL
            )
        else:
            Tc = poses[i]
        Tcw = np.linalg.inv(Tc)
        projected = {}
        for j, (name, geom) in enumerate(geometry.items()):
            if reopened_stage is not None:
                path = {
                    "table_top": "/World/Workcell/Table",
                    "board_A": "/World/Workcell/BoardA",
                }.get(name, f"/World/Objects/{name}")
                prim = reopened_stage.GetPrimAtPath(path)
                if not prim.IsA(UsdGeom.Mesh):
                    prim = reopened_stage.GetPrimAtPath(f"/World/Colliders/{name}")
                pm = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)).T
                pw = apply_transform(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float), pm)
                if name == "table_top":
                    pw = pw[:4]
            else:
                pw = apply_transform(np.asarray(geom, float), W)
            if np.any(apply_transform(pw, Tcw)[:, 2] <= 0):
                warnings.append(f"head_{i:03d}/{name}: nonpositive depth; contour not drawn")
                continue
            uv = project_points(Tcw, pw, K, D)
            projected[name] = uv.tolist()
            hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
            color = [(0, 180, 255), (255, 80, 0), (0, 0, 230)][min(j, 2)]
            for a, b in zip(hull, np.roll(hull, -1, axis=0)):
                a = np.clip(a, -1e6, 1e6).astype(int)
                b = np.clip(b, -1e6, 1e6).astype(int)
                ok, a, b = cv2.clipLine((0, 0, size[0], size[1]), tuple(a), tuple(b))
                if ok:
                    cv2.line(img, a, b, color, 2, cv2.LINE_AA)

        p = apply_transform(receipt["corners_board_m"], W)
        predicted = project_points(Tcw, p, K, D)
        observed = np.asarray(receipt["detected_px"])
        errors = np.linalg.norm(predicted - observed, axis=1)
        for a, b in zip(predicted, observed):
            cv2.circle(img, tuple(np.rint(b).astype(int)), 3, (0, 220, 0), -1)
            cv2.line(img, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (0, 0, 255), 1)

        independent = {}
        for name, contour in frame.get("object_contours_px", {}).items():
            if name not in projected:
                raise ValueError(f"Annotation has unknown or nonprojectable object {name}")
            contour = np.asarray(contour, float)
            if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3 or not np.isfinite(contour).all():
                raise ValueError("Observed contour must be a finite Nx2 polygon")
            hull = cv2.convexHull(np.asarray(projected[name], np.float32)).reshape(-1, 2)
            independent[name] = contour_error(hull, contour)
            cv2.polylines(img, [np.rint(contour).astype(np.int32)], True, (220, 0, 220), 2)

        landmarks = []
        for mark in frame.get("landmarks", []):
            point = points(mark["point_board_m"], (3,))
            pixel = points(mark["pixel"], (2,))
            uv = project_points(Tcw, apply_transform([point], W), K, D)[0]
            landmarks.append(
                {
                    "name": mark["name"],
                    "predicted_px": uv.tolist(),
                    "observed_px": pixel.tolist(),
                    "error_px": float(np.linalg.norm(uv - pixel)),
                }
            )

        result = {
            "frame_id": receipt["frame_id"],
            "board_A_fit": {
                "count": len(errors),
                "rms_px": float(np.sqrt(np.mean(errors**2))),
                "max_px": float(errors.max()),
            },
            "projected_geometry_px": projected,
            "independent_contours": independent,
            "independent_landmarks": landmarks,
            "scope": "Board corners fit PnP; contours/landmarks are independent only when manually supplied.",
        }
        text = f"Board A PnP fit: {result['board_A_fit']['rms_px']:.3f}px; n={len(errors)}"
        cv2.putText(img, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(img, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 1)
        cv2.imwrite(str(out / f"overlay_{i:03d}.png"), img)
        reprojection.append(result)

    save_json(
        out / "calibration.json",
        {
            "T_world_board": W.tolist(),
            "board_frame": "x columns, y rows, +z into table",
            "world_frame": "board A origin; x board x, outward +Z; optional common leveling",
            "board_A_physical_height_m": 0,
            "board_A_visual_offset_m": -0.0001,
            "level_table": bool(cfg.get("level_table", False)),
            "table_nonplanarity_m": flatness,
            "usd_backend": "pxr" if HAS_PXR else "usda_fallback",
            "frames": receipts,
            "warnings": warnings,
        },
    )
    save_json(out / "geometry_board.json", geometry)
    save_json(out / "reprojection.json", {"frames": reprojection, "warnings": warnings})
    write_manifest(
        out,
        cfg["id"],
        "manual",
        entry_name,
        objects=objects,
        cameras=camera_records,
        inputs=input_records,
        support_surfaces=[
            {
                "name": "table_top",
                "prim_path": "/World/Workcell/Table",
                "height_m": float(apply_transform(top, W)[:, 2].mean()),
            }
        ],
        scale_evidence=cfg["scale_evidence"],
        notes="Deterministic RGB board-A head_pnp + measured geometry. D in calibration.json; USD camera is pinhole.",
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measurements", required=True, help="UTF-8 JSON/YAML; paths relative to this file")
    ap.add_argument("--out", required=True, help="New output directory, must not exist")
    ap.add_argument("--robot-package", default=None, help="Optional robot package overriding head intrinsics")
    args = ap.parse_args()
    print(build(args.measurements, args.out, robot_package=args.robot_package))


if __name__ == "__main__":
    main()
