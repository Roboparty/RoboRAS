"""Zero-hardware smoke tests for the open-source RoboRAS repository."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PRIVATE_PATTERNS = [
    r"/home/ng1",
    r"/home/piper",
    r"/data/huangzengxiang",
    r"/data/wqz",
    r"/data/hanziqi",
    r"/data/yanqimai",
    r"/data1/yanqimai",
    r"/data2/yanqimai",
    r"/data/luohy",
    r"/data/tutu_",
    r"/opt/intact_piper",
    r"/opt/recal-paper-map",
    r"/mnt/nas-h",
    r"1207qimai",
    r"1210qimai",
    r"1209qimai",
    r"1208qimai",
    r"yanqimai",
    r"hayfung_r6_dr",
    r"0001-hayfung",
    r"1123RoboParty",
    r"InSpatio",
    r"NAS-H",
    r"\b5090-[0-9]+\b",
    r"\b4090-[0-9]+\b",
    r"10\.43\.",
    r"116\.169\.",
    r"119\.6\.",
    r"223\.167\.",
    r"110\.188\.",
    r"111\.0\.22\.",
    r"61\.49\.",
    r"112\.65\.",
    r"/tmp/s2rfold",
    r"/tmp/roboras-mapcal",
    r"/tmp/roboras-1204",
    r"214523023652",
    r"401323026486",
    r"401323028203",
    r"002D002C5246571120393733",
    r"001A00325631511920313857",
]
PRIVATE_RE = re.compile("|".join(PRIVATE_PATTERNS))

TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".ini", ".urdf"}


def test_python_syntax() -> int:
    py_files = sorted(
        p for p in REPO_ROOT.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    assert py_files, "No Python files found"
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
    return len(py_files)


def test_imports() -> list[str]:
    modules = [
        "core.manifold_core",
        "core.pnp_planar",
        "core.ftvis",
        "core.nh",
        "core.s2lib",
        "dr_collect.c2_dr",
        "dr_collect.mj_code.saep_dr",
        "scene.build_workcell",
        "scene.scene_package",
        "daily_check.finger_check",
        "daily_check.refine_boardless",
        "daily_check.daily_check",
        "daily_check.calib_cov",
        "ras.core.validate",
        "ras.robots.registry",
        "piper.calib.fast_layered_solve",
        "piper.calib.fast_calib.optimize_plan_tsp",
        "piper.calib.build_nominal_baseline",
        "piper.export_saep_dr_config",
        "piper.verify.eval_dynamics_only",
    ]
    optional_viz_modules: list[str] = []
    loaded: list[str] = []
    skipped_optional: list[str] = []
    for name in modules:
        if name in optional_viz_modules:
            if importlib.util.find_spec("matplotlib") is None:
                skipped_optional.append(name)
                continue
        importlib.import_module(name)
        loaded.append(name)
    return loaded, skipped_optional


def test_no_private_paths() -> int:
    hits: list[str] = []
    scanned = 0
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if rel.parts[0] in {".git", "project_page", "__pycache__"} or "__pycache__" in rel.parts:
            continue
        if rel == Path("tests/test_opensource_smoke.py"):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if PRIVATE_RE.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert not hits, "Private paths/IPs found:\n" + "\n".join(hits)
    return scanned


def test_scene_smoke() -> dict:
    smoke_script = REPO_ROOT / "scene" / "examples" / "smoke_test.py"
    with tempfile.TemporaryDirectory(prefix="roboras_scene_smoke_") as tmpdir:
        proc = subprocess.run(
            [sys.executable, str(smoke_script), "--out", tmpdir],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        out = Path(tmpdir) / "workcell"
        overlay = out / "overlay_000.png"
        assert overlay.is_file() and overlay.stat().st_size > 0, "overlay_000.png missing or empty"

        manifest_path = out / "manifest.json"
        assert manifest_path.is_file(), "manifest.json missing"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        usd_entry = out / manifest["entry"]
        assert usd_entry.is_file() and usd_entry.stat().st_size > 0, f"USD entry missing: {usd_entry}"

        reproj = json.loads((out / "reprojection.json").read_text(encoding="utf-8"))
        rms_px = float(reproj["frames"][0]["board_A_fit"]["rms_px"])
        assert rms_px < 0.5, f"Expected rms_px < 0.5, got {rms_px}"

        # Validate SHA-256 hashes recorded in manifest.json
        checked_hashes = 0
        for meta in manifest["files"]:
            target = out / meta["path"]
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual == meta["sha256"], f"SHA-256 mismatch for {target}"
            checked_hashes += 1
        assert checked_hashes > 0, "No SHA-256 hashes verified in manifest.json"

        return {
            "rms_px": round(rms_px, 4),
            "usd_file": usd_entry.name,
            "usd_bytes": usd_entry.stat().st_size,
            "overlay_bytes": overlay.stat().st_size,
            "hashes_verified": checked_hashes,
        }


def test_saep_projection() -> dict:
    from core.manifold_core import s2r_orthogonal_equivalent_projection

    rng = np.random.default_rng(0)
    n_ws, d_task, p, q = 5, 6, 20, 6
    G_full_list = [rng.normal(size=(d_task, p)) for _ in range(n_ws)]
    G_eff_list = [G[:, :q] for G in G_full_list]
    theta_hat = rng.normal(scale=0.05, size=p)
    U = rng.normal(size=(p, q))
    V_full = U @ U.T + 0.1 * np.eye(p)

    res = s2r_orthogonal_equivalent_projection(G_full_list, G_eff_list, theta_hat, V_full)
    theta_eff = np.asarray(res["theta_eff_hat"])
    cov = np.asarray(res["Sigma_eff"])
    assert theta_eff.shape == (q,), f"Unexpected theta_eff_hat shape: {theta_eff.shape}"
    assert cov.shape == (q, q), f"Unexpected Sigma_eff shape: {cov.shape}"
    eigs = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    assert np.all(eigs >= -1e-9), f"Covariance not PSD: min eig = {eigs.min()}"
    assert res["orthogonality_fro_err"] < 1e-6, f"Orthogonality error too large: {res['orthogonality_fro_err']}"
    return {
        "theta_shape": list(theta_eff.shape),
        "cov_shape": list(cov.shape),
        "min_eig": float(eigs.min()),
        "ortho_err": float(res["orthogonality_fro_err"]),
        "variance_explained_ratio": round(float(res["variance_explained_ratio"]), 4),
    }


def test_markdown_links() -> int:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    checked = 0
    broken: list[str] = []
    for md in sorted(REPO_ROOT.rglob("*.md")):
        rel = md.relative_to(REPO_ROOT)
        if rel.parts[0] in {".git", "project_page"}:
            continue
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8", errors="ignore"), flags=re.S)
        for m in link_re.finditer(text):
            url = m.group(1).strip()
            if url.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_rel = url.split("#")[0]
            if not target_rel:
                continue
            checked += 1
            if not (md.parent / target_rel).resolve().exists():
                broken.append(f"{rel} -> {url}")
    assert not broken, "Broken markdown links found:\n" + "\n".join(broken)
    return checked


def test_dr_collect_backbone() -> dict:
    test_dir = REPO_ROOT / "dr_collect" / "mj_code" / "tests"
    assert test_dir.is_dir(), f"Missing dr_collect tests directory: {test_dir}"
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(test_dir), "-p", "test_*.py"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert proc.returncode == 0, f"dr_collect unit tests failed:\n{proc.stdout}\n{proc.stderr}"
    summary_line = next(
        (line.strip() for line in reversed(proc.stderr.splitlines()) if line.startswith("Ran ")),
        "",
    )
    status_line = next(
        (line.strip() for line in reversed(proc.stderr.splitlines()) if line.strip().startswith("OK")),
        "",
    )
    return {"summary": summary_line, "status": status_line}


def test_repo_contracts() -> dict:
    from ras.core import validate as ras_validate
    from ras.robots import registry as ras_registry

    names = ras_registry.robot_names()
    assert names == ("piper", "rpw"), f"Unexpected registered robots: {names}"
    specs = [ras_registry.get_robot(n).spec() for n in names]
    assert len(specs) == 2

    # Verify every dynamic registry entrypoint resolves to real bundled code.
    resolved_entrypoints: list[str] = []
    for name in names:
        reg = ras_registry.get_robot(name)
        if reg.driver is not None:
            mod_name, attr = reg.driver.split(":", 1)
            mod = importlib.import_module(mod_name)
            assert hasattr(mod, attr), f"Missing driver attribute {reg.driver}"
            resolved_entrypoints.append(reg.driver)
        if reg.runtime is not None:
            importlib.import_module(reg.runtime)
            resolved_entrypoints.append(reg.runtime)
    for fam_name, fam in ras_registry.MODEL_FAMILIES.items():
        for field in (
            "solve_entrypoint",
            "geometry_entrypoint",
            "build_entrypoint",
            "evaluation_entrypoint",
            "preparation_options_entrypoint",
        ):
            target = getattr(fam, field)
            if target is None:
                continue
            mod_name, attr = target.split(":", 1)
            mod = importlib.import_module(mod_name)
            assert hasattr(mod, attr), f"Missing ModelFamily({fam_name}).{field}: {target}"
            resolved_entrypoints.append(target)

    schema_dir = REPO_ROOT / "ras" / "core" / "schemas"
    for schema_id, fname in ras_validate.KINDS.items():
        path = schema_dir / fname
        assert path.is_file(), f"Missing schema file for {schema_id}: {path}"

    # Full dotted + relative AST import resolution across all non-project_page Python files.
    stdlib = set(sys.stdlib_module_names)
    third_party = {
        "numpy", "scipy", "cv2", "yaml", "jsonschema", "referencing",
        "pxr", "omni", "isaacsim", "carb", "mujoco", "trimesh", "coacd",
        "h5py", "matplotlib", "pyrealsense2", "can", "piper_sdk",
        "PIL", "torch", "pytest", "reportlab", "av", "usd", "imageio_ffmpeg",
    }
    pkg_dir = REPO_ROOT / "dr_collect" / "packages" / "rp121-calib1204" / "fast" / "package"
    common_dirs = [
        REPO_ROOT,
        REPO_ROOT / "core",
        REPO_ROOT / "rpw1",
        REPO_ROOT / "rp1",
        REPO_ROOT / "daily_check",
        REPO_ROOT / "piper" / "calib",
        REPO_ROOT / "piper" / "calib" / "fast_calib",
        REPO_ROOT / "piper" / "verify",
        REPO_ROOT / "dr_collect",
        REPO_ROOT / "dr_collect" / "mj_code",
        REPO_ROOT / "dr_collect" / "mj_code" / "reach_g5",
        pkg_dir / "code",
        pkg_dir / "code" / "v3_helpers",
        pkg_dir / "scene",
    ]

    def _resolve_mod(parts: list[str], bases: list[Path]) -> Path | None:
        for base in bases:
            cur = base
            ok = True
            for i, part in enumerate(parts):
                last = i == len(parts) - 1
                if (cur / part).is_dir():
                    cur = cur / part
                elif last and (cur / f"{part}.py").is_file():
                    cur = cur / f"{part}.py"
                else:
                    ok = False
                    break
            if ok:
                return cur
        return None

    missing: list[str] = []
    scanned = 0
    for py_path in sorted(REPO_ROOT.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT)
        if rel.parts[0] in {".git", "project_page"} or "__pycache__" in rel.parts:
            continue
        scanned += 1
        search_dirs = [py_path.parent, *common_dirs]
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] in stdlib or parts[0] in third_party:
                        continue
                    if _resolve_mod(parts, search_dirs) is None:
                        missing.append(f"{rel}:{node.lineno} -> import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    anchor = py_path.parent
                    for _ in range(node.level - 1):
                        anchor = anchor.parent
                    mod_parts = node.module.split(".") if node.module else []
                    target = _resolve_mod(mod_parts, [anchor]) if mod_parts else anchor
                    if target is None:
                        missing.append(f"{rel}:{node.lineno} -> from {'.' * node.level}{node.module or ''}")
                    elif target.is_dir():
                        init_py = target / "__init__.py"
                        init_txt = init_py.read_text(encoding="utf-8") if init_py.is_file() else ""
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            if not (
                                (target / f"{alias.name}.py").is_file()
                                or (target / alias.name).is_dir()
                                or alias.name in init_txt
                            ):
                                missing.append(
                                    f"{rel}:{node.lineno} -> from {'.' * node.level}{node.module or ''} import {alias.name}"
                                )
                else:
                    if not node.module:
                        continue
                    parts = node.module.split(".")
                    if parts[0] in stdlib or parts[0] in third_party:
                        continue
                    target = _resolve_mod(parts, search_dirs)
                    if target is None:
                        missing.append(f"{rel}:{node.lineno} -> from {node.module}")
                    elif target.is_dir():
                        init_py = target / "__init__.py"
                        init_txt = init_py.read_text(encoding="utf-8") if init_py.is_file() else ""
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            if not (
                                (target / f"{alias.name}.py").is_file()
                                or (target / alias.name).is_dir()
                                or alias.name in init_txt
                            ):
                                missing.append(f"{rel}:{node.lineno} -> from {node.module} import {alias.name}")
    assert not missing, "Unresolved local/relative imports:\n" + "\n".join(missing)
    return {
        "robots": list(names),
        "schemas": sorted(ras_validate.KINDS.values()),
        "entrypoints_resolved": len(resolved_entrypoints),
        "python_files_import_audited": scanned,
    }


def _synthesize_dual_board_image(width: int, height: int, K: np.ndarray, T_head_A: np.ndarray, T_head_B: np.ndarray):
    import cv2
    from ras.align.robot.targets import make_board, resolve_spec

    spec = resolve_spec(None)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def warp_board(name: str, T_cam_board: np.ndarray) -> None:
        b = spec["boards"][name]
        bw_m = b["cols"] * b["square_mm"] / 1000.0
        bh_m = b["rows"] * b["square_mm"] / 1000.0
        tex_w, tex_h = 800, max(1, round(800 * bh_m / bw_m))
        gray = make_board(name, spec).generateImage((tex_w, tex_h), marginSize=0, borderBits=1)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Add white quiet margin around the board pattern for crisp marker detection.
        pad = 24
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        sx = bw_m / tex_w
        sy = bh_m / tex_h
        world_quad = np.array(
            [
                [-pad * sx, -pad * sy, 0.0],
                [(tex_w + pad) * sx, -pad * sy, 0.0],
                [(tex_w + pad) * sx, (tex_h + pad) * sy, 0.0],
                [-pad * sx, (tex_h + pad) * sy, 0.0],
            ],
            dtype=np.float64,
        )
        rvec, _ = cv2.Rodrigues(T_cam_board[:3, :3])
        tvec = T_cam_board[:3, 3]
        dst, _ = cv2.projectPoints(world_quad, rvec, tvec, K, np.zeros(5))
        src = np.array([[0, 0], [bgr.shape[1] - 1, 0], [bgr.shape[1] - 1, bgr.shape[0] - 1], [0, bgr.shape[0] - 1]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(bgr, H, (width, height), borderValue=(255, 255, 255))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(dst.reshape(4, 2)).astype(np.int32), 255)
        canvas[mask > 0] = warped[mask > 0]

    warp_board("A", T_head_A)
    warp_board("B", T_head_B)
    return canvas


def test_cli_help() -> list[str]:
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    commands = [
        [sys.executable, str(REPO_ROOT / "piper/calib/plan_finger_markers.py"), "--help"],
        [sys.executable, str(REPO_ROOT / "scene/capture_head_workcell.py"), "--help"],
        [sys.executable, str(REPO_ROOT / "piper/calib/capture_finger_markers.py"), "--help"],
        [sys.executable, str(REPO_ROOT / "daily_check/capture_boardless_refine.py"), "--help"],
        [sys.executable, str(REPO_ROOT / "piper/calib/read_feedback.py"), "--help"],
        [sys.executable, str(REPO_ROOT / "optional/robotdlss/record_scene_refs.py"), "--help"],
        [sys.executable, "-m", "ras", "robot", "workcell-survey", "--help"],
        [sys.executable, "-m", "ras", "robot", "auto-plan", "--help"],
        [sys.executable, "-m", "ras", "robot", "calibrate", "--help"],
        [sys.executable, "-m", "ras", "robot", "prepare-layered", "--help"],
    ]
    checked: list[str] = []
    for cmd in commands:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=clean_env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"--help failed for {cmd}:\n{proc.stdout}\n{proc.stderr}"
        checked.append(" ".join(cmd[1:-1]))
    return checked


def test_end_to_end_bridges() -> dict:
    import cv2
    import shutil
    from scipy.spatial.transform import Rotation
    from ras.robots.piper.calibration.error_options import options as error_options
    from ras.robots.piper.calibration.geometry import Geometry, layout

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory(prefix="roboras_e2e_bridges_") as tmp:
        tmp_path = Path(tmp)
        # 1. Synthetic dual-board image -> workcell-survey -> build_nominal_baseline.py -> Geometry
        width, height = 1280, 720
        K = np.array([[910.0, 0.0, 640.0], [0.0, 910.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
        # Camera above midpoint looking cleanly at Board A and 35-deg inclined Board B (z_head < 0 in Board-A frame).
        T_wb = np.eye(4)
        T_wb[:3, :3] = Rotation.from_euler("y", np.deg2rad(-35.0)).as_matrix()
        T_wb[:3, 3] = np.array([0.36, 0.0, -0.02], dtype=float)
        eye = np.array([0.28, 0.20, -0.78], dtype=float)
        target = np.array([0.28, 0.09, -0.03], dtype=float)
        z_cam = target - eye
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.array([1.0, 0.0, 0.0])
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)
        x_cam = np.cross(y_cam, z_cam)
        T_wh = np.eye(4)
        T_wh[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
        T_wh[:3, 3] = eye
        T_ha = np.linalg.inv(T_wh)
        T_hb = np.linalg.inv(T_wh) @ T_wb

        img = _synthesize_dual_board_image(width, height, K, T_ha, T_hb)
        img_path = tmp_path / "head_0.png"
        assert cv2.imwrite(str(img_path), img)

        cams_cfg = json.loads((REPO_ROOT / "piper/calib/templates/cameras.template.json").read_text(encoding="utf-8"))
        base_guess = json.loads((REPO_ROOT / "piper/calib/templates/base_guess.template.json").read_text(encoding="utf-8"))
        cams_path = tmp_path / "cameras.json"
        bg_path = tmp_path / "base_guess.json"
        wc_path = tmp_path / "workcell.json"
        nb_path = tmp_path / "nominal-baseline.json"
        cams_path.write_text(json.dumps(cams_cfg), encoding="utf-8")
        bg_path.write_text(json.dumps(base_guess), encoding="utf-8")

        subprocess.run(
            [
                sys.executable, "-m", "ras", "robot", "workcell-survey",
                "--images", str(img_path),
                "--cameras", str(cams_path),
                "--base-guess", str(bg_path),
                "--out", str(wc_path),
            ],
            cwd=str(REPO_ROOT),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        wc = json.loads(wc_path.read_text(encoding="utf-8"))
        assert wc["accepted"] is True, f"workcell-survey failed: {wc}"

        subprocess.run(
            [sys.executable, str(REPO_ROOT / "piper/calib/build_nominal_baseline.py"), "--workcell", str(wc_path), "--out", str(nb_path)],
            cwd=str(tmp_path),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for side in ("left", "right"):
            Geometry(nb["baseline"], nb["boards"], side)

        # 2. Synthetic head_pnp calibration via `python3 -m ras robot calibrate --mode head_pnp`
        pts = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.15, 0.0], [0.0, 0.15, 0.0], [0.1, 0.075, 0.0]], dtype=float)
        rvec, _ = cv2.Rodrigues(T_ha[:3, :3])
        uv, _ = cv2.projectPoints(pts, rvec, T_ha[:3, 3], K, np.zeros(5))
        hpnp_in = tmp_path / "head_pnp_in.json"
        hpnp_out = tmp_path / "head.json"
        hpnp_in.write_text(
            json.dumps(
                {
                    "mode": "head_pnp",
                    "points_world_m": pts.tolist(),
                    "image_points_px": uv.reshape(-1, 2).tolist(),
                    "K": K.tolist(),
                    "D": [0.0] * 5,
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-m", "ras", "robot", "calibrate", "--mode", "head_pnp", "--input", str(hpnp_in), "--output", str(hpnp_out)],
            cwd=str(REPO_ROOT),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        head_doc = json.loads(hpnp_out.read_text(encoding="utf-8"))
        head_rms = float(head_doc["solver_result"]["rms_px"])
        assert head_rms < 1e-3, f"Expected head_pnp rms_px < 1e-3, got {head_rms}"

        # 3. Export SAEP DR config from synthetic 73-param cov_{left,right}.npz -> saep_dr.sample & c2_dr.record
        pkg_dir = REPO_ROOT / "dr_collect" / "packages" / "rp121-calib1204" / "fast" / "package"
        rm_path = pkg_dir / "scene" / "calibration" / "runtime_model.json"
        lay_map, _, _ = layout("M5G", "strong")
        names = []
        for k, sl in sorted(lay_map.items(), key=lambda kv: kv[1].start):
            names.extend([f"{k}[{i}]" for i in range(sl.stop - sl.start)])
        for k, cnt in (("backlash", 6), ("session:r1", 6), ("session:r2", 6), ("board:B1", 6), ("board:B2", 6), ("intrinsics", 7)):
            names.extend([f"{k}[{i}]" for i in range(cnt)])
        assert len(names) == 73
        cov_dir = tmp_path / "cov"
        cov_dir.mkdir()
        rng = np.random.default_rng(7)
        for side in ("left", "right"):
            A = rng.normal(scale=1e-3, size=(73, 73))
            V = A @ A.T + 1e-6 * np.eye(73)
            Ai = 0.05 * V
            Sb = 1e-5 * np.eye(6)
            np.savez(
                cov_dir / f"cov_{side}.npz",
                names=np.asarray(names),
                x_map=np.zeros(73),
                V_actual=V,
                V_laplace=Ai,
                prior_sigma=np.full(73, 0.05),
                Sigma_b=Sb,
            )
        dr_out = tmp_path / "dr_main5_config.json"
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "piper/export_saep_dr_config.py"),
                "--cov-dir", str(cov_dir),
                "--runtime-model", str(rm_path),
                "--n-cfg", "12",
                "--out", str(dr_out),
            ],
            cwd=str(tmp_path),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        from dr_collect import c2_dr
        from dr_collect.mj_code import saep_dr

        saep_rec = saep_dr.sample(11, group="G5", gamma=1.0, config_path=dr_out)
        assert saep_rec["calib_group"] == "G5"
        prev_cfg = os.environ.get("R6_CALIB_DR_CONFIG")
        try:
            os.environ["R6_CALIB_DR_CONFIG"] = str(dr_out)
            c2_rec = c2_dr.record(11, "G5", gamma=1.0)
            assert c2_rec["c2_dr"]["mode"] == "G5"
        finally:
            if prev_cfg is None:
                os.environ.pop("R6_CALIB_DR_CONFIG", None)
            else:
                os.environ["R6_CALIB_DR_CONFIG"] = prev_cfg

        # 4. Closed-loop dynamics sim against open-source package layout (`scene/control.json` + `scene/calibration/*`)
        from piper.verify.eval_dynamics_only import run_closed_loop_sim

        t_grid = np.arange(0.0, 0.1, 0.005)
        sim = run_closed_loop_sim(
            t_grid,
            [(0.0, np.zeros(6))],
            [(0.0, np.zeros(6))],
            [(0.0, 0.04)],
            [(0.0, 0.04)],
            np.zeros(6),
            np.zeros(6),
            40.0,
            40.0,
            pkg_dir,
        )
        assert sim["q_AB_left"].shape == (len(t_grid), 6)
        assert sim["g_C_right_mm"].shape == (len(t_grid),)

        # 5. Validate paper_error_model.json (`intrinsics=True`) + real synthetic solve_dir pipeline:
        #    fast_layered_solve.py --preset top4 -> calib_cov.py cov -> export_saep_dr_config.py
        #    -> piper/s2r_fold_piper.py left -> gen_piper.py -> piper_sim_methods.py left ours
        paper_em = json.loads((REPO_ROOT / "piper/calib/templates/paper_error_model.json").read_text(encoding="utf-8"))
        paper_em_cfg = error_options(paper_em)
        assert paper_em_cfg["intrinsics"] is True

        # Build a well-conditioned synthetic dual-arm task.json from nominal baseline.
        solve_dir = tmp_path / "solve"
        solve_dir.mkdir()
        baseline_syn = json.loads(json.dumps(nb["baseline"]))
        # Place boards and wrist mounts symmetrically so every sampled pose views both boards cleanly.
        T_board_A = np.eye(4)
        T_board_A[:3, 3] = np.array([0.32, 0.0, 0.0])
        T_board_B = np.eye(4)
        T_board_B[:3, :3] = Rotation.from_euler("y", np.deg2rad(-25.0)).as_matrix()
        T_board_B[:3, 3] = np.array([0.38, 0.08, -0.04])
        boards_syn = {"A": T_board_A.tolist(), "B": T_board_B.tolist()}
        # Compute nominal link6 poses at a neutral pose and aim wrist mounts toward midpoint of A & B.
        mid_ab = 0.5 * (T_board_A[:3, 3] + T_board_B[:3, 3])
        q_mid = np.array([0.0, 0.6, -0.5, 0.0, 0.2, 0.0], dtype=float)
        for side in ("left", "right"):
            g0 = Geometry(baseline_syn, boards_syn, side)
            _, links0, _ = g0.predict([q_mid], {"model": "M1", "level": "medium", "x": [0.0] * 6, "gravity_center": [0.0] * 3})
            T_l6 = links0[0, -1]
            cam_pos = np.array([0.12, -0.22 if side == "left" else 0.22, -0.45], dtype=float)
            zc = mid_ab - cam_pos
            zc /= np.linalg.norm(zc)
            xc = np.cross(np.array([0.0, 0.0, 1.0]), zc)
            if np.linalg.norm(xc) < 1e-6:
                xc = np.array([1.0, 0.0, 0.0])
            xc /= np.linalg.norm(xc)
            yc = np.cross(zc, xc)
            T_wc = np.eye(4)
            T_wc[:3, :3] = np.column_stack([xc, yc, zc])
            T_wc[:3, 3] = cam_pos
            baseline_syn["arms"][side]["mount"] = (np.linalg.inv(T_l6) @ T_wc).tolist()

        # 4x3 planar board grid (12 corners per board view, positive depth guaranteed).
        obj_pts = np.array([[0.04 * ix, 0.04 * iy, 0.0] for iy in range(3) for ix in range(4)], dtype=float)
        K_w = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
        D_w = np.array([0.01, -0.02, 0.0, 0.0, 0.0], dtype=float)
        rng_s = np.random.default_rng(123)
        q_offsets = [
            np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
            np.array([0.08, 0.05, -0.04, 0.05, -0.04, 0.06]),
            np.array([-0.08, 0.04, -0.03, -0.05, 0.04, -0.06]),
            np.array([0.05, -0.05, 0.05, 0.04, 0.05, -0.04]),
            np.array([-0.05, -0.04, 0.04, -0.04, -0.05, 0.05]),
            np.array([0.10, -0.03, 0.02, -0.03, 0.06, 0.03]),
            np.array([-0.06, 0.06, -0.05, 0.06, -0.03, -0.05]),
            np.array([0.04, 0.03, -0.06, -0.06, 0.02, 0.07]),
        ]
        wrist_train, wrist_hold = [], []
        for side in ("left", "right"):
            gs = Geometry(baseline_syn, boards_syn, side)
            for idx, dq in enumerate(q_offsets):
                q = q_mid + dq
                cams, _, _ = gs.predict([q], {"model": "M1", "level": "medium", "x": [0.0] * 6, "gravity_center": [0.0] * 3})
                cam = cams[0]
                is_hold = idx >= 6
                grp = f"{side}_p{idx:02d}"
                ses_list = ("h1",) if is_hold else ("r1", "r2")
                for ses in ses_list:
                    cam_ses = "r1" if is_hold else ses
                    for bname, Tb_raw in (("A", T_board_A), ("B", T_board_B)):
                        T_cb = np.linalg.inv(cam) @ Tb_raw
                        pts_c = obj_pts @ T_cb[:3, :3].T + T_cb[:3, 3]
                        assert np.all(pts_c[:, 2] > 0.1), f"Bad synthetic depth for {side}/{idx}/{bname}: {pts_c[:, 2]}"
                        rvec_s, _ = cv2.Rodrigues(T_cb[:3, :3])
                        uv_s, _ = cv2.projectPoints(obj_pts, rvec_s, T_cb[:3, 3], K_w, D_w)
                        uv_s = uv_s.reshape(-1, 2) + rng_s.normal(0.0, 0.25, (len(obj_pts), 2))
                        row = {
                            "key": f"{side}/{ses}/{grp}/{bname}",
                            "role": side,
                            "session": ses,
                            "camera_session": cam_ses,
                            "case_group": grp,
                            "board": bname,
                            "moving": True,
                            "raw_q_rad": q.tolist(),
                            "requested_q_rad": q.tolist(),
                            "motion_direction": [1.0 if (idx % 2 == 0) else -1.0] * 6,
                            "object_board": obj_pts.tolist(),
                            "image_points": uv_s.tolist(),
                            "K": K_w.tolist(),
                            "D": D_w.tolist(),
                            "resolution": [640, 480],
                        }
                        if is_hold:
                            wrist_hold.append(row)
                        else:
                            wrist_train.append(row)

        task_doc = {
            "mode": "layered",
            "baseline": baseline_syn,
            "boards": boards_syn,
            "wrist": wrist_train,
            "markers": [],
            "holdout": {"wrist": wrist_hold, "markers": []},
            "layered_error_model": paper_em,
            "folds": 2,
            "max_nfev": 60,
        }
        task_path = solve_dir / "task.json"
        cal_path = solve_dir / "calibration.json"
        task_path.write_text(json.dumps(task_doc), encoding="utf-8")

        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "piper/calib/fast_layered_solve.py"),
                "--input", str(task_path),
                "--output", str(cal_path),
                "--preset", "top4",
                "--workers", "2",
            ],
            cwd=str(REPO_ROOT),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        cov_solve_dir = tmp_path / "cov_from_solve"
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "daily_check/calib_cov.py"),
                "cov", "--solve", str(solve_dir), "--out", str(cov_solve_dir),
            ],
            cwd=str(REPO_ROOT),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        dr_from_solve = tmp_path / "dr_from_solve.json"
        subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "piper/export_saep_dr_config.py"),
                "--cov-dir", str(cov_solve_dir),
                "--solve-dir", str(solve_dir),
                "--n-cfg", "8",
                "--out", str(dr_from_solve),
            ],
            cwd=str(REPO_ROOT),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        piper_out = tmp_path / "piper_out"
        fold_env = dict(clean_env, ROBORAS_DATA_DIR=str(solve_dir), ROBORAS_PIPER_OUT_DIR=str(piper_out))
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "piper/s2r_fold_piper.py"), "left"],
            cwd=str(REPO_ROOT),
            env=fold_env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert (piper_out / "s2r_fold_piper_left.json").is_file()

        sim_solve_dir = tmp_path / "solve_sim"
        shutil.copytree(solve_dir, sim_solve_dir)
        sim_env = dict(clean_env, ROBORAS_DATA_DIR=str(sim_solve_dir), ROBORAS_PIPER_OUT_DIR=str(piper_out))
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "piper/simbench/gen_piper.py")],
            cwd=str(REPO_ROOT),
            env=sim_env,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "piper/simbench/piper_sim_methods.py"), "left", "ours"],
            cwd=str(REPO_ROOT),
            env=sim_env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert (sim_solve_dir / "truth.json").is_file()

        return {
            "workcell_survey_accepted": True,
            "head_pnp_rms_px": round(head_rms, 6),
            "exported_dr_groups": sorted(json.loads(dr_out.read_text(encoding="utf-8"))["groups"].keys()),
            "solve_to_cov_dr_groups": sorted(json.loads(dr_from_solve.read_text(encoding="utf-8"))["groups"].keys()),
            "s2r_fold_piper_left": True,
            "simbench_ours": True,
            "eval_dynamics_steps": int(len(t_grid)),
        }


def main() -> None:
    loaded, skipped_optional = test_imports()
    report = {
        "python_files_parsed": test_python_syntax(),
        "modules_imported": len(loaded),
        "modules_skipped_optional_viz": skipped_optional,
        "text_files_scanned": test_no_private_paths(),
        "markdown_links_checked": test_markdown_links(),
        "scene_smoke": test_scene_smoke(),
        "saep_projection": test_saep_projection(),
        "repo_contracts": test_repo_contracts(),
        "cli_help_checked": len(test_cli_help()),
        "end_to_end_bridges": test_end_to_end_bridges(),
        "dr_collect_backbone": test_dr_collect_backbone(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
