"""Zero-hardware smoke tests for the open-source RoboRAS repository."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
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
        "piper.verify.eval_dynamics_only",
    ]
    optional_viz_modules = [
        "piper.verify.eval_dynamics_only",
    ]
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

    schema_dir = REPO_ROOT / "ras" / "core" / "schemas"
    for schema_id, fname in ras_validate.KINDS.items():
        path = schema_dir / fname
        assert path.is_file(), f"Missing schema file for {schema_id}: {path}"

    # Static AST local-import audit across all non-project_page Python files.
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
        REPO_ROOT / "dr_collect",
        REPO_ROOT / "dr_collect" / "mj_code",
        REPO_ROOT / "dr_collect" / "mj_code" / "reach_g5",
        pkg_dir / "code",
        pkg_dir / "code" / "v3_helpers",
        pkg_dir / "scene",
    ]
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
            tops: list[str] = []
            if isinstance(node, ast.Import):
                tops = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                tops = [node.module.split(".")[0]]
            for top in tops:
                if top in stdlib or top in third_party:
                    continue
                if not any((d / f"{top}.py").is_file() or (d / top).is_dir() for d in search_dirs):
                    missing.append(f"{rel}:{node.lineno} -> {top}")
    assert not missing, "Unresolved local imports:\n" + "\n".join(missing)
    return {
        "robots": list(names),
        "schemas": sorted(ras_validate.KINDS.values()),
        "python_files_import_audited": scanned,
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
        "dr_collect_backbone": test_dr_collect_backbone(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
