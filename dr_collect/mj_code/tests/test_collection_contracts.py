"""Contract tests for release-manifest integrity, audit CLI, and live USD intrinsics."""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import symtable
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

DR_ROOT = Path(__file__).resolve().parents[2]
MJ_CODE = DR_ROOT / "mj_code"
PKG_DIR = DR_ROOT / "packages" / "rp121-calib1204" / "fast" / "package"
if str(MJ_CODE) not in sys.path:
    sys.path.insert(0, str(MJ_CODE))


def _import_sim2real_cal():
    try:
        import sim2real_visual_cal as svc
        return svc
    except ImportError:
        fake_pxr = types.ModuleType("pxr")
        for attr in ("Gf", "Sdf", "Usd", "UsdGeom", "UsdShade"):
            setattr(fake_pxr, attr, types.SimpleNamespace())
        with patch.dict(sys.modules, {"pxr": fake_pxr}):
            import sim2real_visual_cal as svc
            return svc


class _FakeAttr:
    def __init__(self, val):
        self._val = val

    def IsValid(self):
        return self._val is not None

    def Get(self):
        return self._val


class _FakePrim:
    def __init__(self, attrs: dict, valid: bool = True):
        self._attrs = attrs
        self._valid = valid

    def IsValid(self):
        return self._valid

    def GetAttribute(self, name: str):
        return _FakeAttr(self._attrs.get(name))


class _FakeStage:
    def __init__(self, prims: dict):
        self._prims = prims

    def GetPrimAtPath(self, path: str):
        return self._prims.get(path, _FakePrim({}, valid=False))


class CollectionContractTests(unittest.TestCase):
    def test_release_manifest_matches_present_files(self):
        manifest = json.loads((PKG_DIR / "release-manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(manifest["files"]), 0)
        checked = 0
        mismatches = []
        for rel, info in manifest["files"].items():
            fp = PKG_DIR / rel
            if not fp.is_file():
                continue
            want = info["sha256"] if isinstance(info, dict) else info
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            if got != want:
                mismatches.append((rel, want, got))
            checked += 1
        untracked = []
        for fp in sorted(PKG_DIR.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts or fp.name == "release-manifest.json":
                continue
            rel = fp.relative_to(PKG_DIR).as_posix()
            if rel not in manifest["files"]:
                untracked.append(rel)
        self.assertGreater(checked, 20)
        self.assertEqual(mismatches, [], f"Manifest hash mismatches: {mismatches}")
        self.assertEqual(untracked, [], f"Files present under PKG_DIR missing from manifest: {untracked}")

    def test_live_usd_wrist_intrinsics_readback(self):
        svc = _import_sim2real_cal()
        src = (MJ_CODE / "render_isaac_r6_61.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_calibrated_camera_intrinsics")
        cameras = {
            "head_camera": "/World/Visual/cam_high/cam_high",
            "left_camera": "/World/Robots/left/link6/cam_left_wrist/cam_left_wrist",
            "right_camera": "/World/Robots/right/link6/cam_right_wrist/cam_right_wrist",
        }
        ns = {"np": np, "os": os, "CAMERAS": cameras, "_resolve_mode": svc._resolve_mode}
        lcfg = svc._load_profile()["wrist_camera_intrinsics"]["left"]
        scale_factor = 1.005
        stage = _FakeStage({
            cameras["left_camera"]: _FakePrim({
                "ras:sim2realWristIntrinsicsApplied": True,
                "omni:lensdistortion:opencvPinhole:fx": lcfg["fx"] * scale_factor,
                "omni:lensdistortion:opencvPinhole:fy": lcfg["fy"] * scale_factor,
                "omni:lensdistortion:opencvPinhole:cx": lcfg["cx"],
                "omni:lensdistortion:opencvPinhole:cy": lcfg["cy"],
                "omni:lensdistortion:opencvPinhole:imageSize": [640, 360],
                "omni:lensdistortion:opencvPinhole:k1": lcfg["coeffs"][0],
                "omni:lensdistortion:opencvPinhole:k2": lcfg["coeffs"][1],
                "omni:lensdistortion:opencvPinhole:p1": lcfg["coeffs"][2],
                "omni:lensdistortion:opencvPinhole:p2": lcfg["coeffs"][3],
                "omni:lensdistortion:opencvPinhole:k3": lcfg["coeffs"][4],
            })
        })
        with patch.dict(sys.modules, {"sim2real_visual_cal": svc}):
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "<ast>", "exec"), ns)
            fn_obj = ns["_calibrated_camera_intrinsics"]
            scale = np.diag([0.5, 2.0 / 3.0, 1.0])
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched", "RP_VISUAL_CAL_CAM": "on"}):
                self.assertIsNone(fn_obj(stage, "head_camera", 640, 360, scale))
                left = fn_obj(stage, "left_camera", 640, 360, scale)
                self.assertAlmostEqual(left["fx"], lcfg["fx"] * scale_factor, places=6)
                self.assertAlmostEqual(left["K_calibrated_out"][0][0], lcfg["fx"] * scale_factor * 0.5, places=6)

    def test_empty_and_synthetic_audit_cli(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        sh_path = DR_ROOT / "run_collect.sh"
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            # 1. Empty directory fails cleanly and STILL writes AUDIT_SUMMARY.json
            rc = subprocess.run([bash, str(sh_path), "--py", sys.executable, "--out-dir", str(out), "--audit-only"], capture_output=True).returncode
            self.assertEqual(rc, 1)
            empty_audit = json.loads((out / "AUDIT_SUMMARY.json").read_text(encoding="utf-8"))
            self.assertTrue(empty_audit["errors"])

            # 2. Valid synthetic train + evaluation dataset passes
            (out / "request.json").write_text(json.dumps({
                "counts": [1, 1, 0],
                "saep_dr": "on",
                "visual_dr": "mixed_1204",
            }), encoding="utf-8")
            (out / "normalization.json").write_text(json.dumps({
                "scope": "train_only_t_ge_train_start_index",
            }), encoding="utf-8")
            valid_rb = {
                "command_period_s": 0.004,
                "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                "peaks": {"velocity_rad_s": 2.8, "acceleration_rad_s2": 12.0, "jerk_rad_s3": 350.0},
            }
            labels = np.zeros((3, 14), dtype=np.float32)
            labels[1, 0] = 0.05
            prev = np.zeros((3, 14), dtype=np.float32)
            prev[1:] = labels[:-1]
            has_h5py = importlib.util.find_spec("h5py") is not None
            ctx_map = {}
            for split, stem, ep_rel, case_rel in (
                ("train", "train", "train/train-00000", "attempts/train-00000/case"),
                ("evaluation", "eval", "evaluation/eval-00000", "attempts/eval-00000/case"),
            ):
                ep_dir = out / ep_rel
                (ep_dir / "raw" / "episode").mkdir(parents=True, exist_ok=True)
                case_dir = out / case_rel
                (case_dir / "episode").mkdir(parents=True, exist_ok=True)
                (case_dir.parent / "outcome.json").write_text(json.dumps({"passed": True}))
                (case_dir / "saep_dr.json").write_text(json.dumps({"schema": "roboras-saep-dr/1"}))
                (case_dir / "episode" / "saep_dr_readback.json").write_text(json.dumps({}))
                (case_dir / "episode" / "saep_dr_render_readback.json").write_text(json.dumps({}))
                (case_dir / "domain_randomization.json").write_text(json.dumps({"plan": {"lighting": {"appearance_mode": "lights_on_1204"}}}))
                (ep_dir / "COMPLETE.json").write_text(json.dumps({"camera_sync": {"peak_pose_matrix_error": 1e-15}}))
                (ep_dir / "raw" / "episode" / "common_command_readback.json").write_text(json.dumps(valid_rb))
                if has_h5py:
                    import h5py
                    with h5py.File(ep_dir / "episode.hdf5", "w") as f:
                        f.create_dataset("signals/label", data=labels)
                        f.create_dataset("signals/previous_action", data=prev)
                else:
                    with (ep_dir / "episode.hdf5").open("wb") as fh:
                        np.savez(fh, **{"signals/label": labels, "signals/previous_action": prev})
                (out / f"{stem}_manifest.json").write_text(json.dumps({
                    "records": [{"split": split, "relative": ep_rel, "case_rel": case_rel}]
                }))
                ctx_map[ep_rel.replace("/", "__")] = np.vstack([prev[:1], labels])
            np.savez(out / "contexts.npz", **ctx_map)

            ok = subprocess.run([bash, str(sh_path), "--py", sys.executable, "--out-dir", str(out), "--audit-only"], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout + "\n" + ok.stderr)
            ok_audit = json.loads((out / "AUDIT_SUMMARY.json").read_text(encoding="utf-8"))
            self.assertEqual(ok_audit["errors"], [])
            self.assertEqual(ok_audit["saep_dr_episodes"], 2)
            self.assertEqual(ok_audit["saep_dr_render_episodes"], 2)

            # 3. Corrupted 4 ms limit fails cleanly
            bad_rb = dict(valid_rb, peaks={"velocity_rad_s": 3.5, "acceleration_rad_s2": 12.0, "jerk_rad_s3": 350.0})
            (out / "train/train-00000/raw/episode/common_command_readback.json").write_text(json.dumps(bad_rb))
            bad = subprocess.run([bash, str(sh_path), "--py", sys.executable, "--out-dir", str(out), "--audit-only"], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 1)
            bad_audit = json.loads((out / "AUDIT_SUMMARY.json").read_text(encoding="utf-8"))
            self.assertTrue(any("exceeds limit" in e for e in bad_audit["errors"]), bad_audit["errors"])

    def test_all_dr_collect_imports_and_symbols_resolve(self):
        py_files = sorted(p for p in DR_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
        search_dirs = [
            DR_ROOT.parent,
            DR_ROOT,
            MJ_CODE,
            MJ_CODE / "reach_g5",
            MJ_CODE / "tests",
            PKG_DIR / "code",
            PKG_DIR / "code" / "v3_helpers",
            PKG_DIR / "scene",
        ]
        external = set(sys.stdlib_module_names) | {
            "numpy", "scipy", "cv2", "yaml", "h5py", "mujoco", "trimesh", "coacd",
            "pxr", "omni", "isaacsim", "carb", "warp", "torch", "PIL", "matplotlib",
            "jsonschema", "pytest", "tqdm", "psutil", "OpenGL", "glfw", "imageio_ffmpeg",
            "msvcrt",
        }
        missing_imports = []
        for p in py_files:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [(node.lineno, a.name, None) for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [(node.lineno, node.module, [a.name for a in node.names])]
                for lineno, mod, names in mods:
                    if mod.split(".")[0] in external:
                        continue
                    rel_parts = mod.split(".")
                    found = False
                    for d in [p.parent, *search_dirs]:
                        if d.joinpath(*rel_parts).with_suffix(".py").is_file():
                            found = True
                            break
                        cand_pkg = d.joinpath(*rel_parts)
                        if cand_pkg.is_dir() and (
                            (cand_pkg / "__init__.py").is_file()
                            or (names and all((cand_pkg / f"{n}.py").is_file() for n in names))
                        ):
                            found = True
                            break
                    if not found:
                        missing_imports.append(f"{p.relative_to(DR_ROOT)}:{lineno} -> {mod} ({names})")
        self.assertEqual(missing_imports, [], f"Unresolved local imports: {missing_imports}")

        builtin_names = set(dir(builtins)) | {"__annotations__", "__file__"}
        undef = []
        for p in py_files:
            st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
            top_def = {s.get_name() for s in st.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}

            def walk_st(tbl, enc):
                loc = enc | {
                    s.get_name() for s in tbl.get_symbols()
                    if s.is_assigned() or s.is_imported() or s.is_parameter() or s.is_namespace()
                }
                for s in tbl.get_symbols():
                    n = s.get_name()
                    if s.is_referenced() and not (s.is_assigned() or s.is_imported() or s.is_parameter()):
                        if n not in loc and n not in top_def and n not in builtin_names:
                            undef.append(f"{p.relative_to(DR_ROOT)} ({tbl.get_name()}): {n}")
                for ch in tbl.get_children():
                    walk_st(ch, loc if tbl.get_type() != "class" else enc)

            walk_st(st, top_def)
        self.assertEqual(undef, [], f"Undefined symbols found: {undef}")

    def test_package_runtime_and_sim2real_cal_target_matching(self):
        svc = _import_sim2real_cal()
        scene_dir = PKG_DIR / "scene"
        if str(scene_dir) not in sys.path:
            sys.path.insert(0, str(scene_dir))
        fake_pxr = types.ModuleType("pxr")
        for attr in ("Gf", "Sdf", "Usd", "UsdGeom", "UsdPhysics"):
            setattr(fake_pxr, attr, types.SimpleNamespace())
        with patch.dict(sys.modules, {"pxr": fake_pxr}):
            import package_runtime as pr
            importlib.reload(pr)
            rt = pr.PackageRuntime(object(), scene_dir, allow_unaccepted=True)
            prof = svc._load_profile()
            self.assertTrue(svc.matches_target_package(scene_dir, prof))
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched", "RP_VISUAL_CAL_CAM": "on"}):
                with patch.object(rt, "update_cameras"):
                    res = svc.apply_sim2real_runtime_calibration(rt)
                    self.assertTrue(res["applied"], res)

            # Copy package metadata to a custom directory name not containing 'rp121-calib1204'.
            with tempfile.TemporaryDirectory() as td:
                custom_pkg = Path(td) / "custom_pkg_name"
                custom_scene = custom_pkg / "scene"
                shutil.copytree(scene_dir, custom_scene)
                rt_custom = pr.PackageRuntime(object(), custom_scene, allow_unaccepted=True)
                self.assertTrue(svc.matches_target_package(custom_scene, prof))
                with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched", "RP_VISUAL_CAL_CAM": "on"}):
                    with patch.object(rt_custom, "update_cameras"):
                        res_custom = svc.apply_sim2real_runtime_calibration(rt_custom)
                        self.assertTrue(res_custom["applied"], res_custom)
                # Mutate manifest id to a different package and verify mismatch is caught.
                mpath = custom_scene / "manifest.json"
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                mdata["id"] = "unrelated-other-robot"
                mpath.write_text(json.dumps(mdata), encoding="utf-8")
                self.assertFalse(svc.matches_target_package(custom_scene, prof))

    def test_spec_physics_saep_dr_off_vs_on_env_gating(self):
        import spec_physics as sp

        captured = []

        def fake_call(cmd, env=None, stdout=None, stderr=None):
            captured.append((Path(cmd[2]).name, env.get("R6_SAEP_DR"), env.get("R6_CALIB_DR_GROUP")))
            if Path(cmd[2]).name == "compose_reach.py":
                case_dir = Path(cmd[cmd.index("--case") + 1])
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir / "case.json").write_text(json.dumps({"asset_split": "seen"}), encoding="utf-8")
            return 0

        for saep_flag, want_group in (("off", ""), ("on", "G5")):
            captured.clear()
            with tempfile.TemporaryDirectory() as td:
                with patch.object(sp.subprocess, "call", side_effect=fake_call):
                    sp.prepare(Path(td), (1, 0, 0), ["G5"], 1, 1000, saep_dr=saep_flag, gamma=1.0)
            self.assertEqual(len(captured), 2)
            for _script, got_saep, got_group in captured:
                self.assertEqual(got_saep, saep_flag)
                self.assertEqual(got_group, want_group)

    def test_roboras_export_and_calibration_audit_gamma(self):
        pkg_code = PKG_DIR / "code"
        for p in (str(pkg_code), str(pkg_code / "v3_helpers"), str(MJ_CODE)):
            if p not in sys.path:
                sys.path.insert(0, p)

        import calib_dr16_r6 as cdr
        import calibration_audit as ca

        cfg_path = PKG_DIR / "config" / "dr_main5_config.json"
        for gamma in (1.0, 1.5):
            dr = cdr.CalibDR16(cfg_path, "G5", gamma=gamma)
            draw = dr.sample(77)
            model = {"_calib_dr16_applied": {"group": "G5", "seed": 77}, "layer_frozen": {"arms": {}}}
            readback = {}
            for side in ("left", "right"):
                zero = [0.01, -0.02, 0.03, -0.01]
                model["layer_frozen"]["arms"][side] = {"x": zero, "layout": {"zero": [0, 4]}}
                readback[side] = {"base_pos_err_m": 0.0, "base_rot_err": 0.0, "zero_applied_rad": zero}
            rec = dr.record(draw, {"base_and_zero": readback})
            case = {
                "seed": 77,
                "calibration_dr": rec,
                "package_configuration": {"calib_dr": "c2-dr16:G5"},
            }
            with tempfile.TemporaryDirectory() as td:
                ep = Path(td)
                (ep / "calibration_dr.json").write_text(json.dumps(rec), encoding="utf-8")
                (ep / "calibration_dr16.json").write_text(json.dumps(rec), encoding="utf-8")
                (ep / "calibration_dr16_readback.json").write_text(json.dumps(readback), encoding="utf-8")
                (ep / "joint_coordinate_model.json").write_text(json.dumps(model), encoding="utf-8")
                ca.validate_calibration(ep, case)

                # Tamper with gamma only and verify rejection.
                bad_rec = json.loads(json.dumps(rec))
                bad_rec["gamma"] = 2.0
                bad_case = dict(case, calibration_dr=bad_rec)
                (ep / "calibration_dr.json").write_text(json.dumps(bad_rec), encoding="utf-8")
                (ep / "calibration_dr16.json").write_text(json.dumps(bad_rec), encoding="utf-8")
                with self.assertRaises(AssertionError):
                    ca.validate_calibration(ep, bad_case)

        # Verify replay_bundle, export_and_audit_111data, and roboras_export import cleanly.
        mods_to_mock = {}
        if importlib.util.find_spec("h5py") is None:
            mods_to_mock["h5py"] = types.SimpleNamespace(File=object, HardLink=object, Group=object)
        with patch.dict(sys.modules, mods_to_mock):
            import replay_bundle  # noqa: F401
            import export_and_audit_111data  # noqa: F401
            import roboras_export  # noqa: F401

    def test_appearance_dr_without_optional_domain_assets(self):
        import appearance_dr as adr

        missing_cat = PKG_DIR / "domain_assets" / "nonexistent_catalog.json"
        empty_cat = adr.load_r6_catalog(missing_cat, "seen", require_assets=False)
        self.assertEqual(empty_cat["textures"]["seen"], [])
        self.assertEqual(empty_cat["clutter"], [])

        # Missing catalog raises actionable DRError when require_assets=True.
        with self.assertRaisesRegex(adr.DRError, "clean_1204"):
            adr.load_r6_catalog(missing_cat, "seen", require_assets=True)

        # visual_dr='off' works with empty catalog.
        off_cfg = adr.R6_INTACT_PROFILE.copy()
        off_cfg.update(background_texture=False, table_texture=False, clutter=False, light_color=False)
        off_plan = adr.sample_r6_domain(101, "train-00000-101", "seen", empty_cat, config=off_cfg)
        self.assertEqual(off_plan["clutter_requested"], 0)
        self.assertEqual(off_plan["clutter_candidates"], [])
        self.assertEqual(off_plan["textures"], {"background": None, "table": None})

        # visual_dr='clean_1204' alternates 50/50 lights_on_1204 / lights_off_1204 with zero external assets.
        modes = []
        for slot in range(4):
            cfg = adr.R6_INTACT_PROFILE.copy()
            cfg["appearance_schedule"] = "clean_1204"
            cfg["appearance_slot"] = slot
            p = adr.sample_r6_domain(200 + slot, f"train-{slot:05d}-{200+slot}", "seen", empty_cat, config=cfg)
            self.assertEqual(p["clutter_candidates"], [])
            modes.append(p["lighting"]["appearance_mode"])
        self.assertEqual(modes, ["lights_on_1204", "lights_off_1204", "lights_on_1204", "lights_off_1204"])

        # run_collect.sh --audit-only passes on a synthetic clean_1204 dataset (1 on + 1 off).
        bash = shutil.which("bash")
        if not bash:
            return
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "request.json").write_text(json.dumps({
                "counts": [2, 0, 0], "saep_dr": "off", "visual_dr": "clean_1204",
            }), encoding="utf-8")
            (out / "normalization.json").write_text(json.dumps({
                "scope": "train_only_t_ge_train_start_index",
            }), encoding="utf-8")
            valid_rb = {
                "command_period_s": 0.004,
                "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                "peaks": {"velocity_rad_s": 2.5, "acceleration_rad_s2": 10.0, "jerk_rad_s3": 300.0},
            }
            labels = np.zeros((2, 14), dtype=np.float32)
            prev = np.zeros((2, 14), dtype=np.float32)
            has_h5py = importlib.util.find_spec("h5py") is not None
            ctx_map = {}
            records = []
            for idx, mode in enumerate(("lights_on_1204", "lights_off_1204")):
                ep_rel = f"train/train-{idx:05d}"
                case_rel = f"attempts/train-{idx:05d}/case"
                ep_dir = out / ep_rel
                (ep_dir / "raw" / "episode").mkdir(parents=True, exist_ok=True)
                case_dir = out / case_rel
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir.parent / "outcome.json").write_text(json.dumps({"passed": True}))
                (case_dir / "domain_randomization.json").write_text(json.dumps({"plan": {"lighting": {"appearance_mode": mode}}}))
                (ep_dir / "COMPLETE.json").write_text(json.dumps({"camera_sync": {"peak_pose_matrix_error": 1e-15}}))
                (ep_dir / "raw" / "episode" / "common_command_readback.json").write_text(json.dumps(valid_rb))
                if has_h5py:
                    import h5py
                    with h5py.File(ep_dir / "episode.hdf5", "w") as f:
                        f.create_dataset("signals/label", data=labels)
                        f.create_dataset("signals/previous_action", data=prev)
                else:
                    with (ep_dir / "episode.hdf5").open("wb") as fh:
                        np.savez(fh, **{"signals/label": labels, "signals/previous_action": prev})
                records.append({"split": "train", "relative": ep_rel, "case_rel": case_rel})
                ctx_map[ep_rel.replace("/", "__")] = np.vstack([prev[:1], labels])
            (out / "train_manifest.json").write_text(json.dumps({"records": records}))
            np.savez(out / "contexts.npz", **ctx_map)
            proc = subprocess.run([bash, str(DR_ROOT / "run_collect.sh"), "--py", sys.executable, "--out-dir", str(out), "--audit-only"], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

    def test_layout_visibility_and_reach_dense_speed_profiles(self):
        v3_helpers = PKG_DIR / "code" / "v3_helpers"
        pkg_code = PKG_DIR / "code"
        reach_dir = MJ_CODE / "reach_g5"
        for p in (str(v3_helpers), str(pkg_code), str(reach_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)

        import dr_ras
        import reach_dense
        from common_parameters import LIMITS

        # Confirm run_r6_mujoco.py imports reach_dense directly (never dense_motion).
        runner_src = (MJ_CODE / "run_r6_mujoco.py").read_text(encoding="utf-8")
        self.assertIn("from reach_dense import sample_dense_commands", runner_src)
        self.assertNotIn("from dense_motion import", runner_src)

        # Build a synthetic overhead camera looking straight down/forward at the table (OpenGL frame).
        cam_cfg = json.loads((PKG_DIR / "scene" / "cameras.json").read_text(encoding="utf-8"))["high"]
        pin = cam_cfg["authored_pinhole"]
        cam = {
            "world": np.asarray(cam_cfg["T_world_camera_gl"], dtype=float).T,
            "focal": float(pin["focal_length"]),
            "hap": float(pin["horizontal_aperture"]),
            "vap": float(pin["vertical_aperture"]),
            "hoff": float(pin["horizontal_aperture_offset"]),
            "voff": float(pin["vertical_aperture_offset"]),
            "res": (640, 360),
        }
        bases = {"left": np.array([-0.27, -0.35]), "right": np.array([0.27, -0.35])}
        layout = dr_ras.sample_layout(
            seed=42, slot="train-00000-42", skus=[0, 1],
            bases=bases,
            table_xy_bounds=([-0.55, -0.36], [0.55, 0.25]),
            table_z=0.004,
            basket_half_xy=[0.12, 0.08],
            basket_height=0.09,
            bottle_dims={0: (0.032, 0.25), 1: (0.032, 0.25)},
            cam=cam,
        )
        self.assertEqual(len(layout["bottles"]), 2)
        self.assertTrue(all(b["head_model"]["visible_fraction"] >= dr_ras.SAMPLING["head_visible_fraction"] for b in layout["bottles"]))

        # Verify reach_dense honours slow/medium/fast profiles within 4 ms limits.
        plan_obj = {
            "v3_sku": 0,
            "phases": [
                {"phase": "ready", "steps": 60, "q": [0.2, 0.4, -0.4, 0.0, 0.2, 0.0], "width": 0.07, "tcp": [-0.25, -0.05, 0.14]},
                {"phase": "pregrasp", "steps": 60, "q": [0.25, 0.55, -0.5, 0.0, 0.25, 0.0], "width": 0.07, "tcp": [-0.22, -0.05, 0.14]},
                {"phase": "approach", "steps": 40, "q": [0.3, 0.65, -0.55, 0.0, 0.25, 0.0], "width": 0.07, "tcp": [-0.18, -0.05, 0.14]},
                {"phase": "close", "steps": 40, "q": [0.3, 0.65, -0.55, 0.0, 0.25, 0.0], "width": 0.0, "tcp": [-0.18, -0.05, 0.14]},
                {"phase": "close_hold", "steps": 24, "q": [0.3, 0.65, -0.55, 0.0, 0.25, 0.0], "width": 0.0, "tcp": [-0.18, -0.05, 0.14]},
                {"phase": "lift", "steps": 80, "q": [0.3, 0.45, -0.35, 0.0, 0.15, 0.0], "width": 0.0, "tcp": [-0.18, -0.05, 0.30]},
                {"phase": "carry", "steps": 100, "q": [-0.1, 0.45, -0.35, 0.0, 0.15, 0.0], "width": 0.0, "tcp": [-0.04, -0.18, 0.30]},
                {"phase": "lower", "steps": 80, "q": [-0.1, 0.65, -0.55, 0.0, 0.25, 0.0], "width": 0.0, "tcp": [-0.04, -0.18, 0.16]},
                {"phase": "release", "steps": 40, "q": [-0.1, 0.65, -0.55, 0.0, 0.25, 0.0], "width": 0.07, "tcp": [-0.04, -0.18, 0.16]},
                {"phase": "release_hold", "steps": 24, "q": [-0.1, 0.65, -0.55, 0.0, 0.25, 0.0], "width": 0.07, "tcp": [-0.04, -0.18, 0.16]},
                {"phase": "retreat", "steps": 60, "q": [-0.1, 0.4, -0.3, 0.0, 0.1, 0.0], "width": 0.07, "tcp": [-0.04, -0.18, 0.28]},
            ],
        }
        ticks = {}
        for prof in ("slow", "medium", "fast"):
            with patch.dict(os.environ, {"REACH_SPEED_PROFILE": prof}):
                segs = reach_dense.sample_dense_commands(plan_obj, np.zeros(6), 0.07)
            qs_all = [np.asarray(s["qs"]) for s in segs if s["kind"] == "fixed"]
            ticks[prof] = sum(len(x) for x in qs_all)
            # Check full-episode 4 ms derivative bounds matching CommandLimits.check().
            full_qs = []
            for s in segs:
                if s["kind"] == "fixed":
                    full_qs.append(np.asarray(s["qs"], dtype=float))
                else:
                    full_qs.append(np.repeat(np.asarray(s["target_q6"], dtype=float)[None, :], 10, axis=0))
            traj = np.vstack(full_qs)
            peaks = reach_dense.derivative_peaks(np.zeros(6), traj)
            self.assertLessEqual(peaks[0], LIMITS["velocity_rad_s"] + 1e-6, (prof, peaks))
            self.assertLessEqual(peaks[1], LIMITS["acceleration_rad_s2"] + 1e-6, (prof, peaks))
            self.assertLessEqual(peaks[2], LIMITS["jerk_rad_s3"] + 1e-6, (prof, peaks))
        self.assertGreater(ticks["slow"], ticks["medium"])
        self.assertGreater(ticks["medium"], ticks["fast"])


if __name__ == "__main__":
    unittest.main()
