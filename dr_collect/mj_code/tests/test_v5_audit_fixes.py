"""Regression tests for v3 -> v5.1 code audit fixes (P0, P2-A/B/C/D, P0-5, release contract)."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "mj_code"
PKG = ROOT / "packages" / "rp121-calib1204" / "fast" / "package"
sys.path.insert(0, str(CODE))


def _import_sim2real_cal():
    try:
        import sim2real_visual_cal as svc
        return svc
    except ImportError:
        fake_pxr = types.ModuleType("pxr")
        for attr in ("Gf", "Sdf", "Usd", "UsdGeom", "UsdShade"):
            setattr(fake_pxr, attr, types.SimpleNamespace())
        fake_scipy = types.ModuleType("scipy")
        fake_spatial = types.ModuleType("scipy.spatial")
        fake_tf = types.ModuleType("scipy.spatial.transform")
        fake_tf.Rotation = types.SimpleNamespace()
        stubs = {
            "pxr": fake_pxr,
            "scipy": fake_scipy,
            "scipy.spatial": fake_spatial,
            "scipy.spatial.transform": fake_tf,
        }
        with patch.dict(sys.modules, stubs):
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


class AuditV5RegressionTests(unittest.TestCase):
    def test_p0_run_r6_mujoco_off_syncs_selected_c_gripper(self):
        src = (CODE / "run_r6_mujoco.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        else_nodes = [
            node.orelse
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "rec"
            and node.orelse
            and any("mapping_readback" in (ast.get_source_segment(src, stmt) or "") for stmt in node.orelse)
        ]
        self.assertTrue(else_nodes, "else branch must sync selected_C_gripper.json mapping_readback")
        joined = "\n".join(ast.unparse(stmt) for stmt in else_nodes[0])
        self.assertIn("selected_C_gripper.json", joined)
        self.assertIn("mapping_readback", joined)
        self.assertIn("_write_json", joined)
        inner_copy_imports = [
            node
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            for node in ast.walk(fn)
            if isinstance(node, ast.Import) and any(alias.name == "copy" for alias in node.names)
        ]
        self.assertFalse(inner_copy_imports, "inner import copy shadows module copy")

    def test_p2a_render_records_live_usd_calibrated_intrinsics(self):
        import numpy as np
        svc = _import_sim2real_cal()
        src = (CODE / "render_isaac_r6_61.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_calibrated_camera_intrinsics")
        cameras = {
            "head_camera": "/World/Visual/cam_high/cam_high",
            "left_camera": "/World/Robots/left/link6/cam_left_wrist/cam_left_wrist",
            "right_camera": "/World/Robots/right/link6/cam_right_wrist/cam_right_wrist",
        }
        ns = {"np": np, "os": os, "CAMERAS": cameras, "_resolve_mode": svc._resolve_mode}
        scale_factor = 1.00476163
        prof = svc._load_profile()["wrist_camera_intrinsics"]
        lcfg, rcfg = prof["left"], prof["right"]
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
            }),
            cameras["right_camera"]: _FakePrim({
                "ras:sim2realWristIntrinsicsApplied": True,
                "omni:lensdistortion:opencvPinhole:fx": rcfg["fx"],
                "omni:lensdistortion:opencvPinhole:fy": rcfg["fy"],
                "omni:lensdistortion:opencvPinhole:cx": rcfg["cx"],
                "omni:lensdistortion:opencvPinhole:cy": rcfg["cy"],
                "omni:lensdistortion:opencvPinhole:imageSize": [640, 360],
                "omni:lensdistortion:opencvPinhole:k1": rcfg["coeffs"][0],
                "omni:lensdistortion:opencvPinhole:k2": rcfg["coeffs"][1],
                "omni:lensdistortion:opencvPinhole:p1": rcfg["coeffs"][2],
                "omni:lensdistortion:opencvPinhole:p2": rcfg["coeffs"][3],
                "omni:lensdistortion:opencvPinhole:k3": rcfg["coeffs"][4],
            }),
        })
        unmarked_stage = _FakeStage({
            cameras["left_camera"]: _FakePrim({
                "omni:lensdistortion:opencvPinhole:fx": lcfg["fx"],
                "omni:lensdistortion:opencvPinhole:fy": lcfg["fy"],
                "omni:lensdistortion:opencvPinhole:cx": lcfg["cx"],
                "omni:lensdistortion:opencvPinhole:cy": lcfg["cy"],
            }),
        })
        with patch.dict(sys.modules, {"sim2real_visual_cal": svc}):
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "<ast>", "exec"), ns)
            fn_obj = ns["_calibrated_camera_intrinsics"]
            scale = np.diag([0.5, 2.0 / 3.0, 1.0])
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched", "RP_VISUAL_CAL_CAM": "on"}):
                self.assertIsNone(fn_obj(stage, "head_camera", 640, 360, scale))
                left = fn_obj(stage, "left_camera", 640, 360, scale)
                right = fn_obj(stage, "right_camera", 640, 360, scale)
                self.assertIsNone(fn_obj(unmarked_stage, "left_camera", 640, 360, scale))
            self.assertEqual(left["source"], "usd_opencv_pinhole_live")
            self.assertAlmostEqual(left["fx"], lcfg["fx"] * scale_factor, places=6)
            self.assertAlmostEqual(left["fy"], lcfg["fy"] * scale_factor, places=6)
            self.assertEqual(left["nominal_profile_intrinsics"]["fx"], float(lcfg["fx"]))
            for item in (left, right):
                self.assertEqual(item["model"], "opencvPinhole")
                self.assertNotEqual(item["fx"], item["fy"])
                self.assertEqual(len(item["coeffs"]), 5)
                self.assertAlmostEqual(item["K_calibrated_render"][0][0], item["fx"])
                self.assertAlmostEqual(item["K_calibrated_out"][0][0], item["fx"] * 0.5)
                self.assertAlmostEqual(item["K_calibrated_out"][1][1], item["fy"] * (2.0 / 3.0))
            for env in (
                {"RP_VISUAL_CAL": "off", "RP_VISUAL_CAL_CAM": "on"},
                {"RP_VISUAL_CAL": "geometry_only", "RP_VISUAL_CAL_CAM": "on"},
                {"RP_VISUAL_CAL": "real_matched", "RP_VISUAL_CAL_CAM": "off"},
            ):
                with patch.dict(os.environ, env):
                    self.assertIsNone(fn_obj(stage, "left_camera", 640, 360, scale))

            missing_k2 = _FakeStage({
                cameras["left_camera"]: _FakePrim({
                    "ras:sim2realWristIntrinsicsApplied": True,
                    "omni:lensdistortion:opencvPinhole:fx": lcfg["fx"],
                    "omni:lensdistortion:opencvPinhole:fy": lcfg["fy"],
                    "omni:lensdistortion:opencvPinhole:cx": lcfg["cx"],
                    "omni:lensdistortion:opencvPinhole:cy": lcfg["cy"],
                    "omni:lensdistortion:opencvPinhole:imageSize": [640, 360],
                    "omni:lensdistortion:opencvPinhole:k1": lcfg["coeffs"][0],
                    "omni:lensdistortion:opencvPinhole:p1": lcfg["coeffs"][2],
                    "omni:lensdistortion:opencvPinhole:p2": lcfg["coeffs"][3],
                    "omni:lensdistortion:opencvPinhole:k3": lcfg["coeffs"][4],
                }),
            })
            zero_size = _FakeStage({
                cameras["left_camera"]: _FakePrim({
                    "ras:sim2realWristIntrinsicsApplied": True,
                    "omni:lensdistortion:opencvPinhole:fx": lcfg["fx"],
                    "omni:lensdistortion:opencvPinhole:fy": lcfg["fy"],
                    "omni:lensdistortion:opencvPinhole:cx": lcfg["cx"],
                    "omni:lensdistortion:opencvPinhole:cy": lcfg["cy"],
                    "omni:lensdistortion:opencvPinhole:imageSize": [0, 360],
                    "omni:lensdistortion:opencvPinhole:k1": lcfg["coeffs"][0],
                    "omni:lensdistortion:opencvPinhole:k2": lcfg["coeffs"][1],
                    "omni:lensdistortion:opencvPinhole:p1": lcfg["coeffs"][2],
                    "omni:lensdistortion:opencvPinhole:p2": lcfg["coeffs"][3],
                    "omni:lensdistortion:opencvPinhole:k3": lcfg["coeffs"][4],
                }),
            })
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched", "RP_VISUAL_CAL_CAM": "on"}):
                with self.assertRaisesRegex(RuntimeError, r"k2.*left_camera|left_camera.*k2"):
                    fn_obj(missing_k2, "left_camera", 640, 360, scale)
                with self.assertRaisesRegex(RuntimeError, r"imageSize.*left_camera"):
                    fn_obj(zero_size, "left_camera", 640, 360, scale)

    def test_p2b_usd_to_mjcf_matches_runtime_calibration_conditions(self):
        svc = _import_sim2real_cal()
        src = (CODE / "usd_to_mjcf.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_active_gripper_mapping")
        ns = {"Path": Path, "sys": sys, "json": json, "__file__": str(CODE / "usd_to_mjcf.py")}
        with patch.dict(sys.modules, {"sim2real_visual_cal": svc}):
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "<ast>", "exec"), ns)
            fn_obj = ns["_active_gripper_mapping"]
            pkg_map = json.loads((PKG / "scene/calibration/gripper.json").read_text(encoding="utf-8"))["arms"]["left"]["mapping_mm"]
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched"}):
                active_left = fn_obj(PKG, "left")
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "geometry_only"}):
                geom_left = fn_obj(PKG, "left")
            with patch.dict(os.environ, {"RP_VISUAL_CAL": "off"}):
                off_left = fn_obj(PKG, "left")
            # Mismatched package id should also fall back to package baseline just like apply_sim2real_runtime_calibration.
            with tempfile.TemporaryDirectory() as td:
                fake_pkg = Path(td) / "other_pkg" / "fast" / "package"
                gpath = fake_pkg / "scene" / "calibration" / "gripper.json"
                gpath.parent.mkdir(parents=True, exist_ok=True)
                gpath.write_text(json.dumps({"arms": {"left": {"mapping_mm": pkg_map}}}), encoding="utf-8")
                with patch.dict(os.environ, {"RP_VISUAL_CAL": "real_matched"}):
                    mismatch_left = fn_obj(fake_pkg, "left")
        self.assertEqual(off_left, pkg_map)
        self.assertEqual(geom_left, pkg_map)
        self.assertEqual(mismatch_left, pkg_map)
        self.assertNotEqual(active_left, pkg_map)
        self.assertIn("link7", active_left)

    def test_p2c_eval_manifest_applies_runtime_cal_without_rec(self):
        src = (CODE / "eval_manifest.py").read_text(encoding="utf-8")
        lines = src.splitlines()
        cal_line = next(i for i, l in enumerate(lines) if "apply_sim2real_runtime_calibration(ras_runtime)" in l)
        rec_line = next(i for i, l in enumerate(lines) if "rec = full.load_case(" in l)
        self.assertLess(cal_line, rec_line)
        self.assertIn("gripper_controllers[s].arm = copy.deepcopy(ras_runtime.gripper['arms'][s])", src)

    def test_p2d_frozen_release_manifest_370_and_gitattributes_scope(self):
        ga = (ROOT / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("mj_code/*.py text eol=lf", ga)
        self.assertIn("mj_code/**/*.py text eol=lf", ga)
        self.assertIn("packages/** -text", ga)
        manifest = json.loads((PKG / "release-manifest.json").read_text(encoding="utf-8"))
        mismatches = []
        checked = 0
        for rel, info in manifest["files"].items():
            fpath = PKG / rel
            if not fpath.is_file():
                continue
            want = info["sha256"] if isinstance(info, dict) else info
            raw = fpath.read_bytes()
            if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
                got = next(
                    (l.split("sha256:", 1)[1].strip() for l in raw.decode("utf-8").splitlines() if l.startswith("oid sha256:")),
                    None,
                )
            else:
                got = hashlib.sha256(raw).hexdigest()
            checked += 1
            if got != want:
                mismatches.append(rel)
        self.assertGreaterEqual(checked, 40)
        self.assertEqual(mismatches, [], f"frozen package SHA mismatches: {mismatches}")

    def test_p05_audit_uses_4ms_command_contract_not_60ms_slow_false_positive(self):
        import numpy as np
        sh_path = ROOT / "run_collect_1207qimai.sh"
        sh_bytes = sh_path.read_bytes()
        self.assertEqual(sh_bytes.count(b"\r"), 0)
        sh_text = sh_bytes.decode("utf-8")
        self.assertIn("common_command_readback.json", sh_text)
        self.assertNotIn("vel_ceiling", sh_text)

        # Build multi-split dataset (train + evaluation) with slow profile, 60ms diff=2.907, 4ms peak=2.98<=3.0 -> must pass.
        with tempfile.TemporaryDirectory() as td:
            root_td = Path(td)
            out = root_td / "ds"
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            use_h5py = True
            try:
                import h5py  # noqa: F401
            except ImportError:
                use_h5py = False
                shim_dir = root_td / "shim"
                shim_dir.mkdir(exist_ok=True)
                (shim_dir / "h5py.py").write_text(
                    "import numpy as np\n"
                    "class _D:\n"
                    "    def __init__(self, a): self._a = a\n"
                    "    def __getitem__(self, s): return self._a[s]\n"
                    "class File:\n"
                    "    def __init__(self, p, mode='r'): self._z = np.load(p)\n"
                    "    def __enter__(self): return self\n"
                    "    def __exit__(self, *a): self._z.close()\n"
                    "    def __getitem__(self, k): return _D(self._z[k])\n",
                    encoding="utf-8",
                )
                env["PYTHONPATH"] = str(shim_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

            (out / "request.json").write_text(json.dumps({
                "counts": [1, 0, 1, 0],
                "visual_dr": "mixed_1204", "roboras_dr": "off", "speed_profile": "slow",
            }))
            (out / "normalization.json").write_text(json.dumps({"scope": "train_only_t_ge_train_start_index"}))
            valid_rb = {
                "command_period_s": 0.004,
                "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                "peaks": {"velocity_rad_s": 2.98, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
            }
            ctx_map = {}
            labels = np.zeros((3, 14), dtype=np.float32)
            labels[1, 0] = 2.907 * 0.06  # 60ms finite diff = 2.907 rad/s (>2.0, <=3.0 4ms limit)
            prev = np.zeros((3, 14), dtype=np.float32)
            prev[1:] = labels[:-1]
            for split, stem, ep_rel, case_rel in (
                ("train", "train", "train/clean-00000", "attempts/clean-00000/case"),
                ("evaluation", "eval", "evaluation/clean-00000", "attempts/eval-00000/case"),
            ):
                ep_dir = out / ep_rel
                (ep_dir / "raw" / "episode").mkdir(parents=True, exist_ok=True)
                case_dir = out / case_rel
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir.parent / "outcome.json").write_text(json.dumps({"passed": True}))
                (out / f"{stem}_manifest.json").write_text(json.dumps({
                    "records": [{"split": split, "relative": ep_rel, "case_rel": case_rel}]
                }))
                (case_dir / "domain_randomization.json").write_text(json.dumps({"plan": {"lighting": {"appearance_mode": "lights_on_1204"}}}))
                (ep_dir / "COMPLETE.json").write_text(json.dumps({"camera_sync": {"peak_pose_matrix_error": 1e-15}}))
                (ep_dir / "raw" / "episode" / "common_command_readback.json").write_text(json.dumps(valid_rb))
                if use_h5py:
                    import h5py
                    with h5py.File(ep_dir / "episode.hdf5", "w") as f:
                        f.create_dataset("signals/label", data=labels)
                        f.create_dataset("signals/previous_action", data=prev)
                else:
                    with (ep_dir / "episode.hdf5").open("wb") as fh:
                        np.savez(fh, **{"signals/label": labels, "signals/previous_action": prev})
                ctx_map[ep_rel.replace("/", "__")] = np.vstack([prev[:1], labels])
            np.savez(out / "contexts.npz", **ctx_map)

            bash_bin = "bash"
            if os.name == "nt":
                git_bin = shutil.which("git")
                if git_bin:
                    cand = Path(git_bin).resolve().parents[1] / "bin" / "bash.exe"
                    if cand.is_file():
                        bash_bin = str(cand)
            cmd = [bash_bin, sh_path.as_posix(), "--py", sys.executable, "--out-dir", out.as_posix(), "--audit-only"]
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
            audit = json.loads((out / "AUDIT_1207QIMAI.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["errors"], [])
            self.assertAlmostEqual(audit["peak_dense_cmd_vel_rad_s"], 2.98, places=4)
            self.assertGreater(audit["peak_cmd_vel_rad_s"], 2.9)

            train_rb = out / "train/clean-00000/raw/episode/common_command_readback.json"
            eval_rb = out / "evaluation/clean-00000/raw/episode/common_command_readback.json"
            bad_cases = [
                (
                    {
                        "command_period_s": 0.004,
                        "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                        "peaks": {"velocity_rad_s": 3.05, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"dense command velocity_rad_s exceeds limit.*train/clean-00000",
                ),
                (
                    {
                        "command_period_s": 0.004,
                        "limits": {"velocity_rad_s": "NaN", "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                        "peaks": {"velocity_rad_s": 3.05, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"invalid dense command limit velocity_rad_s='NaN'.*train/clean-00000",
                ),
                (
                    {
                        "command_period_s": 0.004,
                        "limits": {"velocity_rad_s": None, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                        "peaks": {"velocity_rad_s": 2.5, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"invalid dense command limit velocity_rad_s=None.*train/clean-00000",
                ),
                (
                    {
                        "command_period_s": 0.004,
                        "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0},
                        "peaks": {"velocity_rad_s": 2.5, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"missing jerk_rad_s3 in common_command_readback.*train/clean-00000",
                ),
                (
                    {
                        "command_period_s": 0.004,
                        "limits": {"velocity_rad_s": 3.0000009, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                        "peaks": {"velocity_rad_s": 3.0000018, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"invalid dense command limit velocity_rad_s=3\.0000009.*train/clean-00000",
                ),
                (
                    {
                        "command_period_s": 0.004,
                        "limits": {"velocity_rad_s": True, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                        "peaks": {"velocity_rad_s": 2.5, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"invalid dense command limit velocity_rad_s=True.*train/clean-00000",
                ),
                (
                    {
                        "command_period_s": 0.005,
                        "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                        "peaks": {"velocity_rad_s": 2.5, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
                    },
                    r"invalid command_period_s=0\.005.*train/clean-00000",
                ),
            ]
            # Corrupt train ep0 and ALSO violate eval ep1 to verify auditing continues across episodes.
            eval_rb.write_text(json.dumps({
                "command_period_s": 0.004,
                "limits": {"velocity_rad_s": 3.0, "acceleration_rad_s2": 15.0, "jerk_rad_s3": 500.0},
                "peaks": {"velocity_rad_s": 3.2, "acceleration_rad_s2": 14.5, "jerk_rad_s3": 450.0},
            }))
            for bad_payload, err_re in bad_cases:
                train_rb.write_text(json.dumps(bad_payload))
                res_bad = subprocess.run(cmd, capture_output=True, text=True, env=env)
                self.assertEqual(res_bad.returncode, 1)
                bad_audit = json.loads((out / "AUDIT_1207QIMAI.json").read_text(encoding="utf-8"))
                self.assertTrue(any(__import__("re").search(err_re, e) for e in bad_audit["errors"]), bad_audit["errors"])
                self.assertTrue(any("evaluation/clean-00000" in e for e in bad_audit["errors"]), bad_audit["errors"])

            # Truncated HDF5 & malformed domain_randomization in ep0 must record per-episode errors and still audit ep1.
            train_rb.write_text(json.dumps(valid_rb))
            (out / "attempts/clean-00000/case/domain_randomization.json").write_text(json.dumps({"plan": None}))
            (out / "train/clean-00000/episode.hdf5").write_bytes(b"corrupt-truncated-hdf5")
            res_corrupt = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertEqual(res_corrupt.returncode, 1)
            corrupt_audit = json.loads((out / "AUDIT_1207QIMAI.json").read_text(encoding="utf-8"))
            self.assertTrue(any("domain_randomization.json" in e and "train/clean-00000" in e for e in corrupt_audit["errors"]), corrupt_audit["errors"])
            self.assertTrue(any("corrupt hdf5" in e and "train/clean-00000" in e for e in corrupt_audit["errors"]), corrupt_audit["errors"])
            self.assertTrue(any("evaluation/clean-00000" in e for e in corrupt_audit["errors"]), corrupt_audit["errors"])


if __name__ == "__main__":
    unittest.main()
