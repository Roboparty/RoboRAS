"""Contract tests for release-manifest integrity, audit CLI, and live USD intrinsics."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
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
        self.assertGreater(checked, 20)
        self.assertEqual(mismatches, [], f"Manifest hash mismatches: {mismatches}")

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


if __name__ == "__main__":
    unittest.main()
