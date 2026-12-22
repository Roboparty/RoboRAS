"""Unit tests verifying paper-exact SAEP Domain Randomization (Eq. s2r_domain, Theorem 1)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import types
import unittest
from unittest.mock import patch

import numpy as np

DR_ROOT = Path(__file__).resolve().parents[2]
MJ_CODE = DR_ROOT / "mj_code"
PKG_DIR = DR_ROOT / "packages" / "rp121-calib1204" / "fast" / "package"
PKG_CODE = PKG_DIR / "code"
CFG_PATH = PKG_DIR / "config" / "dr_main5_config.json"

for _p in (str(MJ_CODE), str(PKG_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import saep_dr  # noqa: E402
from calib_dr16_r6 import CalibDR16  # noqa: E402


class SaepDrTests(unittest.TestCase):
    def test_no_hand_tuned_heuristics_in_saep_dr(self):
        src = (MJ_CODE / "saep_dr.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"uniform", "randint", "truncated_normal"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden, f"Unexpected heuristic RNG call: .{node.attr}")

    def test_deterministic_replay_and_g1_zero(self):
        for group in ("G1", "G2", "G3", "G4", "G5"):
            a = saep_dr.sample(42, group=group, gamma=1.0, config_path=CFG_PATH)
            b = saep_dr.sample(42, group=group, gamma=1.0, config_path=CFG_PATH)
            self.assertEqual(a, b)
            self.assertEqual(a["schema"], "roboras-saep-dr/1")
            c = saep_dr.sample(43, group=group, gamma=1.0, config_path=CFG_PATH)
            if group != "G1":
                self.assertNotEqual(a["arms"]["left"]["delta16"], c["arms"]["left"]["delta16"])
        g1 = saep_dr.sample(7, group="G1", gamma=1.0, config_path=CFG_PATH)
        self.assertFalse(g1["applied"])
        for side in ("left", "right"):
            np.testing.assert_array_equal(g1["arms"][side]["delta16"], np.zeros(16))
            np.testing.assert_array_equal(g1["arms"][side]["b6"], np.zeros(6))
            np.testing.assert_array_equal(g1["arms"][side]["dynamic"]["delay_delta_s"], np.zeros(6))
            self.assertEqual(g1["arms"][side]["dynamic"]["source"], "point_estimate")
        np.testing.assert_array_equal(g1["cameras"]["head_camera"]["b6"], np.zeros(6))

    def test_gamma_scales_theta_only_not_camera_bias(self):
        cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        r1 = saep_dr.sample(123, group="G5", gamma=1.0, config_path=CFG_PATH)
        r2 = saep_dr.sample(123, group="G5", gamma=2.0, config_path=CFG_PATH)
        self.assertTrue(r1["applied"])
        for side in ("left", "right"):
            shift = np.asarray(cfg["groups"]["G5"][side]["shift"], dtype=float)
            d1 = np.asarray(r1["arms"][side]["delta16"], dtype=float)
            d2 = np.asarray(r2["arms"][side]["delta16"], dtype=float)
            np.testing.assert_allclose(d2 - shift, 2.0 * (d1 - shift), rtol=1e-12, atol=1e-12)
            # Per Eq. (s2r_domain), b_c is kappa_max^2 * Sigma_b + Sigma_rem (unscaled by gamma).
            np.testing.assert_allclose(r2["arms"][side]["b6"], r1["arms"][side]["b6"], rtol=0, atol=1e-15)
            # Verify Cholesky consistency with G5 covariance.
            z = np.asarray(r1["arms"][side]["z16"], dtype=float)
            cov_theta = np.asarray(cfg["groups"]["G5"][side]["cov_theta"], dtype=float)
            np.testing.assert_allclose(d1, shift + np.linalg.cholesky(cov_theta) @ z, rtol=1e-12, atol=1e-12)
            # Default config has no cov_dyn / head_camera.cov_b -> exact zero deltas.
            self.assertEqual(r1["arms"][side]["dynamic"]["source"], "point_estimate")
            np.testing.assert_array_equal(r1["arms"][side]["dynamic"]["log_tau_fast_delta"], np.zeros(6))
            np.testing.assert_array_equal(r1["cameras"]["head_camera"]["b6"], np.zeros(6))

    def test_invalid_gamma_rejected(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                saep_dr.sample(1, group="G5", gamma=bad, config_path=CFG_PATH)
            with self.assertRaises(ValueError):
                CalibDR16(CFG_PATH, "G5", gamma=bad)

    def test_optional_dynamic_log_space_and_delay_rounding(self):
        base_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        # Inject synthetic 5x5 per-joint posterior cov & 6x6 head camera cov_b.
        cov_j = np.diag([0.006**2, 0.05**2, 0.05**2, 0.03**2, 0.03**2]).tolist()
        base_cfg["dynamic"] = {
            "arms": {
                "left": {"joints": [{"cov": cov_j} for _ in range(6)]},
                "right": {"joints": [{"cov": cov_j} for _ in range(6)]},
            }
        }
        base_cfg["head_camera"] = {"cov_b": np.diag([0.002**2] * 3 + [0.001**2] * 3).tolist()}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg_dyn.json"
            p.write_text(json.dumps(base_cfg), encoding="utf-8")
            rec = saep_dr.sample(11, group="G5", gamma=1.0, config_path=p, sim_dt=0.004)
            self.assertEqual(rec["cameras"]["head_camera"]["source"], "posterior_cov_b")
            self.assertTrue(np.any(np.asarray(rec["cameras"]["head_camera"]["b6"]) != 0.0))
            for side in ("left", "right"):
                self.assertEqual(rec["arms"][side]["dynamic"]["source"], "posterior_per_joint")
                model = SimpleNamespace(
                    vmax=np.full(6, 2.0),
                    amax=np.full(6, 5.0),
                    fast=np.full(6, 0.02),
                    slow=np.full(6, 0.01),
                    delay=np.full(6, 0.008),
                )
                eff = saep_dr.controller_params(model, rec["arms"][side]["dynamic"], sim_dt=0.004)
                # Positive params stay strictly positive and match nominal * exp(delta).
                np.testing.assert_allclose(eff["fast"], model.fast * np.exp(rec["arms"][side]["dynamic"]["log_tau_fast_delta"]))
                np.testing.assert_allclose(eff["vmax"], model.vmax * np.exp(rec["arms"][side]["dynamic"]["log_vmax_delta"]))
                self.assertTrue(np.all(eff["fast"] > 0.0) and np.all(eff["slow"] > 0.0))
                # Discrete delays are nonnegative multiples of 4 ms (0.004 s).
                self.assertTrue(np.all(eff["delay"] >= 0.0))
                rem = np.abs(eff["delay"] / 0.004 - np.round(eff["delay"] / 0.004))
                self.assertTrue(np.all(rem < 1e-9))

    def test_c2_dr_out_of_the_box_and_rendered_pose_frames(self):
        repo_root = DR_ROOT.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from dr_collect import c2_dr

        for mode in ("G1", "G2", "G3", "G4", "G5"):
            rec = c2_dr.record(42, mode, gamma=1.0)
            self.assertEqual(rec["c2_dr"]["mode"], mode)
            self.assertEqual(rec["applied"], mode != "G1")
        r1 = c2_dr.record(42, "G5", gamma=1.0)
        r2 = c2_dr.record(42, "G5", gamma=2.0)
        cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        for side in ("left", "right"):
            shift = np.asarray(cfg["groups"]["G5"][side]["shift"], dtype=float)
            d1 = np.asarray(r1["arms"][side]["delta16"], dtype=float)
            d2 = np.asarray(r2["arms"][side]["delta16"], dtype=float)
            np.testing.assert_allclose(d2 - shift, 2.0 * (d1 - shift), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(r2["arms"][side]["b6"], r1["arms"][side]["b6"], rtol=0, atol=1e-15)

        # Verify OpenCV <-> USD/GL frame conversion in saep_dr.author_cameras & rendered_pose.
        scene_dir = PKG_DIR / "scene"
        if str(scene_dir) not in sys.path:
            sys.path.insert(0, str(scene_dir))
        nominal_head_gl = np.eye(4)
        nominal_head_gl[:3, 3] = [0.0, -0.5, 0.8]
        state = {"head": nominal_head_gl.copy()}
        b_head = [0.03, -0.02, 0.01, 0.01, -0.02, 0.05]  # +0.05 m along OpenCV +Z (forward)
        rec = saep_dr.sample(123, group="G5", gamma=1.0, config_path=CFG_PATH)
        rec["cameras"]["head_camera"]["b6"] = list(b_head)

        fake_pr = types.ModuleType("package_runtime")
        fake_pr.world = lambda _stage, path: state["head"] if path == saep_dr.HEAD else np.eye(4)
        fake_pr.set_world = lambda _stage, path, mat: state.__setitem__("head", np.asarray(mat, dtype=float).copy())
        fake_pr.pose = lambda v: saep_dr.transform(v)

        class _FakeCam:
            def GetFocalLengthAttr(self):
                return SimpleNamespace(Get=lambda: 18.0)

        fake_pxr = types.ModuleType("pxr")
        fake_pxr.UsdGeom = SimpleNamespace(Camera=SimpleNamespace(Get=lambda _s, _p: _FakeCam()))
        fake_pxr.Gf = SimpleNamespace()
        fake_pxr.Sdf = SimpleNamespace()
        fake_pxr.Usd = SimpleNamespace()
        fake_pxr.UsdPhysics = SimpleNamespace()

        with patch.dict(sys.modules, {"pxr": fake_pxr, "package_runtime": fake_pr}):
            rt = SimpleNamespace(
                stage=object(),
                cameras={"left_wrist": {"path": "/L"}, "right_wrist": {"path": "/R"}},
                model={"layer_frozen": {"arms": {}}},
            )
            cam_usd = saep_dr.author_cameras(object(), rt, rec)
            rec["camera_usd"] = cam_usd
            # OpenCV +Z shift of +0.05 m must become USD/GL -Z shift of -0.05 m under identity rotation.
            expected_head_gl = (nominal_head_gl @ saep_dr.CV_GL) @ saep_dr.transform(b_head) @ saep_dr.CV_GL
            np.testing.assert_allclose(state["head"], expected_head_gl, atol=1e-12)
            self.assertLess(state["head"][2, 3] - nominal_head_gl[2, 3], -0.04)

            # RTX cameraViewTransform satisfies observed_cv = inv(view.T) @ CV_GL => view = inv(T_gl).T.
            view_head = np.linalg.inv(state["head"]).T
            head_chk = saep_dr.rendered_pose(rt, rec, None, "head_camera", view_head)
            np.testing.assert_allclose(head_chk["pose_delta"], saep_dr.transform(b_head), atol=1e-12)

            # Test wrist cameras with real PackageRuntime (including posture-dependent bracket flex).
            import importlib
            sys.modules.pop("package_runtime", None)
            import package_runtime as real_pr
            importlib.reload(real_pr)
            real_rt = real_pr.PackageRuntime(object(), scene_dir, allow_unaccepted=True)
            rec["nominal_wrist_mount"] = {
                s: list(real_rt.model["layer_frozen"]["arms"][s]["T_link_camera"]) for s in ("left", "right")
            }
            cdr = CalibDR16(CFG_PATH, "G5", gamma=1.0)
            calib16 = cdr.sample(123)
            cdr.apply_model(real_rt, calib16)
            link_world = saep_dr.transform([0.2, -0.3, 0.1, 0.3, 0.1, 0.4])
            with patch.object(real_pr, "world", return_value=link_world):
                for side in ("left", "right"):
                    cam_cv = real_rt.camera_from_link(side, link_world)
                    cam_gl = cam_cv @ saep_dr.CV_GL
                    view_w = np.linalg.inv(cam_gl).T
                    chk = saep_dr.rendered_pose(real_rt, rec, calib16, f"{side}_camera", view_w)
                    row = calib16["arms"][side]
                    want = real_pr.pose(row["delta16"][10:16]) @ real_pr.pose(row["b6"])
                    np.testing.assert_allclose(chk["pose_delta"], want, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
