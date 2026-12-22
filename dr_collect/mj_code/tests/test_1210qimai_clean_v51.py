"""Regression guard verifying 1210qimai uses clean v5.1 trajectory planning + safe 1209 fixes."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "mj_code"
REACH_G5 = CODE / "reach_g5"


class Clean1210QimaiTests(unittest.TestCase):
    def test_reach_g5_has_no_1208_or_1209_planning_files(self):
        self.assertFalse((REACH_G5 / "entry_precheck.py").exists())
        self.assertFalse((REACH_G5 / "placement_clearance.py").exists())

    def test_reach_g5_has_no_1208_or_1209_planning_symbols(self):
        forbidden = (
            "entry_speed_scale",
            "entry_precheck",
            "placement_clearance",
            "yaw_fallback_candidates",
            "RP_PLAN_STRATEGY",
        )
        for name in ("compose_reach.py", "level_plan.py", "reach_dense.py"):
            src = (REACH_G5 / name).read_text(encoding="utf-8")
            for sym in forbidden:
                self.assertNotIn(sym, src, f"{name} unexpectedly contains {sym}")

    def test_1209_safe_fixes_are_present(self):
        render_src = (CODE / "render_isaac_r6_61.py").read_text(encoding="utf-8")
        self.assertIn("_resync_cold_forearms", render_src)
        self.assertIn("_cold_geometry", render_src)
        self.assertIn("CREATE_NO_WINDOW", render_src)

        mujoco_src = (CODE / "run_r6_mujoco.py").read_text(encoding="utf-8")
        self.assertIn("p0_diag.json", mujoco_src)

        usd_src = (CODE / "usd_to_mjcf.py").read_text(encoding="utf-8")
        tree = ast.parse(usd_src)
        fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("compute_active_sync_c0", fn_names)


if __name__ == "__main__":
    unittest.main()
