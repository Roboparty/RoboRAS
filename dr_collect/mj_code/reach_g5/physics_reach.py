"""Opt-in runner. Both initial and Stage B live plans use the reach profile."""
import runpy, sys
from pathlib import Path
import reach_dense, level_plan
sys.modules['dense_motion'] = reach_dense
sys.modules['sampled_plan'] = level_plan
runner = Path(__file__).resolve().parents[1] / 'run_r6_mujoco.py'
sys.path.insert(0, str(runner.parent))
runpy.run_path(str(runner), run_name='__main__')
