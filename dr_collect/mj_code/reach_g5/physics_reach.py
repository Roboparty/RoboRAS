"""CLI wrapper launching run_r6_mujoco.py with reach_g5 helpers on sys.path."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent / 'run_r6_mujoco.py'
for _p in (str(HERE), str(RUNNER.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
runpy.run_path(str(RUNNER), run_name='__main__')
