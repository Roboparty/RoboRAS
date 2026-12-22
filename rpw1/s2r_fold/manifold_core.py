"""Backward-compatible re-export; canonical module lives in `core/manifold_core.py`."""
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.manifold_core import *  # noqa: E402,F401,F403
