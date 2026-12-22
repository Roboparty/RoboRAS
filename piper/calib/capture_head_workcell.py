#!/usr/bin/env python3
"""Backward-compatible wrapper; implementation lives in `scene/capture_head_workcell.py`."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scene.capture_head_workcell import compute_diagnostics, main, read_options  # noqa: E402,F401

if __name__ == "__main__":
    main()
