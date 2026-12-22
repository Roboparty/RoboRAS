#!/usr/bin/env python3
"""Build a `ras/layered-input/1` nominal baseline JSON from `workcell.json` and RobotSpec."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ras.robots.piper.calibration.selection import default_candidates  # noqa: E402
from ras.robots.spec import load_spec  # noqa: E402


def build_nominal_baseline(
    workcell: dict,
    *,
    robot: str = "piper",
    pose_folds: int = 4,
    max_nfev: int = 160,
) -> dict:
    spec = load_spec(robot)
    arms_out = {}
    joints_out = {}
    eye4 = np.eye(4, dtype=float).tolist()

    for side in ("left", "right"):
        if side not in workcell.get("arms", {}):
            raise ValueError(f"workcell.json missing arms.{side}")
        entry = workcell["arms"][side]
        n_joints = len(spec.arms[side].joints)
        arms_out[side] = {
            "base": np.asarray(entry["T_world_base"], dtype=float).tolist(),
            "offset": [0.0] * n_joints,
            "posture": [0.0, 0.0],
            "mount": np.asarray(entry["T_link_camera"], dtype=float).tolist(),
        }
        chain = spec.chain(side)
        jlist = []
        for idx, (orig, axis) in enumerate(zip(chain.origins, chain.axes)):
            orig_list = np.asarray(orig, dtype=float).tolist()
            axis_list = np.asarray(axis, dtype=float).tolist()
            jlist.append(
                {
                    "name": f"joint{idx + 1}",
                    "kind": "revolute",
                    "parent": "base_link" if idx == 0 else f"link{idx}",
                    "child": f"link{idx + 1}",
                    "origin": orig_list,
                    "axis": axis_list,
                    "frame0": orig_list,
                    "frame1": eye4,
                    "axis_joint": axis_list,
                }
            )
        joints_out[side] = jlist

    boards_out = {}
    for bname, bentry in workcell.get("boards", {}).items():
        if isinstance(bentry, dict) and "T_world_board" in bentry:
            boards_out[bname] = np.asarray(bentry["T_world_board"], dtype=float).tolist()
        else:
            boards_out[bname] = np.asarray(bentry, dtype=float).tolist()
    if not boards_out:
        raise ValueError("workcell.json missing boards")

    return {
        "schema": "ras/layered-input/1",
        "mode": "layered",
        "baseline": {"arms": arms_out, "joints": joints_out},
        "boards": boards_out,
        "candidates": default_candidates(),
        "pose_folds": int(pose_folds),
        "max_nfev": int(max_nfev),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workcell", type=Path, required=True, help="Accepted workcell.json from `ras robot workcell-survey`")
    ap.add_argument("--robot", default="piper", help="Registered RobotSpec name (default: piper)")
    ap.add_argument("--pose-folds", type=int, default=4, help="Cross-validation pose folds (default: 4)")
    ap.add_argument("--max-nfev", type=int, default=160, help="Max nonlinear LS evaluations per fit (default: 160)")
    ap.add_argument("--out", type=Path, required=True, help="Output nominal-baseline.json path")
    args = ap.parse_args()

    workcell = json.loads(args.workcell.read_text(encoding="utf-8"))
    doc = build_nominal_baseline(
        workcell,
        robot=args.robot,
        pose_folds=args.pose_folds,
        max_nfev=args.max_nfev,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(doc['candidates'])} candidates, boards={sorted(doc['boards'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
