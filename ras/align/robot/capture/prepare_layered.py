"""Build a layered solver task from an immutable capture-run archive."""
from __future__ import annotations
from ras.core.compat import schema_id as _schema_id

import hashlib
import json
from pathlib import Path

from ..io import write
from .metadata import row_metadata


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _feedback_q(record):
    rows = [r for r in record.get("feedback", []) if r.get("independent") and r.get("q_rad")]
    if not rows:
        rows = [r for r in record.get("feedback", []) if r.get("q_rad")]
    if not rows:
        return None
    return list(rows[0]["q_rad"])


def _session_provenance(record):
    # capture-session publishes the physical round (including retry identity)
    # independently of the acquisition-wide session and the registered split.
    field = "board_B_session" if record.get("board_B_session") else "session_id"
    return {
        "source_session": record.get("session_id", "capture"),
        "board_B_session": record.get("board_B_session"),
        "session_identity_field": field,
    }


def _row(record, frame, board_name, board, split):
    detection = (frame.get("detection") or {}).get("boards", {}).get(board_name) or {}
    if detection.get("accepted") is not True:
        return None
    q = _feedback_q(record)
    if q is None:
        return None
    points = detection.get("object_points_m")
    pixels = detection.get("image_points_px")
    camera = frame.get("camera") or {}
    if not points or not pixels or not camera.get("K"):
        return None
    return {
        "key": f"{record['case_id']}/{frame['role']}/{board_name}",
        **row_metadata(record),
        "role": record["side"],
        # Split names keep held observations separate; only explicit acquisition
        # round metadata can distinguish physical sessions within either split.
        "session": f"{split}:{record.get('board_B_session') or record.get('session_id', 'capture')}",
        **_session_provenance(record),
        "case_group": record.get("pose_id", record["case_id"]),
        "raw_q_rad": q,
        "board": board_name,
        "object_board": points,
        "image_points": pixels,
        "K": camera["K"],
        "D": camera.get("D", [0.0] * 5),
        "T_camera_board": detection.get("T_camera_board"),
        # Capture pose images are static observations, not motion claims.  The
        # solver's moving selector means "include this pose in fitting" here.
        "moving": True,
        "moving_source": "capture_pose_observation",
    }


def _roots(value):
    if value is None:
        return []
    items = [value] if isinstance(value, (str, Path)) else list(value)
    out = []
    for item in items:
        p = Path(item).resolve()
        out.append(p.parent if p.name == "capture.json" else p)
    return out


def _marker_observation(record, frame, marker_id, marker):
    return {
        "key": f"{record['case_id']}/{frame['role']}/marker-{marker_id}",
        "case_id": record["case_id"], "pose_id": record.get("pose_id", record["case_id"]),
        "role": record.get("side"), "camera_role": frame.get("role"),
        "split": "holdout" if record.get("split") == "holdout" else "train",
        "session_id": record.get("session_id", "capture"),
        "marker_id": str(marker_id), "accepted": marker.get("accepted") is True,
        "physical_identity_confirmed": marker.get("physical_identity_confirmed") is True,
        "reasons": marker.get("reasons", []), "rms_px": marker.get("rms_px"),
        "min_side_px": marker.get("min_side_px"),
        "T_camera_marker": marker.get("T_camera_marker"),
        "object_points_m": marker.get("object_points_m", marker.get("object", [])),
        "image_points_px": marker.get("image_points_px", marker.get("image", [])),
        "camera": frame.get("camera"), "image": frame.get("image"),
        "measurement_purpose": "head_code_or_fingertip_observation",
    }


def prepare_layered(capture_root, controller_root, baseline_path, output, *, head_calibration=None, error_model=None):
    capture_roots = _roots(capture_root)
    controller_roots = _roots(controller_root)
    baseline_path = Path(baseline_path).resolve()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    if not capture_roots:
        raise ValueError("at least one capture root is required")
    captures, plans = [], []
    for root in capture_roots:
        capture_path, plan_path = root / "capture.json", root / "plan.json"
        if not capture_path.is_file() or not plan_path.is_file():
            raise ValueError(f"capture root requires capture.json and plan.json: {root}")
        from .archives import load_capture
        captures.append((root, load_capture(root)))
        plans.append((root, json.loads(plan_path.read_text(encoding="utf-8"))))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("mode") not in (None, "layered") and _schema_id(baseline.get("schema")) != 'ras/layered-input/1':
        raise ValueError("baseline must be a layered task skeleton")
    if "baseline" not in baseline or "boards" not in baseline:
        raise ValueError("baseline must declare baseline and boards; no nominal values are invented")

    boards = baseline["boards"]
    from ras.robots.model_families import model_family
    config = model_family(baseline).preparation_options(
        baseline.get('layered_error_model') if error_model is None else error_model)
    sigma = config.get('sigma_q_rad', 0) if config else 0
    numerical_errors = bool(config) and (any(config.get(k) for k in (
        'requested_q', 'backlash', 'joint_board', 'session_mount', 'corner_weights',
        'learn_joint_sigma', 'learn_corner_sigma')) or
        any(sigma if isinstance(sigma, (list, tuple)) else [sigma]))
    wrist, holdout, missing = [], [], []
    marker_observations = {"train": [], "holdout": []}
    coverage = {}
    identities = []
    all_records = []
    for capture_root, capture in captures:
        for record in capture.get("records", []):
            all_records.append((capture_root, record))
    from .metadata import annotate
    all_records = annotate(all_records, namespace_cases=config.get('repeat_sessions', False))
    registration = None
    if head_calibration:
        from .registration import register
        boards, registration = register(all_records, head_calibration)
    for capture_root, record in all_records:
        q = _feedback_q(record)
        if q is None:
            missing.append({"case_id": record.get("case_id"), "reason": "independent q feedback missing"})
            continue
        split = "holdout" if record.get("split") == "holdout" else "train"
        target = holdout if split == "holdout" else wrist
        found = 0
        for frame in record.get("frames", []):
            split_name = "holdout" if record.get("split") == "holdout" else "train"
            for marker_id, marker in ((frame.get("detection") or {}).get("markers") or {}).items():
                marker_observations[split_name].append(_marker_observation(record, frame, marker_id, marker))
            if frame.get("role") != record.get("side"):
                continue
            counts = coverage.setdefault(record["side"]+"/"+split, dict(expected=0,single_board=0,dual_board=0,missing=0))
            counts["expected"] += 1
            valid_boards = sum((frame.get("detection") or {}).get("boards", {}).get(b, {}).get("accepted") is True for b in ("A","B"))
            counts[{0:"missing",1:"single_board",2:"dual_board"}[valid_boards]] += 1
            for board_name in ("A", "B"):
                if board_name not in boards:
                    missing.append({"case_id": record.get("case_id"), "reason": f"registered board {board_name} missing from baseline"})
                    continue
                row = _row(record, frame, board_name, boards[board_name], split)
                if row is not None:
                    if config and not numerical_errors:
                        # Night's archived pre-round contract: exact opt-out.
                        row['session'] = split + ':' + record.get('session_id', 'capture')
                    if board_name == 'B' and registration:
                        row['board'] = registration['case_board_B'][record['case_id']]
                    target.append(row); found += 1
            identities.extend((frame.get("detection") or {}).get("markers", {}).keys())
        if not found:
            missing.append({"case_id": record.get("case_id"), "reason": "no accepted wrist board observation"})

    source_files = {}
    for root in [*capture_roots, *controller_roots]:
        if root and root.exists():
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                source_files[str(root / path.relative_to(root)).replace("\\", "/")] = {
                    "root": str(root), "sha256": _sha(path), "bytes": path.stat().st_size
                }
    task = dict(baseline)
    task.update({
        "layered_error_model": config,
        "schema": 'ras/layered-input/1',
        "mode": "layered",
        "boards": boards,
        "board_registration": registration,
        "wrist_observation_coverage": coverage,
        "wrist": wrist,
        "markers": [],
        "marker_observations": marker_observations["train"],
        "holdout": {"wrist": holdout, "markers": [],
                     "marker_observations": marker_observations["holdout"]},
        "pose_folds": int(baseline.get("pose_folds", 4)),
        "provenance": {
            "capture_roots": [str(root) for root in capture_roots],
            "controller_roots": [str(root) for root in controller_roots],
            "capture_sha256": {str(root): _sha(root / "capture.json") for root in capture_roots},
            "plan_sha256": {str(root): _sha(root / "plan.json") for root in capture_roots},
            "baseline_sha256": _sha(baseline_path),
            "source_files": source_files,
            "source_plan_sha256": [plan.get("source_plan_sha256") for _, plan in plans],
            "pose_split": [{"case_id": r.get("case_id"), "pose_id": r.get("pose_id"), "split": r.get("split"), "arm": r.get("side"), **_session_provenance(r), "source_root": str(root)} for root, r in all_records],
            "finger_identities": sorted(set(identities)),
            "controller_files": sorted(source_files),
            "train_only_fit": True,
            "board_registration": registration,
            "capture_sessions": sorted({r.get("session_id", "capture") for _, r in all_records}),
        },
        "accepted": bool(wrist) and not missing,
        "acceptance_reasons": missing or (["no accepted wrist observations"] if not wrist else []),
        "missing": missing,
        "capture_roots": [str(root) for root in capture_roots],
        "controller_roots": [str(root) for root in controller_roots],
        "marker_observation_counts": {key: len(value) for key, value in marker_observations.items()},
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, task)
    return task
