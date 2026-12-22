"""Physical target specifications; configured lengths are in millimetres."""
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np


def default_spec():
    """Return the configured target data, never a robot-specific code branch."""
    from importlib.resources import files
    return json.loads(files(__package__).joinpath('default.json').read_text(encoding='utf-8'))


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def resolve_spec(spec=None):
    """Merge a mapping (or JSON file) with defaults; accept an outer targets key.

    YAML decoding belongs to the caller, keeping this package independent of YAML.
    Lists replace defaults; board mappings merge by name. IDs are global dictionary
    IDs; ChArUco chessboard corner IDs remain local to each board.
    """
    if isinstance(spec, (str, Path)):
        spec = json.loads(Path(spec).read_text(encoding="utf-8"))
    if spec is not None and not isinstance(spec, dict):
        raise ValueError("target spec must be a mapping or JSON path")
    override = (spec or {}).get("targets", spec or {})
    result = _merge(default_spec(), override)
    dictionary = get_dictionary(result)
    seen = set()
    for name, b in result["boards"].items():
        if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("board names must be filename-safe identifiers")
        for key in ("cols", "rows"):
            if not isinstance(b[key], int) or isinstance(b[key], bool) or b[key] < 2:
                raise ValueError(f"{name}.{key} must be an integer >= 2")
        if not np.isfinite([b["square_mm"], b["marker_mm"]]).all() or not 0 < b["marker_mm"] < b["square_mm"]:
            raise ValueError("require 0 < marker_mm < square_mm")
        if not isinstance(b["legacy_pattern"], bool):
            raise ValueError("legacy_pattern must be bool")
        ids = board_ids(b)
        _check_ids(ids, seen, dictionary.bytesList.shape[0])
        b["ids"] = [int(ids[0]), int(ids[-1])]
    for group in ("single_markers", "finger_markers"):
        for m in result[group]:
            _check_ids([m["id"]], seen, dictionary.bytesList.shape[0])
            if not np.isfinite(m["size_mm"]) or m["size_mm"] <= 0:
                raise ValueError("size_mm must be finite and positive")
    p = result["print"]
    if p["scale_percent"] != 100:
        raise ValueError("physical targets require scale_percent=100")
    if not np.isfinite([p["dpi"], p["quiet_zone_mm"]]).all() or p["dpi"] <= 0 or p["quiet_zone_mm"] <= 0:
        raise ValueError("dpi and quiet_zone_mm must be finite and positive")
    return result


def _check_ids(ids, seen, count):
    for mid in ids:
        if not isinstance(mid, (int, np.integer)) or isinstance(mid, bool) or not 0 <= mid < count:
            raise ValueError("marker ID outside dictionary")
        if int(mid) in seen:
            raise ValueError(f"duplicate global marker ID {mid}")
        seen.add(int(mid))


def get_dictionary(spec):
    name = spec["dictionary"]
    if not isinstance(name, str) or not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError("unknown ArUco dictionary")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def board_ids(board):
    first = board["first_id"]
    if not isinstance(first, int) or isinstance(first, bool):
        raise ValueError("first_id must be an integer")
    return np.arange(first, first + board["cols"] * board["rows"] // 2, dtype=np.int32)


def make_board(name, spec=None):
    """Construct OpenCV board in metres, with explicit global IDs and pattern."""
    spec = resolve_spec(spec)
    b = spec["boards"][name]
    board = cv2.aruco.CharucoBoard(
        (b["cols"], b["rows"]), b["square_mm"] / 1000,
        b["marker_mm"] / 1000, get_dictionary(spec), board_ids(b))
    board.setLegacyPattern(b["legacy_pattern"])
    return board


def measure_print(target, measured_x_mm, measured_y_mm=None, *, spec=None,
                  squares_x=1, squares_y=1, tolerance_mm=None):
    """Assess a ruler measurement; no unmeasured print is labelled verified.

    target is a board name or integer marker ID. For a board, measure across
    squares_x/squares_y squares to reduce ruler error. Tolerance is caller policy,
    not an invented source acceptance threshold; omit it for measurement only.
    """
    spec = resolve_spec(spec)
    if target in spec["boards"]:
        size = spec["boards"][target]["square_mm"]
    else:
        markers = spec["single_markers"] + spec["finger_markers"]
        matches = [m for m in markers if m["id"] == target]
        if not matches:
            raise ValueError("unknown measurement target")
        size = matches[0]["size_mm"]
        if squares_x != 1 or squares_y != 1:
            raise ValueError("marker measurements span exactly one black marker edge")
    if tolerance_mm is not None and (not np.isfinite(tolerance_mm) or tolerance_mm < 0):
        raise ValueError("tolerance_mm must be finite and nonnegative")
    axes = {}
    for axis, actual, count in [("x", measured_x_mm, squares_x), ("y", measured_y_mm, squares_y)]:
        if actual is None:
            continue
        if not isinstance(count, int) or isinstance(count, bool) or count < 1 or not np.isfinite(actual) or actual <= 0:
            raise ValueError("measurement must be positive; square count must be a positive integer")
        expected = size * count
        axes[axis] = dict(expected_mm=expected, measured_mm=float(actual),
                          scale=float(actual / expected), error_mm=float(actual - expected))
    if not axes:
        raise ValueError("at least one measured length is required")
    accepted = None if tolerance_mm is None else all(abs(a["error_mm"]) <= tolerance_mm for a in axes.values())
    return dict(target=target, axes=axes, tolerance_mm=tolerance_mm, accepted=accepted,
                status="measured_unassessed" if accepted is None else ("accepted" if accepted else "reprint"))
