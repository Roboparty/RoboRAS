"""Deterministic target detection and explicit quality gates."""
from .core import DetectionGates, detect_targets

def detect_board(image, board_name="A", spec=None, **camera):
    """CLI convenience wrapper; retain diagnostics and require calibrated pose.

    Returns the selected board observation, or an explicit rejection record.
    """
    camera.setdefault("gates", {"require_pose": True})
    result = detect_targets(image, spec=spec, board=board_name, **camera)
    obs = result["boards"].get(board_name)
    if obs is None:
        obs = dict(board=board_name, accepted=False, reasons=["insufficient_board_features"],
                   object_points_m=[], image_points_px=[], T_camera_board=None)
    return dict(obs, detected_global_ids=result["ids"], duplicate_ids=result["duplicate_ids"],
                rejected=result["rejected"])


def detect_markers(image, spec=None, **camera):
    """CLI convenience wrapper returning keyed marker observations and diagnostics."""
    camera.setdefault("gates", {"require_pose": True})
    result = detect_targets(image, spec=spec, **camera)
    return {"markers": result["markers"], "ids": result["ids"],
            "duplicate_ids": result["duplicate_ids"], "rejected": result["rejected"]}


__all__ = ["DetectionGates", "detect_targets", "detect_board", "detect_markers"]
