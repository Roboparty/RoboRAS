"""Offline capture contract and pure device feedback conversion example."""
from ras.core.compat import schema_id as _schema_id
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .planning import _vector, freeze_cases


@dataclass(frozen=True)
class Readback:
    side: str
    q_rad: tuple[float, ...]
    gripper_mm: float
    monotonic_s: float
    source: str
    independent: bool = False

    def __post_init__(self):
        q = _vector(self.q_rad)
        if not self.side or not self.source or not np.isfinite([self.gripper_mm, self.monotonic_s]).all() or self.monotonic_s < 0:
            raise ValueError("readback requires named source, finite measured values and timestamp")
        if not isinstance(self.independent, bool):
            raise ValueError("independent must be an explicit boolean")
        object.__setattr__(self, "q_rad", tuple(float(x) for x in q))
        object.__setattr__(self, "gripper_mm", float(self.gripper_mm))
        object.__setattr__(self, "monotonic_s", float(self.monotonic_s))

    def to_dict(self):
        return dict(asdict(self), q_rad=list(self.q_rad))


@runtime_checkable
class RobotProtocol(Protocol):
    """Minimal robot-side READBACK boundary; callers own any external runtime.

    This readback contract exposes no control method. A runtime implementing
    this protocol must identify its measured source and timestamp clock domain.
    """
    def read_state(self, side: str) -> Readback:
        ...




@dataclass(frozen=True)
class CaptureGates:
    # Source config: settle_s=1.2, endpoint_error_rad=.005; source gripper check=2mm.
    settle_s: float = 1.2
    endpoint_error_rad: float = 0.005
    gripper_error_mm: float = 2.0
    required_roles: tuple[str, ...] = ("head", "left", "right")
    # Optional caller policy; historical polling period is not a worst-case gap.
    max_feedback_gap_s: float | None = None
    require_pose: bool = True
    require_independent_readback: bool = True

    def __post_init__(self):
        if not np.isfinite([self.settle_s, self.endpoint_error_rad, self.gripper_error_mm]).all() or self.settle_s < 1 or min(self.endpoint_error_rad, self.gripper_error_mm) < 0:
            raise ValueError("capture needs >=1s settling and nonnegative finite error gates")
        if self.max_feedback_gap_s is not None and (not np.isfinite(self.max_feedback_gap_s) or self.max_feedback_gap_s <= 0):
            raise ValueError("max_feedback_gap_s must be positive")
        if not self.required_roles or len(set(self.required_roles)) != len(self.required_roles):
            raise ValueError("required camera roles must be nonempty and unique")


def capture_ledger(cases, *, session_id, board_B_session):
    """Freeze all cases and openings before acquisition; preserve unfinished rows."""
    if not session_id or not board_B_session:
        raise ValueError("session and board-B placement session required")
    frozen = freeze_cases(cases)
    identifiers = [str(c["id"]) for c in frozen]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("case IDs must be unique")
    return dict(schema='ras/capture/1', session_id=str(session_id),
                board_B_session=str(board_B_session), cases=frozen,
                static_hold_s=1.2, observed=False, hardware_executed=False,
                requirements=["immobilize boards within placement session",
                              "illuminate targets and keep fingers facing observer",
                              "record actual feedback before and after each frame",
                              "use independent final readback; retain every failed/skipped/unfinished case",
                              "do not use finger tags as rigid joint-calibration targets"])


def _readback(value):
    return value if isinstance(value, Readback) else Readback(**value)


def validate_capture(record, *, gates=None):
    """Validate an offline static capture without sleeping, polling or controlling.

    Record keys: case_id, pose_id, split, session_id, board_B_session, side,
    requested_q_rad, optional requested_width_mm, feedback (Readback mappings),
    frames [{role, frame_number, monotonic_s, detection}], required_targets
    {role: [board name or global integer marker ID]}, independent_final_readback.
    All timestamps must share one monotonic clock. Feedback must bracket the
    entire static window and all frames. Every required frame/target must pass.
    """
    g = gates if isinstance(gates, CaptureGates) else CaptureGates(**(gates or {}))
    reasons = []
    for field in ("case_id", "pose_id", "split", "session_id", "board_B_session"):
        if not record.get(field):
            reasons.append("missing_" + field)
    side = record["side"]
    requested = _vector(record["requested_q_rad"])
    feedback = [_readback(v) for v in record.get("feedback", [])]
    feedback = [v for v in feedback if v.side == side]
    frames = list(record.get("frames", []))
    if not frames:
        reasons.append("missing_frames")
    times = []
    for frame in frames:
        t = float(frame["monotonic_s"])
        if not np.isfinite(t) or t < 0:
            raise ValueError("invalid frame timestamp")
        if not isinstance(frame["frame_number"], int) or frame["frame_number"] < 0:
            raise ValueError("frame_number must be a nonnegative integer")
        times.append(t)
    required = record.get("required_targets", {})
    for role in g.required_roles:
        rows = [f for f in frames if f["role"] == role]
        if not rows:
            reasons.append("missing_camera:" + role)
            continue
        if not required.get(role):
            reasons.append("missing_target_contract:" + role)
        for before, after in zip(rows, rows[1:]):
            if after["frame_number"] != before["frame_number"] + 1:
                reasons.append("frame_sequence_gap:" + role)
            if after["monotonic_s"] <= before["monotonic_s"]:
                reasons.append("frame_timestamp_order:" + role)
        for frame in rows:
            detection = frame.get("detection", {})
            if detection.get("duplicate_ids"):
                reasons.append("duplicate_global_id:" + role)
            for target in required.get(role, []):
                kind = "markers" if isinstance(target, int) else "boards"
                obs = detection.get(kind, {}).get(str(target))
                if not obs or obs.get("accepted") is not True:
                    reasons.append(f"detection_rejected:{role}:{target}")
                elif g.require_pose and obs.get("pose_status") != "solved":
                    reasons.append(f"pose_required:{role}:{target}")
    static_span, max_error, max_gap = None, None, None
    if len(feedback) < 2:
        reasons.append("insufficient_actual_feedback")
    elif times:
        ftimes = np.array([f.monotonic_s for f in feedback])
        if np.any(np.diff(ftimes) <= 0):
            reasons.append("feedback_timestamp_order")
        first, last = min(times), max(times)
        anchor = np.flatnonzero(ftimes <= first - g.settle_s)
        after = np.flatnonzero(ftimes >= last)
        if not len(anchor) or not len(after):
            reasons.append("feedback_does_not_bracket_static_window")
        else:
            window = feedback[int(anchor[-1]):int(after[0])+1]
            actual = np.array([_vector(f.q_rad, len(requested)) for f in window])
            max_error = float(np.max(np.abs(actual - requested)))
            static_span = float(first - window[0].monotonic_s)
            max_gap = float(np.max(np.diff([f.monotonic_s for f in window])))
            if max_error > g.endpoint_error_rad:
                reasons.append("joint_not_settled")
            if g.max_feedback_gap_s is not None and max_gap > g.max_feedback_gap_s:
                reasons.append("feedback_gap")
            if "requested_width_mm" in record:
                width = float(record["requested_width_mm"])
                if not np.isfinite(width):
                    raise ValueError("requested width must be finite")
                if max(abs(f.gripper_mm-width) for f in window) > g.gripper_error_mm:
                    reasons.append("gripper_not_settled")
    final = record.get("independent_final_readback")
    actual_final = None
    if final is not None:
        final = _readback(final)
        actual_final = final.to_dict()
        if final.side != side or not final.independent:
            reasons.append("final_readback_not_independent")
        if times and final.monotonic_s < max(times):
            reasons.append("final_readback_precedes_capture")
        if np.max(np.abs(_vector(final.q_rad, len(requested))-requested)) > g.endpoint_error_rad:
            reasons.append("final_readback_joint_error")
        if "requested_width_mm" in record and abs(final.gripper_mm-record["requested_width_mm"]) > g.gripper_error_mm:
            reasons.append("final_readback_gripper_error")
    elif g.require_independent_readback:
        reasons.append("missing_independent_final_readback")
    return dict(case_id=record.get("case_id"), pose_id=record.get("pose_id"), split=record.get("split"),
                accepted=not reasons, reasons=list(dict.fromkeys(reasons)), gates=asdict(g),
                static_span_s=static_span, maximum_joint_error_rad=max_error,
                maximum_feedback_gap_s=max_gap, actual_final_readback=actual_final,
                feedback_semantics="actual measured values; requested values retained separately",
                static_evidence="sampled readbacks; no continuous-state inference",
                hardware_executed=False)


# 旧导入路径兼容；设备数据格式集中在机器人实现中。
