"""Offline dual-board coverage policy from REPORT-mount_zh.md/resume 4 and
REPORT-bracket-history_zh.md/resume 6. No acquisition or device access.
"""
import math


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_wrist_coverage(records, *, board_normal_angle_deg, lighting_stable,
                         required_arms=("left", "right")):
    """Check archived pilot frames before capture, then the full frozen dataset.

    Each record has arm, pose_id, split and boards, with A/B in the SAME frame.
    Each board has corners, pnp_rms_px and positive_depth. Mechanical pose IDs
    must be frozen by the caller; repeated frames/openings never add poses.
    Requires >=30 dual-board poses per arm, training and holdout support, stable
    lighting and nonparallel board normals. This is coverage, not a rank proof.
    A small pilot reports missing coverage; it cannot certify a full session.
    """
    if not required_arms or len(set(required_arms)) != len(required_arms):
        raise ValueError("required arms must be nonempty and unique")
    records = list(records)
    reasons, by_arm = [], {}
    if not _number(board_normal_angle_deg) or not 0 < board_normal_angle_deg < 180:
        reasons.append("noncoplanar_boards_required")
    if lighting_stable is not True:
        reasons.append("stable_lighting_required")

    def quality(board):
        count, rms = board.get("corners"), board.get("pnp_rms_px")
        return (isinstance(count, int) and not isinstance(count, bool) and count >= 12
                and _number(rms) and 0 <= rms <= 1.5
                and board.get("positive_depth") is True)

    for arm in required_arms:
        poses, splits = {"train": set(), "holdout": set()}, {}
        board_poses = {"A": set(), "B": set()}
        for row in records:
            if row.get("arm") != arm:
                continue
            pose, split = row.get("pose_id"), row.get("split")
            if not isinstance(pose, str) or not pose or split not in poses:
                reasons.append(f"invalid_pose_identity:{arm}")
                continue
            if pose in splits and splits[pose] != split:
                reasons.append(f"split_conflict:{arm}:{pose}")
            splits[pose] = split
            boards = row.get("boards", {})
            good = {name: quality(boards.get(name) or {}) for name in board_poses}
            for name in board_poses:
                if good[name]:
                    board_poses[name].add(pose)
            if all(good.values()):
                poses[split].add(pose)
        count = len(poses["train"] | poses["holdout"])
        if count < 30:
            reasons.append(f"insufficient_dual_board_poses:{arm}")
        for split in poses:
            if not poses[split]:
                reasons.append(f"missing_dual_board_{split}:{arm}")
        by_arm[arm] = dict(qualified_board_poses={k: len(v) for k, v in board_poses.items()},
                           simultaneous_dual_board_poses=count,
                           train_poses=len(poses["train"]), holdout_poses=len(poses["holdout"]))
    return dict(accepted=not reasons, reasons=list(dict.fromkeys(reasons)), by_arm=by_arm,
                minimum_poses_per_arm=30, minimum_corners=12, maximum_pnp_rms_px=1.5,
                board_normal_angle_deg=board_normal_angle_deg, hardware_executed=False)
