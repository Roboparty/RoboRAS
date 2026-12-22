"""Offline candidate ranking, projection and sampled clearance checks."""
from dataclasses import asdict, dataclass
from itertools import product

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..detect.core import camera_intrinsics
from ..targets import make_board, resolve_spec


def _vector(value, size=None, name="vector"):
    a = np.asarray(value, dtype=float)
    if a.ndim != 1 or not a.size or (size is not None and a.size != size) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite vector" + (f" of length {size}" if size else ""))
    return a


def _transform(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1]) or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-6):
        raise ValueError("rigid right-handed 4x4 transform required")
    return a


def _apply(T, points):
    return np.asarray(points, float) @ T[:3, :3].T + T[:3, 3]


@dataclass(frozen=True)
class PlanningGates:
    min_visible_corners: int = 8
    min_depth_m: float = 0.08
    image_margin_px: float = 25.0
    near_distance_min_m: float = 0.10
    near_distance_max_m: float = 0.25
    near_score_weight: float = 3.0
    collision_step_rad: float = 0.025
    clearance_m: float = 0.05
    uncertainty_margin_m: float = 0.035
    ordinary_clearance_m: float = 0.005
    self_clearance_m: float = 0.003
    min_joint_separation_rad: float = 0.30
    max_poses: int | None = None

    def __post_init__(self):
        for key, value in asdict(self).items():
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"invalid planning gate {key}")
        if self.collision_step_rad <= 0 or self.min_visible_corners < 1:
            raise ValueError("positive path step and corner count required")
        if self.near_distance_min_m > self.near_distance_max_m:
            raise ValueError("distance interval reversed")
        if self.max_poses is not None and (not isinstance(self.max_poses, int) or self.max_poses < 1):
            raise ValueError("max_poses must be a positive integer")


def predict_visibility(T_world_camera, camera, boards, *, spec=None, gates=None):
    """Predict chessboard corner coverage; geometric visibility excludes occlusion.

    boards maps names to {'T_world_board': matrix}; camera contains K, optional D
    and image_size [width,height]. All transforms and distances use metres.
    Board +z is the printed back side; its camera-facing direction is -z.
    """
    gates = gates if isinstance(gates, PlanningGates) else PlanningGates(**(gates or {}))
    spec = resolve_spec(spec)
    T = _transform(T_world_camera)
    K, D = camera_intrinsics(camera["K"], camera.get("D"))
    width, height = _vector(camera["image_size"], 2, "image_size")
    if min(width, height) <= 0:
        raise ValueError("positive image size required")
    inverse = np.linalg.inv(T)
    results, score = [], 0.0
    for name, b in boards.items():
        B = _transform(b["T_world_board"])
        obj = make_board(name, spec).getChessboardCorners().astype(float)
        world = _apply(B, obj)
        points = _apply(inverse, world)
        facing = float(np.dot(-B[:3, 2], T[:3, 3] - world.mean(axis=0))) > 0
        pixels = np.full((len(points), 2), np.nan)
        positive = points[:, 2] > gates.min_depth_m
        if np.any(positive):
            pixels[positive] = cv2.projectPoints(points[positive], np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        margin = gates.image_margin_px
        visible = positive & (pixels[:, 0] > margin) & (pixels[:, 0] < width - margin) & (pixels[:, 1] > margin) & (pixels[:, 1] < height - margin) & facing
        count = int(visible.sum())
        distance = float(np.linalg.norm(T[:3, 3] - world.mean(axis=0)))
        weight = gates.near_score_weight if gates.near_distance_min_m <= distance <= gates.near_distance_max_m else 1.0
        score += count * weight
        results.append(dict(board=name, corners=count, visible_corner_ids=np.flatnonzero(visible).tolist(),
                            distance_m=distance, front_facing=facing,
                            predicted_only=True, occlusion_checked=False))
    return dict(score=float(score), visible_corners=sum(r["corners"] for r in results),
                boards=results, accepted=any(r["corners"] >= gates.min_visible_corners for r in results),
                predicted_only=True)


def check_path(start, end, clearance, *, step_rad=0.025):
    """Check both endpoints and interpolants with an externally supplied evaluator.

    clearance(q) must return {safe: bool, minimum_margin_m: finite float, reasons:
    list}. Its margin already subtracts the required clearance and uncertainty.
    Sampling is explicitly NOT a continuous swept-volume proof.
    """
    start = _vector(start)
    end = _vector(end, len(start))
    if not np.isfinite(step_rad) or step_rad <= 0:
        raise ValueError("step_rad must be positive")
    count = max(2, int(np.ceil(np.max(np.abs(end - start)) / step_rad)) + 1)
    minimum, failures = None, []
    for index, alpha in enumerate(np.linspace(0, 1, count)):
        report = clearance((1 - alpha) * start + alpha * end)
        if not isinstance(report, dict) or not isinstance(report.get("safe"), (bool, np.bool_)):
            raise ValueError("clearance callback must return an explicit safe boolean")
        margin = float(report["minimum_margin_m"])
        if not np.isfinite(margin):
            raise ValueError("clearance callback must supply a finite margin")
        minimum = margin if minimum is None else min(minimum, margin)
        if not report["safe"] or margin < 0:
            failures.append(dict(sample=index, q_rad=((1-alpha)*start+alpha*end).tolist(),
                                 minimum_margin_m=margin, reasons=report.get("reasons", ["clearance"])))
    return dict(safe=not failures, samples=count, minimum_margin_m=minimum,
                failures=failures, sampling_step_rad=float(step_rad), continuous_collision_proof=False)


def freeze_cases(cases):
    """Freeze splits BEFORE filtering, grouping all openings of a mechanical pose.

    Default holdout is unique pose group order modulo four == zero; other groups
    are train, matching the package validation policy. Extra gripper openings do
    not advance the mechanical group order. Historical fit/validation labels
    remain explicit inputs and must be mapped by consumers if necessary.
    Provide pose_id to group externally frozen poses; otherwise exact q_rad and
    side determine the group. Conflicting explicit assignments are errors.
    """
    result, groups, q_groups = [], {}, {}
    for index, original in enumerate(cases):
        row = dict(original)
        q = _vector(row["q_rad"])
        qkey = (str(row.get("side", "")), tuple(float(x) for x in q))
        pose = str(row.get("pose_id", q_groups.get(qkey, f"pose_{len(groups):04d}")))
        if qkey in q_groups and q_groups[qkey] != pose:
            raise ValueError("same mechanical pose cannot use different pose IDs")
        q_groups[qkey] = pose
        identity = (str(row.get("side", "")), pose)
        group_index = groups[identity]["group_index"] if identity in groups else len(groups)
        split = row.get("split", groups.get(identity, {}).get("split",
                            "holdout" if group_index % 4 == 0 else "train"))
        if split not in ("fit", "train", "validation", "test", "holdout"):
            raise ValueError("unknown frozen case split")
        if identity in groups and (groups[identity]["split"] != split or groups[identity]["qkey"] != qkey):
            raise ValueError("pose group must keep one mechanical pose and one frozen split")
        groups[identity] = dict(split=split, qkey=qkey, group_index=group_index)
        row.update(q_rad=q.tolist(), pose_id=pose, split=split,
                   original_index=index, group_index=group_index,
                   status=row.get("status", "not_started"))
        result.append(row)
    return result


def select_identifiable_poses(rows, *, criterion="min_singular", max_poses=None, ridge=1e-9):
    """Greedily order visible candidates by a supplied sensitivity Jacobian.

    Each row is the tuple emitted by ``plan_capture`` and carries a finite
    ``jacobian`` or ``identifiability_jacobian`` matrix.  The caller still
    performs collision and return checks after this ordering.  A missing
    Jacobian disables the selector instead of inventing kinematic sensitivity.
    """
    if criterion not in ("min_singular", "d_opt"):
        raise ValueError("identifiability criterion must be min_singular or d_opt")
    if max_poses is not None and (not isinstance(max_poses, int) or max_poses < 1):
        raise ValueError("identifiability max_poses must be a positive integer")
    matrices = []
    for item in rows:
        matrix = item[3].get("jacobian", item[3].get("identifiability_jacobian"))
        if matrix is None:
            return dict(enabled=False, reason="jacobian_missing", order=rows, selected_ids=[])
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.size == 0 or not np.isfinite(matrix).all():
            raise ValueError("each identifiability jacobian must be a finite 2D matrix")
        matrices.append(matrix)
    width = matrices[0].shape[1]
    if any(matrix.shape[1] != width for matrix in matrices):
        raise ValueError("identifiability jacobians must have equal column counts")
    remaining = list(range(len(rows)))
    chosen, scores = [], []

    def score(indices):
        stacked = np.vstack([matrices[index] for index in indices]) if indices else np.zeros((0, width))
        if criterion == "d_opt":
            information = stacked.T @ stacked + ridge * np.eye(width)
            sign, logdet = np.linalg.slogdet(information)
            return (float(logdet) if sign > 0 else float("-inf"), float(np.linalg.norm(stacked)))
        singular = np.linalg.svd(stacked, compute_uv=False) if len(stacked) else np.zeros(0)
        rank = int(np.sum(singular > max(ridge, 1e-12)))
        minimum = float(singular[-1]) if len(singular) else 0.0
        return (rank, minimum, float(np.linalg.norm(stacked)))

    limit = len(rows) if max_poses is None else min(max_poses, len(rows))
    for _ in range(limit):
        candidates = []
        for index in remaining:
            value = score(chosen + [index])
            candidates.append((value, -int(rows[index][1]), index))
        _, _, index = max(candidates, key=lambda item: item[0:2])
        chosen.append(index)
        remaining.remove(index)
        scores.append(score(chosen))
    ordered = [rows[index] for index in chosen] + [rows[index] for index in remaining]
    return dict(enabled=True, criterion=criterion, order=ordered,
                selected_ids=[rows[index][3]["id"] for index in chosen],
                scores=[list(score) for score in scores],
                singular_values=list(np.linalg.svd(np.vstack([matrices[index] for index in chosen]), compute_uv=False)) if chosen else [])


def plan_capture(candidates, *, start_q_rad, lower_q_rad, upper_q_rad,
                 camera, boards, camera_pose, clearance, gates=None, spec=None,
                 identifiability=None, approach_direction=None,
                 approach_overshoot_rad=.02, repeats=1):
    """Select deterministic offline poses using caller FK and collision callbacks.

    Candidates are mappings {id, q_rad}; input order breaks equal-score ties.
    Rejections remain in the result. Connector starts at the last selected pose,
    and each candidate must have an independently checked return to start.
    Neither callbacks nor this function should perform I/O or robot commands.
    """
    gates = gates if isinstance(gates, PlanningGates) else PlanningGates(**(gates or {}))
    start = _vector(start_q_rad)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError('repeats must be a positive integer')
    direction = None if approach_direction is None else _vector(approach_direction, len(start))
    if direction is not None and (not np.all(np.isin(direction, [-1, 1])) or
            not np.isfinite(approach_overshoot_rad) or approach_overshoot_rad <= 0):
        raise ValueError('approach_direction must be +/-1 per joint with positive overshoot')
    lower, upper = _vector(lower_q_rad, len(start)), _vector(upper_q_rad, len(start))
    if np.any(lower > upper) or np.any(start < lower) or np.any(start > upper):
        raise ValueError("invalid joint limits or start outside limits")
    if not boards:
        raise ValueError("at least one known board transform required")
    rows, rejected, accepted, identifiers = [], [], [], set()
    start_check = check_path(start, start, clearance, step_rad=gates.collision_step_rad)
    for index, candidate in enumerate(freeze_cases(candidates)):
        cid = str(candidate["id"])
        if cid in identifiers:
            raise ValueError("candidate IDs must be unique")
        identifiers.add(cid)
        q = _vector(candidate["q_rad"], len(start))
        row = dict(candidate, id=cid, q_rad=q.tolist(), status="planned", predicted_only=True)
        if np.any(q < lower) or np.any(q > upper):
            rejected.append(dict(row, status="rejected", reasons=["joint_limits"]))
            continue
        T = _transform(camera_pose(q))
        visibility = predict_visibility(T, camera, boards, spec=spec, gates=gates)
        row.update(predicted_camera=T.tolist(), predicted_coverage=visibility)
        if not start_check["safe"]:
            rejected.append(dict(row, status="rejected", reasons=["start_clearance"]))
        elif not visibility["accepted"]:
            rejected.append(dict(row, status="rejected", reasons=["insufficient_predicted_visibility"]))
        else:
            rows.append((visibility["score"], index, q, row))
    identifiability_report = dict(enabled=False, reason="not_requested", selected_ids=[])
    ordered_rows = sorted(rows, key=lambda r: (-r[0], r[1]))
    if identifiability:
        options = dict(identifiability)
        options.setdefault("max_poses", gates.max_poses)
        identifiability_report = select_identifiable_poses(ordered_rows, **options)
        ordered_rows = identifiability_report.pop("order")
    last = start
    for _, _, q, row in ordered_rows:
        if gates.max_poses is not None and len(accepted) >= gates.max_poses:
            rejected.append(dict(row, status="not_selected", reasons=["pose_limit"]))
            continue
        if any(np.linalg.norm(q - np.asarray(r["q_rad"])) < gates.min_joint_separation_rad for r in accepted):
            rejected.append(dict(row, status="not_selected", reasons=["pose_redundancy"]))
            continue
        approach = q - direction*approach_overshoot_rad if direction is not None else q
        if np.any(approach < lower) or np.any(approach > upper):
            rejected.append(dict(row, status='rejected', reasons=['approach_joint_limits']))
            continue
        connector = check_path(last, approach, clearance, step_rad=gates.collision_step_rad)
        if direction is not None:
            inward = check_path(approach, q, clearance, step_rad=gates.collision_step_rad)
            repeated = check_path(q, approach, clearance, step_rad=gates.collision_step_rad)
            row.update(approach_q_rad=approach.tolist(), approach_direction=direction.tolist(),
                       approach_check=inward, repeat_approach_check=repeated)
            if not inward['safe'] or (repeats > 1 and not repeated['safe']):
                rejected.append(dict(row, status='rejected', reasons=['approach_clearance']))
                continue
        returning = check_path(q, start, clearance, step_rad=gates.collision_step_rad)
        row.update(path_check=connector, return_check=returning)
        if not connector["safe"] or not returning["safe"]:
            rejected.append(dict(row, status="rejected", reasons=["connector_clearance" if not connector["safe"] else "return_clearance"]))
            continue
        accepted.append(row)
        last = q
    if repeats > 1:
        from copy import deepcopy
        expanded = []
        for row in accepted:
            for i in range(repeats):
                r = deepcopy(row)
                r.update(id=row['id'] + f'/repeat-{i+1:03d}', source_candidate_id=row['id'],
                         repeat_index=i, repeat_count=repeats)
                if i:
                    r['path_check'] = (r['repeat_approach_check'] if direction is not None else
                                       check_path(r['q_rad'], r['q_rad'], clearance, step_rad=gates.collision_step_rad))
                expanded.append(r)
        accepted = expanded
    return dict(mode="offline", status="planned" if accepted else "no_admissible_candidates",
                accepted=accepted, rejected=rejected, start_check=start_check,
                final_return_check=check_path(last, start, clearance, step_rad=gates.collision_step_rad),
                gates=asdict(gates), candidate_count=len(identifiers), motion_implemented=False,
                identifiability=identifiability_report,
                limitations=["visibility predicts geometry, not observed detection or occlusion",
                             "sampled paths do not prove continuous collision clearance",
                             "clearance covers only supplied geometry and registration margin"])


def _bounds(body):
    low, high = _vector(body["lower_m"], 3), _vector(body["upper_m"], 3)
    if np.any(low > high):
        raise ValueError("AABB lower bound exceeds upper bound")
    return low, high


def _aabb_distance(a, b):
    gaps = np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0)
    return float(np.linalg.norm(gaps))


class OfflineKinematics:
    """Explicit revolute serial chain and conservative local-box collision proxies.

    frames[0] is the base. frames[i+1] = frames[i] @ T_parent_joint[i]
    @ rotation(axis[i], q[i]). Camera is frames[-1] @ T_tip_camera.
    No robot DH parameters, base poses or camera mounts are invented here.
    Static obstacles must include other arms, board/support and scene objects.
    Body flags: protected (default true), ignore_table (default false).
    """
    def __init__(self, data, gates=None):
        self.gates = gates if isinstance(gates, PlanningGates) else PlanningGates(**(gates or {}))
        self.base = _transform(data["T_world_base"])
        self.mount = _transform(data["T_tip_camera"])
        self.joints = []
        for joint in data["joints"]:
            axis = _vector(joint["axis"], 3)
            if np.linalg.norm(axis) <= 0:
                raise ValueError("joint axis cannot be zero")
            self.joints.append((_transform(joint["T_parent_joint"]), axis / np.linalg.norm(axis)))
        if not self.joints:
            raise ValueError("provide at least one joint")
        self.bodies = []
        for body in data["bodies"]:
            link = body["link_index"]
            if not isinstance(link, int) or not 0 <= link <= len(self.joints):
                raise ValueError("body link_index outside chain")
            low, high = _bounds(body)
            vertices = np.array(list(product(*zip(low, high))), float)
            self.bodies.append((body, vertices))
        if not self.bodies:
            raise ValueError("clearance cannot be evaluated without body geometry")
        self.obstacles = [(o["name"], _bounds(o)) for o in data["obstacles"]]
        self.table = data.get("table")
        if self.table is not None:
            normal = _vector(self.table["normal"], 3)
            norm = np.linalg.norm(normal)
            offset = float(self.table["offset_m"])
            if norm == 0 or not np.isfinite(offset):
                raise ValueError("invalid table plane")
            self.table = (normal / norm, offset / norm)
        if not self.obstacles and self.table is None:
            raise ValueError("provide obstacles or table; unknown scene is not clear")

    def frames(self, q):
        q = _vector(q, len(self.joints))
        frames = [self.base]
        for value, (origin, axis) in zip(q, self.joints):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            frames.append(frames[-1] @ origin @ rotation)
        return frames

    def camera_pose(self, q):
        return self.frames(q)[-1] @ self.mount

    def clearance(self, q):
        frames, boxes, checks = self.frames(q), [], []
        g = self.gates
        for body, vertices in self.bodies:
            points = _apply(frames[body["link_index"]], vertices)
            box = (points.min(axis=0), points.max(axis=0))
            required = (g.clearance_m if body.get("protected", True) else g.ordinary_clearance_m) + g.uncertainty_margin_m
            boxes.append((body, box))
            for name, obstacle in self.obstacles:
                d = _aabb_distance(box, obstacle)
                checks.append(dict(pair=[body["name"], name], actual_m=d, required_m=required, margin_m=d-required))
            if self.table is not None and not body.get("ignore_table", False):
                normal, offset = self.table
                d = float(np.min(points @ normal + offset))
                checks.append(dict(pair=[body["name"], "table"], actual_m=d, required_m=required, margin_m=d-required))
        # Same rigid wrist assemblies and near neighbours are excluded as in the
        # source's link-order check; separate non-neighbour proxies are checked.
        for i, (body, box) in enumerate(boxes):
            for other, otherbox in boxes[i+1:]:
                if abs(body["link_index"] - other["link_index"]) <= 2:
                    continue
                d = _aabb_distance(box, otherbox)
                checks.append(dict(pair=[body["name"], other["name"]], actual_m=d,
                                   required_m=g.self_clearance_m, margin_m=d-g.self_clearance_m))
        if not checks:
            raise ValueError("no clearance pairs evaluated")
        limiting = min(checks, key=lambda c: c["margin_m"])
        failed = [c for c in checks if c["margin_m"] < 0 or c["actual_m"] <= 0]
        return dict(safe=not failed, minimum_margin_m=float(limiting["margin_m"]),
                    reasons=["clearance:" + ":".join(c["pair"]) for c in failed],
                    limiting_clearance=limiting, geometry="conservative_transformed_AABB")


def plan_from_dict(payload):
    """JSON CLI entry; see OfflineKinematics for the explicit chain contract."""
    data = dict(payload)
    model = OfflineKinematics(data.pop("kinematics"), data.get("gates"))
    result = plan_capture(**data, camera_pose=model.camera_pose, clearance=model.clearance)
    result["geometry"] = "conservative_transformed_AABB"
    return result


def plan_candidates(**input_data):
    """Keyword compatibility entry for the file-only plan CLI."""
    return plan_from_dict(input_data)
