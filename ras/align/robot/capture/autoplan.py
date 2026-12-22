"""Automatic workcell survey and wrist pose generation; offline, never commands motion.

World is the Board A pattern frame: +z points into the table, so base/head heights
are negative. The output plan is the same frozen contract ``capture-run`` consumes.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from ras.align.robot.detect import detect_board
from ras.align.robot.detect.core import camera_intrinsics
from ras.align.robot.targets import make_board, resolve_spec
from ras.align.robot.capture.planning import PlanningGates, _transform, _vector, plan_capture, select_identifiable_poses

WORKCELL_SCHEMA = 'ras/workcell/1'
SEEDS_SCHEMA = 'ras/seed-poses/1'
PLAN_SCHEMA = 'ras/auto-plan/1'
ARMS = ('left', 'right')
# Head site gates and wrist single-board gates of the frozen capture protocol.
HEAD_MIN_CORNERS = {'A': 16, 'B': 10}
MAX_RMS_PX = 1.5
MIN_BOARD_CORNERS = 12


@dataclass(frozen=True)
class AutoPlanConfig:
    seed: int = 20261110
    views_per_arm: int = 5000
    distance_m: tuple[float, float] = (.24, .60)
    max_tilt_deg: float = 72.
    roll_jitter_deg: float = 25.
    focus_jitter_m: float = .07
    ik_iterations: int = 80
    ik_position_m: float = .06
    ik_rotation_rad: float = .35
    seed_perturbations: int = 400
    seed_sigma_rad: float = .10
    expansion_rounds: int = 12
    expansion_count: int = 2000
    expansion_sigma_rad: float = .08
    joint_margin_rad: float = .08
    # Predicted margin above the 12-corner capture gate; robust count is the worst
    # case over base-pose perturbations of the stated uncertainty.
    min_board_corners: int = 16
    min_robust_corners: int = MIN_BOARD_CORNERS
    max_view_angle_deg: float = 60.
    min_square_px: float = 14.
    # Archived Piper wrist views keep corners only above 57-71% of the image height
    # (gripper occlusion); .60 best matches their counts. Use 1 for an unobstructed camera.
    wrist_usable_height: float = .60
    image_margin_px: float = 25.
    base_uncertainty_m: float = .03
    base_uncertainty_rad: float = .03
    train_per_arm: int = 36
    holdout_per_arm: int = 12
    oversample: float = 1.2
    pool_size: int = 260
    refill_rounds: int = 8
    criterion: str = 'd_opt'
    min_joint_separation_rad: float = .20
    link_radius_m: float = .05
    gripper_length_m: float = .16
    gripper_radius_m: float = .055
    camera_radius_m: float = .05
    cross_arm_m: float = .035

    def __post_init__(self):
        if self.criterion not in ('min_singular', 'd_opt'):
            raise ValueError('criterion must be min_singular or d_opt')
        if self.min_robust_corners < MIN_BOARD_CORNERS or self.min_board_corners < self.min_robust_corners:
            raise ValueError('generated poses must keep the 12-corner capture gate')
        if self.train_per_arm < 1 or self.holdout_per_arm < 0 or self.oversample < 1:
            raise ValueError('invalid pose counts')
        if self.distance_m[0] <= 0 or self.distance_m[0] >= self.distance_m[1]:
            raise ValueError('invalid camera distance interval')
        if not 0 < self.wrist_usable_height <= 1:
            raise ValueError('wrist_usable_height must lie in (0,1]')


def sha256_json(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def nominal_mount(spec, arm):
    """Mount initial value from RobotSpec without loading wrist meshes."""
    config = spec.cameras[arm].config
    if config.get('T_parent_camera_cv') is not None:
        return _transform(config['T_parent_camera_cv'])
    geometry = config.get('wrist_geometry')
    if not geometry:
        raise ValueError(arm + '：RobotSpec 缺少腕部相机安装初值')
    return _transform(geometry['housing']['T_parent_mesh']) @ _transform(geometry['T_housing_camera_cv'])


def joint_bounds(spec, arm, firmware=None):
    joints = spec.arms[arm].joints
    lower = np.array([-np.inf if j.lower_rad is None else j.lower_rad for j in joints])
    upper = np.array([np.inf if j.upper_rad is None else j.upper_rad for j in joints])
    if spec.name == 'piper':
        from ras.robots.piper.limits import SPEC_DEG
        table = np.deg2rad(SPEC_DEG)
        lower, upper = np.maximum(lower, table[:, 0]), np.minimum(upper, table[:, 1])
    if firmware is not None:
        lower = np.maximum(lower, _vector(firmware['lower_rad'], len(joints)))
        upper = np.minimum(upper, _vector(firmware['upper_rad'], len(joints)))
    if not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
        raise ValueError(arm + '：需要有限的关节限位；请在 RobotSpec 或 workcell 中提供')
    return lower, upper


def _base_from_guess(entry, T_world_head):
    """Accept a measured extrinsic or a tape-measured position and yaw."""
    if 'T_world_base' in entry:
        return _transform(entry['T_world_base']), 'T_world_base'
    for key in ('T_head_base', 'T_camera_base'):
        if key in entry:
            return T_world_head @ _transform(entry[key]), key
    for key in ('T_base_head', 'T_base_camera'):
        if key in entry:
            return T_world_head @ np.linalg.inv(_transform(entry[key])), key
    if 'xyz_m' in entry:
        # Nominal mounting: base +z up (world -z), base +x towards world -y.
        nominal = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
        yaw = np.deg2rad(float(entry.get('yaw_deg', 0.)))
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([0, 0, -yaw]).as_matrix() @ nominal
        T[:3, 3] = _vector(entry['xyz_m'], 3, 'xyz_m')
        return T, 'tape_xyz_yaw'
    raise ValueError('base guess needs T_world_base, T_head_base, T_base_head or xyz_m')


def _pose_spread(reference, transforms):
    inverse = np.linalg.inv(reference)
    deltas = [inverse @ T for T in transforms]
    return (max([float(np.linalg.norm(d[:3, 3])) for d in deltas] or [0.]),
            max([float(Rotation.from_matrix(d[:3, :3]).magnitude()) for d in deltas] or [0.]))


def survey_workcell(head_images, cameras, base_guess, spec, *, targets=None, hardware=None,
                    obstacles=None, hardware_executed=False, source='replay'):
    """Register the boards from static head frames and bind arm initial values.

    Rejections stay in the returned document; ``auto-plan`` refuses it unless accepted.
    """
    if not head_images:
        raise ValueError('至少需要一帧头部图像')
    if set(cameras) < {'head', *ARMS}:
        raise ValueError('cameras 需要 head/left/right 的 K、D 和 image_size')
    for role, camera in cameras.items():
        camera_intrinsics(camera['K'], camera.get('D'))
        if len(camera['image_size']) != 2:
            raise ValueError(role + '：image_size 需要 [width, height]')
    gates = dict(min_charuco_corners=6, max_rms_px=MAX_RMS_PX, allow_board_marker_fallback=False, require_pose=True)
    head, observations = cameras['head'], []
    for index, image in enumerate(head_images):
        row = dict(frame=index, boards={})
        for name in ('A', 'B'):
            found = detect_board(image, name, targets, K=head['K'], D=head.get('D'), gates=gates)
            count = len(found.get('object_points_m') or [])
            usable = bool(found['accepted'] and found.get('T_camera_board') is not None
                          and count >= HEAD_MIN_CORNERS[name])
            row['boards'][name] = dict(accepted=usable, corners=count, rms_px=found.get('rms_px'),
                                       reasons=found.get('reasons', []), T_camera_board=found.get('T_camera_board'))
        observations.append(row)
    usable = [r for r in observations if r['boards']['A']['accepted'] and r['boards']['B']['accepted']]
    reasons, boards, T_world_head, arms = [], {}, None, {}
    if not usable:
        for name in ('A', 'B'):
            best = max(r['boards'][name]['corners'] for r in observations)
            reasons.append(f'head_board_{name}_below_gate:{best}/{HEAD_MIN_CORNERS[name]}')
    else:
        best = min(usable, key=lambda r: r['boards']['A']['rms_px'] + r['boards']['B']['rms_px'])
        T_head_A = _transform(best['boards']['A']['T_camera_board'])
        T_head_B = _transform(best['boards']['B']['T_camera_board'])
        T_world_head = np.linalg.inv(T_head_A)
        T_world_B = T_world_head @ T_head_B
        boards = dict(A=dict(T_world_board=np.eye(4).tolist()), B=dict(T_world_board=T_world_B.tolist()))
        spread_t, spread_r = _pose_spread(T_head_A, [_transform(r['boards']['A']['T_camera_board']) for r in usable])
        if spread_t > .002 or spread_r > np.deg2rad(1):
            reasons.append('head_or_board_moved_between_frames')
        if T_world_head[2, 3] >= 0:
            reasons.append('head_camera_below_board_A')
        angle = float(np.degrees(np.arccos(np.clip(abs(T_world_B[:3, 2] @ [0, 0, 1]), -1, 1))))
        if angle < 15:
            reasons.append('board_B_not_inclined')
        for arm in ARMS:
            if arm not in base_guess:
                reasons.append('missing_base_guess:' + arm)
                continue
            T_base, origin = _base_from_guess(base_guess[arm], T_world_head)
            tilt = float(np.degrees(np.arccos(np.clip(T_base[:3, 2] @ [0, 0, -1], -1, 1))))
            if tilt > 20:
                reasons.append(f'base_orientation_implausible:{arm}:{tilt:.1f}deg')
            arms[arm] = dict(T_world_base=T_base.tolist(), base_source=origin,
                             T_link_camera=(base_guess[arm].get('T_link_camera') or nominal_mount(spec, arm).tolist()),
                             T_link_camera_source='base_guess' if base_guess[arm].get('T_link_camera') else 'robot_spec_nominal')
    for row in observations:
        for board in row['boards'].values():
            board.pop('T_camera_board')
    obstacles = list(obstacles or [])
    if T_world_head is not None:
        p = T_world_head[:3, 3]
        half = np.array([.06, .06, .06])
        obstacles = [dict(name='head_camera', lower_m=(p - half).tolist(), upper_m=(p + half).tolist()),
                     dict(name='head_column', lower_m=[float(p[0]) - .05, float(p[1]) - .05, float(p[2]) - .15],
                          upper_m=[float(p[0]) + .05, float(p[1]) + .05, 0.])] + obstacles
    return dict(schema=WORKCELL_SCHEMA, units=dict(length='m', angle='rad'), world_frame='board_A_pattern_z_into_table',
                robot=spec.name, source=source, hardware_executed=bool(hardware_executed), motion_commanded=False,
                accepted=not reasons, reasons=reasons, cameras=cameras,
                T_world_head=None if T_world_head is None else T_world_head.tolist(),
                boards=boards, arms=arms, table=dict(normal=[0., 0., -1.], offset_m=0.),
                obstacles=obstacles, hardware=hardware or {}, targets=targets,
                survey=dict(frames=len(head_images), observations=observations,
                            base_uncertainty_m=float(base_guess.get('uncertainty_m', .03)),
                            base_uncertainty_rad=float(base_guess.get('uncertainty_rad', .03))))


class ChainModel:
    """Batched FK/Jacobian over the RobotSpec chain, in the base frame."""
    def __init__(self, chain):
        self.origins, self.axes, self.tips = np.asarray(chain.origins), np.asarray(chain.axes), np.asarray(chain.tips)
        self.n = len(self.axes)

    @staticmethod
    def _rotation(axis, angle):
        c, s = np.cos(angle), np.sin(angle)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        T = np.tile(np.eye(4), (len(angle), 1, 1))
        T[:, :3, :3] = np.eye(3) + s[:, None, None] * K + (1 - c)[:, None, None] * (K @ K)
        return T

    def frames(self, q):
        q = np.atleast_2d(q)
        T = np.tile(np.eye(4), (len(q), self.n + 1, 1, 1))
        for j in range(self.n):
            T[:, j + 1] = T[:, j] @ self.origins[j] @ self._rotation(self.axes[j], q[:, j]) @ self.tips[j]
        return T

    def forward_jacobian(self, q):
        q = np.atleast_2d(q)
        T, zs, ps = np.tile(np.eye(4), (len(q), 1, 1)), [], []
        for j in range(self.n):
            T = T @ self.origins[j]
            zs.append(T[:, :3, :3] @ self.axes[j])
            ps.append(T[:, :3, 3].copy())
            T = T @ self._rotation(self.axes[j], q[:, j]) @ self.tips[j]
        z, p = np.stack(zs, 1), np.stack(ps, 1)
        J = np.concatenate([np.cross(z, T[:, None, :3, 3] - p), z], axis=2).transpose(0, 2, 1)
        return T, J

    def solve_ik(self, targets, starts, lower, upper, *, iterations=80, damping=.03):
        """Damped least squares clamped to limits; returns q and pose errors."""
        q = np.clip(starts, lower, upper)
        for _ in range(iterations):
            T, J = self.forward_jacobian(q)
            dp = targets[:, :3, 3] - T[:, :3, 3]
            dr = Rotation.from_matrix(targets[:, :3, :3] @ T[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
            error = np.concatenate([dp, dr], axis=1)
            JJ = J @ J.transpose(0, 2, 1) + damping ** 2 * np.eye(6)
            step = (J.transpose(0, 2, 1) @ np.linalg.solve(JJ, error[..., None]))[..., 0]
            norm = np.max(np.abs(step), axis=1, keepdims=True)
            q = np.clip(q + step * np.minimum(1, .2 / np.maximum(norm, 1e-9)), lower, upper)
        T, _ = self.forward_jacobian(q)
        position = np.linalg.norm(targets[:, :3, 3] - T[:, :3, 3], axis=1)
        rotation = np.linalg.norm(Rotation.from_matrix(targets[:, :3, :3] @ T[:, :3, :3].transpose(0, 2, 1)).as_rotvec(), axis=1)
        return q, position, rotation


class SphereClearance:
    """Sphere-swept links against the table, boxes, other arm and non-neighbour links.

    A pair already closer than its gate at home keeps the home distance as its gate,
    so the shared q=0 parking pose stays admissible without loosening any other pair.
    Sampled spheres are an approximation, never a continuous collision proof.
    """
    def __init__(self, model, T_world_base, T_link_camera, table, obstacles, config, gates, home=None, other=None, bounds=None):
        self.model, self.base, self.config, self.gates = model, T_world_base, config, gates
        self.table = table
        self.obstacles = [(o['name'], np.asarray(o['lower_m'], float), np.asarray(o['upper_m'], float)) for o in obstacles]
        self.other = None if other is None else (np.asarray(other[0], float), np.asarray(other[1], float))
        centers, radii, groups = [], [], []

        def add(group, a, b, radius):
            count = max(2, int(np.ceil(np.linalg.norm(b - a) / max(radius, .02))) + 1)
            for t in np.linspace(0, 1, count):
                centers.append(a + (b - a) * t); radii.append(radius); groups.append(group)
        add(0, np.zeros(3), model.origins[0][:3, 3], .06)
        for j in range(model.n - 1):
            add(j + 1, np.zeros(3), model.origins[j + 1][:3, 3], config.link_radius_m)
        add(model.n, np.zeros(3), np.array([0, 0, config.gripper_length_m]), config.gripper_radius_m)
        camera = T_link_camera[:3, 3]
        add(model.n, camera, camera + T_link_camera[:3, 2] * .02, config.camera_radius_m)
        self.centers, self.radii, self.groups = np.array(centers), np.array(radii), np.array(groups)
        self.relaxed, self.ignored = {}, set()
        if bounds is not None:
            # Like an SRDF "always close" list: serial neighbours in the compact wrist
            # overlap in every posture, so that pair carries no information.
            samples = np.random.default_rng(0).uniform(bounds[0], bounds[1], (512, model.n))
            for name, group, value in self._distances(samples):
                if name.startswith('self:') and np.mean(value < self._required(name)) >= .9:
                    self.ignored.add((name, group))
        if home is not None:
            home = np.atleast_2d(home)
            for name, group, value in self._distances(home):
                required = self._required(name)
                if value[0] < required:
                    self.relaxed[(name, group)] = float(value[0] - .002)

    def _required(self, name):
        g = self.gates
        if name.startswith('self:'):
            return g.self_clearance_m
        if name == 'other_arm':
            return self.config.cross_arm_m
        return g.clearance_m + g.uncertainty_margin_m

    def world_spheres(self, q):
        frames = self.model.frames(q)[:, self.groups]
        homogeneous = np.c_[self.centers, np.ones(len(self.centers))]
        return ((self.base @ frames) @ homogeneous[..., None])[..., :3, 0]

    def _distances(self, q):
        centers = self.world_spheres(q)
        names = np.unique(self.groups)
        normal, offset = np.asarray(self.table['normal'], float), float(self.table['offset_m'])
        for group in names:
            index = np.flatnonzero(self.groups == group)
            c, r = centers[:, index], self.radii[index]
            if group >= 2:
                yield 'table', int(group), np.min(c @ normal + offset - r, axis=1)
            for name, low, high in self.obstacles:
                gap = np.linalg.norm(np.maximum(np.maximum(low - c, c - high), 0), axis=2)
                yield name, int(group), np.min(gap - r, axis=1)
            if self.other is not None:
                d = np.linalg.norm(c[:, :, None] - self.other[0][None, None], axis=3) - r[:, None] - self.other[1][None]
                yield 'other_arm', int(group), np.min(d, axis=(1, 2))
            for other in names[names > group + 1]:
                if (f'self:{other}', int(group)) in self.ignored:
                    continue
                second = np.flatnonzero(self.groups == other)
                d = np.linalg.norm(c[:, :, None] - centers[:, second, None].transpose(0, 2, 1, 3), axis=3)
                yield f'self:{other}', int(group), np.min(d - r[:, None] - self.radii[second][None], axis=(1, 2))

    def margins(self, q, chunk=512):
        q = np.atleast_2d(q)
        out = np.full(len(q), np.inf)
        for start in range(0, len(q), chunk):
            part = q[start:start + chunk]
            for name, group, value in self._distances(part):
                required = self.relaxed.get((name, group), self._required(name))
                out[start:start + chunk] = np.minimum(out[start:start + chunk], value - required)
        return out

    def camera_pose_fn(self, mount):
        return lambda q: self.base @ self.model.frames(q)[0, -1] @ mount

    def clearance(self, q):
        checks = [(name, group, float(value[0]), self.relaxed.get((name, group), self._required(name)))
                  for name, group, value in self._distances(np.asarray(q, float))]
        name, group, distance, required = min(checks, key=lambda c: c[2] - c[3])
        failed = [f'clearance:link{g}:{n}' for n, g, d, r in checks if d < r]
        return dict(safe=not failed, minimum_margin_m=distance - required, reasons=failed,
                    limiting_clearance=dict(pair=[f'link{group}', name], actual_m=distance, required_m=required),
                    geometry='sampled_link_spheres')


class VisibilityModel:
    """Vectorised dual-board prediction, equivalent to predict_visibility plus gates."""
    def __init__(self, camera, boards, targets, config):
        self.K, D = camera_intrinsics(camera['K'], camera.get('D'))
        self.D = np.r_[D, np.zeros(5)][:5]
        self.size = np.asarray(camera['image_size'], float)
        self.config = config
        spec = resolve_spec(targets)
        self.boards = []
        for name in ('A', 'B'):
            T = _transform(boards[name]['T_world_board'])
            cvboard = make_board(name, spec)
            corners = cvboard.getChessboardCorners().astype(float)
            markers = np.asarray(cvboard.getObjPoints(), float)
            square = spec['boards'][name]['square_mm'] / 1000.
            world = corners @ T[:3, :3].T + T[:3, 3]
            marker_world = markers.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
            # ChArUco interpolates a corner only from its two adjacent detected markers.
            adjacent = np.linalg.norm(corners[:, None, :2] - markers.mean(axis=1)[None, :, :2], axis=2) <= .75 * square
            self.boards.append(dict(name=name, T=T, world=world, marker_world=marker_world, adjacent=adjacent,
                                    normal=-T[:3, 2], center=world.mean(axis=0), square=square))

    def corners(self, T_world_camera):
        """Corner counts per pose and board: visible, in-frame, facing and not too oblique."""
        T = np.asarray(T_world_camera)
        counts = np.zeros((len(T), 2), int)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        k1, k2, p1, p2, k3 = self.D
        margin = self.config.image_margin_px
        v_max = min(self.size[1] - margin, self.size[1] * self.config.wrist_usable_height)
        inverse = np.linalg.inv(T)

        def in_view(points):
            p = inverse[:, :3, :3] @ points.T + inverse[:, :3, 3, None]
            x, y, z = p[:, 0], p[:, 1], p[:, 2]
            positive = z > .08
            safe = np.where(positive, z, 1.)
            a, c = x / safe, y / safe
            r2 = a * a + c * c
            factor = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
            u = fx * (a * factor + 2 * p1 * a * c + p2 * (r2 + 2 * a * a)) + cx
            v = fy * (c * factor + p1 * (r2 + 2 * c * c) + 2 * p2 * a * c) + cy
            return positive & (u > margin) & (u < self.size[0] - margin) & (v > margin) & (v < v_max)

        for b, board in enumerate(self.boards):
            markers_seen = in_view(board['marker_world']).reshape(len(T), -1, 4).all(axis=2)
            supported = (markers_seen.astype(int) @ board['adjacent'].T.astype(int)) >= 2
            visible = in_view(board['world']) & supported
            ray = T[:, :3, 3] - board['center']
            distance = np.linalg.norm(ray, axis=1)
            angle = np.degrees(np.arccos(np.clip(ray @ board['normal'] / np.maximum(distance, 1e-9), -1, 1)))
            square_px = fx * board['square'] / np.maximum(distance, 1e-3)
            allowed = (angle <= self.config.max_view_angle_deg) & (square_px >= self.config.min_square_px)
            counts[:, b] = np.where(allowed, visible.sum(axis=1), 0)
        return counts

    def perturbations(self, base_position, rotation_rad, translation_m):
        """Signed translations and rotations of the camera pose about the arm base."""
        deltas = []
        for i in range(3):
            for sign in (-1, 1):
                D = np.eye(4); D[i, 3] = sign * translation_m
                deltas.append(D)
                R = np.eye(4); R[:3, :3] = Rotation.from_rotvec(np.eye(3)[i] * sign * rotation_rad).as_matrix()
                R[:3, 3] = base_position - R[:3, :3] @ base_position
                deltas.append(R)
        return np.array(deltas)


def _sample_views(rng, board_model, wrist_cam, config, count):
    """Camera poses above the table looking at a point between both board centres."""
    a, b = board_model.boards[0]['center'], board_model.boards[1]['center']
    span = b - a
    alpha = rng.uniform(0, 1, count)
    focus = a + np.outer(alpha, span) + rng.normal(0, config.focus_jitter_m, (count, 3)) * [1, 1, .25]
    polar = np.radians(config.max_tilt_deg) * np.sqrt(rng.uniform(0, 1, count))
    azimuth = rng.uniform(-np.pi, np.pi, count)
    # World +z points down into the table; the camera stays on the -z side.
    direction = np.c_[np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), -np.cos(polar)]
    distance = rng.uniform(*config.distance_m, count)
    position = focus + direction * distance[:, None]
    z = (focus - position) / distance[:, None]
    # Align the wide image axis with the board-to-board baseline, either sign.
    sign = rng.choice([-1., 1.], count)
    x = sign[:, None] * (span - (z @ span)[:, None] * z)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=2)
    roll = np.radians(config.roll_jitter_deg) * rng.uniform(-1, 1, count)
    # Move the focus into the part of the image the gripper leaves free.
    target_v = wrist_cam['image_size'][1] * config.wrist_usable_height / 2
    pitch = np.arctan((target_v - wrist_cam['K'][1][2]) / wrist_cam['K'][1][1]) + rng.uniform(-.06, .06, count)
    R = R @ Rotation.from_euler('zx', np.c_[roll, pitch]).as_matrix()
    T = np.tile(np.eye(4), (count, 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, position
    return T


def _ik_starts(model, targets, lower, upper, seeds):
    p = targets[:, :3, 3]
    j1 = np.arctan2(p[:, 1], p[:, 0])
    rows = [np.c_[j1, np.full(len(p), j2), np.full(len(p), j3), np.full(len(p), j4), np.full(len(p), .6), np.zeros(len(p))]
            for j2, j3 in ((.6, -.8), (1.2, -1.4), (.9, -1.1)) for j4 in (-.7, .2)]
    for seed in seeds:
        rows.append(np.tile(seed, (len(p), 1)))
    return np.clip(np.stack(rows, axis=1), lower, upper)


def _farthest_first(points, count, *, start=None):
    n = len(points)
    if n == 0:
        return np.zeros(0, int)
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1))) if start is None else start]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < min(count, n):
        index = int(np.argmax(distance))
        chosen.append(index)
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    return np.array(chosen, int)


# Parameter scales follow the layered prior widths: base/mount m, rad; zeros and posture rad.
_SCALES = np.r_[[.02] * 3, [.01] * 3, [.01] * 3, [.01] * 3, [.01] * 4, [.01] * 2]


def _identifiability_jacobians(model, q, base, mount, boards, K, D):
    """Pixel sensitivity of both boards to base, mount, J2-J5 zeros and posture."""
    from ras.align.robot.capture.planning import _apply
    K, D = np.asarray(K), np.r_[D, np.zeros(5)][:5]
    points = np.concatenate([b['world'][np.linspace(0, len(b['world']) - 1, 8, dtype=int)] for b in boards])

    def project(T):
        p = _apply(np.linalg.inv(T), points)
        a, c = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        r2 = a * a + c * c
        factor = 1 + D[0] * r2 + D[1] * r2 ** 2 + D[4] * r2 ** 3
        return np.c_[K[0, 0] * (a * factor + 2 * D[2] * a * c + D[3] * (r2 + 2 * a * a)) + K[0, 2],
                     K[1, 1] * (c * factor + D[2] * (r2 + 2 * c * c) + 2 * D[3] * a * c) + K[1, 2]].ravel()

    def camera(row, parameters):
        B, M, value = base.copy(), mount.copy(), row.copy()
        B[:3, :3] = Rotation.from_rotvec(parameters[3:6]).as_matrix() @ B[:3, :3]
        B[:3, 3] += parameters[:3]
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = Rotation.from_rotvec(parameters[9:12]).as_matrix(), parameters[6:9]
        M = M @ delta
        value[1:5] += parameters[12:16]
        value[1] += parameters[16] * np.sin(value[1])
        value[2] += parameters[17] * np.sin(value[1] + value[2])
        return B @ model.frames(value)[0, -1] @ M

    result = []
    for row in np.atleast_2d(q):
        nominal = project(camera(row, np.zeros(18)))
        columns = []
        for i, scale in enumerate(_SCALES):
            step = np.zeros(18); step[i] = scale * .05
            columns.append((project(camera(row, step)) - nominal) / .05)
        result.append(np.column_stack(columns))
    return result


def _tour(rows, start):
    """Nearest-neighbour joint-space order from the parked pose."""
    left, last, order = list(rows), np.asarray(start, float), []
    while left:
        index = min(range(len(left)), key=lambda i: float(np.max(np.abs(np.asarray(left[i]['q_rad']) - last))))
        row = left.pop(index)
        order.append(row)
        last = np.asarray(row['q_rad'])
    return order


def plan_arm(workcell, spec, arm, config, gates, seeds=(), other_home_spheres=None, tag='auto'):
    """Generate, filter, select and check one arm; every rejection is counted."""
    entry = workcell['arms'][arm]
    camera = workcell['cameras'][arm]
    base, mount = _transform(entry['T_world_base']), _transform(entry['T_link_camera'])
    chain = spec.chain(arm)
    model = ChainModel(chain)
    home = np.asarray(spec.arms[arm].home_rad or np.zeros(model.n), float)
    bounds = joint_bounds(spec, arm, entry.get('joint_limits_rad'))
    lower, upper = bounds[0] + config.joint_margin_rad, bounds[1] - config.joint_margin_rad
    visibility = VisibilityModel(camera, workcell['boards'], workcell.get('targets'), config)
    obstacles = list(workcell.get('obstacles', []))
    board_b = visibility.boards[1]
    extent = np.vstack([board_b['world'].min(axis=0), board_b['world'].max(axis=0)])
    obstacles.append(dict(name='board_B_support', lower_m=(extent[0] - .03).tolist(), upper_m=[float(extent[1, 0]) + .03, float(extent[1, 1]) + .03, 0.]))
    clearance = SphereClearance(model, base, mount, workcell['table'], obstacles, config, gates, home=home,
                                other=other_home_spheres, bounds=bounds)
    rng = np.random.default_rng(config.seed + (0 if arm == 'left' else 1))

    views = _sample_views(rng, visibility, camera, config, config.views_per_arm)
    targets = np.linalg.inv(base) @ views @ np.linalg.inv(mount)
    seeds = [np.asarray(s, float) for s in seeds]
    starts = _ik_starts(model, targets, lower, upper, seeds)
    width = starts.shape[1]
    solved, position, rotation = model.solve_ik(np.repeat(targets, width, axis=0), starts.reshape(-1, model.n), lower, upper,
                                                iterations=config.ik_iterations)
    # An IK miss still yields a legal joint vector; the visibility model below is
    # evaluated on the actual q, so near misses remain useful candidates.
    near = (position <= config.ik_position_m) & (rotation <= config.ik_rotation_rad)
    candidates = solved[near]
    sources = ['ik'] * len(candidates)
    if seeds and config.seed_perturbations:
        repeat = max(1, config.seed_perturbations // len(seeds))
        around = np.concatenate([s + rng.normal(0, config.seed_sigma_rad, (repeat, model.n)) for s in seeds])
        kept = np.all((around >= lower) & (around <= upper), axis=1)
        candidates = np.concatenate([candidates, np.array(seeds), around[kept]])
        sources += ['seed'] * len(seeds) + ['seed_perturbation'] * int(kept.sum())
    funnel = dict(sampled_views=config.views_per_arm, ik_solved=int(near.sum()), seed_candidates=len(candidates) - int(near.sum()))
    if not len(candidates):
        return _empty_arm(arm, funnel, 'no_inverse_kinematics_solution')
    deltas = visibility.perturbations(base[:3, 3], config.base_uncertainty_rad, config.base_uncertainty_m)

    def assess(q):
        cameras = base @ model.frames(q)[:, -1] @ mount
        nominal = visibility.corners(cameras)
        worst = np.zeros_like(nominal)
        passing = np.all(nominal >= config.min_board_corners, axis=1)
        if passing.any():
            worst[passing] = np.minimum.reduce([visibility.corners(delta @ cameras[passing]) for delta in deltas])
        return nominal, worst, passing, passing & np.all(worst >= config.min_robust_corners, axis=1)

    nominal, worst, passing, robust = assess(candidates)
    funnel.update(dual_board_nominal=int(passing.sum()), dual_board_robust=int(robust.sum()), expanded=0)
    train_count = int(np.ceil(config.train_per_arm * config.oversample))
    holdout_count = int(np.ceil(config.holdout_per_arm * config.oversample))
    enough = min(config.pool_size, 2 * (train_count + holdout_count))
    safe = np.zeros(len(candidates), bool)
    if robust.any():
        safe[robust] = clearance.margins(candidates[robust]) >= 0

    def spaced_pool():
        pool = np.flatnonzero(safe)
        if not len(pool):
            return pool
        pool = pool[_farthest_first(candidates[pool], config.pool_size)]
        # The capture gate drops poses closer than this anyway; do not spend the selection on them.
        kept = []
        for i in pool:
            if all(np.linalg.norm(candidates[i] - candidates[j]) >= gates.min_joint_separation_rad for j in kept):
                kept.append(i)
        return np.array(kept, int)

    index = spaced_pool()
    # Dual-board views are a small part of the workspace: grow around the spread-out ones.
    for _ in range(config.expansion_rounds):
        if len(index) >= enough or not passing.any():
            break
        origin = index if len(index) else np.flatnonzero(robust if robust.any() else passing)
        centers = candidates[origin[rng.integers(0, len(origin), config.expansion_count)]]
        grown = centers + rng.normal(0, config.expansion_sigma_rad, centers.shape)
        grown = grown[np.all((grown >= lower) & (grown <= upper), axis=1)]
        more = assess(grown)
        grown_safe = np.zeros(len(grown), bool)
        if more[3].any():
            grown_safe[more[3]] = clearance.margins(grown[more[3]]) >= 0
        candidates, sources = np.concatenate([candidates, grown]), sources + ['expansion'] * len(grown)
        nominal, worst = np.concatenate([nominal, more[0]]), np.concatenate([worst, more[1]])
        passing, robust = np.concatenate([passing, more[2]]), np.concatenate([robust, more[3]])
        safe = np.concatenate([safe, grown_safe])
        funnel['expanded'] += len(grown)
        index = spaced_pool()
    funnel.update(dual_board_nominal=int(passing.sum()), dual_board_robust=int(robust.sum()),
                  clear=int(safe.sum()), spaced=int(len(index)))
    if not len(index):
        return _empty_arm(arm, funnel, 'no_dual_board_clear_pose')
    jacobians = _identifiability_jacobians(model, candidates[index], base, mount, visibility.boards, camera['K'], camera.get('D', []))
    # 1-based score keeps the ordering API; the Jacobian drives the selection.
    rows = [(float(nominal[i].sum()), n, candidates[i], dict(id=str(n), jacobian=j)) for n, (i, j) in enumerate(zip(index, jacobians))]
    if len(rows) < train_count + holdout_count:
        # A short pool keeps the train/holdout proportion instead of starving holdout.
        holdout_count = int(round(len(rows) * holdout_count / (train_count + holdout_count)))
        train_count = len(rows) - holdout_count
    selected = select_identifiable_poses(rows, criterion=config.criterion, max_poses=train_count)
    train_ids = {int(v) for v in selected['selected_ids']}
    remaining = np.array([n for n in range(len(index)) if n not in train_ids], int)
    holdout_ids = set()
    if holdout_count and len(remaining):
        holdout_ids = {int(remaining[i]) for i in _farthest_first(candidates[index[remaining]], holdout_count)}
    chosen = {n: 'holdout' if n in holdout_ids else 'train' for n in train_ids | holdout_ids}

    def pose_row(n, split):
        i = index[n]
        return dict(id=f'{arm}_{tag}_{n:04d}', pose_id=f'{arm}_{tag}_{n:04d}', side=arm, split=split,
                    q_rad=candidates[i].tolist(), source=sources[i], predicted_corners=dict(A=int(nominal[i, 0]), B=int(nominal[i, 1])),
                    predicted_robust_corners=dict(A=int(worst[i, 0]), B=int(worst[i, 1])))

    earlier, wanted = [], dict(train=train_count, holdout=holdout_count)
    required = dict(train=config.train_per_arm, holdout=config.holdout_per_arm)
    for round_index in range(config.refill_rounds + 1):
        planned = plan_capture(_tour([pose_row(n, split) for n, split in sorted(chosen.items())], home), start_q_rad=home,
                               lower_q_rad=bounds[0], upper_q_rad=bounds[1], camera=camera, boards=workcell['boards'],
                               camera_pose=clearance.camera_pose_fn(mount), clearance=clearance.clearance, gates=gates,
                               spec=workcell.get('targets'), preserve_order=True)
        have = {split: sum(r['split'] == split for r in planned['accepted']) for split in wanted}
        if all(have[k] >= required[k] for k in required) or round_index == config.refill_rounds:
            break
        # Path checks drop poses the selector could not foresee: refill from the pool.
        failed = {int(row['id'].rsplit('_', 1)[1]) for row in planned['rejected']}
        spare = [n for n in range(len(index)) if n not in chosen]
        additions = {}
        for split in wanted:
            need = max(0, wanted[split] - have[split])
            additions.update({n: split for n in spare[:need]})
            spare = spare[need:]
        if not additions:
            break
        earlier += planned['rejected']
        chosen = {n: split for n, split in chosen.items() if n not in failed}
        chosen.update(additions)
    accepted = [dict(row, reference_frame='board_A_world') for row in planned['accepted']]
    return dict(arm=arm, accepted=accepted, rejected=earlier + planned['rejected'], funnel=funnel,
                start_check=planned['start_check'], final_return_check=planned['final_return_check'],
                identifiability=dict(criterion=config.criterion, selected=len(train_ids),
                                     scores_tail=[list(map(float, s)) for s in selected.get('scores', [])[-1:]]),
                counts=dict(train=sum(r['split'] == 'train' for r in accepted),
                            holdout=sum(r['split'] == 'holdout' for r in accepted)),
                status='planned' if planned['accepted'] else planned['status'])


def _empty_arm(arm, funnel, reason):
    return dict(arm=arm, accepted=[], rejected=[], funnel=funnel, status=reason, counts=dict(train=0, holdout=0),
                identifiability=dict(selected=0))


def _advice(arm, report):
    funnel, messages = report['funnel'], []
    if not funnel.get('ik_solved'):
        messages.append(f'{arm}：相机视点都不可达，检查基座位姿或把两块板移近该臂。')
    elif not funnel.get('dual_board_nominal'):
        messages.append(f'{arm}：可达姿态里腕相机看不全两块板，缩小 A/B 间距，或把两块板移到两臂共同可达区。')
    elif not funnel.get('dual_board_robust'):
        messages.append(f'{arm}：名义可见但对基座误差不稳，先减小基座初值误差（实测基座，或用试拍结果精修）。')
    elif not funnel.get('clear'):
        messages.append(f'{arm}：可见姿态净距不足，检查桌面高度、障碍物和碰撞模型。')
    return messages


def generate_plan(workcell, spec, *, seeds=None, config=None, gates=None, hardware=None,
                  mode='batch', session='auto'):
    """Frozen dual-arm plan in capture-run's format, with all rejections retained."""
    if workcell.get('schema') != WORKCELL_SCHEMA or not workcell.get('accepted'):
        raise ValueError('需要 accepted=true 的 ras/workcell/1；先运行 workcell-survey 并解决 reasons')
    config = config or AutoPlanConfig()
    gates = gates or PlanningGates(min_visible_corners=config.min_robust_corners,
                                   image_margin_px=config.image_margin_px,
                                   min_joint_separation_rad=config.min_joint_separation_rad)
    if not isinstance(gates, PlanningGates):
        gates = PlanningGates(**gates)
    seed_map = {arm: [] for arm in ARMS}
    if seeds is not None:
        if seeds.get('schema') != SEEDS_SCHEMA:
            raise ValueError('seeds 需要 ras/seed-poses/1')
        for row in seeds['seeds']:
            seed_map[row['side']].append(row['q_rad'])
    # Each arm parks at home while the other moves, as capture-run does.
    home_spheres = {}
    for arm in ARMS:
        model = ChainModel(spec.chain(arm))
        entry = workcell['arms'][arm]
        q0 = np.asarray(spec.arms[arm].home_rad or np.zeros(model.n), float)
        probe = SphereClearance(model, _transform(entry['T_world_base']), _transform(entry['T_link_camera']),
                                workcell['table'], [], config, gates)
        home_spheres[arm] = (probe.world_spheres(q0)[0], probe.radii)
    reports = {arm: plan_arm(workcell, spec, arm, config, gates, seeds=seed_map[arm],
                             other_home_spheres=home_spheres['right' if arm == 'left' else 'left'],
                             tag='pilot' if mode == 'pilot' else 'auto') for arm in ARMS}
    accepted = [row for arm in ARMS for row in reports[arm]['accepted']]
    rejected = [dict(id=row['id'], side=row.get('side'), q_rad=row['q_rad'], status=row['status'], reasons=row['reasons'])
                for arm in ARMS for row in reports[arm]['rejected']]
    summary = {arm: {k: reports[arm][k] for k in ('funnel', 'counts', 'status', 'identifiability')} for arm in ARMS}
    advice = [message for arm in ARMS for message in _advice(arm, reports[arm])]
    required = dict(train=config.train_per_arm, holdout=config.holdout_per_arm)
    shortfall = {arm: {k: max(0, required[k] - reports[arm]['counts'][k]) for k in required} for arm in ARMS
                 if any(reports[arm]['counts'][k] < required[k] for k in required)}
    for arm, gap in shortfall.items():
        if not _advice(arm, reports[arm]):
            advice.append(f'{arm}：只生成了 {reports[arm]["counts"]}，少于要求 {required}；把标定板放到更靠近两臂共同可达区或补充示教种子。')
    return dict(schema=PLAN_SCHEMA, mode='offline', plan_mode=mode, status='planned' if not shortfall else 'insufficient_coverage',
                robot=spec.name, predicted_only=True, motion_implemented=False, hardware_executed=False,
                accepted=accepted, rejected=rejected, boards=workcell['boards'],
                hardware=hardware if hardware is not None else workcell.get('hardware', {}),
                board_B_session=session, camera_roles=dict(head='head', left='left', right='right'),
                required_targets=dict(head=['A', 'B'], left=['A', 'B'], right=['A', 'B']),
                targets=workcell.get('targets'), required=required, shortfall=shortfall, advice=advice,
                coverage=summary, workcell_sha256=sha256_json(workcell),
                seeds_sha256=None if seeds is None else sha256_json(seeds),
                config=asdict(config), gates=asdict(gates),
                checks={arm: dict(start=reports[arm].get('start_check'), final_return=reports[arm].get('final_return_check')) for arm in ARMS},
                limitations=['predicted from the survey; wrist detection, glare and hand occlusion are only known after the pilot',
                             'clearance covers the sampled link spheres and listed obstacles only; it is not a continuous collision proof',
                             'keep a person at the emergency stop for every real run'])


def pilot_config(config=None, per_arm=8):
    """Short, deliberately spread pilot; poses are never merged into the batch."""
    config = config or AutoPlanConfig()
    return replace(config, train_per_arm=per_arm, holdout_per_arm=0, oversample=1.5)


def refined_config(config=None, workcell=None):
    """Batch plan after the pilot: a refined base no longer needs the wide uncertainty."""
    config = config or AutoPlanConfig()
    refinement = (workcell or {}).get('refinement') or {}
    return replace(config, base_uncertainty_m=max(.01, float(refinement.get('base_uncertainty_m', .012))),
                   base_uncertainty_rad=max(.01, float(refinement.get('base_uncertainty_rad', .012))))
