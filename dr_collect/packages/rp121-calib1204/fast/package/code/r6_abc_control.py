"""RoboRAS A/B/C control contract & readback for RAS-Scene r6 (250 Hz physics, 4 ms dense commands).

Reuses the exact 0001-hayfung RoboRAS algorithms:
- B-layer: readback & verify r6/scene.usdc joint drives (1000/200/100/0.01/0.05/vel=3.0 rad/s)
  and wrist added mass (+0.15 kg prior already authored on r6 link6).
- A-layer: StreamingAccelMoveJ (5 ms integration grid) wrapped in MoveJ250 (linear 4 ms sample),
  driven by 4 ms dense commands targets using r6/scene/calibration/{left,right}_100.json.
- C-layer: SelectedCGripper (delayed 1st-order encoder state + polynomial mapping_mm -> joint7/8),
  driven by r6/scene/calibration/gripper.json without double-applying finger_offsets (already in r6).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from common_parameters import effective_a_parameters

RELEASE_ID = 'ras-r6-dense-commands-20261130'
LIMITS = {'velocity_rad_s': 3.0, 'acceleration_rad_s2': 15.0, 'jerk_rad_s3': 500.0}
B_SPEC = {
    'stiffness': 1000.0,
    'damping': 200.0,
    'max_force': 100.0,
    'armature': 0.01,
    'joint_friction': 0.05,
    'added_wrist_mass_kg': 0.15,
}
R6_SCENE_DIR = Path(__file__).resolve().parents[1] / 'scene'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mapping_value(mapping, feedback_mm: float) -> float:
    if isinstance(mapping, dict):
        return float(np.interp(feedback_mm / 1000.0, mapping['input_m'], mapping['output_m']))
    return float(np.polynomial.polynomial.polyval(feedback_mm, mapping) / 1000.0)


def joint_positions(arm: dict, feedback_mm: float, branch: str) -> np.ndarray:
    w = float(feedback_mm)
    if not np.isfinite(w) or not (0.0 <= w <= 70.0) or branch not in ('up', 'down'):
        raise ValueError(f'Selected C feedback outside [0,70] mm: {w}')
    return np.array(
        [sign * mapping_value(arm['mapping_mm'][name][branch], w) for name, sign in (('link7', 1), ('link8', -1))],
        dtype=float,
    )


def feedback_from_slides(arm: dict, slides, branch: str) -> float:
    values = []
    for q, name, sign in zip(slides, ('link7', 'link8'), (1, -1)):
        mapping = arm['mapping_mm'][name][branch]
        if isinstance(mapping, dict):
            y, ids = np.unique(mapping['output_m'], return_index=True)
            values.append(float(np.interp(float(q) * sign, y, np.asarray(mapping['input_m'])[ids])) * 1000.0)
            continue
        if len(mapping) == 2:
            c, b = mapping
            a = 0.0
        else:
            c, b, a = mapping
        y = float(q) * sign * 1000.0
        values.append((2.0 * (y - c) / (b + np.sqrt(max(0.0, b * b + 4.0 * a * (y - c))))) if abs(a) > 1e-12 else (y - c) / b)
    return float(np.mean(values)) / 1000.0


class StreamingAccelMoveJ:
    """Exact streaming form of AccelerationMoveJ on a 5 ms grid (aligned_control.py)."""
    def __init__(self, parameters: dict, initial):
        self.delay, self.fast, self.slow, self.vmax = [
            np.broadcast_to(np.asarray(parameters[k], dtype=float), (6,)).copy()
            for k in ('delay_s', 'tau_fast_s', 'tau_slow_s', 'max_velocity')
        ]
        self.amax = np.broadcast_to(np.asarray(parameters['max_acceleration'], dtype=float), (6,)).copy()
        self.position = np.asarray(initial, dtype=float).copy()
        self.precursor = self.position.copy()
        self.initial = self.position.copy()
        self.velocity = np.zeros(6, dtype=float)
        self.precursor_velocity = np.zeros(6, dtype=float)
        self.commands = []
        self.times = []
        self.tick = 0

    def command(self, target):
        self.times.append(self.tick * 0.005)
        self.commands.append(np.asarray(target, dtype=float).copy())

    def advance(self):
        indices = np.searchsorted(self.times, self.tick * 0.005 - self.delay, side='right') - 1
        desired = np.array([self.commands[i][j] if i >= 0 else self.initial[j] for j, i in enumerate(indices)])
        for j in range(6):
            delta = desired[j] - self.precursor[j]
            requested = np.sign(delta) * min(
                self.vmax[j],
                abs(delta) / self.fast[j],
                np.sqrt(2.0 * self.amax[j] * abs(delta)),
            )
            self.precursor_velocity[j] += min(
                max(requested - self.precursor_velocity[j], -self.amax[j] * 0.005),
                self.amax[j] * 0.005,
            )
            step = self.precursor_velocity[j] * 0.005
            if step * delta >= 0.0 and abs(step) > abs(delta):
                step = delta
                self.precursor_velocity[j] = step / 0.005
            self.precursor[j] += step
        previous = self.position.copy()
        self.position += -np.expm1(-0.005 / self.slow) * (self.precursor - self.position)
        self.velocity = (self.position - previous) / 0.005
        self.tick += 1


class MoveJ250:
    """Keep frozen A model's 5 ms clock while sampling linearly at 4 ms (250 Hz)."""
    def __init__(self, model: StreamingAccelMoveJ):
        self.model = model
        self.position = model.position.copy()
        self.velocity = np.zeros_like(self.position)
        self.elapsed_ticks = 0
        self.grid_ticks = 0
        self.low = self.position.copy()
        self.high = self.position.copy()
        self.last_target = self.position.copy()
        self.commands = []

    def command(self, target):
        self.last_target = np.asarray(target, dtype=float).copy()
        self.model.command(self.last_target)
        self.commands.append({
            'physics_tick': self.elapsed_ticks,
            'time_s': self.elapsed_ticks * 0.004,
            'target': self.last_target.tolist(),
        })

    def advance(self):
        self.elapsed_ticks += 1
        time_s = self.elapsed_ticks * 0.004
        while self.grid_ticks * 0.005 < time_s - 1e-12:
            self.low = self.high.copy()
            self.model.advance()
            self.high = self.model.position.copy()
            self.grid_ticks += 1
        weight = (time_s - (self.grid_ticks - 1) * 0.005) / 0.005
        self.position = self.low + np.clip(weight, 0.0, 1.0) * (self.high - self.low)
        self.velocity = (self.high - self.low) / 0.005


class SelectedCGripper:
    """Selected C gripper dynamics (real_gripper.py), initialized at open 70 mm."""
    def __init__(self, arm: dict, initial_width_m: float = 0.070):
        self.arm = arm
        self.dynamic = arm['dynamics_source']['shared_dynamic']
        init_mm = float(initial_width_m) * 1000.0
        self.branch = 'up'
        self.target_mm = init_mm
        self.feedback_mm = float(np.clip(self.dynamic['gain'] * init_mm + self.dynamic['bias_mm'], 0.0, 70.0))
        self.history = [(0.0, init_mm)]
        self.time_s = 0.0

    def command(self, width_m: float):
        value = float(width_m) * 1000.0
        if not np.isfinite(value) or not (0.0 <= value <= 70.0 + 1e-7):
            raise ValueError(f'Invalid gripper width command: {width_m}')
        if abs(value - self.target_mm) > 1e-9:
            self.branch = 'up' if value > self.target_mm else 'down'
        self.target_mm = min(value, 70.0)
        self.history.append((self.time_s, self.target_mm))

    def advance(self, dt: float = 0.004) -> np.ndarray:
        t = self.time_s - self.dynamic['delay_s']
        i = np.searchsorted([r[0] for r in self.history], t, side='right') - 1
        command = self.history[max(i, 0)][1]
        desired = float(np.clip(self.dynamic['gain'] * command + self.dynamic['bias_mm'], 0.0, 70.0))
        self.feedback_mm += -np.expm1(-dt / self.dynamic['tau_s']) * (desired - self.feedback_mm)
        self.time_s += dt
        return joint_positions(self.arm, self.feedback_mm, self.branch)

    def steady_open_m(self) -> float:
        return float(np.clip(self.dynamic['gain'] * 70.0 + self.dynamic['bias_mm'], 0.0, 70.0)) / 1000.0


def verify_b_layer(stage) -> dict:
    """Read back and validate B-layer parameters authored in r6/scene.usdc."""
    from pxr import UsdPhysics
    expected = {
        'drive:angular:physics:stiffness': 1000.0,
        'drive:angular:physics:damping': 200.0,
        'drive:angular:physics:maxForce': 100.0,
        'physxJoint:armature': 0.01,
        'physxJoint:jointFriction': 0.05,
        'physxJoint:maxJointVelocity': float(np.rad2deg(3.0)),
    }
    readback = {}
    for side in ('left', 'right'):
        for j in range(1, 7):
            p = f'/World/Robots/{side}/Joints/joint{j}'
            prim = stage.GetPrimAtPath(p)
            if not prim or not prim.IsValid():
                raise RuntimeError('Missing joint: ' + p)
            row = {}
            for attr, want in expected.items():
                got = float(prim.GetAttribute(attr).Get())
                if not np.isclose(got, want, rtol=1e-6, atol=1e-6):
                    raise RuntimeError(f'B-layer mismatch on {p}.{attr}: got {got}, want {want}')
                row[attr] = got
            readback[p] = row
        l6_path = f'/World/Robots/{side}/link6'
        l6 = stage.GetPrimAtPath(l6_path)
        mass_kg = float(UsdPhysics.MassAPI(l6).GetMassAttr().Get())
        if mass_kg < 0.15 + 1e-4:
            raise RuntimeError(f'B-layer link6 mass {mass_kg} missing +0.15 kg wrist camera prior')
        readback[l6_path] = {
            'mass_kg': mass_kg,
            'source_mass_kg': round(mass_kg - 0.15, 6),
            'camera_mass_status': '0.15kg prior already authored in r6 scene.usdc',
        }
    return readback


def configure_roboras_r6(stage, initial_q_by_side: dict, output_dir: Path, scene_dir: Path = R6_SCENE_DIR, *, calibration_dr_applied=False):
    """Initialize RoboRAS A/B/C controllers and write alignment_control.json, selected_C_gripper.json, collection_protocol.json."""
    output_dir = Path(output_dir)
    manifest = json.loads((scene_dir / 'manifest.json').read_text(encoding='utf-8'))
    b_readback = verify_b_layer(stage)

    # Load and checksum-verify A models
    a_models_meta = {}
    controllers = {}
    for side in ('left', 'right'):
        rel = f'calibration/{side}_100.json'
        p = scene_dir / rel
        digest = _sha(p)
        if digest != manifest['calibration_files'][rel]:
            raise RuntimeError(f'A-model checksum mismatch for {rel}')
        data = json.loads(p.read_text(encoding='utf-8'))
        if data.get('model') != 'acceleration_movej_v1' or data.get('fit_integration_period_s') != 0.005:
            raise RuntimeError(f'Unexpected A-model spec in {rel}')
        # Common operating ceilings only. Keep this robot's calibrated delays
        # and time constants, and preserve the complete original source file.
        params = effective_a_parameters(data['parameters'])
        ctrl = StreamingAccelMoveJ(params, initial_q_by_side[side][:6])
        if not (np.array_equal(ctrl.vmax, np.full(6, 3.))
                and np.array_equal(ctrl.amax, np.full(6, 15.))):
            raise RuntimeError('Actual A operating limits mismatch')
        controllers[side] = MoveJ250(ctrl)
        source_name = f'a_model_source_{side}.json'
        (output_dir / source_name).write_bytes(p.read_bytes())
        a_models_meta[side] = {
            'path': str(p),
            'sha256': digest,
            'model': data,
            'effective_parameters': params,
            'source_copy': source_name,
            'parameter_scope': 'common velocity/acceleration ceilings; original delay/tau retained',
        }

    # Load and checksum-verify C gripper package
    g_rel = 'calibration/gripper.json'
    g_path = scene_dir / g_rel
    g_digest = _sha(g_path)
    if g_digest != manifest['calibration_files'][g_rel]:
        raise RuntimeError('Gripper C checksum mismatch')
    g_pkg = json.loads(g_path.read_text(encoding='utf-8'))
    if g_pkg.get('schema') != 'piper-selected-C/1' or g_pkg.get('model') != 'C':
        raise RuntimeError('Unexpected gripper C schema')

    gripper_controllers = {}
    profiles = {}
    for side in ('left', 'right'):
        arm = g_pkg['arms'][side]
        gc = SelectedCGripper(arm, initial_width_m=0.070)
        gripper_controllers[side] = gc
        limits = []
        for j, name in ((6, 'link7'), (7, 'link8')):
            prim = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{j + 1}')
            lo = float(prim.GetAttribute('physics:lowerLimit').Get())
            hi = float(prim.GetAttribute('physics:upperLimit').Get())
            limits.append([lo, hi])
        profiles[side] = {
            'effective_limits_m': limits,
            'max_width_m': 0.070,
            'mapping': 'selected-C encoder inverse; independent physical slides (authored in r6)',
            'hardware_calibrated': False,
        }

    contract = {
        'joint_coordinate_space': 'raw_encoder_radians_v1',
        'domain': 'RoboRAS',
        'physics_hz': 250,
        'movej_period_s': 0.004,
        'A_enabled': True,
        'A_grid_s': 0.005,
        'limits': dict(LIMITS),
        'B': dict(B_SPEC),
        'fixed_settle_ticks': 2500,
        'comparison_ticks': 200,
        'calibration_dr_applied': calibration_dr_applied,
        'expert': 'horizontal_grasp_original_ik_dense250',
        'recovery_enabled': False,
        'execution_chain': 'encoder commands 4ms -> frozen encoder A 5ms -> linear 4ms sample -> calibrated angle/Jacobian map -> USD B',
    }
    alignment = {
        'physics_hz': 250,
        'control_period_s': 0.004,
        'frozen_A_grid_s': 0.005,
        'planner_limits': dict(LIMITS),
        'control_limits': dict(LIMITS),
        'models': a_models_meta,
        'a_model': a_models_meta,
        'b_readback': b_readback,
        'post_plan_retiming': True,
        'planning_method': 'original sampled IK waypoints and continuous spline timing',
        'limit_validation_scope': 'actual 4ms command finite differences; not native MotionGen derivatives',
        'execution_chain': contract['execution_chain'],
        'standard_contract': contract,
        'release_id': RELEASE_ID,
        'domain': 'RoboRAS',
    }
    selected_c = {
        'model': 'C',
        'scientific_acceptance': False,
        'controllers': {s: gc.dynamic for s, gc in gripper_controllers.items()},
        'profiles': profiles,
        'installation_offsets_scope': 'authored in r6 scene.usdc; not double-applied',
        'mapping_readback': {s: gc.arm['mapping_mm'] for s, gc in gripper_controllers.items()},
        'geometry_readback': {
            s: {'finger_offsets': gc.arm['finger_offsets'], 'finger_geometry': gc.arm['finger_geometry']}
            for s, gc in gripper_controllers.items()
        },
        'package': str(g_path),
        'package_sha256': g_digest,
        'hardware_parameters_written': False,
    }
    (output_dir / 'alignment_control.json').write_text(json.dumps(alignment, indent=2) + '\n', encoding='utf-8')
    (output_dir / 'collection_protocol.json').write_text(json.dumps(contract, indent=2) + '\n', encoding='utf-8')
    (output_dir / 'selected_C_gripper.json').write_text(json.dumps(selected_c, indent=2) + '\n', encoding='utf-8')
    return controllers, gripper_controllers, profiles, alignment, selected_c
