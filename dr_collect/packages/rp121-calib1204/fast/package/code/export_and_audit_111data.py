"""Strict 0001-hayfung 111data-threeview/v1 exporter, auditor, and dataset publisher for RAS-Scene r6."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import uuid

import cv2
import h5py
import numpy as np
from joint_coordinates import JointCoordinates, ENCODER_SPACE
from common_parameters import (IDENTITY, effective_a_parameters,
                               validate_dense_commands, physical_reference)
from camera_sync import audit_calibration
from replay_bundle import audit_replay, create_replay, sha

CAMERAS = {'head_camera': 'head_camera', 'left_camera': 'left_camera', 'right_camera': 'right_camera'}
DOMAINS = ('RoboRAS',)
SPLITS = ('train', 'validation', 'evaluation')
LEGACY_LABEL_VERSION = 'bottle-in-basket-r6-common-physical-reference/1'
LABEL_VERSION = 'bottle-in-basket-r6-ctx-end/2'
LABEL_ALIGNMENT = 'ctx_end: final actual command in the 15-tick interval following this observation'
EXPORT_CONTRACT = 'ras-standard-release-episode/v1'
RELEASE_FIELDS = ('release_id', 'source_manifest_sha256')
REQUIRED_EP = (
    'trajectory.npz', 'raw_physics.npz', 'rgb_snapshots.npz', 'diagnostic_prefix_raw.npz',
    'task_success.json', 'result.json', 'identity.json', 'task.json', 'events.json', 'plan.json',
    'camera_calibration.json', 'clutter_settle.json', 'domain_randomization.json',
    'calibration_dr.json', 'alignment_control.json', 'selected_C_gripper.json',
    'joint_coordinates.json', 'joint_coordinate_model.json',
    'gripper_geometry_repair.json', 'gripper_constraints.json',
    'common_command_readback.json', 'a_model_source_left.json', 'a_model_source_right.json',
)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, val):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def validate_release(metadata):
    require(isinstance(metadata.get('release_id'), str) and bool(metadata['release_id'].strip()),
            'Missing release ID')
    digest = metadata.get('source_manifest_sha256')
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest),
            'Invalid release manifest SHA256')
    return {key: metadata[key] for key in RELEASE_FIELDS}


def release_metadata_from_manifest(path):
    return validate_release({'release_id': read(path).get('release_id'), 'source_manifest_sha256': sha(path)})


def execution_proof(root, release):
    ep = root / 'episode'
    identity = read(ep / 'identity.json')
    require(identity.get('release_id') == release['release_id']
            and identity.get('release_manifest_sha256') == release['source_manifest_sha256'],
            'Collected episode release does not match export release')
    dr_path = ep / 'domain_randomization.json'
    dr = read(dr_path)
    evidence = dr.get('execution_evidence') or {}
    with np.load(ep / 'raw_physics.npz', allow_pickle=False) as dense:
        ticks = len(dense['timestamp'])
    require(dr.get('physics_resimulated') is True and dr.get('physical_execution_verified') is True
            and evidence.get('physics_hz') == 250 and evidence.get('command_period_s') == 0.004
            and ticks > 0 and evidence.get('executed_ticks') == ticks
            and evidence.get('task_succeeded') is True
            and evidence.get('task_success_sha256') == sha(ep / 'task_success.json')
            and evidence.get('command_readback_sha256') == sha(ep / 'common_command_readback.json'),
            'Missing or invalid physical execution evidence for domain randomization')
    proof = {'domain_randomization_sha256': sha(dr_path), 'physical_execution_verified': True}
    if release['release_id'].startswith(('ras-bottle-cruise129-finger-lock-',
                                         'ras-bottle-cruise100-finger-lock-',
                                         'ras-bottle-cruise190-finger-lock-',
                                         'ras-bottle-cruise248-finger-lock-')):
        lock_file = ep / 'finger_lock.json'
        locked = read(lock_file)
        require(locked.get('schema') == 'ras-finger-lock/1' and locked.get('passed') is True
                and read(ep / 'task_success.json')['checks'].get('finger_lock') is True,
                'Missing or failed finger locking audit')
        proof['finger_lock_sha256'] = sha(lock_file)
    return proof


def decoded(payload):
    bgr = cv2.imdecode(np.frombuffer(bytes(payload), np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape == (240, 320, 3), 'Invalid camera JPEG payload or shape != (240,320,3)')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def no_hdf_links(group):
    for name in group:
        require(isinstance(group.get(name, getlink=True), h5py.HardLink), 'HDF5 external/soft link forbidden')
        if isinstance(group[name], h5py.Group):
            no_hdf_links(group[name])


def close(actual, expected, name, tol=1e-7):
    require(np.isfinite(actual).all() and np.allclose(actual, expected, atol=tol, rtol=0), f'{name} mismatch')


def validate_observation_coordinates(state, physical, dense_state, coordinates):
    require(physical.shape == (len(state), 12), 'Invalid physical observation coordinate trace')
    close(state[1:], dense_state[14::15], 'Causal observation coordinate feedback', 1e-10)
    for si, side in enumerate(('left', 'right')):
        raw = state[:, si*7:si*7+6]
        close(coordinates[side].forward(raw), physical[:, si*6:si*6+6], 'Physical observation coordinate '+side, 1e-10)


def validate_standard_readback(attempt_root: Path, domain: str, split: str, case: dict):
    ep = attempt_root / 'episode'
    control = read(ep / 'alignment_control.json')
    require(control.get('standard_contract', {}).get('joint_coordinate_space') == ENCODER_SPACE, 'Missing/mismatched encoder coordinate contract; recompose legacy sample')
    require(control.get('physics_hz') == 250 and control.get('control_period_s') == 0.004, 'Control clock mismatch')

    # B-layer verification
    b = control.get('b_readback', {})
    expected_b = {
        'drive:angular:physics:stiffness': 1000.0,
        'drive:angular:physics:damping': 200.0,
        'drive:angular:physics:maxForce': 100.0,
        'physxJoint:armature': 0.01,
        'physxJoint:jointFriction': 0.05,
        'physxJoint:maxJointVelocity': float(np.rad2deg(3.0)),
    }
    for side in ('left', 'right'):
        for j in range(1, 7):
            row = b.get(f'/World/Robots/{side}/Joints/joint{j}', {})
            for k, v in expected_b.items():
                close(row.get(k, np.nan), v, f'Actual B {side}/joint{j}/{k}', 2e-5)
        l6 = b.get(f'/World/Robots/{side}/link6', {})
        close(l6.get('mass_kg', np.nan) - l6.get('source_mass_kg', np.nan), 0.15, f'Actual wrist mass {side}', 1e-6)

    # A-layer verification
    models = control.get('models', {})
    require(set(models) == {'left', 'right'}, 'Missing A models')
    for side, m in models.items():
        require(m['model']['model'] == 'acceleration_movej_v1', f'Unexpected A model type {side}')
        require(m['model']['fit_integration_period_s'] == 0.005, f'Actual A grid mismatch {side}')
        source = ep / f'a_model_source_{side}.json'
        require(m.get('source_copy') == source.name and sha(source) == m['sha256'],
                'A calibration source hash mismatch '+side)
        require(read(source) == m['model'], 'A original calibration mismatch '+side)
        require(m['effective_parameters'] == effective_a_parameters(m['model']['parameters']),
                'Actual A limits/calibrated delay/tau mismatch '+side)
    require(control.get('frozen_A_grid_s') == .005, 'A integration grid mismatch')

    # Scene stability & DR verification
    stable = read(ep / 'clutter_settle.json')
    require(
        stable.get('qualified') is True and stable.get('fixed_settle_ticks') == 2500
        and stable.get('comparison_ticks') == 200 and stable.get('samples') == 200
        and stable.get('adaptive_extension') is False and not stable.get('removed'),
        'Fixed 2500-tick scene stability mismatch',
    )
    from calibration_audit import validate_calibration
    validate_calibration(ep, case)
    require(control["standard_contract"]["calibration_dr_applied"] is case["calibration_dr"]["applied"],
            "Control and case calibration DR flags differ")
    actual_dr = read(ep / 'domain_randomization.json').get('plan', {})
    require(actual_dr.get('sha256') == case['paired_domain_sha256'], 'Domain randomization SHA mismatch')
    expected_asplit = 'unseen' if split == 'evaluation' else 'seen'
    require(actual_dr.get('split') == expected_asplit, 'Asset split mismatch')

    # C-layer verification
    c = read(ep / 'selected_C_gripper.json')
    require(c.get('model') == 'C', 'Selected C model mismatch')
    identity = read(ep / 'identity.json')
    require(identity.get('joint_coordinate_space') == ENCODER_SPACE, 'Identity joint coordinate mismatch')
    require(identity.get('domain') == 'RoboRAS' and identity.get('A_enabled') is True and identity.get('ab') is True, 'Identity A mismatch')
    require(identity.get('C_adapter') == 'C', 'Identity C mismatch')
    require(identity.get('control_mode') == IDENTITY, 'Actual collection implementation mismatch')
    require(identity.get('A_models') == models, 'Identity A model readback mismatch')
    require(c['profiles'] == identity.get('gripper_profiles'), 'Gripper profiles mismatch')

    raw_hdf = attempt_root / ('raw-episode.hdf5' if (attempt_root / 'raw-episode.hdf5').exists() else 'episode.hdf5')
    with np.load(ep / 'raw_physics.npz', allow_pickle=False) as dense, h5py.File(raw_hdf, 'r') as f:
        require(bool(f.attrs.get('A_enabled')) is True and bool(f.attrs.get('ab')) is True, 'Raw HDF A attrs mismatch')
        require(f.attrs.get('joint_coordinate_space') == ENCODER_SPACE, 'Raw HDF joint coordinate mismatch')
        require(f.attrs.get('control_mode') == IDENTITY, 'Raw implementation mismatch')
        common = validate_dense_commands(dense['action_qpos_target'], dense['timestamp'],
                                         f['provenance/physics_tick'][:], dense['physical_home_qpos'][0])
        np.testing.assert_array_equal(dense['command_tick'], np.arange(len(dense['timestamp'])))
        recorded = read(ep / 'common_command_readback.json')
        require(recorded == {key: common[key] for key in recorded}
                and set(recorded) == {'schema', 'commands', 'command_period_s', 'limits',
                                      'peaks', 'method', 'continuous_planner_bound_claim'},
                'Actual common command readback mismatch')
        coordinate_rows = read(ep / 'joint_coordinates.json')
        coordinate_model = read(ep / 'joint_coordinate_model.json')
        coordinates = {}
        for k in ('measured_usd_q12', 'servo_usd_q12', 'servo_usd_velocity12', 'servo_raw_velocity12'):
            require(dense[k].shape == (len(dense['timestamp']), 12), 'Invalid coordinate trace: '+k)
            np.testing.assert_array_equal(f['raw_250hz/'+k][:], dense[k])
        for si, side in enumerate(('left', 'right')):
            row = coordinate_rows[side]
            require(row['command_observation_space'] == ENCODER_SPACE, 'Saved joint coordinate mismatch')
            coord = JointCoordinates(coordinate_model, side, row['semantic_limits_rad'], row['joint_frame_bias_rad'])
            coordinates[side] = coord
            raw_slice, usd_slice = slice(si*7, si*7+6), slice(si*6, si*6+6)
            close(coord.forward(dense['measured_q14'][:, raw_slice]), dense['measured_usd_q12'][:, usd_slice], 'Inverse coordinate readback '+side, 1e-10)
            raw_refs = dense['servo_qpos_target'][:, raw_slice]
            close(coord.forward(raw_refs), dense['servo_usd_q12'][:, usd_slice], 'Drive coordinate targets '+side, 1e-10)
            for source in ('action_qpos_target',):
                values = dense[source][:, raw_slice]
                require(np.all(values >= coord.limits[:, 0]-1e-6) and np.all(values <= coord.limits[:, 1]+1e-6), 'Encoder command/reference outside semantic limits: '+side)
            native_limits = np.asarray(row.get('native_limits_rad'), dtype=float)
            require(native_limits.shape == (6, 2) and np.isfinite(native_limits).all()
                    and np.all(native_limits[:, 0] < native_limits[:, 1]), 'Invalid physical limits '+side)
            usd_targets = dense['servo_usd_q12'][:, usd_slice]
            require(np.all(usd_targets >= native_limits[:, 0]-1e-6)
                    and np.all(usd_targets <= native_limits[:, 1]+1e-6),
                    'Actual physical servo outside USD limits '+side)
            raw_vel = dense['servo_raw_velocity12'][:, usd_slice]
            expected_vel = np.asarray([coord.jacobian(q) @ v for q, v in zip(raw_refs, raw_vel)])
            close(expected_vel, dense['servo_usd_velocity12'][:, usd_slice], 'Drive Jacobian velocities '+side, 1e-10)
        with np.load(ep / 'trajectory.npz', allow_pickle=False) as tr:
            validate_observation_coordinates(tr['q14'], tr['usd_q12'], dense['measured_q14'], coordinates)
        constraints = read(ep / 'gripper_constraints.json')
        require(constraints.get('passed') is True and constraints.get('samples', 0) >= len(dense['timestamp'])+2500, 'Incomplete/failed gripper constraint coverage')
        feedback = dense['gripper_model_feedback_mm']
        targets = dense['gripper_slide_target4']
        branches = dense['gripper_branch']
        cnt = len(dense['timestamp'])
        require(feedback.shape == (cnt, 2) and targets.shape == (cnt, 4) and branches.shape == (cnt,), 'Dense C shape mismatch')
        require(np.isfinite(feedback).all() and np.all((feedback >= 0) & (feedback <= 70)), 'Dense C feedback out of [0,70]')
        for k in ('gripper_model_feedback_mm', 'gripper_slide_target4'):
            np.testing.assert_array_equal(f['raw_250hz/' + k][:], dense[k])
        np.testing.assert_array_equal(f['raw_250hz/gripper_branch'].asstr()[:], branches.astype(str))
        branch_sides = np.array([str(v).split('|') for v in branches])
        expected = np.empty_like(targets)
        for idx, side in enumerate(('left', 'right')):
            for finger, name in enumerate(('link7', 'link8')):
                for branch in ('up', 'down'):
                    mask = branch_sides[:, idx] == branch
                    vals = feedback[mask, idx]
                    mapping = c['mapping_readback'][side][name][branch]
                    mapped = (
                        np.interp(vals / 1000.0, mapping['input_m'], mapping['output_m'])
                        if isinstance(mapping, dict)
                        else np.polynomial.polynomial.polyval(vals, mapping) / 1000.0
                    )
                    expected[mask, idx * 2 + finger] = mapped * (1 if finger == 0 else -1)
        close(targets, expected, 'Actual dense C mapping targets', 1e-8)

    # GPU binding readback
    gpu = read(attempt_root / 'gpu_binding_readback.json')
    require(gpu.get('verified') is True, 'Active GPU binding not verified')
    active = gpu.get('active', {})
    return {
        'domain': 'RoboRAS',
        'control_mode': IDENTITY,
        'A_enabled': True,
        'ab': True,
        'A_model_source': identity.get('A_model_source'),
        'C_adapter': 'C',
        'gripper_units': 'metres',
        'joint_coordinate_space': ENCODER_SPACE,
        'gpu_uuid': gpu.get('requested_uuid'),
        'renderer_gpu': active.get('renderer_gpu'),
    }


def inspect_core(attempt_root: Path, raw_hdf: Path = None):
    ep = attempt_root / 'episode'
    for name in REQUIRED_EP:
        require((ep / name).is_file(), f'Missing raw episode file: {name}')
    raw_hdf = Path(raw_hdf) if raw_hdf else attempt_root / 'raw-episode.hdf5'
    result = read(ep / 'result.json')
    success = read(ep / 'task_success.json')
    require(result.get('failure') is None and result.get('capture_errors') == [], 'Task failure/capture errors')
    rt = result.get('runtime_result', {})
    require(rt.get('complete') is True and rt.get('actor_pose_writes', 0) == 0, 'Runtime incomplete or pose writes > 0')
    verdicts = [rt.get('official', {})] + [e for e in read(ep / 'events.json') if e.get('phase') == 'official_result']
    require(len(verdicts) >= 2 and all(v.get('plan_success') and v.get('check_success') and not v.get('recoveries') for v in verdicts), 'Official verdicts failed')
    require(success.get('succeeded') is True and bool(success.get('checks')) and all(v is True for v in success['checks'].values()), 'Task success checks failed')

    identity = read(ep / 'identity.json')
    require(identity.get('physics_hz') == 250 and bool(identity.get('physical_episode_id')), 'Identity physics_hz/id mismatch')

    with (
        np.load(ep / 'trajectory.npz', allow_pickle=False) as tr,
        np.load(ep / 'raw_physics.npz', allow_pickle=False) as dense,
        np.load(ep / 'diagnostic_prefix_raw.npz', allow_pickle=False) as prefix,
        np.load(ep / 'rgb_snapshots.npz', allow_pickle=False) as images,
        h5py.File(raw_hdf, 'r') as f,
    ):
        no_hdf_links(f)
        require(f.attrs.get('action_semantics') == 'absolute_joint_target_same_row', 'Unexpected causal action schema')
        times = tr['time_s']
        state = tr['q14']
        n = len(times) - 1
        require(n > 0 and state.shape == (n + 1, 14) and np.isfinite(state).all(), 'Invalid measured N+1 state')
        close(np.diff(times), 0.06, 'Image clock', 1e-8)
        require(f['timestamp/observation'].shape == (n,), 'Raw HDF observation count mismatch')
        close(times[:-1], f['timestamp/observation'][:], 'Raw observation times', 1e-9)
        np.testing.assert_array_equal(state[:-1].astype('float32'), f['observation/qpos'][:])

        dt = dense['timestamp']
        ticks = f['provenance/physics_tick'][:]
        for k in ('timestamp', 'physical_home_qpos', 'command_tick'):
            np.testing.assert_array_equal(f['raw_250hz/' + k][:], dense[k])
        require(ticks.shape == (n,) and np.all(np.diff(ticks) > 0), 'Invalid dense indices')
        close(np.diff(dt), 0.004, 'Physics clock', 1e-8)
        close(dt[ticks], times[:-1], 'Causal image/dense clock', 1e-9)
        close(times[-1] - dt[-1], 0.004, 'Terminal physics boundary', 1e-8)
        close(times[0] - prefix['timestamp'][-1], 0.004, 'Prefix clock', 1e-8)

        action = f['action/qpos_target'][:]
        reference = f['reference/servo_qpos_target'][:]
        for name, value, source in (('action', action, 'action_qpos_target'), ('reference', reference, 'servo_qpos_target')):
            require(value.shape == (n, 14) and np.isfinite(value).all(), f'Invalid {name}')
            np.testing.assert_array_equal(value, dense[source][ticks].astype(value.dtype))
            np.testing.assert_array_equal(f['raw_250hz/' + source][:], dense[source])

        reference_encoder = reference.copy()
        reference = physical_reference(reference_encoder, dense['servo_usd_q12'][ticks])

        command_ticks = f['provenance/command_tick'][:]
        np.testing.assert_array_equal(command_ticks, dense['command_tick'][ticks])
        issued = np.vstack([prefix['action_qpos_target'][-1], dense['action_qpos_target'][ticks[1:] - 1]])
        label_ticks = ticks + 14
        np.testing.assert_array_equal(label_ticks, np.arange(14, len(dt), 15))
        require(label_ticks[-1] == len(dt) - 1, 'Missing final interval command')
        label = dense['action_qpos_target'][label_ticks]
        np.testing.assert_array_equal(label[:-1], issued[1:])
        previous = issued.copy()
        previous[0] = dense['physical_home_qpos'][0]
        require(np.isfinite(previous).all() and np.isfinite(issued).all(), 'Invalid previous command')
        require(str(tr['phase'][-1]) == 'final_observation', 'Missing final_observation phase')

        rd = success['independent_readback']
        require(rd['grippers_open'].get('left') is True and rd['grippers_open'].get('right') is True, 'Terminal grippers not open')
        require(all(np.linalg.norm(c.get('impulse', [0, 0, 0])) <= 1e-6 for c in rd.get('task_finger_contacts', [])), 'Terminal load-bearing finger contact')

        payloads = {}
        for cam in CAMERAS:
            buf = images[f'{cam}_bytes']
            off = images[f'{cam}_offsets']
            vals = [bytes(buf[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
            require(len(vals) == n + 1 and len(f['observation/' + cam + '/rgb']) == n, f'Missing camera terminal frame {cam}')
            require(all(bytes(a) == bytes(b) for a, b in zip(vals[:-1], f['observation/' + cam + '/rgb'][:])), f'Raw JPEG mismatch {cam}')
            for v in vals:
                decoded(v)
            payloads[cam] = vals

        calib = read(ep / 'camera_calibration.json')
        require(len(calib) == n + 1 and all(all(k in r['cameras'] for k in CAMERAS) for r in calib), 'Incomplete camera calibration')
        close([r['time_s'] for r in calib], times, 'Camera timestamps')
        sync = audit_calibration(calib, CAMERAS)

        proof = {
            'index': n,
            'time': float(times[-1]),
            'recorded_success': True,
            'goal_matches_independent_readback': True,
            'rule': 'full successful horizontal bottle-in-basket placement, release and settle; final saved observation',
            'checks': success['checks'],
            'usd_object_poses': rd['usd_object_poses'],
            'widths_m': rd['widths_m'],
            'grippers_open': rd['grippers_open'],
            'source_success': 'raw/episode/task_success.json',
            'source_frame': 'raw/episode/rgb_snapshots.npz[-1]',
        }
        return {
            'label': label, 'label_ticks': label_ticks,
            'n': n, 'times': times.copy(), 'state': state.copy(), 'action': action, 'reference': reference,
            'reference_encoder': reference_encoder,
            'previous': previous, 'issued': issued, 'ticks': ticks, 'command_ticks': command_ticks,
            'phase': tr['phase'].copy(), 'payloads': payloads, 'calibration': calib, 'proof': proof, 'identity': identity,
            'camera_sync': sync,
        }


def source_files(root: Path):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'Invalid attempt directory')
    for parent, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d != 'cache']
        for d in dirs:
            require(not (Path(parent) / d).is_symlink(), 'Source symlink dir')
        for f in files:
            p = Path(parent) / f
            require(p.is_file() and not p.is_symlink(), 'Source symlink/nonregular file')
            yield p


def audit_episode(path: Path, expected_release=None):
    path = Path(path)
    done = read(path / 'COMPLETE.json')
    require(not any(p.is_symlink() for p in path.rglob('*')), 'Output symlink forbidden')
    release = validate_release(done)
    contract_version = done.get('export_contract')
    require(contract_version in (None, EXPORT_CONTRACT), 'Unknown episode export contract')
    strict = contract_version == EXPORT_CONTRACT
    if expected_release is not None:
        require(strict and release == validate_release(expected_release), 'Episode release provenance mismatch')
    artifact_sha = done['artifact_sha256']
    required_artifacts = {'episode.hdf5', 'case.json', 'metadata.json', 'raw/inventory.json'}
    required_artifacts.update(f'goal_{cam}.png' for cam in CAMERAS)
    if strict:
        required_artifacts.update(('replay/scene.usda', 'replay/manifest.json'))
    require(required_artifacts.issubset(artifact_sha), 'Incomplete derived artifact hashes')
    for name, expected in artifact_sha.items():
        require((path / name).resolve().is_relative_to(path.resolve()), f'Artifact path outside episode: {name}')
        require(sha(path / name) == expected, f'Derived hash mismatch: {name}')
    require(done['episode_sha256'] == artifact_sha['episode.hdf5'], 'Derived HDF5 SHA mismatch')
    if strict:
        require(read(path / 'metadata.json') == {k: v for k, v in done.items() if k != 'artifact_sha256'},
                'Episode metadata and COMPLETE differ')
    inventory = read(path / 'raw/inventory.json')
    raw_hashes = {}
    for item in inventory['files']:
        name = item['path']
        p = path / item['path']
        require(name not in raw_hashes and p.resolve().is_relative_to((path / 'raw').resolve())
                and p.is_file() and p.stat().st_size == item['bytes'] and sha(p) == item['sha256'],
                f'Raw hash mismatch: {name}')
        raw_hashes[name] = item['sha256']
    raw_hdf5_sha = raw_hashes.get('raw/episode.hdf5')
    require(raw_hdf5_sha and raw_hdf5_sha == done['source_hdf5_sha256'], 'Raw HDF5 SHA mismatch')
    replay = {'replay_verified': False}
    execution = {'physical_execution_verified': False}
    if strict:
        require(done.get('raw_episode_sha256') == raw_hdf5_sha and raw_hashes.get('raw/scene.usda'),
                'Missing bound raw episode or scene SHA')
        replay = audit_replay(path / 'replay', raw_hashes['raw/scene.usda'], release)
        execution = execution_proof(path / 'raw', release)
        require(all(done.get(k) == v for k, v in {**replay, **execution}.items()),
                'Replay or physical execution evidence differs from COMPLETE')
    else:
        require(not (path / 'replay').exists(), 'Replay present without versioned export contract')
    case = read(path / 'case.json')
    for k, exp in [('scene_seed', case['seed']), ('initial_state_sha256', case['initial_state_sha256']), ('paired_domain_sha256', case['paired_domain_sha256'])]:
        require(done.get(k) == exp, f'Case identity mismatch: {k}')
    contract = validate_standard_readback(path / 'raw', done['domain'], done['split'], case)
    require(done.get('domain_contract') == contract, 'Derived domain contract mismatch')
    data = inspect_core(path / 'raw', path / 'raw/episode.hdf5')
    require(data['identity']['physical_episode_id'] == done['physical_episode_id'], 'Physical identity mismatch')
    require(done.get('camera_sync') == data['camera_sync'], 'Camera synchronization evidence differs from COMPLETE')
    n = data['n']
    require(done['actions'] == n and done['observations'] == n + 1, 'Action/obs count mismatch')
    with h5py.File(path / 'episode.hdf5', 'r') as f:
        no_hdf_links(f)
        version = f.attrs['label_version']
        require(f.attrs['schema'] == '111data-threeview/v1' and version == done['label_version']
                and version in (LABEL_VERSION, LEGACY_LABEL_VERSION), 'Schema or label version mismatch')
        if version == LABEL_VERSION:
            require(f.attrs.get('label_alignment') == LABEL_ALIGNMENT, 'Unknown training target alignment')
            np.testing.assert_array_equal(f['label_dense_index'][:], data['label_ticks'])
        label_key = 'label' if version == LABEL_VERSION else 'action'
        require(all(f.attrs.get(k) == v for k, v in release.items()), 'HDF5 release provenance mismatch')
        for key in ('scene_seed', 'physical_episode_id', 'initial_state_sha256'):
            require(f.attrs.get(key) == done[key], f'HDF5 episode identity mismatch: {key}')
        require(f.attrs.get('reference_coordinates') == 'native physical servo arm radians; semantic gripper metres',
                'Physical reference coordinate declaration mismatch')
        for name, key in [('action', 'action'), ('label', label_key), ('reference', 'reference'), ('reference_encoder', 'reference_encoder'), ('state', 'state'),
                          ('previous_action', 'previous'), ('previous_action_issued', 'issued')]:
            np.testing.assert_array_equal(f['signals/' + name][:], data[key])
        for name, key in [('timestamps', 'times'), ('action_dense_index', 'ticks'), ('action_command_tick', 'command_ticks')]:
            np.testing.assert_array_equal(f[name][:], data[key])
        np.testing.assert_array_equal(f['action_observation_index'][:], np.arange(n))
        require(json.loads(f['goal/proof_json'][()]) == data['proof'], 'Goal proof mismatch')
        for cam in CAMERAS:
            require(len(f['observation/' + cam + '/rgb']) == n + 1, f'Camera count mismatch {cam}')
            require(json.loads(f[f'observation/{cam}/calibration_json'][()]) ==
                    [r['cameras'][cam] for r in data['calibration']], f'Camera calibration differs {cam}')
            require(all(bytes(a) == bytes(b) for a, b in zip(f['observation/' + cam + '/rgb'][:], data['payloads'][cam])), f'Camera bytes differ {cam}')
            goal = decoded(data['payloads'][cam][-1])
            np.testing.assert_array_equal(f['goal/' + cam + '/rgb'][:], goal)
            np.testing.assert_array_equal(cv2.cvtColor(cv2.imread(str(path / f'goal_{cam}.png')), cv2.COLOR_BGR2RGB), goal)
    return {
        'passed': True, 'actions': n, 'observations': n + 1, 'raw_files': len(inventory['files']),
        'export_contract': contract_version or 'legacy-archive',
        'episode_sha256': done['episode_sha256'], 'source_hdf5_sha256': raw_hdf5_sha,
        'raw_episode_sha256': raw_hdf5_sha, **release, **replay, **execution,
        'scene_seed': done['scene_seed'], 'physical_episode_id': done['physical_episode_id'],
        'initial_state_sha256': done['initial_state_sha256'],
        'camera_sync': data['camera_sync'],
    }


def export_episode(attempt_dir: Path, destination_dir: Path, split: str, release_metadata: dict):
    cv2.setNumThreads(1)
    source, dest = Path(attempt_dir), Path(destination_dir)
    release = validate_release(release_metadata)
    case = read(source / 'case.json')
    require(case.get('split') == split, 'Case split mismatch')
    contract = validate_standard_readback(source, 'RoboRAS', split, case)
    files = list(source_files(source))
    if dest.exists():
        raise FileExistsError('Refusing to overwrite existing episode: '+str(dest))
    data = inspect_core(source)
    execution = execution_proof(source, release)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name('.' + dest.name + '.' + uuid.uuid4().hex + '.exporting')
    temp.mkdir()
    try:
        inventory = []
        for src in files:
            rel = src.relative_to(source)
            if rel == Path('raw-episode.hdf5'):
                rel = Path('episode.hdf5')
            target = temp / 'raw' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            before = sha(src)
            shutil.copyfile(src, target)
            require(sha(target) == before, f'Raw copy hash mismatch: {src}')
            inventory.append({'path': 'raw/' + rel.as_posix(), 'source': str(src), 'bytes': target.stat().st_size, 'sha256': before})
        write(temp / 'raw/inventory.json', {'files': inventory, 'source_attempt': str(source), 'method': 'full sha256 verified byte copies'})
        pool = dest.parent.parent / '.replay-assets' if dest.parent.name == split else None
        replay = create_replay(source / 'scene.usda', temp / 'replay', release, pool=pool)
        shutil.copyfile(source / 'case.json', temp / 'case.json')
        if (source / 'review.mp4').is_file():
            shutil.copyfile(source / 'review.mp4', temp / 'review.mp4')

        n = data['n']
        with h5py.File(temp / 'episode.hdf5', 'w') as f:
            f.attrs.update(
                schema='111data-threeview/v1',
                variant='RoboRAS',
                task='bottle_in_basket',
                native_task='ras_r6_bottle_in_basket',
                basket_kind=case['basket_kind'],
                skus=json.dumps(case['skus']),
                label_version=LABEL_VERSION, label_alignment=LABEL_ALIGNMENT,
                signal_units='arm rad; semantic gripper metres',
                reference_coordinates='native physical servo arm radians; semantic gripper metres',
                reference_encoder_coordinates='raw encoder arm radians; semantic gripper metres',
                joint_coordinate_space=ENCODER_SPACE,
                action_alignment='current observation -> current interval command; no additional frame shift',
                previous_action_first='physical-home boundary token; actual prior command in previous_action_issued',
                camera_encoding='original JPEG bytes (240x320); decode to RGB',
                goal_index=n,
                physics_hz=250,
                collection_period_s=0.06,
                source_preserved='raw/episode.hdf5',
                scene_seed=case['seed'],
                physical_episode_id=data['identity']['physical_episode_id'],
                initial_state_sha256=case['initial_state_sha256'],
                **release,
            )
            for k in ('control_mode', 'A_enabled', 'ab', 'C_adapter', 'A_model_source'):
                f.attrs[k] = contract[k] if contract[k] is not None else ''
            for name, key in [('action', 'action'), ('label', 'label'), ('reference', 'reference'), ('reference_encoder', 'reference_encoder'),
                              ('state', 'state'), ('previous_action', 'previous'), ('previous_action_issued', 'issued')]:
                f.create_dataset('signals/' + name, data=data[key], compression='lzf')
            f.create_dataset('timestamps', data=data['times'])
            f.create_dataset('action_observation_index', data=np.arange(n, dtype=np.int64))
            f.create_dataset('action_dense_index', data=data['ticks'])
            f.create_dataset('label_dense_index', data=data['label_ticks'])
            f.create_dataset('action_command_tick', data=data['command_ticks'])
            f.create_dataset('phase', data=data['phase'].astype(object), dtype=h5py.string_dtype('utf-8'))
            f.create_dataset('language/instruction', data=case.get('instruction', ''))
            for cam in CAMERAS:
                payloads = data['payloads'][cam]
                arr = np.empty(len(payloads), dtype=object)
                for j_idx, payload in enumerate(payloads):
                    arr[j_idx] = np.frombuffer(payload, dtype=np.uint8)
                f.create_dataset(f'observation/{cam}/rgb', data=arr, dtype=h5py.vlen_dtype(np.uint8), compression='lzf')
                f.create_dataset(f'observation/{cam}/calibration_json', data=json.dumps([r['cameras'][cam] for r in data['calibration']]))
                goal = decoded(payloads[-1])
                f.create_dataset(f'goal/{cam}/rgb', data=goal, compression='lzf')
                require(cv2.imwrite(str(temp / f'goal_{cam}.png'), cv2.cvtColor(goal, cv2.COLOR_RGB2BGR)), 'PNG export failed')
            f.create_dataset('goal/proof_json', data=json.dumps(data['proof']))

        raw_hdf5_sha = sha(temp / 'raw/episode.hdf5')
        item = {
            'id': dest.name,
            'relative': f'{split}/{dest.name}',
            'domain': 'RoboRAS',
            'split': split,
            'slot': case['slot'],
            'basket_kind': case['basket_kind'],
            'skus': case['skus'],
            'scene_seed': case['seed'],
            'initial_state_sha256': case['initial_state_sha256'],
            'paired_domain_sha256': case['paired_domain_sha256'],
            'physical_episode_id': data['identity']['physical_episode_id'],
            'actions': n,
            'observations': n + 1,
            'source_hdf5_sha256': raw_hdf5_sha,
            'raw_episode_sha256': raw_hdf5_sha,
            'episode_sha256': sha(temp / 'episode.hdf5'),
            'label_version': LABEL_VERSION,
            'goal': data['proof'],
            'original_archive': str(source),
            'exporter_sha256': sha(Path(__file__)),
            'export_contract': EXPORT_CONTRACT,
            **release,
            **replay,
            **execution,
            'domain_contract': contract,
            'camera_sync': data['camera_sync'],
        }
        write(temp / 'metadata.json', item)
        artifacts = ['episode.hdf5', 'case.json', 'metadata.json', 'raw/inventory.json',
                     'replay/scene.usda', 'replay/manifest.json'] + [f'goal_{c}.png' for c in CAMERAS]
        if (temp / 'review.mp4').is_file():
            artifacts.append('review.mp4')
        item['artifact_sha256'] = {name: sha(temp / name) for name in artifacts}
        write(temp / 'COMPLETE.json', item)
        audit_episode(temp, expected_release=release)
        os.replace(temp, dest)
        return item
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def publish_dataset(dataset_root: Path, expected_total: int = 4, expected_train: int = 2,
                    expected_eval: int = 2, expected_validation: int = 0, expected_release=None):
    base = Path(dataset_root) / 'RoboRAS/bottle_in_basket'
    records = {split: [] for split in SPLITS}
    expected = {'train': expected_train, 'validation': expected_validation, 'evaluation': expected_eval}
    unique = ('scene_seed', 'physical_episode_id', 'source_hdf5_sha256', 'episode_sha256')
    seen = {key: {} for key in (*unique, 'initial_state_sha256')}
    release = validate_release(expected_release) if expected_release is not None else None
    audit_rows = []
    for split in SPLITS:
        sdir = base / split
        if not sdir.is_dir():
            continue
        for ep_dir in sorted(p for p in sdir.iterdir() if p.is_dir() and not p.name.startswith('.')):
            meta = read(ep_dir / 'COMPLETE.json')
            require(meta['label_version'] == LABEL_VERSION, 'Re-export with ctx_end before publishing')
            episode_release = validate_release(meta)
            release = release or episode_release
            require(release == episode_release, f'Mixed episode release provenance: {ep_dir}')
            res = audit_episode(ep_dir, expected_release=release)
            require(res['replay_verified'] and res['physical_execution_verified'], f'Missing episode evidence: {ep_dir}')
            require(meta['id'] == ep_dir.name and meta['split'] == split
                    and meta['relative'] == f'{split}/{ep_dir.name}', f'Episode directory identity mismatch: {ep_dir}')
            case = read(ep_dir / 'case.json')
            dr = case['domain_randomization']
            for field, index in seen.items():
                value = meta[field]
                previous = index.get(value)
                if previous is not None:
                    require(previous[0] == split, f'Cross-split leakage on {field}: {value}')
                    require(field not in unique, f'Duplicate {field} in {split}: {previous[1]} and {ep_dir.name}')
                index[value] = (split, ep_dir.name)
            settle = read(ep_dir / 'raw/episode/clutter_settle.json')
            max_clutter_deg = max(settle['max_angle_degrees'].values()) if settle['max_angle_degrees'] else 0.0
            records[split].append(meta)
            audit_rows.append({
                'slot': meta['slot'],
                'id': meta['id'],
                'split': split,
                'asset_split': dr['split'],
                'basket_kind': meta['basket_kind'],
                'skus': meta['skus'],
                'seed': meta['scene_seed'],
                'actions': meta['actions'],
                'observations': meta['observations'],
                'table_height_delta_m': round(dr['table_height_delta_m'], 5),
                'table_tex': dr['textures']['table']['path'] if dr['textures']['table'] else 'native',
                'bg_tex': dr['textures']['background']['path'] if dr['textures']['background'] else 'native',
                'clutter_requested': dr['clutter_requested'],
                'clutter_actual': read(ep_dir / 'raw/episode/domain_randomization.json')['changes']['clutter']['actual'],
                'settle_max_deg': round(max_clutter_deg, 4),
                'object_friction': dr.get('object_friction'),
                'dynamic_light': dr['lighting']['dynamic'],
                'audit': res,
            })

    for split, rows in records.items():
        write(base / f'{split}_manifest.json', {'split': split, 'count': len(rows), 'episodes': rows})

    # Train-only signal normalization statistics
    stats = {}
    if records['train']:
        for field in ('action', 'label', 'state', 'previous_action'):
            tot = np.zeros(14); sq = np.zeros(14); lo = np.full(14, np.inf); hi = -lo; cnt = 0
            for row in records['train']:
                with h5py.File(base / row['relative'] / 'episode.hdf5', 'r') as f:
                    v = f['signals/' + field][:].astype(np.float64)
                tot += v.sum(axis=0); sq += np.square(v).sum(axis=0); cnt += len(v)
                lo = np.minimum(lo, v.min(axis=0)); hi = np.maximum(hi, v.max(axis=0))
            mean = tot / cnt
            std = np.sqrt(np.maximum(sq / cnt - mean * mean, 0.0))
            stats[field] = {'count': cnt, 'mean': mean.tolist(), 'std': std.tolist(), 'min': lo.tolist(), 'max': hi.tolist()}
        write(base / 'provenance/train_statistics.json', {
            'split': 'train', 'episodes': len(records['train']),
            'units': 'arm rad; semantic grippers metres', 'fields': stats,
        })

    write(base / 'audit_summary.json', {
        'schema': '111data-threeview/v1',
        'domain': 'RoboRAS',
        'task': 'bottle_in_basket',
        'total': len(audit_rows),
        'train_count': len(records['train']),
        'validation_count': len(records['validation']),
        'evaluation_count': len(records['evaluation']),
        'all_passed': all(r['audit']['passed'] for r in audit_rows),
        **(release or {}),
        'episodes': audit_rows,
    })
    counts = {split: len(rows) for split, rows in records.items()}
    write(base / 'DATASET_READY.json', {
        'ready': bool(audit_rows) and len(audit_rows) == expected_total and counts == expected
        and all(r['audit']['passed'] for r in audit_rows),
        'total_episodes': len(audit_rows),
        'splits': counts,
        **(release or {}),
    })
    return audit_rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('--attempt', type=Path, required=True)
    e.add_argument('--dest', type=Path, required=True)
    e.add_argument('--split', choices=SPLITS, required=True)
    e.add_argument('--release-manifest', type=Path, required=True)
    a = sub.add_parser('audit')
    a.add_argument('--dest', type=Path, required=True)
    a.add_argument('--release-manifest', type=Path)
    pub = sub.add_parser('publish')
    pub.add_argument('--dataset-root', type=Path, required=True)
    pub.add_argument('--release-manifest', type=Path)
    pub.add_argument('--expected-total', type=int, default=4)
    pub.add_argument('--expected-train', type=int, default=2)
    pub.add_argument('--expected-eval', type=int, default=2)
    pub.add_argument('--expected-validation', type=int, default=0)
    args = p.parse_args()
    release = release_metadata_from_manifest(args.release_manifest) if args.release_manifest else None
    if args.cmd == 'export':
        print(json.dumps(export_episode(args.attempt, args.dest, args.split, release), indent=2))
    elif args.cmd == 'audit':
        print(json.dumps(audit_episode(args.dest, expected_release=release), indent=2))
    else:
        print(json.dumps(publish_dataset(args.dataset_root, args.expected_total, args.expected_train,
                                         args.expected_eval, args.expected_validation, release), indent=2))
