"""Recovery-specific adaptation of the frozen r6 exporter (same signals and label clock)."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import uuid
from contextlib import contextmanager
import export_and_audit_111data as frozen

import cv2
import h5py
import numpy as np
from joint_coordinates import JointCoordinates, ENCODER_SPACE
from common_parameters import (IDENTITY, effective_a_parameters,
                               validate_dense_commands, physical_reference)
from camera_sync import audit_calibration
from replay_bundle import audit_replay, create_replay, sha

from export_and_audit_111data import (
    CAMERAS, SPLITS, REQUIRED_EP, LABEL_VERSION, LEGACY_LABEL_VERSION, LABEL_ALIGNMENT,
    read, write, require, close, decoded, no_hdf_links, validate_release, execution_proof,
    validate_standard_readback, source_files, release_metadata_from_manifest,
)
EXPORT_CONTRACT = 'ras-stage-b-recovery-episode/v1'

FAMILY_CONTRACTS = {
    'noisy_pose_3d': ('eccentric_misgrasp_drag','lateral_graze_miss','shallow_bump_miss',
                      'shallow_empty_miss','overshoot_bump_miss','high_shoulder_slip'),
    'adc_external_force': ('adc_approach_push',),
    'midflight_retarget': ('midflight_retarget',),
    'dagger_takeover': ('dagger_takeover',),
}
FAMILY_OF_FAULT = {fault: family for family, faults in FAMILY_CONTRACTS.items() for fault in faults}
NEW_ATTRS = ('recovery_family','recovery_end_index','trigger_reason','ckpt_hash','round_id')

@contextmanager
def scoped_dense_validator(family, scope):
    if family != 'dagger_takeover':
        yield
        return
    original = frozen.validate_dense_commands
    def suffix(a,t,indices,home):
        k = scope['train_start_tick']
        require(len(a)%15==k%15==0 and 0<k<len(a), 'Invalid takeover scope')
        np.testing.assert_allclose(t,np.arange(len(a))*.004,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(indices,np.arange(0,len(a),15))
        blocks = a[:k].reshape(-1,15,14)
        require(np.isfinite(blocks).all() and np.all(blocks==blocks[:,:1]),
                'Nonfinite or non-ZOH policy prefix')
        require(np.all((blocks[:,:,[6,13]]>=0.0)&(blocks[:,:,[6,13]]<=.070)), 'Invalid policy width')
        # Frozen coordinate readback checks actual encoder limits on the full trace.
        report = validate_dense_commands(a[k:],t[k:]-t[k],indices[k//15:]-k,a[k-1])
        report.pop('physics_ticks'); report.pop('physics_period_s')
        report['method'] += ' (dagger suffix from k_tick)'
        return report
    try:
        frozen.validate_dense_commands = suffix
        yield
    finally:
        frozen.validate_dense_commands = original
        assert frozen.validate_dense_commands is original

def family_readback(root, domain, split, case):
    rec = read(root/'episode/fault_observation.json')
    family = FAMILY_OF_FAULT[rec['fault_type']]
    require(rec.get('recovery_family',family)==family, 'Fault family mismatch')
    with scoped_dense_validator(family,rec):
        return validate_standard_readback(root,domain,split,case)

def recovery_attrs(rec):
    if FAMILY_OF_FAULT[rec['fault_type']]=='noisy_pose_3d':
        return {}
    return {k:rec[k] for k in NEW_ATTRS if k in rec}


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
    log = read(ep / 'events.json')
    rs = log['recoveries']
    verdicts = [rt.get('official', {})] + [e for e in log['events'] if e.get('phase') == 'official_result']
    require(len(rs) == 1 and len(verdicts) == 2 and all(v.get('plan_success') and v.get('check_success') and v.get('recoveries') == rs for v in verdicts), 'Recovery verdicts failed')
    recovery = rs[0]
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
        k, start, retry = (recovery[key] for key in ('train_start_index','train_start_tick','replan_tick'))
        a = recovery['snapshot_A_tick']
        fault_type = recovery.get('fault_type', '')
        require(0 < k < n and ticks[k] == start and 0 <= a < start < retry < len(dt), 'Invalid recovery index')
        require(recovery == read(ep / 'fault_observation.json'), 'Fault observation mismatch')
        phases = dense['phase']
        if fault_type == 'eccentric_misgrasp_drag':
            require(0 <= recovery['tilt_deg'] <= 30 and (0.01 <= recovery['displacement_m'] <= 0.04 or
                    10 <= recovery['tilt_deg'] <= 30), 'Fault magnitude outside envelope')
            require(set(phases[a:start]) == {'fault_entry','fault_close','fault_drag'} and
                    set(phases[start:retry]) == {'fault_release','fault_retract','safe_rest'} and
                    phases[start] == 'fault_release' and phases[retry-1] == 'safe_rest',
                    'Fault, release or retry boundaries disagree with commands')
        elif fault_type in ('lateral_graze_miss', 'shallow_bump_miss', 'shallow_empty_miss', 'overshoot_bump_miss', 'high_shoulder_slip'):
            require(recovery.get('not_grasped_verified') is True, 'Recovery v2 missing not_grasped verification')
            require(float(recovery.get('measured_w_at_k_m', 1.0)) < 0.015 and float(recovery.get('bottle_lift_at_k_mm', 99.0)) < 8.0,
                    'Recovery v2 failed strict observability (<15mm empty jaw, <8mm lift) at k')
            require(0 <= recovery['tilt_deg'] < 8.0 and 0.0 <= recovery['displacement_m'] <= 0.045,
                    'Fault magnitude outside v2 recovery envelope')
            if fault_type in ('lateral_graze_miss', 'overshoot_bump_miss', 'high_shoulder_slip'):
                require(float(recovery.get('peak_contact_N', 0.0)) > 0.04,
                        f'{fault_type} missing physical contact')
            if fault_type == 'lateral_graze_miss':
                require(abs(float(recovery.get('jaw_y_err_mm', 0.0))) >= 0.35 * float(recovery.get('D_grip_m', 0.05)) * 1000.0,
                        'Lateral graze missing lateral clearance')
            require(float(recovery.get('other_bottle_shift_mm', 0.0)) <= 3.0,
                    'Untouched bottle displaced > 3 mm during recovery fault')
            expected_pre = {'fault_entry', 'fault_close', 'fault_test_lift'} if float(recovery.get('test_lift_mm', 0.0)) > 0.0 else {'fault_entry', 'fault_close'}
            require(set(phases[a:start]) == expected_pre and
                    phases[start] == 'fault_retract_closed' and
                    set(phases[start:retry]).issubset({'fault_retract_closed', 'fault_release', 'fault_settle_brief'}) and
                    phases[retry - 1] in ('fault_release', 'fault_settle_brief'),
                    'Recovery v2 fault, release or retry boundaries disagree with commands')
        elif fault_type == 'adc_approach_push':
            w = dense['bottle_xfrc_applied']
            count = len(read(ep/'plan.json')['objects'])
            require(w.shape==(len(dt),count,6) and w.dtype==np.float64 and np.isfinite(w).all(),
                    'Invalid bottle wrench trace')
            require(w[a:start,recovery['object']].any() and not w[start:].any(), 'Invalid wrench interval')
            require(.020<=recovery['displacement_m']<=.045 and recovery['tilt_deg']<8 and
                    recovery['other_bottle_shift_mm']<=3. and recovery['brake_displacement_m']>=.005
                    and retry-start>=15 and np.all(phases[start:retry]=='adc_hold'), 'ADC contract failed')
        elif fault_type == 'midflight_retarget':
            require(recovery['external_force_zero'] is True and 'bottle_xfrc_applied' not in dense
                    and .020<=recovery['offset_m']<=.045 and recovery['wrist_offset_x_px']>=6
                    and np.all(phases[start:retry]=='retarget_brake')
                    and np.all(dense['action_qpos_target'][a:retry, [6,13]]==.070), 'Retarget contract failed')
            pose = np.asarray(recovery['original_pose'])
            oi = recovery['object']
            obj = read(attempt_root/'scene.json')['objects'][oi] if (attempt_root/'scene.json').exists() else read(ep/'plan.json')['objects'][oi]
            h = obj['grasp_height_mm']*.001
            pts = pose[:3,3]+pose[:3,1]*h + np.array([np.zeros(3),recovery['offset_world']])
            cam = read(ep/'camera_calibration.json')[k]['cameras'][recovery['arm']+'_camera']
            T = np.asarray(cam['world_from_cv'])
            cv = (pts-T[:3,3]) @ T[:3,:3]
            require(cv[:,2].min()>0 and abs(np.diff(cam['K'][0][0]*cv[:,0]/cv[:,2])[0])>=6,
                    'Rendered wrist offset below threshold')
        elif fault_type=='dagger_takeover':
            require(np.all(phases[:start]=='policy') and not np.any(phases[start:]=='policy'),
                    'Policy prefix partition mismatch')
        else:
            raise AssertionError(f'Unknown recovery fault_type: {fault_type}')
        locks = read(ep / 'finger_lock.json')
        if fault_type=='dagger_takeover':
            expected = recovery['remaining_objects']
            require(locks['passed'] and sorted(r['object'] for r in locks['objects'])==sorted(expected),
                    'Missing takeover object lock')
            for r in locks['objects']:
                require((r['source']=='expert' and r['lock_tick']>=retry) or
                        (r['source']=='policy_handover' and r['lock_tick']==start),'Invalid lock source')
            held = set()
            for e in locks['policy_events']:
                key=e['arm']
                require(e['tick']<=start,'Late policy event')
                if e['event']=='lock':
                    require(key not in held,'Double policy lock'); held.add(key)
                else:
                    require(e['event'] in ('unlock','handover') and key in held,'Unpaired policy unlock')
                    held.remove(key)
            require(not held,'Unclosed policy events')
        else:
            expected = list(range(len(read(ep/'plan.json')['objects'])))
            require(locks['passed'] and all(row['unlock_tick'] < a or row['lock_tick'] >= retry
                    for row in locks['objects']), 'Failed interaction acquired a lock')
        replans = [e for e in log['events'] if e['phase']=='live_replan']
        require([e['object'] for e in replans] == expected
                and any(e['tick']==retry and e['pose']==recovery['live_pose'] for e in replans),
                'Missing live pose at retry')
        require(np.array_equal(dense['action_qpos_target'][retry-1], recovery['command_at_replan']),
                'Replan command boundary differs')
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
            'camera_sync': sync, 'recovery': recovery,
        }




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
    contract = family_readback(path / 'raw', done['domain'], done['split'], case)
    require(done.get('domain_contract') == contract, 'Derived domain contract mismatch')
    data = inspect_core(path / 'raw', path / 'raw/episode.hdf5')
    require(data['identity']['physical_episode_id'] == done['physical_episode_id'], 'Physical identity mismatch')
    require(done.get('camera_sync') == data['camera_sync'], 'Camera synchronization evidence differs from COMPLETE')
    n = data['n']
    require(done['actions'] == n and done['observations'] == n + 1, 'Action/obs count mismatch')
    with h5py.File(path / 'episode.hdf5', 'r') as f:
        no_hdf_links(f)
        for key in ('fault_type','train_start_index'):
            require(f.attrs[key] == done[key] == data['recovery'][key], f'Recovery attribute differs: {key}')
        require({k:f.attrs[k] for k in NEW_ATTRS if k in f.attrs}==recovery_attrs(data['recovery']),
                'Family attributes disagree')
        require(bool(f.attrs['replay_verified']) == replay['replay_verified'] and
                bool(f.attrs['physical_execution_verified']) == execution['physical_execution_verified'] and
                f.attrs['camera_sync'] == data['camera_sync']['peak_pose_matrix_error'] <= 5e-5,
                'HDF verification evidence differs')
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
    contract = family_readback(source, 'RoboRAS', split, case)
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
                train_start_index=data['recovery']['train_start_index'], fault_type=data['recovery']['fault_type'],
                replay_verified=replay['replay_verified'], physical_execution_verified=execution['physical_execution_verified'],
                camera_sync=data['camera_sync']['peak_pose_matrix_error'], export_contract=EXPORT_CONTRACT,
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
            for key,val in recovery_attrs(data['recovery']).items():
                f.attrs[key] = val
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
            'train_start_index': data['recovery']['train_start_index'], 'fault_type': data['recovery']['fault_type'],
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
    args = p.parse_args()
    release = release_metadata_from_manifest(args.release_manifest) if args.release_manifest else None
    if args.cmd == 'export':
        print(json.dumps(export_episode(args.attempt, args.dest, args.split, release), indent=2))
    elif args.cmd == 'audit':
        print(json.dumps(audit_episode(args.dest, expected_release=release), indent=2))
