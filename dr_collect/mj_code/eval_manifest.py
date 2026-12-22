"""Generate a frozen, deterministic unseen evaluation bank for dual-arm Piper R6/G5.

Rules enforced:
- Uses `split='evaluation'` and asserts `asset_split == 'unseen'` for every case.
- Fixes `(pair, group)` per slot index before stepping seeds, keeping SKU/DR balance deterministic.
- Never filters out cases by expert or policy success; only skips uncomposable scenes or settle-unstable clutter.
- Rejects any seed appearing in `--exclude-seeds` or `--exclude-manifests`.
"""
import argparse
from collections import Counter
import concurrent.futures as cf
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from spec_physics import CODE, PAIRS, PKG, ROOT, dump, package_env


def _canonical_sha(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def collect_excluded_seeds(paths, extra_seeds):
    excluded = {int(s) for s in extra_seeds}
    for p in paths:
        path = Path(p).resolve()
        if not path.exists():
            raise FileNotFoundError(f'Exclude manifest not found: {path}')
        if path.suffix == '.json':
            data = json.loads(path.read_text(encoding='utf-8'))
            rows = data.get('records', data.get('cases', data if isinstance(data, list) else []))
            for row in rows:
                if isinstance(row, dict):
                    if 'seed' in row:
                        excluded.add(int(row['seed']))
                    elif isinstance(row.get('case'), dict) and 'seed' in row['case']:
                        excluded.add(int(row['case']['seed']))
        elif path.suffix == '.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    row = json.loads(line)
                    if 'seed' in row:
                        excluded.add(int(row['seed']))
    return excluded


def verify_settle_once(case_dir: Path, pkg_dir: Path, cache_dir: Path) -> dict:
    """Run deterministic 2500-tick Phase-0 settle stability check on a temporary XML."""
    import tempfile
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    for p in (pkg_dir / 'code/v3_helpers', pkg_dir / 'code', pkg_dir / 'scene', CODE):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import r6_abc_control as ABC
    from joint_coordinates import JointCoordinates
    from package_runtime import PackageRuntime
    from gripper_geometry import restore_finger_assembly
    from usd_to_mjcf import build_case_mjcf
    from pxr import Usd

    scene = json.loads((case_dir / 'scene.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td)
        xml_path = tmp_p / 'settle_probe.xml'
        _, map_info = build_case_mjcf(case_dir, pkg_dir, cache_dir, xml_path, verify_fk=False)
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)

        stage = Usd.Stage.Open(str(case_dir / 'scene.usda'))
        ras_runtime = PackageRuntime(stage, pkg_dir / 'scene', allow_unaccepted=True)
        from sim2real_visual_cal import apply_sim2real_runtime_calibration
        apply_sim2real_runtime_calibration(ras_runtime)
        import roboras_full_dr as full
        rec = full.load_case(case_dir,json.loads((case_dir/'case.json').read_text()))
        if (case_dir / 'calibration_dr16.json').exists():
            import calib_dr16_r6 as CDR
            calib_rec = json.loads((case_dir / 'calibration_dr16.json').read_text(encoding='utf-8'))
            CDR.CalibDR16(pkg_dir / 'config/dr_main5_config.json', calib_rec['group']).apply_model(ras_runtime, calib_rec)
        if rec:
            full.apply_runtime(ras_runtime, rec)
        coordinates = {s: JointCoordinates.from_runtime(stage, ras_runtime, s) for s in ('left', 'right')}
        restore_finger_assembly(stage, pkg_dir / 'scene')

        arm_qadr = {s: [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{s}_joint{j}')]) for j in range(1, 7)] for s in ('left', 'right')}
        arm_aids = {s: [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act_{s}_joint{j}')) for j in range(1, 7)] for s in ('left', 'right')}
        fin_aids = {s: [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act_{s}_joint{j}')) for j in (7, 8)] for s in ('left', 'right')}
        kv_over_kp = {s: [float(-m.actuator_biasprm[aid, 2]) / max(float(m.actuator_gainprm[aid, 0]), 1e-6) for aid in arm_aids[s]] for s in ('left', 'right')}
        q0_by_side = {s: coordinates[s].inverse([d.qpos[adr] for adr in arm_qadr[s]]) for s in ('left', 'right')}
        ep_tmp = tmp_p / 'ep'
        ep_tmp.mkdir()
        calib_flag = (case_dir / 'calibration_dr16.json').exists() and json.loads((case_dir / 'calibration_dr16.json').read_text()).get('group') != 'G1'
        controllers, gripper_controllers, _, _, _ = ABC.configure_roboras_r6(
            stage, q0_by_side, ep_tmp, scene_dir=pkg_dir / 'scene', calibration_dr_applied=calib_flag,
        )
        if rec:
            full.apply_controls(controllers, gripper_controllers, ras_runtime, rec)
        else:
            for s in ('left', 'right'):
                gripper_controllers[s].arm = copy.deepcopy(ras_runtime.gripper['arms'][s])
        for s in ('left', 'right'):
            controllers[s].command(np.zeros(6))
            gripper_controllers[s].command(0.070)

        bottle_bids = [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b['name'])) for b in map_info['bottles']]
        clutter_bids = [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, c['name'])) for c in map_info['clutter']]
        probe_bids = list(clutter_bids) + list(bottle_bids)
        initial_bottle_pos = np.array([d.xpos[bid].copy() for bid in bottle_bids])
        probe_frames = []
        dt = 0.004
        substeps = 12
        m.opt.timestep = dt / substeps
        for st_tick in range(2500):
            for s in ('left', 'right'):
                slides = gripper_controllers[s].advance(dt)
                for aid, val in zip(fin_aids[s], slides):
                    d.ctrl[aid] = float(val)
                raw_q, raw_v = controllers[s].position, controllers[s].velocity
                qref = coordinates[s].forward(raw_q)
                vref = coordinates[s].jacobian(raw_q) @ raw_v
                ctrl_vec = qref + kv_over_kp[s] * vref
                for aid, val in zip(arm_aids[s], ctrl_vec):
                    d.ctrl[aid] = float(val)
            for _ in range(substeps):
                mujoco.mj_step(m, d)
            for s in ('left', 'right'):
                controllers[s].advance()
            if st_tick >= 2450:
                probe_frames.append([Rotation.from_matrix(d.xmat[bid].reshape(3, 3)).as_quat() for bid in probe_bids])

        q_arr = np.asarray(probe_frames)
        dot = np.abs(np.sum(q_arr * q_arr[-1], axis=-1))
        angles = np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
        max_angle = float(angles.max()) if angles.size else 0.0
        bottle_drift = float(np.max(np.linalg.norm(np.array([d.xpos[bid].copy() for bid in bottle_bids]) - initial_bottle_pos, axis=1)))
        return {'qualified': bool(max_angle <= 3.0 and bottle_drift <= 0.015), 'max_angle_deg': max_angle, 'bottle_drift_m': bottle_drift}


def build_manifest(out_dir: Path, n: int, groups: list, planner: str, seed_base: int,
                   exclude_skus: list, excluded_seeds: set, workers: int, verify_settle: bool, roboras_dr='off'):
    if roboras_dr=='on' and planner!='reach':
        raise ValueError('Full DR requires reach composer')
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_root = out_dir / 'cases'
    logs_root = out_dir / 'logs'
    cases_root.mkdir(exist_ok=True)
    logs_root.mkdir(exist_ok=True)

    excl = {int(s) for s in exclude_skus}
    active_pairs = [p for p in PAIRS if not (set(p) & excl)]
    if not active_pairs:
        raise ValueError(f'exclude_skus={sorted(excl)} leaves no SKU pairs')

    cache_dir = Path(os.environ.get('REACH_MJCF_CACHE', ROOT / 'mjcf_cache'))
    if verify_settle and not (cache_dir / 'cache_meta.json').is_file():
        print('[eval_manifest] Prebuilding single-process MJCF cache...', flush=True)
        subprocess.run([sys.executable, '-B', str(CODE / 'usd_to_mjcf.py'), '--pkg', str(PKG), '--cache', str(cache_dir)],
                       check=True)

    compose_bin = CODE / 'reach_g5/compose_reach.py' if planner == 'reach' else PKG / 'code/compose_r6_case.py'
    stride = max(n, 1000)

    def build_slot(i: int):
        pair = active_pairs[i % len(active_pairs)]
        group = groups[i % len(groups)]
        slot_name = f'eval-{i:05d}'
        slot_dir = cases_root / slot_name
        case_dir = slot_dir / 'case'
        receipt_p = slot_dir / 'receipt.json'
        if receipt_p.is_file() and (case_dir / 'case.json').is_file():
            rec = json.loads(receipt_p.read_text(encoding='utf-8'))
            if rec.get('roboras_dr', 'off') != roboras_dr:
                raise ValueError(f'{slot_name}: existing bank uses a different RoboRAS DR setting')
            if int(rec['seed']) not in excluded_seeds:
                return rec
            raise ValueError(f'Existing bank slot {slot_name} seed {rec["seed"]} now in excluded_seeds')

        rejects = []
        max_attempts = 200
        for attempt in range(max_attempts):
            seed = seed_base + i + attempt * stride
            if seed in excluded_seeds:
                rejects.append({'attempt': attempt, 'seed': seed, 'reason': 'excluded_seed'})
                continue
            if slot_dir.exists():
                shutil.rmtree(slot_dir)
            slot_dir.mkdir(parents=True, exist_ok=True)
            log_p = logs_root / f'{slot_name}.a{attempt}.compose.log'
            env = dict(
                package_env(),
                CUDA_VISIBLE_DEVICES='',
                R6_ROBORAS_DR=roboras_dr, R6_CALIB_DR_GROUP=group,
                R6_CALIB_DR_CONFIG=str(PKG / 'config/dr_main5_config.json'),
            )
            if planner == 'reach':
                env['REACH_VERTICAL'] = env.get('REACH_VERTICAL', '1')
            cmd = [
                sys.executable, '-B', str(compose_bin),
                '--case', str(case_dir), '--slot', f'{slot_name}-{seed}',
                '--seed', str(seed), '--split', 'evaluation', '--skus', *map(str, pair),
            ]
            with log_p.open('w', encoding='utf-8') as fh:
                rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
            if rc:
                tail = log_p.read_text(errors='replace')[-1500:]
                err_lines = [s for s in tail.splitlines() if s.startswith(('ValueError:', 'RuntimeError:', 'DRError:'))]
                reason = err_lines[-1] if err_lines else f'compose_rc_{rc}'
                if not reason.startswith(('ValueError:', 'DRError:', 'RuntimeError: Unable to')):
                    raise RuntimeError(f'{slot_name} infrastructure failure: {log_p}: {reason}')
                rejects.append({'attempt': attempt, 'seed': seed, 'reason': reason})
                continue

            meta = json.loads((case_dir / 'case.json').read_text(encoding='utf-8'))
            if meta.get('asset_split') != 'unseen':
                raise ValueError(f'{slot_name}: expected asset_split=unseen, got {meta.get("asset_split")!r}')

            settle_info = None
            if verify_settle:
                settle_info = verify_settle_once(case_dir, PKG, cache_dir)
                if not settle_info['qualified']:
                    rejects.append({'attempt': attempt, 'seed': seed, 'reason': f'settle_unstable: {settle_info}'})
                    continue

            record = {
                'slot': slot_name,
                'index': i,
                'seed': int(seed),
                'group': group,
                'skus': list(pair),
                'asset_split': 'unseen',
                'split': 'evaluation',
                'planner': planner,
                'case_rel': str(case_dir.relative_to(out_dir)).replace('\\', '/'),
                'scene_usda_sha256': hashlib.sha256((case_dir / 'scene.usda').read_bytes()).hexdigest(),
                'initial_state_sha256': meta['initial_state_sha256'],
                'evaluation_case_sha256': _canonical_sha({
                    'slot': slot_name,
                    'seed': int(seed),
                    'group': group,
                    'skus': list(pair),
                    'initial_state_sha256': meta['initial_state_sha256'],
                }),
                'settle_check': settle_info,
                'rejected_attempts': rejects,
            }
            if roboras_dr=='on':
                record['roboras_dr'] = roboras_dr
                record['evaluation_case_sha256'] = _canonical_sha([record['evaluation_case_sha256'], meta['roboras_dr']])
            dump(receipt_p, record)
            print(f'[eval_manifest] {slot_name} seed={seed} group={group} pair={pair} rejects={len(rejects)}', flush=True)
            return record
        raise RuntimeError(f'Exhausted {max_attempts} attempts for {slot_name} (pair={pair}, group={group})')

    with cf.ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(build_slot, range(n)))

    seeds = [r['seed'] for r in records]
    assert len(set(seeds)) == len(records), 'Duplicate seed in eval manifest'
    assert not (set(seeds) & excluded_seeds), 'Seed overlap with excluded set'

    cases_path = out_dir / 'cases.json'
    manifest_payload = {
        'schema': 'ras-piper-eval-manifest/1',
        'n': len(records),
        'groups': groups,
        'planner': planner,
        'seed_base': seed_base,
        'selected_by_expert_success': False,
        'records': records,
    }
    dump(cases_path, manifest_payload)
    manifest_sha = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    summary = {
        'schema': 'ras-piper-eval-manifest-summary/1',
        'manifest_sha256': manifest_sha,
        'n': len(records),
        'planner': planner,
        'groups': dict(Counter(r['group'] for r in records)),
        'pairs': dict(Counter(f'{r["skus"][0]}_{r["skus"][1]}' for r in records)),
        'total_rejected_before_freeze': sum(len(r['rejected_attempts']) for r in records),
        'verify_settle': bool(verify_settle),
        'excluded_seeds_count': len(excluded_seeds),
        'seed_min': min(seeds),
        'seed_max': max(seeds),
    }
    dump(out_dir / 'summary.json', summary)
    return manifest_payload, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--roboras-dr', choices=('on','off'), default='off')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--groups', nargs='+', choices=['G1', 'G2', 'G3', 'G4', 'G5'], default=['G5'])
    ap.add_argument('--planner', choices=['reach', 'frozen'], default='reach')
    ap.add_argument('--seed-base', type=int, default=710000000)
    ap.add_argument('--exclude-skus', nargs='*', type=int, default=[])
    ap.add_argument('--exclude-manifests', nargs='*', type=Path, default=[])
    ap.add_argument('--exclude-seeds', nargs='*', type=int, default=[])
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--no-verify-settle', action='store_true')
    a = ap.parse_args()
    excluded = collect_excluded_seeds(a.exclude_manifests, a.exclude_seeds)
    _, summary = build_manifest(
        a.out_dir, a.n, a.groups, a.planner, a.seed_base,
        a.exclude_skus, excluded, a.workers, not a.no_verify_settle, a.roboras_dr,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
