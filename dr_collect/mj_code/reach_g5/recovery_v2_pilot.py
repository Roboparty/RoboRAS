"""40-episode stratified 3D Recovery v2 pilot (5 SKUs x 2 arms x 4 modes, continuous interval sampling)."""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

H = Path('/data/roboras/ras_mj_isaac61_1325/mj_code/reach_g5')
ROOT = H.parent.parent
PKG = ROOT / 'packages/rp121-calib1127-v2/fast/package'
RUN_DIR = H / 'runs/recovery_v2_pilot'
PAIRS = [(0, 1), (8, 16), (16, 1), (12, 0), (12, 8), (0, 8), (1, 12), (16, 12)]
MODES = ('shallow_empty_miss', 'lateral_graze_miss', 'high_shoulder_slip', 'overshoot_bump_miss')
SKU_HEIGHT_MM = {0: 250.3, 1: 250.3, 8: 182.6, 12: 250.4, 16: 251.1}
SKUS = (0, 1, 8, 12, 16)
ARMS = ('left', 'right')


def build_slot_specs():
    """40 stratified slots: 5 SKUs x 2 arms x 4 modes (left->obj_i=0, right->obj_i=1 in 2-bottle G5)."""
    specs = []
    idx = 0
    for sku in SKUS:
        for arm in ARMS:
            obj_i = 0 if arm == 'left' else 1
            for mode in MODES:
                specs.append(dict(slot_id=idx, sku=sku, arm=arm, mode=mode, obj_i=obj_i))
                idx += 1
    return specs


def compose_matching_case(slot_dir: Path, spec: dict, attempt_idx: int, seed_cursor: list):
    """Compose fresh G5 cases until bottle[obj_i] matches target (sku, arm)."""
    sku, arm, obj_i = spec['sku'], spec['arm'], spec['obj_i']
    cand_pairs = [p for p in PAIRS if sku in p]
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES='', REACH_VERTICAL='1',
        R6_CALIB_DR_GROUP='G5', R6_CALIB_DR_CONFIG=str(PKG / 'config/dr_main5_config.json'),
    )
    for step in range(40):
        seed = 710_000_000 + spec['slot_id'] * 1000 + seed_cursor[0]
        seed_cursor[0] += 1
        pair = cand_pairs[(attempt_idx + step) % len(cand_pairs)]
        case = slot_dir / f'att_{attempt_idx}' / 'case'
        if case.exists():
            shutil.rmtree(case)
        case.parent.mkdir(parents=True, exist_ok=True)
        clog = case.parent / 'compose.log'
        with clog.open('w') as f:
            rc = subprocess.call([
                sys.executable, '-B', str(H / 'compose_reach.py'),
                '--case', str(case), '--slot', f'rec3d-{spec["slot_id"]:02d}-a{attempt_idx}',
                '--seed', str(seed), '--split', 'train', '--skus', *map(str, pair),
            ], env=env, stdout=f, stderr=subprocess.STDOUT)
        if rc != 0:
            continue
        sc = json.loads((case / 'scene.json').read_text())
        if obj_i < len(sc['objects']) and int(sc['objects'][obj_i]['model_id']) == sku and sc['objects'][obj_i]['arm'] == arm:
            pl = json.loads((case / 'plan.json').read_text())
            return case, seed, pair, sc, pl
    raise RuntimeError(f'Failed to compose matching case for {spec}')


def compute_fault_offsets_3d(spec: dict, sc: dict, pl: dict, seed: int, intervals: dict):
    """Continuously sample 3D noisy pose offset within calibrated SKU-safe intervals."""
    rng = np.random.default_rng(seed + 991)
    obj_i = spec['obj_i']
    o = sc['objects'][obj_i]
    p_obj = pl['objects'][obj_i]
    R_mm = 0.5 * float(o['body_jaw_profile']['width_max_m']) * 1000.0
    H_mm = SKU_HEIGHT_MM[spec['sku']]
    h_grasp = float(o['grasp_height_mm'])
    mcfg = intervals['modes'][spec['mode']]

    if spec['mode'] == 'shallow_empty_miss':
        lat_mm = float(rng.uniform(*mcfg['lat_mm']))
        depth_mm = -(R_mm + float(rng.uniform(*mcfg['depth_mm_rel_neg_R'])))
        dz_mm = float(rng.uniform(*mcfg['dz_mm']))
    elif spec['mode'] == 'lateral_graze_miss':
        axis = np.asarray(p_obj['planned_approach_direction_world'][:2], dtype=float)
        axis /= np.linalg.norm(axis)
        lat2d = np.array([-axis[1], axis[0]], dtype=float)
        pos_o = np.asarray(o['initial_xy'], dtype=float)
        obstacles = [np.asarray(sc['bin_xy'], dtype=float)] + [
            np.asarray(oo['initial_xy'], dtype=float) for j, oo in enumerate(sc['objects']) if j != obj_i
        ]
        d_plus = min(float(np.linalg.norm(pos_o + lat2d * 0.065 - obs)) for obs in obstacles)
        d_minus = min(float(np.linalg.norm(pos_o - lat2d * 0.065 - obs)) for obs in obstacles)
        sign = 1.0 if d_plus >= d_minus else -1.0
        lat_mm = sign * (R_mm + float(rng.uniform(*mcfg['lat_delta_above_R_mm'])))
        depth_mm = -(R_mm + float(rng.uniform(*mcfg['depth_mm_rel_neg_R'])))
        dz_mm = float(rng.uniform(*mcfg['dz_mm']))
    else:
        lat_mm = float(rng.uniform(*mcfg['lat_mm']))
        depth_mm = float(rng.uniform(*mcfg['depth_mm']))
        frac = float(rng.uniform(*mcfg['height_frac_of_H']))
        dz_mm = frac * H_mm - h_grasp

    return float(lat_mm), float(depth_mm), float(dz_mm)


def run_slot(job):
    spec, intervals = job
    slot_dir = RUN_DIR / f'slot_{spec["slot_id"]:02d}_sku{spec["sku"]}_{spec["arm"]}_{spec["mode"][:7]}_o{spec["obj_i"]}'
    of = slot_dir / 'slot_outcome.json'
    if of.exists():
        return json.loads(of.read_text())
    slot_dir.mkdir(parents=True, exist_ok=True)
    seed_cursor = [0]
    attempts = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', REACH_VERTICAL='1')
    passed_case = None
    test_lift_mm = float(intervals.get('test_lift_mm', 40.0))

    for att in range(3):
        case, seed, pair, sc, pl = compose_matching_case(slot_dir, spec, att, seed_cursor)
        lat_mm, depth_mm, dz_mm = compute_fault_offsets_3d(spec, sc, pl, seed, intervals)
        plog = case.parent / 'physics.log'
        with plog.open('w') as f:
            rc = subprocess.call([
                sys.executable, '-B', str(H / 'physics_reach.py'),
                '--case', str(case), '--cache', str(ROOT / 'mjcf_cache'), '--pkg', str(PKG),
                '--no-replay-check',
                '--recovery-mode', spec['mode'],
                '--recovery-obj-idx', str(spec['obj_i']),
                '--recovery-lat-mm', f'{lat_mm:.2f}',
                '--recovery-depth-mm', f'{depth_mm:.2f}',
                '--recovery-dz-mm', f'{dz_mm:.2f}',
                '--recovery-test-lift-mm', f'{test_lift_mm:.1f}',
            ], env=env, stdout=f, stderr=subprocess.STDOUT)
        ep = case / 'episode'
        diag = json.loads((ep / 'fault_diag.json').read_text()) if (ep / 'fault_diag.json').exists() else {}
        o_cls = diag.get('outcome_class', 'unknown')
        fault_accepted = (o_cls in ('fault_accepted', 'replan_ik_fail')) or ((ep / 'fault_observation.json').exists())
        gc = json.loads((ep / 'gripper_constraints.json').read_text()) if (ep / 'gripper_constraints.json').exists() else {}
        ts = json.loads((ep / 'task_success.json').read_text()) if (ep / 'task_success.json').exists() else {}
        rec = dict(
            attempt=att, seed=seed, skus=list(pair), case=str(case),
            lat_mm=round(lat_mm, 2), depth_mm=round(depth_mm, 2), dz_mm=round(dz_mm, 2),
            passed=(rc == 0), rc=rc, outcome_class=o_cls,
            fault_accepted=bool(fault_accepted),
            w_before_lift_mm=round(diag.get('w_before_lift_mm', 0.0), 2) if 'w_before_lift_mm' in diag else None,
            w_at_k_mm=round(diag.get('measured_w_at_k_m', 0.0) * 1000.0, 2) if 'measured_w_at_k_m' in diag else None,
            slipped_during_lift=diag.get('slipped_during_lift'),
            contact_N=round(diag.get('peak_contact_N', 0.0), 2) if 'peak_contact_N' in diag else None,
            shift_mm=round(diag.get('displacement_m', diag.get('shift_at_k_mm', 0.0) / 1000.0) * 1000.0, 2) if diag else None,
            tilt_deg=round(diag.get('tilt_deg', diag.get('tilt_at_k_deg', 0.0)), 2) if diag else None,
            other_mm=round(diag.get('other_bottle_shift_mm', 0.0), 2) if 'other_bottle_shift_mm' in diag else None,
            max_gc_shift_mm=gc.get('max_finger_center_shift_mm'),
            train_start_index=diag.get('train_start_index'),
            failed_checks=[k for k, v in ts.get('checks', {}).items() if not v] if ts else [],
        )
        attempts.append(rec)
        if rc == 0:
            passed_case = rec
            break

    out = dict(spec=spec, passed=bool(passed_case), first_attempt=attempts[0], final_pass=passed_case, attempts=attempts)
    of.write_text(json.dumps(out, indent=2))
    print(f"[slot {spec['slot_id']:02d}] sku={spec['sku']:2d} {spec['arm']:5s} {spec['mode']:19s} o{spec['obj_i']} -> att0={attempts[0]['outcome_class']} ({'PASS' if attempts[0]['passed'] else 'FAIL'}) slot_pass={out['passed']}", flush=True)
    return out


def main():
    intervals = json.loads((H / 'runs/recovery_v2_3d_sweep/calibrated_intervals.json').read_text())
    specs = build_slot_specs()
    print(f'Running 40-slot 3D Recovery v2 pilot ({len(specs)} slots, 64 CPU workers)...', flush=True)
    with cf.ThreadPoolExecutor(64) as pool:
        results = list(pool.map(run_slot, [(s, intervals) for s in specs]))

    first = [r['first_attempt'] | r['spec'] for r in results]
    n0 = len(first)
    tipped0 = sum(1 for r in first if r['outcome_class'] == 'tipped')
    acc_grasp0 = sum(1 for r in first if r['outcome_class'] == 'accidental_grasp')
    acc0 = [r for r in first if r['fault_accepted']]
    rec_pass0 = sum(1 for r in acc0 if r['passed'])

    by_sku = {}
    sku_rates = []
    for sku in SKUS:
        sub = [r for r in first if r['sku'] == sku]
        a_s = [r for r in sub if r['fault_accepted']]
        rate = len(a_s) / len(sub)
        sku_rates.append(rate)
        by_sku[str(sku)] = dict(
            n=len(sub), fault_accepted=len(a_s), fault_accept_rate=round(rate, 4),
            recovered_of_accepted=f"{sum(1 for r in a_s if r['passed'])}/{len(a_s)}",
            slot_eventually_passed=f"{sum(1 for r in results if r['spec']['sku']==sku and r['passed'])}/{len(sub)}",
            classes=dict(Counter(r['outcome_class'] for r in sub)),
        )

    by_mode = {}
    for m in MODES:
        sub = [r for r in first if r['mode'] == m]
        a_m = [r for r in sub if r['fault_accepted']]
        by_mode[m] = dict(
            n=len(sub), fault_accepted=len(a_m),
            recovered_of_accepted=f"{sum(1 for r in a_m if r['passed'])}/{len(a_m)}",
            slot_eventually_passed=f"{sum(1 for r in results if r['spec']['mode']==m and r['passed'])}/{len(sub)}",
            classes=dict(Counter(r['outcome_class'] for r in sub)),
            slipped_of_acc=sum(1 for r in a_m if r.get('slipped_during_lift')),
            w_k_max_mm=round(float(max([r['w_at_k_mm'] for r in a_m if r['w_at_k_mm'] is not None], default=0.0)), 2),
            contact_N_med=round(float(np.median([r['contact_N'] for r in a_m if r['contact_N'] is not None])), 2) if a_m else None,
            shift_mm_med=round(float(np.median([r['shift_mm'] for r in a_m if r['shift_mm'] is not None])), 2) if a_m else None,
        )

    gcs = [r['max_gc_shift_mm'] for r in first if r['max_gc_shift_mm'] is not None]
    others = [r['other_mm'] for r in first if r['other_mm'] is not None]
    ratio = (max(sku_rates) / min(sku_rates)) if min(sku_rates) > 0 else float('inf')

    kill = dict(
        per_sku_accept_ge_60pct=all(v >= 0.60 for v in sku_rates),
        tipping_lt_10pct=(tipped0 / n0) < 0.10,
        accidental_grasp_lt_20pct=(acc_grasp0 / n0) < 0.20,
        recovery_success_ge_80pct=(rec_pass0 / len(acc0) >= 0.80) if acc0 else False,
        sku_ratio_le_1_5=(ratio <= 1.5),
        finger_center_shift_le_1mm=(max(gcs) <= 1.0) if gcs else True,
        other_bottle_le_3mm=(max(others) <= 3.0) if others else True,
    )

    summary = dict(
        n_slots=n0,
        slots_passed_within_3att=sum(1 for r in results if r['passed']),
        first_attempt=dict(
            fault_accepted=f'{len(acc0)}/{n0}',
            fault_accept_rate=round(len(acc0) / n0, 4),
            recovered_of_accepted=f'{rec_pass0}/{len(acc0)}',
            recovery_success_rate=round(rec_pass0 / len(acc0), 4) if acc0 else 0.0,
            tipped=f'{tipped0}/{n0}',
            accidental_grasp=f'{acc_grasp0}/{n0}',
            sku_accept_ratio=round(ratio, 3),
            max_gc_shift_mm=round(float(max(gcs)), 4) if gcs else None,
            max_other_shift_mm=round(float(max(others)), 3) if others else None,
        ),
        kill_criteria=kill,
        by_sku=by_sku,
        by_mode=by_mode,
        slots=[dict(slot_id=r['spec']['slot_id'], sku=r['spec']['sku'], arm=r['spec']['arm'],
                    mode=r['spec']['mode'], obj_i=r['spec']['obj_i'],
                    att0_cls=r['first_attempt']['outcome_class'], att0_pass=r['first_attempt']['passed'],
                    att0_fails=r['first_attempt']['failed_checks'],
                    final_pass=r['passed'], pass_case=r['final_pass']['case'] if r['final_pass'] else None)
               for r in results],
    )
    (RUN_DIR / 'pilot_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'slots'}, indent=2))


if __name__ == '__main__':
    main()
