"""3D noisy-pose interval calibration sweep for high_shoulder_slip (dz>0) & overshoot_bump_miss (depth>0)."""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

H = Path('/data/roboras/ras_mj_isaac61_1325/mj_code/reach_g5')
ROOT = H.parent.parent
PKG = ROOT / 'packages/rp121-calib1127-v2/fast/package'
SRC_PAIRED = H / 'runs/paired/option_b_v3'
RUN_DIR = H / 'runs/recovery_v2_3d_sweep'
SWEEP_2D_DIR = H / 'runs/recovery_v2_sweep'

SKU_HEIGHT_MM = {0: 250.3, 1: 250.3, 8: 182.6, 12: 250.4, 16: 251.1}


def select_cases():
    """Pick 3 composed clean cases per SKU (covering left/right arm & obj_i 0/1)."""
    by_sku_arm = defaultdict(list)
    for p in sorted(SRC_PAIRED.iterdir()):
        of = p / 'outcome.json'
        c = p / 'case'
        if not of.exists() or not (c / 'scene.json').exists() or not (c / 'plan.json').exists():
            continue
        r = json.loads(of.read_text())
        if r['kind'] != 'clean' or not r['passed']:
            continue
        sc = json.loads((c / 'scene.json').read_text())
        pl = json.loads((c / 'plan.json').read_text())
        for obj_i, o in enumerate(sc['objects']):
            by_sku_arm[(int(o['model_id']), o['arm'], obj_i)].append((p.name, str(c), sc, pl, o))

    selected = []
    seen = set()
    for sku in (0, 1, 8, 12, 16):
        picks = []
        for arm, idx in [('left', 0), ('right', 1), ('left', 1), ('right', 0)]:
            for name, cpath, sc, pl, o in by_sku_arm.get((sku, arm, idx), []):
                if (name, idx) not in seen:
                    picks.append((sku, arm, idx, name, cpath, sc, pl, o))
                    seen.add((name, idx))
                    break
            if len(picks) >= 3:
                break
        if len(picks) < 3:
            for (s, arm, idx), cands in sorted(by_sku_arm.items()):
                if s != sku:
                    continue
                for name, cpath, sc, pl, o in cands:
                    if (name, idx) not in seen:
                        picks.append((sku, arm, idx, name, cpath, sc, pl, o))
                        seen.add((name, idx))
                        break
                if len(picks) >= 3:
                    break
        selected.extend(picks[:3])
    return selected


def sign_away(sc, pl, obj_i):
    o = sc['objects'][obj_i]
    p_obj = pl['objects'][obj_i]
    axis = np.asarray(p_obj['planned_approach_direction_world'][:2], dtype=float)
    axis /= np.linalg.norm(axis)
    lat2d = np.array([-axis[1], axis[0]], dtype=float)
    pos_o = np.asarray(o['initial_xy'], dtype=float)
    obstacles = [np.asarray(sc['bin_xy'], dtype=float)] + [
        np.asarray(oo['initial_xy'], dtype=float) for j, oo in enumerate(sc['objects']) if j != obj_i
    ]
    d_plus = min(float(np.linalg.norm(pos_o + lat2d * 0.065 - obs)) for obs in obstacles)
    d_minus = min(float(np.linalg.norm(pos_o - lat2d * 0.065 - obs)) for obs in obstacles)
    return 1.0 if d_plus >= d_minus else -1.0


def run_cell(job):
    tag, mode, sku, arm, obj_i, src_name, src_case, lat_mm, depth_mm, dz_mm, p1, p2 = job
    slot_dir = RUN_DIR / f'sku{sku}' / tag
    of = slot_dir / 'outcome.json'
    if of.exists():
        return json.loads(of.read_text())
    case = slot_dir / 'case'
    case.mkdir(parents=True, exist_ok=True)
    src = Path(src_case)
    for fn in ['scene.usda', *[p.name for p in src.glob('*.json')]]:
        if fn not in ('gpu_binding_readback.json', 'model.map.json'):
            dst = case / fn
            if not dst.exists():
                shutil.copy2(src / fn, dst)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', REACH_VERTICAL='1')
    log = slot_dir / 'physics.log'
    cmd = [
        sys.executable, '-B', str(H / 'physics_reach.py'),
        '--case', str(case), '--cache', str(ROOT / 'mjcf_cache'), '--pkg', str(PKG),
        '--no-replay-check',
        '--recovery-mode', mode,
        '--recovery-obj-idx', str(obj_i),
        '--recovery-lat-mm', f'{lat_mm:.2f}',
        '--recovery-depth-mm', f'{depth_mm:.2f}',
        '--recovery-dz-mm', f'{dz_mm:.2f}',
        '--recovery-test-lift-mm', '40.0',
    ]
    with log.open('w') as f:
        rc = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    ep = case / 'episode'
    diag = json.loads((ep / 'fault_diag.json').read_text()) if (ep / 'fault_diag.json').exists() else {}
    o_cls = diag.get('outcome_class', 'unknown')
    if rc == 0 and o_cls == 'fault_accepted':
        final_cls = 'clean_miss_recovered'
    elif o_cls == 'fault_accepted':
        final_cls = 'clean_miss_physics_fail'
    else:
        final_cls = o_cls
    row = dict(
        tag=tag, mode=mode, sku=sku, arm=arm, obj_i=obj_i, src_name=src_name,
        lat_mm=round(lat_mm, 2), depth_mm=round(depth_mm, 2), dz_mm=round(dz_mm, 2),
        p1=p1, p2=p2, passed=(rc == 0), rc=rc, outcome_class=final_cls,
        w_before_lift_mm=round(diag.get('w_before_lift_mm', 0.0), 1) if 'w_before_lift_mm' in diag else None,
        w_at_k_mm=round(diag.get('measured_w_at_k_m', 0.0) * 1000.0, 1) if 'measured_w_at_k_m' in diag else None,
        slipped_during_lift=diag.get('slipped_during_lift'),
        shift_mm=round(diag.get('displacement_m', diag.get('shift_at_k_mm', 0.0) / 1000.0) * 1000.0, 2) if diag else None,
        tilt_deg=round(diag.get('tilt_deg', diag.get('tilt_at_k_deg', 0.0)), 2) if diag else None,
        contact_N=round(diag.get('peak_contact_N', 0.0), 2) if diag else None,
    )
    of.write_text(json.dumps(row, indent=2))
    return row


def main():
    cases = select_cases()
    jobs = []
    for c_idx, (sku, arm, obj_i, name, cpath, sc, pl, o) in enumerate(cases):
        R_mm = 0.5 * float(o['body_jaw_profile']['width_max_m']) * 1000.0
        H_mm = SKU_HEIGHT_MM[sku]
        h_grasp = float(o['grasp_height_mm'])
        sgn = sign_away(sc, pl, obj_i)
        # 1. high_shoulder_slip (dz > 0)
        for frac in (0.82, 0.88, 0.94, 1.00):
            dz_mm = frac * H_mm - h_grasp
            for d_dep in (0.0, -8.0):
                tag = f'slip_{c_idx}_{name}_o{obj_i}_f{int(frac*100)}_d{int(d_dep)}'
                jobs.append((tag, 'high_shoulder_slip', sku, arm, obj_i, name, cpath, 0.0, d_dep, dz_mm, frac, d_dep))
        # 2. overshoot_bump_miss (depth > 0, side or high shoulder)
        for d_dep in (8.0, 16.0, 24.0):
            for d_lat in (20.0, 28.0):
                lat_mm = sgn * (R_mm + d_lat)
                tag = f'over_{c_idx}_{name}_o{obj_i}_d{int(d_dep)}_dl{int(d_lat)}'
                jobs.append((tag, 'overshoot_bump_miss', sku, arm, obj_i, name, cpath, lat_mm, d_dep, 0.0, d_dep, d_lat))
        dz_top = 0.92 * H_mm - h_grasp
        for d_dep in (10.0, 20.0):
            tag = f'overtop_{c_idx}_{name}_o{obj_i}_d{int(d_dep)}_f92'
            jobs.append((tag, 'overshoot_bump_miss', sku, arm, obj_i, name, cpath, 0.0, d_dep, dz_top, d_dep, 92.0))

    print(f'Running {len(jobs)} 3D sweep simulations across 64 CPU workers...', flush=True)
    with cf.ThreadPoolExecutor(64) as pool:
        rows = list(pool.map(run_cell, jobs))

    summary = {'total_cells': len(rows), 'by_mode_param': {}, 'by_sku_mode_param': {}}
    for mode in ('high_shoulder_slip', 'overshoot_bump_miss'):
        by_p = defaultdict(list)
        for r in rows:
            if r['mode'] == mode:
                by_p[f"p1={r['p1']},p2={r['p2']}"].append(r)
        summary['by_mode_param'][mode] = {
            k: dict(
                n=len(g), recovered=sum(1 for x in g if x['outcome_class'] == 'clean_miss_recovered'),
                classes=dict(Counter(x['outcome_class'] for x in g)),
                slipped=sum(1 for x in g if x['slipped_during_lift']),
            )
            for k, g in sorted(by_p.items())
        }
    for sku in (0, 1, 8, 12, 16):
        summary['by_sku_mode_param'][str(sku)] = {}
        for mode in ('high_shoulder_slip', 'overshoot_bump_miss'):
            by_p = defaultdict(list)
            for r in rows:
                if r['sku'] == sku and r['mode'] == mode:
                    by_p[f"p1={r['p1']},p2={r['p2']}"].append(r)
            summary['by_sku_mode_param'][str(sku)][mode] = {
                k: dict(n=len(g), recovered=sum(1 for x in g if x['outcome_class'] == 'clean_miss_recovered'),
                        classes=dict(Counter(x['outcome_class'] for x in g)))
                for k, g in sorted(by_p.items())
            }
    (RUN_DIR / 'sweep_3d_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary['by_mode_param'], indent=2))


if __name__ == '__main__':
    main()
