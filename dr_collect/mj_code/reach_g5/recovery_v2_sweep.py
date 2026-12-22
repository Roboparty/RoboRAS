"""2D CPU parameter sweep for Recovery v2 (lateral_graze_miss & shallow_bump_miss) per SKU."""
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
RUN_DIR = H / 'runs/recovery_v2_sweep'

# Relative-to-R (R = 0.5 * body_jaw_profile.width_max_m * 1000) sweep grids in mm
GRAZE_DELTA_LAT = (20.0, 28.0, 36.0, 44.0)   # lat_mm = sign * (R + d_lat)
GRAZE_DELTA_DEPTH = (-4.0, 4.0, 12.0)        # depth_mm = -(R + d_rel), hits in approach decel tail
SHALLOW_DELTA_DEPTH = (0.0, 5.0, 10.0, 15.0) # depth_mm = -(R + d_depth)
SHALLOW_LAT = (0.0, 14.0, -14.0)


def select_cases():
    """Pick up to 4 composed clean cases per SKU (covering left/right arm & obj_i 0/1)."""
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
        for obj_i, o in enumerate(sc['objects']):
            key = (int(o['model_id']), o['arm'], obj_i)
            by_sku_arm[key].append((p.name, str(c), o))

    selected = []
    seen_case_obj = set()
    for sku in (0, 1, 8, 12, 16):
        picks = []
        # Aim for 4 slots per SKU covering left/right and obj_i 0/1
        for arm, idx in [('left', 0), ('right', 1), ('left', 1), ('right', 0)]:
            cands = by_sku_arm.get((sku, arm, idx), [])
            if cands:
                name, cpath, o = cands[0]
                if (name, idx) not in seen_case_obj:
                    picks.append((sku, arm, idx, name, cpath, o))
                    seen_case_obj.add((name, idx))
        # Fallback if a combination wasn't present
        if len(picks) < 4:
            for (s, arm, idx), cands in sorted(by_sku_arm.items()):
                if s != sku:
                    continue
                for name, cpath, o in cands:
                    if (name, idx) not in seen_case_obj:
                        picks.append((sku, arm, idx, name, cpath, o))
                        seen_case_obj.add((name, idx))
                        break
                if len(picks) >= 4:
                    break
        selected.extend(picks[:3])
    return selected


def run_cell(job):
    tag, mode, sku, arm, obj_i, src_name, src_case, lat_mm, depth_mm, d_lat_or_depth, extra = job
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
    ]
    with log.open('w') as f:
        rc = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    ep = case / 'episode'
    diag = {}
    if (ep / 'fault_diag.json').exists():
        diag = json.loads((ep / 'fault_diag.json').read_text())
    o_cls = diag.get('outcome_class', 'unknown')
    if rc == 0 and o_cls == 'fault_accepted':
        final_cls = 'clean_miss_recovered'
    elif o_cls == 'fault_accepted':
        final_cls = 'clean_miss_physics_fail'
    else:
        final_cls = o_cls

    row = dict(
        tag=tag, mode=mode, sku=sku, arm=arm, obj_i=obj_i, src_name=src_name,
        lat_mm=round(lat_mm, 2), depth_mm=round(depth_mm, 2),
        rel_param=d_lat_or_depth, extra_param=extra,
        passed=(rc == 0), rc=rc, outcome_class=final_cls,
        shift_mm=round(diag.get('displacement_m', diag.get('shift_at_k_mm', 0.0) / 1000.0) * 1000.0, 2) if diag else None,
        tilt_deg=round(diag.get('tilt_deg', diag.get('tilt_at_k_deg', 0.0)), 2) if diag else None,
        peak_tilt_deg=round(diag.get('peak_tilt_deg', 0.0), 2) if diag else None,
        contact_N=round(diag.get('peak_contact_N', 0.0), 2) if diag else None,
        w_at_k_mm=round(diag.get('measured_w_at_k_m', 0.0) * 1000.0, 1) if 'measured_w_at_k_m' in diag else None,
        jaw_y_mm=round(diag.get('jaw_y_err_mm', 0.0), 1) if 'jaw_y_err_mm' in diag else None,
        jaw_z_mm=round(diag.get('jaw_z_err_mm', 0.0), 1) if 'jaw_z_err_mm' in diag else None,
        other_mm=round(diag.get('other_bottle_shift_mm', 0.0), 2) if 'other_bottle_shift_mm' in diag else None,
    )
    of.write_text(json.dumps(row, indent=2))
    return row


def main():
    cases = select_cases()
    print(f'Selected {len(cases)} (sku, arm, obj_i) base slots across 5 SKUs.', flush=True)
    jobs = []
    for c_idx, (sku, arm, obj_i, name, cpath, o) in enumerate(cases):
        R_mm = 0.5 * float(o['body_jaw_profile']['width_max_m']) * 1000.0
        sign = 1.0 if (c_idx % 2 == 0) else -1.0
        for d_lat in GRAZE_DELTA_LAT:
            for d_dep in GRAZE_DELTA_DEPTH:
                lat_mm = sign * (R_mm + d_lat)
                depth_mm = -(R_mm + d_dep)
                tag = f'graze_{c_idx}_{name}_o{obj_i}_dl{int(d_lat)}_dd{int(d_dep)}'
                jobs.append((tag, 'lateral_graze_miss', sku, arm, obj_i, name, cpath, lat_mm, depth_mm, d_lat, d_dep))
        for d_dep in SHALLOW_DELTA_DEPTH:
            for s_lat in SHALLOW_LAT:
                depth_mm = -(R_mm + d_dep)
                tag = f'shallow_{c_idx}_{name}_o{obj_i}_dd{int(d_dep)}_l{int(s_lat)}'
                jobs.append((tag, 'shallow_bump_miss', sku, arm, obj_i, name, cpath, s_lat, depth_mm, d_dep, s_lat))

    print(f'Running {len(jobs)} 2D sweep simulations across 48 CPU workers...', flush=True)
    with cf.ThreadPoolExecutor(64) as pool:
        rows = list(pool.map(run_cell, jobs))

    summary = {'total_cells': len(rows), 'by_sku_mode_param': {}}
    for sku in (0, 1, 8, 12, 16):
        s_rows = [r for r in rows if r['sku'] == sku]
        sku_block = {}
        for mode in ('lateral_graze_miss', 'shallow_bump_miss'):
            m_rows = [r for r in s_rows if r['mode'] == mode]
            grid = defaultdict(list)
            for r in m_rows:
                grid[f"rel={r['rel_param']},extra={r['extra_param']}"].append(r)
            mode_table = {}
            for k, grp in sorted(grid.items()):
                cls_counts = dict(Counter(r['outcome_class'] for r in grp))
                rec_ok = cls_counts.get('clean_miss_recovered', 0)
                fault_acc = rec_ok + cls_counts.get('clean_miss_replan_fail', 0) + cls_counts.get('clean_miss_physics_fail', 0) + cls_counts.get('replan_ik_fail', 0)
                shs = [r['shift_mm'] for r in grp if r['outcome_class'] == 'clean_miss_recovered' and r['shift_mm'] is not None]
                cnts = [r['contact_N'] for r in grp if r['outcome_class'] == 'clean_miss_recovered' and r['contact_N'] is not None]
                mode_table[k] = dict(
                    n=len(grp), recovered=rec_ok, fault_accepted=fault_acc,
                    classes=cls_counts,
                    rec_shift_mm=round(float(np.median(shs)), 1) if shs else None,
                    rec_contact_N=round(float(np.median(cnts)), 1) if cnts else None,
                )
            sku_block[mode] = mode_table
        summary['by_sku_mode_param'][str(sku)] = sku_block
    (RUN_DIR / 'sweep_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
