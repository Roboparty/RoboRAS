"""Paired CPU lift speed ablation across all composed SKU 8 / SKU 16 clean & eval cases."""
import argparse, concurrent.futures as cf, json, os, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

H = Path('/data/roboras/ras_mj_isaac61_1325/mj_code/reach_g5')
ROOT = H.parent.parent
PKG = ROOT / 'packages/rp121-calib1127-v2/fast/package'
RUN_DIR = H / 'runs/lift_ablation_v3'

def gather_cases():
    items = []
    for src_name, src_dir in [('paired', H / 'runs/paired/option_b_v3'), ('holdout', H / 'runs/holdout/option_b_v3')]:
        for p in sorted(src_dir.iterdir()):
            of = p / 'outcome.json'
            if not of.exists():
                continue
            r = json.loads(of.read_text())
            if src_name == 'paired' and r['kind'] not in ('clean', 'eval'):
                continue
            skus = r['skus']
            if 8 not in skus and 16 not in skus:
                continue
            c = p / 'case'
            if not (c / 'scene.usda').exists() or not (c / 'plan.json').exists():
                continue
            items.append(dict(source=src_name, slot=p.name, kind=r['kind'], skus=skus, src_case=str(c)))
    return items

def run_one(job):
    tier, item = job
    slot_dir = RUN_DIR / tier / item['slot']
    of = slot_dir / 'outcome.json'
    if of.exists():
        return json.loads(of.read_text())
    case = slot_dir / 'case'
    case.mkdir(parents=True, exist_ok=True)
    src = Path(item['src_case'])
    for fn in ['scene.usda', *[p.name for p in src.glob('*.json')]]:
        if fn not in ('gpu_binding_readback.json', 'model.map.json'):
            dst = case / fn
            if not dst.exists():
                shutil.copy2(src / fn, dst)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', REACH_VERTICAL='1', LIFT_TIER=tier)
    log = slot_dir / 'physics.log'
    with log.open('w') as f:
        rc = subprocess.call(
            [sys.executable, '-B', str(H / 'physics_lift_tier.py'),
             '--case', str(case), '--cache', str(ROOT / 'mjcf_cache'), '--pkg', str(PKG), '--no-replay-check'],
            env=env, stdout=f, stderr=subprocess.STDOUT,
        )
    ep = case / 'episode'
    row = dict(tier=tier, source=item['source'], slot=item['slot'], kind=item['kind'], skus=item['skus'], passed=(rc == 0), rc=rc)
    if (ep / 'task_success.json').exists():
        ts = json.loads((ep / 'task_success.json').read_text())
        row['failed_checks'] = [k for k, v in ts['checks'].items() if not v]
        row['per_object'] = [
            dict(arm=po['arm'], model_id=po['model_id'], passed=po['passed'],
                 lift_m=po['observed_lift_m'], bilateral_ticks=po['bilateral_ticks'],
                 failed=[k for k, v in po['checks'].items() if not v])
            for po in ts['per_object']
        ]
    else:
        tail = log.read_text(errors='replace').strip().splitlines()
        row['failed_checks'] = [tail[-1] if tail else f'rc={rc}']
        row['per_object'] = []
    if (ep / 'finger_lock.json').exists():
        fl = json.loads((ep / 'finger_lock.json').read_text())
        row['lock_events'] = [
            dict(obj=e['object'], arm=e['arm'], shift_mm=e['max_bottle_shift_mm'], rot_deg=e['max_bottle_rotation_deg'])
            for e in fl.get('objects', [])
        ]
    if (ep / 'gripper_constraints.json').exists():
        gc = json.loads((ep / 'gripper_constraints.json').read_text())
        row['max_finger_center_shift_mm'] = gc['max_finger_center_shift_mm']
    if rc == 0 and (ep / 'raw_physics.npz').exists():
        rp = np.load(ep / 'raw_physics.npz', allow_pickle=True)
        ph = rp['phase']; ix = rp['object_index']
        sc = json.loads((case / 'scene.json').read_text())
        lift_stats = []
        for obj_i, o in enumerate(sc['objects']):
            m = (ix == obj_i) & (ph == 'lift')
            dur_s = float(m.sum()) * 0.004
            c0 = 7 * (0 if o['arm'] == 'left' else 1)
            q_sl = rp['measured_q14'][m, c0:c0+6]
            dq_max = float(np.max(np.abs(np.diff(q_sl, axis=0))) / 0.004) if len(q_sl) > 1 else 0.0
            lift_stats.append(dict(obj_i=obj_i, sku=o['model_id'], arm=o['arm'], dur_s=dur_s, max_jvel_rad_s=dq_max))
        row['lift_stats'] = lift_stats
    of.write_text(json.dumps(row, indent=2))
    return row

def summarize(tiers):
    items = gather_cases()
    by_tier = {}
    for t in tiers:
        tdir = RUN_DIR / t
        by_tier[t] = [json.loads((tdir / it['slot'] / 'outcome.json').read_text()) for it in items if (tdir / it['slot'] / 'outcome.json').exists()]
    base_map = {r['slot']: r['passed'] for r in by_tier['v3_baseline']}
    summary = {'n_cases': len(items), 'tiers': {}}
    for t in tiers:
        tr = by_tier[t]
        ep_pass = sum(r['passed'] for r in tr)
        gained = sum(1 for r in tr if r['passed'] and not base_map.get(r['slot'], False))
        lost = sum(1 for r in tr if not r['passed'] and base_map.get(r['slot'], False))
        paired_rows = [r for r in tr if r['source'] == 'paired']
        hold_rows = [r for r in tr if r['source'] == 'holdout']
        p_sku8 = [r for r in paired_rows if 8 in r['skus']]
        p_sku16 = [r for r in paired_rows if 16 in r['skus']]
        obj_stats = {}
        for target_sku in (8, 16):
            objs = []
            for r in tr:
                for idx, po in enumerate(r.get('per_object', [])):
                    if po['model_id'] == target_sku:
                        ls = next((x for x in r.get('lift_stats', []) if x['obj_i'] == idx), {})
                        le = next((x for x in r.get('lock_events', []) if x['obj'] == idx), {})
                        objs.append(dict(passed=po['passed'], arm=po['arm'], failed=po['failed'],
                                         dur_s=ls.get('dur_s'), max_jvel=ls.get('max_jvel_rad_s'),
                                         shift_mm=le.get('shift_mm'), rot_deg=le.get('rot_deg')))
            n_o = len(objs); p_o = sum(o['passed'] for o in objs)
            l_objs = [o for o in objs if o['arm'] == 'left']
            r_objs = [o for o in objs if o['arm'] == 'right']
            fail_c = Counter(f for o in objs if not o['passed'] for f in o['failed'])
            durs = [o['dur_s'] for o in objs if o['dur_s'] is not None]
            jvs = [o['max_jvel'] for o in objs if o['max_jvel'] is not None]
            shs = [o['shift_mm'] for o in objs if o['shift_mm'] is not None]
            rots = [o['rot_deg'] for o in objs if o['rot_deg'] is not None]
            obj_stats[f'sku{target_sku}'] = dict(
                total=n_o, passed=p_o, pass_rate=round(p_o / n_o, 4) if n_o else 0,
                left_pass=f"{sum(o['passed'] for o in l_objs)}/{len(l_objs)}",
                right_pass=f"{sum(o['passed'] for o in r_objs)}/{len(r_objs)}",
                fail_checks=dict(fail_c),
                lift_dur_med_s=round(float(np.median(durs)), 3) if durs else None,
                lift_dur_p95_s=round(float(np.percentile(durs, 95)), 3) if durs else None,
                lift_jvel_med=round(float(np.median(jvs)), 3) if jvs else None,
                bottle_shift_med_mm=round(float(np.median(shs)), 3) if shs else None,
                bottle_shift_max_mm=round(float(np.max(shs)), 3) if shs else None,
                bottle_rot_max_deg=round(float(np.max(rots)), 3) if rots else None,
            )
        gc_shifts = [r['max_finger_center_shift_mm'] for r in tr if 'max_finger_center_shift_mm' in r]
        ep_fails = Counter(f for r in tr if not r['passed'] for f in r.get('failed_checks', []))
        summary['tiers'][t] = dict(
            ep_pass=ep_pass, ep_total=len(tr), ep_rate=round(ep_pass / len(tr), 4) if tr else 0,
            gained_vs_v3=gained, lost_vs_v3=lost, net_vs_v3=gained - lost,
            paired_sku8_ep=f"{sum(r['passed'] for r in p_sku8)}/{len(p_sku8)}",
            paired_sku16_ep=f"{sum(r['passed'] for r in p_sku16)}/{len(p_sku16)}",
            holdout_8_16_ep=f"{sum(r['passed'] for r in hold_rows)}/{len(hold_rows)}",
            max_finger_center_shift_mm=round(float(max(gc_shifts)), 4) if gc_shifts else None,
            top_ep_fails=dict(ep_fails.most_common(6)),
            objects=obj_stats,
        )
    (RUN_DIR / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', nargs='+', default=['v3_baseline', 'unified_135'])
    ap.add_argument('--workers', type=int, default=64)
    args = ap.parse_args()
    items = gather_cases()
    jobs = [(t, it) for t in args.tiers for it in items]
    print(f"Running {len(jobs)} jobs across {args.tiers} ({args.workers} workers)...", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run_one, jobs))
    all_done = [t for t in ['v3_baseline', 'unified_135', 'unified_115', 'unified_095', 'sku8_070']
                if len(list((RUN_DIR / t).glob('*/outcome.json'))) == len(items)]
    summarize(all_done)

if __name__ == '__main__':
    main()
