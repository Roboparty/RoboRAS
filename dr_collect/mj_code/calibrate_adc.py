"""Fixed-seed CPU calibration: one G5 scene and one push per seed, no retries."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from recovery_registry import select_recovery_spec
from spec_physics import PAIRS

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
PKG = ROOT/'packages/rp121-calib1127-v2/fast/package'

def run_one(out,seed,i,pair_mode='g5_pairs'):
    if pair_mode == 'g5_pairs':
        skus = list(PAIRS[i % len(PAIRS)])
    else:
        sku = [0,1,8,12,16]
        skus = [sku[(i+j)%5] for j in range(2+i%2)]
    slot = f'cal-{i:03d}-{seed}'
    case = out/slot/'case'
    case.parent.mkdir()
    row = dict(seed=seed,skus=skus,case=str(case),accepted=False)
    t = time.monotonic()
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',REACH_VERTICAL='1',R6_CALIB_DR_GROUP='G5',
               REACH_SPEED_PROFILE='medium',R6_CALIB_DR_CONFIG=str(PKG/'config/dr_main5_config.json'))
    def execute(stage,args):
        cmd = [sys.executable,'-B',*map(str,args)]
        with (case.parent/(stage+'.log')).open('w') as fh:
            rc = subprocess.call(cmd,env=env,stdout=fh,stderr=subprocess.STDOUT)
        row[stage] = {'command':cmd,'exit':rc}
        if rc:
            lines = (case.parent/(stage+'.log')).read_text(errors='replace').strip().splitlines()
            raise ValueError(stage+': '+(lines[-1] if lines else str(rc)))
    try:
        execute('compose',[CODE/'reach_g5/compose_reach.py','--case',case,'--slot',slot,'--seed',seed,
                           '--split','train','--skus',*skus])
        spec = select_recovery_spec(i,0,json.loads((case/'scene.json').read_text()),
                   json.loads((case/'plan.json').read_text()), seed,modes=['adc_approach_push'])
        row['object'] = spec['obj_idx']
        execute('physics',[CODE/'reach_g5/physics_reach.py','--case',case,*spec['cli_args']])
        rec = json.loads((case/'episode/fault_observation.json').read_text())
        start,retry = rec['train_start_tick'],rec['replan_tick']
        with np.load(case/'episode/raw_physics.npz') as z:
            w = z['bottle_xfrc_applied']
            assert not w[start:].any() and w[:start].any()
            assert start%15==0 and retry-start>=15 and np.all(z['phase'][start:retry]=='adc_hold')
        assert .020<=rec['displacement_m']<=.045 and rec['tilt_deg']<8 and rec['other_bottle_shift_mm']<=3
        row.update(accepted=True,displacement_mm=1000*rec['displacement_m'],tilt_deg=rec['tilt_deg'],
                   neighbor_mm=rec['other_bottle_shift_mm'],reason='accepted')
    except (ValueError,AssertionError) as e:
        row['reason'] = str(e) or 'calibration readback mismatch'
    row['elapsed_s'] = time.monotonic()-t
    (case.parent/'result.json').write_text(json.dumps(row,indent=2))
    return row

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=200)
    p.add_argument('--groups',choices=['G5'],default='G5')
    p.add_argument('--out',type=Path,default=ROOT/'work_adc_dagger_verify'/'calibration')
    p.add_argument('--base',type=int,default=763000000)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--pair-mode',choices=['g5_pairs','mixed'],default='g5_pairs')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    start=time.monotonic()
    with ThreadPoolExecutor(a.workers) as ex,(a.out/'records.jsonl').open('x') as f:
        futures=[ex.submit(run_one,a.out,a.base+i,i,a.pair_mode) for i in range(a.n)]
        for fut in as_completed(futures):
            row=fut.result()
            rows.append(row)
            f.write(json.dumps(row)+'\n')
            f.flush()
    ok=[r for r in rows if r['accepted']]
    summary=dict(n=a.n,pair_mode=a.pair_mode,passed=len(ok),rate=len(ok)/a.n,elapsed_s=time.monotonic()-start,
                 reasons=dict(Counter(r['reason'] for r in rows)),records=str(a.out/'records.jsonl'))
    for k in ('displacement_mm','tilt_deg','neighbor_mm'):
        summary[k]={str(i):float(np.percentile([r[k] for r in ok],i)) for i in (0,10,50,90,100)} if ok else {}
    (a.out/'calibration.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
    return int(summary['rate']<.8)

if __name__=='__main__':
    sys.exit(main())
