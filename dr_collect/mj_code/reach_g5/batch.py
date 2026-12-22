"""One row per fixed input. A rejected attempt is never replaced."""
import argparse, concurrent.futures as cf, json, os, subprocess, sys
from pathlib import Path
from functools import partial
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
PKG=ROOT/'packages/rp121-calib1127-v2/fast/package'
ATT=ROOT/'spec_G5/attempts'
def read(p):return json.loads(p.read_text())
def job(j,run):
    name,h,d,version=j
    old=read(ATT/name/'outcome.json')
    parent=H/'runs'/run/version/name
    rowfile=parent/'outcome.json'
    if rowfile.exists():return read(rowfile)
    parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,REACH_8_HEIGHT_MM=str(h),REACH_8_DEPTH_MM=str(d),CUDA_VISIBLE_DEVICES='')
    case=parent/'case'
    row=dict(kind=old['kind'],seed=old['seed'],skus=old['skus'],slot=name,split=old['split'],case=str(case),h=h,d=d,version=version,passed=False)
    compose=PKG/'code/compose_r6_case.py' if version=='baseline' else H/'compose_reach.py'
    args=[compose,'--case',case,'--seed',str(row['seed']),'--split',row['split'],'--slot',name,'--skus',*map(str,row['skus'])]
    physics=[H.parent/'run_r6_mujoco.py','--case',case,'--cache',ROOT/'mjcf_cache','--pkg',PKG]
    if version=='slow':
        env['REACH_VERTICAL']='1'
        physics[0]=H/'slow_probe.py'
    if version in ('candidate','partner','option_b','option_b_v2','option_b_v3','merged_v4'):
        env['REACH_VERTICAL']='1'
        physics[0]=H/'physics_reach.py'
        env['REACH_STEADY_PARTNER']=str(int(version=='partner' and row['skus']==[8,16]))
    if old['kind']=='recovery':
        offset=(.018,.021,.024,-.022)[old['index']%4]
        physics+=['--recovery-offset-m',str(offset)]
        row['recovery_offset_m']=offset
    for stage,cmd in [('compose',args),('physics',physics)]:
        log=parent/(stage+'.log')
        with log.open('w') as f: rc=subprocess.call([sys.executable,'-B',*cmd],env=env,stdout=f,stderr=subprocess.STDOUT)
        row[stage]=rc==0
        if rc:
            tail=log.read_text(errors='replace').strip().splitlines()
            error=next((s for s in reversed(tail) if s.startswith(('ValueError:', 'RuntimeError:', 'DRError:'))),None)
            row.update(fail_stage=stage,reason=error or (tail[-1] if tail else str(rc)),returncode=rc)
            if rc!=42 and not row['reason'].startswith(('ValueError:', 'RuntimeError:', 'DRError:')):
                raise RuntimeError(f'{log}: {row["reason"]}')
            break
    else:row['passed']=True
    rowfile.write_text(json.dumps(row,indent=2));print(version,name,row.get('fail_stage','PASS'),flush=True)
    return row
def batch(jobs,run,workers):
    with cf.ThreadPoolExecutor(workers) as pool:return list(pool.map(partial(job,run=run),jobs))
if __name__=='__main__':
    trials=['clean-00001-700000081','clean-00004-700000004','clean-00005-700000685']
    jobs=[(n,h,d,f'h{h}d{d}') for n in trials for h in (105,110,115) for d in (-8,0,10,18) if (h,d)!=(115,0)]
    batch(jobs,'contact1',16)

