"""Central, CPU-only baking, release register and end-to-end inventory."""
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import threading
import time

from bake_2d_aug import bake,sha
from worker1 import RAW,TOP,CODE,read,stamp,dump

META=TOP/'_meta'
BAKES={1:'02_mj_medium_1a_2d',3:'04_mj_medium_1c_2d3d',5:'05_mj_medium_2a_tight_1c',
       6:'06_mj_medium_2b_wide_1c',7:'08_mj_fast_1a_2d',9:'10_mj_fast_1c_2d3d',
       11:'11_mj_fast_2a_tight_1c',12:'12_mj_fast_2b_wide_1c'}
SPLITS={'train':500,'eval':100,'val':50}

def oldseeds():
    sources={}
    root=CODE.parent
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('seed','scene_seed') and type(v)==int:yield v
                else:yield from walk(v)
        elif isinstance(x,list):
            for v in x:yield from walk(v)
    for base in [root/'eval_bank_g5_16',root/'samples_fast_ablation',root/'samples_current_v4',
                 root/'work_adc_dagger_verify',CODE/'reach_g5']:
        for f in base.rglob('*.json'):
            if f.name not in ('manifest.json','eval_manifest.json','holdout_manifest.json','case.json'):continue
            if f.name=='case.json' and base.name!='eval_bank_g5_16':continue
            seeds=set(walk(read(f)))
            if seeds:sources[str(f)]=sorted(seeds)
    summary=read(root/'eval_bank_g5_16/summary.json')
    sources['eval_bank_g5_16/summary_range']=list(range(summary['seed_min'],summary['seed_max']+1))
    for split in ['eval_cases_100','val_cases_50']:
        src=TOP/'15_roboras_zengxiang_legacy'/split
        sources[str(src)]=[read(p)['seed'] for p in src.glob('*.json')]
    dump(META/'old_eval_seeds.json',sources)
    return set().union(*[set(v) for v in sources.values()])

def audit(path,forbidden):
    summary=read(path/'AUDIT_SUMMARY.json')
    assert summary['episode_audits_sha256']==sha(path/'episode_audits.json') and summary['passed']==650
    legacy=path.name.startswith('15_'); aug=path.name in BAKES.values()
    counts={};seeds={};complete=0;h5=0;aug_n=0
    for split,n in SPLITS.items():
        eps=list((path/split).iterdir());assert len(eps)==n
        counts[split]=len(eps);seeds[split]=set()
        for ep in eps:
            m=read(ep/'COMPLETE.json');seed=m['scene_seed'];seeds[split].add(seed);complete+=1
            assert (ep/'episode.hdf5').is_file() and (ep/'task_success.json').is_file()
            h5+=1
            baked=(ep/'aug_2d_meta.json').exists();assert baked==(aug and split=='train')
            aug_n+=int(baked)
            if not legacy:
                dr=read(ep/'domain_randomization.json');assert dr['table_height_dr_enabled'] is False and dr['changes']['table_height_delta_m']==0.
                assert dr['visual_dr_enabled']==(int(path.name.split('_')[0]) not in (1,2,7,8))
                assert seed not in forbidden
            else:
                assert (ep/'episode.hdf5').samefile(Path(summary['original'])/split/ep.name/'episode.hdf5')
        assert len(seeds[split])==n
        if split!='train':
            key=f'{split}_cases_{n}'; files=list((path/key).glob('*.json'))
            assert {read(p)['seed'] for p in files}==seeds[split] and len(files)==n
            counts[key]=len(files)
    overlaps={a+'_'+b:len(seeds[a]&seeds[b]) for a,b in combinations(SPLITS,2)}
    assert not any(overlaps.values())
    return dict(path=str(path),counts=counts,overlaps=overlaps,complete_ok=complete,hdf5_ok=h5,
                missing_hdf5=650-h5,augmented_train=aug_n,summary_sha256=sha(path/'AUDIT_SUMMARY.json'))

def release():
    while not all((META/f'w1_published_{h}.json').exists() for h in (12,13,14)):time.sleep(12)
    flags=[read(META/f'mj_gpu_free_5090-{h}.flag') for h in (12,13,14)]
    assert all((TOP/p/'AUDIT_SUMMARY.json').exists() for p in RAW.values())
    dump(META/'MUJOCO_GPUS_RELEASED.json',dict(time=stamp(),receipts=flags))

def main():
    os.nice(8)
    t=threading.Thread(target=release,daemon=True);t.start()
    wait=set(BAKES)
    while wait:
        for n in sorted(wait):
            src=TOP/RAW[n];dest=TOP/BAKES[n]
            if not (src/'AUDIT_SUMMARY.json').exists():continue
            if not dest.exists():
                print(stamp(),'starting bake',n,flush=True)
                # Avoid forking this thread's state into HDF5 workers.
                sp.run([sys.executable,'-Bu',CODE/'bake_2d_aug.py',src,dest,'--workers','16'],check=True)
            assert read(dest/'AUDIT_SUMMARY.json')['train_augmented']==500
            wait.remove(n)
        if wait:time.sleep(15)
    t.join()
    assert (META/'MUJOCO_GPUS_RELEASED.json').exists()
    forbidden=oldseeds()
    names=sorted([RAW[n] for n in (1,3,7,9)]+list(BAKES.values())+['15_roboras_zengxiang_legacy'])
    rows=[audit(TOP/name,forbidden) for name in names]
    backups=[audit(TOP/RAW[n],forbidden) for n in (5,6,11,12)]
    for entry,dest in [('evidence',META/'initial_evidence'),('SMOKE_GATE.json',META/'SMOKE_GATE.json'),
                       ('A_mujoco_0_1a_visual_off',TOP/'_raw_backups/A_medium_work'),
                       ('D_mujoco_2b_wide',TOP/'_raw_backups/D_medium_smoke')]:
        if (TOP/entry).exists():assert not dest.exists();(TOP/entry).rename(dest)
    report=dict(time=stamp(),datasets=rows,unaugmented_backups=backups,root_listing=sorted(p.name for p in TOP.iterdir()),
                disk=sp.check_output(['df','-h',TOP],text=True))
    dump(META/'W1_FINAL_AUDIT.json',report)
    dump(META/'INDEX_MUJOCO.json',{r['path'].split('/')[-1]:r['path'] for r in rows})
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
