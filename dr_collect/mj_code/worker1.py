"""Durable per-host W1 queue. Only 12/13/14; atomic claims and handoff on host 12."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
from concurrent.futures import ThreadPoolExecutor
from spec_physics import dump

TOP=Path('/data/roboras/ablation_20261204')
CODE=Path(__file__).resolve().parent
OLD=['A_mujoco_0_1a_visual_off','B_mujoco_1b_1c_visual_on','C_mujoco_2a_tight']
RAW={1:'01_mj_medium_0_base',3:'03_mj_medium_1b_3d',5:'_raw_backups/05_no2d',
     6:'_raw_backups/06_no2d',7:'07_mj_fast_0_base',9:'09_mj_fast_1b_3d',
     11:'_raw_backups/11_no2d',12:'_raw_backups/12_no2d'}

def read(p): return json.loads(p.read_bytes())
def native(p):
    d=read(p/'AUDIT_SUMMARY.json')
    assert d['total']==d['passed']==650 and not d['errors'],p
    for k,n in [('train',500),('eval',100),('val',50)]:
        assert d['splits'][k]['hdf5_ok']==d['splits'][k]['episode_count']==n
    return d
def stamp(): return datetime.now().astimezone().isoformat()
def command(*cmd):
    print(stamp(),*cmd,flush=True)
    sp.run(list(map(str,cmd)),check=True)

def publish(src,root,n,host):
    dst=root/RAW[n]
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists(): native(dst); return
    summary=native(src)
    stage=root/'_meta'/f'incoming_{n:02d}'
    if host==12:
        if not stage.exists(): shutil.copytree(src,stage,copy_function=os.link)
    else:
        stage.mkdir(exist_ok=True)
        command('rsync','-aH','--partial',str(src)+'/',str(stage)+'/')
    assert native(stage)==summary
    for k,n1 in [('train',500),('eval',100),('val',50)]:
        assert len(list((stage/k).glob('*/episode.hdf5')))==len(list((stage/k).glob('*/COMPLETE.json')))==n1
    stage.rename(dst)
    print(stamp(),'PUBLISHED',dst,flush=True)

def idle():
    g=sp.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,nounits'],text=True)
    a=sp.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv'],text=True)
    lines=g.splitlines()[1:]
    assert len(lines)==8 and len(a.strip().splitlines())==1 and all(int(x.split(',')[-2])<100 and
            int(x.split(',')[-1])==0 for x in lines),(g,a)
    return dict(time=stamp(),gpu=g,compute_apps=a)

def main(h):
    root=TOP if h==12 else Path('/mnt/5090-12/yanqimai')/TOP.name
    meta=root/'_meta'; localmeta=TOP/'_meta'; localmeta.mkdir(exist_ok=True)
    flag=meta/f'mj_gpu_free_5090-{h}.flag'
    assert not flag.exists(),f'already handed off: {flag}'
    i=h-12; group='ABC'[i]; first=1+2*i
    f=TOP/OLD[i]/'formal'
    def run(g,p,gpus=tuple(range(8))): command('bash',CODE/'ablation_run.sh',g,p,*gpus)
    # Wait for the original ctask shell (not just collect_spec), plus the replacement lane.
    orig=next(Path('/data/roboras/ctask/run').glob(f'mj1204-{group.lower()}-formal-*/out.log'))
    def alive(pattern):
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try: parts=proc.read_bytes().split(b'\0')
            except (PermissionError,FileNotFoundError,ProcessLookupError): continue
            if any(x.endswith(pattern) for x in parts) and (pattern==b'/repair_lane.py' or
                    ('formal'.encode() in parts and group.encode() in parts)):return True
        return False
    src=f.parent/'dataset'
    while alive(b'/ablation_run.sh') or (h==12 and alive(b'/repair_lane.py')): time.sleep(12)
    if not (src/'AUDIT_SUMMARY.json').is_file():
        assert (f/'physics.json').is_file(),orig
        run(group,'formal')
    native(src)
    transfers=[]
    with ThreadPoolExecutor(1) as io:
        transfers.append(io.submit(publish,src,root,first,h))
        gate=meta/'FAST_GATE.json'
        if not gate.exists():
            try: (meta/'fast_smoke_claim').mkdir(); own=True
            except FileExistsError: own=False
            if own:
                run('D','fastsmoke',[0])
                result=read(TOP/'_raw_backups/work/D/fastsmoke/SMOKE_AUDIT.json')
                assert result['passed'] and result['speed_profile']=='fast'
                dump(gate,result)
            else:
                while not gate.exists(): time.sleep(8)
        if localmeta/'FAST_GATE.json'!=gate: dump(localmeta/'FAST_GATE.json',read(gate))
        def wave(g,p,n):
            path=TOP/'_raw_backups/work'/g/p/'sealed'
            if not (path/'AUDIT_SUMMARY.json').exists(): run(g,p)
            native(path);transfers.append(io.submit(publish,path,root,n,h))
        wave(group,'master-fast',first+6)
        for n in (6,12):
            claim=meta/f'claim_{n:02d}'
            try: claim.mkdir()
            except FileExistsError:
                if not (claim/'host.json').exists() or read(claim/'host.json')!=h: continue
            dump(claim/'host.json',h)
            wave('D','master-medium' if n==6 else 'master-fast',n)
            break
        # All local renders sealed and no future GPU work assigned. Never reuse after flag.
        for attempt in range(20):
            try: proof=idle(); break
            except AssertionError:
                if attempt==19:raise
                time.sleep(3)
        dump(flag,dict(host=h,queue_empty=True,**proof))
        for ftr in transfers:ftr.result()
    dump(meta/f'w1_published_{h}.json',dict(host=h,time=stamp()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',type=int,choices=[12,13,14]);main(p.parse_args().host)
