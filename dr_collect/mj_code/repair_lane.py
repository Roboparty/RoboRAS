"""Resume only the dead lane of a still-healthy, lease-holding formal collection."""
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collect_spec import export
from spec_render import render

def main():
    out=Path('/data/roboras/ablation_20261204/A_mujoco_0_1a_visual_off/formal')
    owner=949161
    lane=out/'render/lane-1'
    launch=json.loads((lane/'launch.json').read_text())
    if launch['gpu']!=1 or Path(f"/proc/{launch['pid']}").exists(): raise RuntimeError('lane is not dead')
    cmd=Path(f'/proc/{owner}/cmdline').read_bytes().split(b'\0')
    if str(out).encode() not in cmd or not any(x.endswith(b'/collect_spec.py') for x in cmd): raise RuntimeError('owner changed')
    lock=Path('/data/roboras/run/rpwam-gpu-leases/gpu-1.lock')
    if not any(x.split()[4]==str(owner) and x.split()[5].split(':')[-1]==str(lock.stat().st_ino)
               for x in Path('/proc/locks').read_text().splitlines() if len(x.split())>6): raise RuntimeError('not our lease')
    env=dict(x.split(b'=',1) for x in Path(f'/proc/{owner}/environ').read_bytes().split(b'\0') if x)
    os.environ.update({k.decode():v.decode() for k,v in env.items()})
    os.environ['RP_RGB_WARMUP_S']='900'
    with ThreadPoolExecutor(2) as pool:
        futures=[]
        def submit(t):
            row=json.loads(Path(t['ticket']).read_text()); futures.append(pool.submit(export,row,out))
        render(launch['cases'],[1],1,out/'render'/('resume-lane1-'+str(int(time.time()))),on_done=submit)
        for f in futures: f.result()
if __name__=='__main__': main()
