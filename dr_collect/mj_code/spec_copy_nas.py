"""Copy checkpoint, dataset and video artifacts directly from 4090-6 to NAS-H."""
import argparse,os,subprocess,time
from pathlib import Path
from spec_physics import ROOT,dump
HOST = os.environ.get('RP_NAS_SSH_HOST', 'user@nas-host')
DST = os.environ.get('RP_NAS_DST_DIR', '/mnt/nas/roboras_collect')
SSH_PORT = os.environ.get('RP_NAS_SSH_PORT', '22')
def copy(stage):
    bench=ROOT/'bench';tv=ROOT/'train_verify';spec=ROOT/'spec_G5'
    log=bench/('nas-'+stage+'.log')
    if stage=='bench':
        import json
        paths={ROOT/'train_verify/pilot48/result.json',ROOT/'train_verify/pilot48/live_trace.npz'}
        for launch in bench.glob('sweep-W*/lane-*/launch.json'):
            for row in json.loads(launch.read_text())['cases']:paths.add(Path(row['case'])/'review.mp4')
        paths=list(sorted(p for p in paths if p.is_file()))
    elif stage=='spec':
        paths=[spec/x for x in ['train','evaluation','train_manifest.json','eval_manifest.json','normalization.json','contexts.npz']]
    else:
        paths=[tv/'runs/smoke500/run/checkpoints',tv/'runs/smoke500/config.json',tv/'runs/smoke500/run/effective_config.json',tv/'runs/smoke500/package/source',tv/'rollout/result.json',tv/'rollout/live_trace.npz',tv/'offline.json',tv/'unit_recovery.json']
    cmd=['rsync','-rtR','--stats','--partial','--partial-dir=.rsync-partial',
         '-e','ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile='+str(bench/'verified_hosts')+' -p '+str(SSH_PORT),
         *[str(p.relative_to(ROOT)) for p in paths],HOST+':'+DST+'/']
    with log.open('a') as fh:rc=subprocess.call(cmd,cwd=ROOT,stdout=fh,stderr=subprocess.STDOUT)
    result=dict(stage=stage,exit=rc,time=time.time(),remote=DST,source_count=len(paths),log=str(log))
    dump(bench/('nas-'+stage+'.json'),result)
    if rc:raise RuntimeError(str(log))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['bench','spec','training']);copy(p.parse_args().stage)
