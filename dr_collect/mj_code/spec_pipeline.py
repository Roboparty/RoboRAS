"""Continue verified benchmarks through formal collection, fit, offline evaluation and one rollout."""
import contextlib,fcntl,json,os,subprocess as sp,sys,time,traceback
from pathlib import Path
from spec_physics import ROOT,CODE,dump
from spec_render import boards,apps,admit
from spec_status import status
from spec_copy_nas import copy
BENCH=ROOT/'bench';TV=ROOT/'train_verify';DATA=ROOT/'spec_G5';RUN=TV/'runs/smoke500'
SOURCE=RUN/'package/source';TRAIN=RUN/'run';CKPT=TRAIN/'checkpoints/weights_step_500.pt'
def state(stage,**extra):
    dump(BENCH/'pipeline.json',dict(stage=stage,updated=time.time(),pid=os.getpid(),**extra))
    status()
def wait_for(path,process=None):
    while not path.is_file():
        if process and not Path('/proc',str(process)).exists():raise RuntimeError(f'Producer {process} exited before {path}')
        time.sleep(15)
def idle(n,stage):
    while True:
        bs=boards();active=apps()
        gs=[i for i in [7,6,4,3,2,1,0,5] if bs[i][1]<100 and bs[i][2]==0 and bs[i][0] not in active.values()]
        if len(gs)>=n:
            try:admit(gs[:n],BENCH/('probe-'+stage+'.json'));return gs[:n]
            except RuntimeError:pass
        state('waiting_idle',next=stage,required=n,currently_idle=gs)
        time.sleep(20)
def run(script,args,log,env=None):
    with log.open('a') as fh:
        cmd=[sys.executable,'-B','-u',str(script),*map(str,args)]
        print(time.ctime(),cmd,file=fh,flush=True)
        sp.run(cmd,stdout=fh,stderr=sp.STDOUT,check=True,env=env)
def sync_later(stage):
    return sp.Popen([sys.executable,'-B',str(CODE/'spec_copy_nas.py'),stage])
def release():
    bs=boards();ac=apps()
    logs=list(BENCH.glob('sweep-W*/lane-*/launch.json'))+list((DATA/'render').rglob('launch.json'))
    pids={json.loads(f.read_text())['pid'] for f in logs}
    evidence=ROOT/'train_verify/runs/smoke500/run/status.json'
    if evidence.is_file():pids.add(json.loads(evidence.read_text())['pid'])
    ours=[p for p in ac if p in pids or (Path('/proc',str(p),'cmdline').exists() and str(ROOT).encode() in Path('/proc',str(p),'cmdline').read_bytes())]
    return dict(time=time.time(),all_task_gpu_processes_released=not ours,residual_task_pids=ours,
        idle_all_boards=all(m<100 and u==0 and uuid not in ac.values() for uuid,m,u in bs.values()),
        boards={i:dict(uuid=uuid,used_MiB=m,util_pct=u,compute_pids=[p for p,pu in ac.items() if pu==uuid]) for i,(uuid,m,u) in bs.items()})
def main():
    lock=(BENCH/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state('waiting_benchmark');wait_for(BENCH/'sweep.json',817364)
    bench_sync=BENCH/'nas-bench.json'
    nas=[] if bench_sync.is_file() and json.loads(bench_sync.read_text())['exit']==0 else [sync_later('bench')]
    state('waiting_cpu');wait_for(DATA/'physics.json',977342)
    w=json.loads((BENCH/'sweep.json').read_text())['best_W']
    if not (DATA/'normalization.json').exists():
        gs=idle(4,'collection')
        state('formal_collection',gpus=gs,W=w)
        run(CODE/'collect_spec.py',['--clean',40,'--recovery',10,'--eval',10,'--groups','G5','--tier','fast',
            '--cpu-workers',32,'--gpus',*gs,'--render-workers-per-gpu',w,'--export-workers',8,
            '--seed-base',700000000,'--out-dir',DATA],BENCH/'formal.log')
    nas.append(sync_later('spec'))
    state('testing_recovery')
    if not (TV/'unit_recovery.json').is_file():run(CODE/'verify_training.py',[],TV/'unit_recovery.log')
    if not CKPT.is_file():
        g=idle(1,'smoke')[0];state('training',gpu=g)
        run(SOURCE/'train.py',['--config',RUN/'config.json','--output',TRAIN,'--gpu',g,'--device-data','auto','--verify-data'],TV/'smoke500.log')
    if not (TV/'offline.json').is_file():
        g=idle(1,'offline')[0]
        sys.path.insert(0,str(SOURCE))
        from gpu_lease import acquire
        fd=acquire(g)
        try:
            state('offline',gpu=g)
            u=admit([g],TV/'offline-admission.json')[g]
            assert len(json.loads((DATA/'eval_manifest.json').read_text())['records'])==10
            run(TV/'code_templates/eval_offline_select.py',['--run-dir',RUN,'--data-root',DATA,'--splits','eval',
                '--steps',500,'--gpu',0,'--out',TV/'offline.json'],TV/'offline.log',env=dict(os.environ,CUDA_VISIBLE_DEVICES=u))
        finally:os.close(fd)
    if not (TV/'rollout/result.json').exists():
        g=idle(1,'rollout')[0];state('rollout',gpu=g)
        row=json.loads((DATA/'eval_manifest.json').read_text())['records'][0]
        run(CODE/'spec_serve.py',['--case',row['case'],'--steps',row['actions'],'--source',SOURCE,'--weights',CKPT,
                '--out',TV/'rollout','--gpu',g],TV/'rollout.log')
    state('nas_transfer');nas.append(sync_later('training'))
    dump(BENCH/'release.json',release())
    if not json.loads((BENCH/'release.json').read_text())['all_task_gpu_processes_released']:raise RuntimeError('Residual task GPU process')
    errors=[p.wait() for p in nas]
    if any(errors):raise RuntimeError(f'NAS-H transfers {errors}; see bench/nas-*.log; sources retained on server')
    state('complete')
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        state('error',message=str(exc),traceback=traceback.format_exc());raise
