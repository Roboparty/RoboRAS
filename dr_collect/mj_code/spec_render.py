"""Persistent Isaac lanes. Record board samples and completion clocks at the reader."""
import csv
import json
import os
import shutil
import subprocess as sp
import sys
import threading
import time
from pathlib import Path
from spec_physics import CODE, ROOT, dump

def query(args):
    return list(csv.reader(sp.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True).splitlines(),skipinitialspace=True))

def boards():
    return {int(i):(u,int(m),int(v)) for i,u,m,v in query(["--query-gpu=index,uuid,memory.used,utilization.gpu"])}

def apps():
    return {int(pid):uuid for uuid,pid in query(["--query-compute-apps=gpu_uuid,pid"])}

def admit(gpus, log, readings=None):
    if readings is None: readings=[]
    for n in range(2):
        b=boards(); a=apps()
        readings.append(dict(time=time.time(),boards=b,apps=a))
        if log is not None:
            dump(log,readings)
        for g in gpus:
            u,m,v=b[g]
            if m>=100 or v or u in a.values(): raise RuntimeError(f"GPU {g} unavailable: {b[g]}")
        if n==0: time.sleep(1)
    return {g:b[g][0] for g in gpus}

def render(rows,gpus,w,folder,limit=None,exclusive=False,on_done=None):
    readings=[]
    uuids=admit(gpus,None,readings)
    folder.mkdir(parents=True)
    lanes=[g for _ in range(w) for g in gpus][:len(rows)]
    assignments=[rows[j::len(lanes)] for j in range(len(lanes))]
    dirs=[folder/f"lane-{i}" for i in range(len(lanes))]
    prewarmed=Path(os.environ.get("RP_PREWARMED_PORTABLE",str(ROOT/"bench/prewarmed")))
    hot=ROOT/"bench/sweep-W4/lane-0/portable/cache"
    for d in dirs:
        if prewarmed.is_dir():
            shutil.copytree(prewarmed,d/"portable")
            if len(gpus)>1 and hot.is_dir():shutil.copytree(hot,d/"portable/cache",dirs_exist_ok=True)
        else:
            (d/"portable").mkdir(parents=True,exist_ok=True)
    dump(folder/"admission.json",readings)
    procs=[]; th=[]; completions=[[] for _ in lanes]; peaks={g:0 for g in gpus}
    starts=[]; placed=set()
    fatal=set(); generations=[0]*len(lanes); launches=[]; failed_at=[[] for _ in lanes]
    def read(i,p):
        with (dirs[i]/"render.log").open("a",buffering=1) as f:
            for line in p.stdout:
                f.write(line)
                if "[Fatal] [omni.rtx] Out of resource descriptors!" in line:
                    fatal.add(i)
                if line.startswith("RENDER_DONE "):
                    completions[i].append(dict(**json.loads(line.split(" ",1)[1]),completed=time.monotonic()))
                    if on_done:
                        on_done(assignments[i][len(completions[i])-1])
    def sample(f):
        b=boards(); a=apps()
        own={p.pid for p in procs}
        for i,p in enumerate(procs):
            if p.pid in a:
                if a[p.pid]!=uuids[lanes[i]]: raise RuntimeError(f"renderer {p.pid} misplaced")
                placed.add(p.pid)
        for g in gpus:
            u,m,v=b[g]; peaks[g]=max(peaks[g],m)
            f.write(json.dumps(dict(t=time.time(),gpu=g,uuid=u,used_MiB=m,util=v,pids=[p for p in a if a[p]==u]))+"\n")
            if exclusive and any(pid not in own and pu==u for pid,pu in a.items()):
                raise RuntimeError(f"contended benchmark on GPU {g}")
            if limit and m>limit: raise MemoryError(f"render memory {m} MiB exceeds {limit}")
    t0=time.monotonic()
    try:
        with (folder/"gpu.jsonl").open("w",buffering=1) as f:
            for i,(g,batch) in enumerate(zip(lanes,assignments)):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuids[g],RP_PHYSICS_GPU="0",RP_PORTABLE_ROOT=str(dirs[i]/"portable"))
                key="ticket" if "ticket" in batch[0] else "case"
                cmd=[sys.executable,"-u",CODE/"render_isaac_r6_61.py","--pkg",os.environ.get("RP_PKG_DIR",str(ROOT/"packages/rp121-calib1204/fast/package")),"--gpu",str(g),"--tickets" if key=="ticket" else "--case",*[r[key] for r in batch]]
                if len(gpus)>1:
                    cpus=sorted(os.sched_getaffinity(0));cores=cpus[i::len(lanes)] or cpus
                    cmd=["taskset","-c",",".join(map(str,cores)),*cmd]
                    env.update(RP_KIT_THREADS="4",RP_RGB_WARMUP_S=os.getenv("RP_RGB_WARMUP_S","240"))
                starts.append(time.monotonic())
                p=sp.Popen(cmd,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors="replace")
                launches.append((cmd,env,len(batch)))
                procs.append(p)
                dump(dirs[i]/"launch.json",dict(pid=p.pid,gpu=g,uuid=uuids[g],cmd=list(map(str,cmd)),cases=batch,start=starts[-1]))
                t=threading.Thread(target=read,args=(i,p));t.start();th.append(t)
                if i+1<len(lanes): time.sleep(2)
                sample(f)
            while any(p.poll() is None for p in procs):
                if os.getenv("RP_RESTART_DESCRIPTOR_FATAL")=="1":
                    for i in tuple(fatal):
                        p=procs[i];count=len(completions[i])
                        if failed_at[i].count(count)>=2:raise RuntimeError(f"repeated RTX descriptor failure, lane {i}, slot {count}")
                        failed_at[i].append(count)
                        p.terminate()
                        try:p.wait(10)
                        except sp.TimeoutExpired:p.kill();p.wait()
                        th[i].join();fatal.discard(i)
                        cmd,env,n=launches[i];count=len(completions[i])
                        if count>=n:raise RuntimeError("fatal error after final slot")
                        argv=cmd[:-n]+cmd[-n:][count:];generations[i]+=1
                        procs[i]=q=sp.Popen(argv,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors="replace")
                        dump(dirs[i]/f"restart-{generations[i]}.json",dict(pid=q.pid,gpu=lanes[i],uuid=uuids[lanes[i]],previous_pid=p.pid,
                             reason="RTX descriptor exhaustion",resume_at=count,cmd=list(map(str,argv))))
                        th[i]=threading.Thread(target=read,args=(i,q));th[i].start()
                sample(f)
                if any(p.poll() not in (0,None) for p in procs): raise RuntimeError("renderer exit; inspect lane logs")
                time.sleep(.8)
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:
            try:p.wait(30)
            except sp.TimeoutExpired:p.kill();p.wait()
        for t in th:t.join()
        dump(folder/"completions.json",completions)
    if any(p.returncode or p.pid not in placed for p in procs): raise RuntimeError("worker failed or placement unverified")
    for c,r in zip(completions,assignments):
        expect=[json.loads(Path(y["ticket"]).read_text()) if "ticket" in y else y for y in r]
        if [x["slot"] for x in c]!=[Path(y["case"]).parent.name for y in expect]:raise RuntimeError("missing render completions")
    dt=time.monotonic()-t0
    cold=[c[0]["completed"]-s for c,s in zip(completions,starts)]
    intervals=[b["completed"]-a["completed"] for c in completions for a,b in zip(c,c[1:])]
    result=dict(episodes=len(rows),W=w,gpus=gpus,seconds=dt,ep_hr_gpu=len(rows)*3600/dt/len(gpus),
        cold_s_per_first_episode=sum(cold)/len(cold),
        steady_s_per_episode_per_lane=sum(intervals)/len(intervals) if intervals else None,
        peak_sampled_MiB=peaks,camera_sync_max=max(r["peak_cam_err"] for c in completions for r in c),
        verified_views=sum(r["views_verified"] for c in completions for r in c),evidence=str(folder))
    dump(folder/"render_result.json",result)
    return result
