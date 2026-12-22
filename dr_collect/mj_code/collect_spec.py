"""Collect and audit G5 Piper episodes. Source mj_code/spec_env.sh before invoking."""
import argparse
import concurrent.futures as cf
import contextlib
import uuid
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from recovery_registry import DEFAULT_CONFIG as DEFAULT_RECOVERY_CONFIG, load_registry, resolve_modes
from spec_physics import CODE, ROOT, PKG, KINDS, prepare, dump, package_env
from spec_render import render

def export(row, out):
    case=Path(row["case"])
    dest=out/row["split"]/case.parent.name
    script=CODE/"recovery_export.py" if row["kind"]=="recovery" else PKG/"code/export_and_audit_111data.py"
    extra = []
    if (case/"roboras_dr.json").exists():
        script = CODE/"roboras_export.py"
        extra = ["--recovery"] if row["kind"]=="recovery" else []
    if not (dest/"COMPLETE.json").is_file():
        with (case.parent/"export.log").open("w") as log:
            subprocess.run([sys.executable,script,"export",*extra,"--attempt",case,"--dest",dest,"--split",row["split"],
                            "--release-manifest",PKG/"release-manifest.json"],env=package_env(),stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=json.loads((dest/"COMPLETE.json").read_text())
    data=json.loads((case/"case.json").read_text())
    if not meta["physical_execution_verified"] or not meta["replay_verified"]:raise ValueError(dest)
    return dict(row,case_rel=case.relative_to(out).as_posix(),relative=str(dest.relative_to(out)),actions=meta["actions"],
                physical_episode_id=meta["physical_episode_id"],initial_state_sha256=meta["initial_state_sha256"],
                train_start_index=meta.get("train_start_index",0),fault_type=meta.get("fault_type","none"),
                asset_split=data["asset_split"],camera_sync=meta["camera_sync"])

def manifests(out,rows):
    import h5py
    contexts={}; acts=[]; states=[]
    for row in rows:
        with h5py.File(out/row["relative"]/"episode.hdf5","r") as f:
            a=f["signals/label"][:]; p=f["signals/previous_action"][:]; q=f["signals/state"][:-1]
            k=row["train_start_index"]
            assert 0<=k<len(a)==row["actions"] and (k>0)==(row["kind"]=="recovery")
            assert a.shape==q.shape and a.shape[1]==14 and np.isfinite(q).all() and np.isfinite(a).all()
            np.testing.assert_allclose(p[1:],a[:-1],atol=1e-7,rtol=0)
            np.testing.assert_allclose(np.diff(f["timestamps"][:]),.06,atol=1e-8)
            contexts[row["relative"].replace("/","__")]=np.concatenate((p[:1],a))
            if row["split"]=="train":
                acts.append(a[k:]);states.append(q[k:])
    if any(len({r[key] for r in rows})!=len(rows) for key in ("seed","physical_episode_id","initial_state_sha256")):
        raise ValueError("duplicate episode")
    np.savez(out/"contexts.npz",**contexts)
    for split,m in [("train","train"),("evaluation","eval")]:
        dump(out/(m+"_manifest.json"),{"records":[r for r in rows if r["split"]==split]})
    val=[r for r in rows if r["split"]=="validation"]
    if val: dump(out/"val_manifest.json",{"records":val})
    if not acts:return
    norm=dict(domain="RoboRAS",scope="train_only_t_ge_train_start_index",label_field="ctx_end",std_floor=.01,ddof=0,train_episodes=len(acts))
    for prefix,parts in (("qpos",states),("action",acts)):
        values=np.concatenate(parts).astype(np.float64)
        values[:,[6,13]]/=.07
        raw=values.std(0)
        norm.update({prefix+"_mean":values.mean(0).tolist(),prefix+"_raw_std":raw.tolist(),
                     prefix+"_std":np.maximum(.01,raw).tolist(),prefix+"_rows":len(values)})
    lo,hi=values.min(0),values.max(0);lo[[6,13]]=0.0;hi[[6,13]]=1
    norm.update(clip_low=lo.tolist(),clip_high=hi.tolist(),action_clip_low=lo.tolist(),action_clip_high=hi.tolist())
    dump(out/"normalization.json",norm)

def resolve_counts(clean, recovery, eval_n, total_train, recovery_ratio, val_n=0):
    """Resolve (clean, recovery, eval) counts from explicit counts or --recovery-ratio [0, 1]."""
    if recovery_ratio is not None:
        if not math.isfinite(recovery_ratio) or not (0.0 <= recovery_ratio <= 1.0):
            raise ValueError(f"--recovery-ratio must be in [0.0, 1.0], got {recovery_ratio}")
        if clean is not None or recovery is not None:
            raise ValueError("cannot combine --recovery-ratio with --clean or --recovery")
        total = 50 if total_train is None else int(total_train)
        if total < 0:
            raise ValueError("--total-train must be >= 0")
        rec = 0 if recovery_ratio == 0.0 else (total if recovery_ratio == 1.0 else int(round(total * recovery_ratio)))
        cln = total - rec
    else:
        if total_train is not None:
            raise ValueError("--total-train requires --recovery-ratio")
        cln = 40 if clean is None else int(clean)
        rec = 10 if recovery is None else int(recovery)
    evl = int(eval_n)
    if min(cln, rec, evl, val_n) < 0 or (cln + rec + evl + val_n) == 0:
        raise ValueError(f"invalid episode counts: {(cln, rec, evl)}")
    return cln, rec, evl


def parse_cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roboras-dr",choices=("on","off"))
    p.add_argument("--clean",type=int,default=None)
    p.add_argument("--recovery",type=int,default=None)
    p.add_argument("--eval",type=int,default=10)
    p.add_argument("--val",type=int,default=0)
    p.add_argument("--visual-dr",choices=["off","on","mixed_1204","mixed_1204_50"],default="on")
    p.add_argument("--table-height-dr",choices=["off","on","half15"],default="on")
    p.add_argument("--layout-preset","--space-preset",dest="space_preset",choices=["default","2a_tight","2b_wide","2b_wide_byaw180","2b_boxxy_half","2b_boxxy_full","2b_boxxy_full_byaw180","2b_boxyaw_only"],default="default")
    p.add_argument("--total-train",type=int,default=None,help="Total train episodes (clean + recovery) when --recovery-ratio is used")
    p.add_argument("--recovery-ratio",type=float,default=None,help="Fraction of train dataset that is recovery, in [0.0, 1.0]")
    p.add_argument("--recovery-modes",nargs="+",default=None,help="Optional subset of enabled recovery modes from recovery_modes.json")
    p.add_argument("--recovery-config",type=Path,default=DEFAULT_RECOVERY_CONFIG,help="Path to recovery_modes.json")
    for opt,default in [("cpu-workers",12),("render-workers-per-gpu",1),("export-workers",4),("seed-base",700000000)]:
        p.add_argument("--"+opt,type=int,default=default)
    p.add_argument("--groups",nargs="+",choices=["G1","G2","G3","G4","G5"],default=["G5"])
    p.add_argument("--tier",choices=["fast"],default="fast")
    p.add_argument("--planner",choices=["reach","frozen"],default="reach")
    p.add_argument("--speed-profile",choices=["slow","medium","fast"],default="medium",help="Arm/gripper trajectory speed profile")
    p.add_argument("--exclude-skus",nargs="*",type=int,default=[])
    p.add_argument("--gpus",nargs="+",required=True)
    p.add_argument("--out-dir",required=True,type=Path)
    p.add_argument("--pool-mode",choices=["single","coordinator","worker"],default="single")
    for name in ("allowed-gpus","exclude-gpus"):
        p.add_argument("--"+name,nargs="*")
    for name, default in (("max-gpus",None),("idle-mem-mib",100),("stack-min-free-mib",12000),("stack-max-util",50)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--allow-own-stack",action="store_true")
    p.add_argument("--poll-interval",type=float,default=20)
    p.add_argument("--lease-ttl",type=float,default=600)
    p.add_argument("--no-local-render",action="store_true")
    p.add_argument("--local-work-dir",type=Path)
    a=p.parse_args(argv)
    if len(a.gpus)==1 and a.gpus[0].lower()=="auto":
        a.gpus=["auto"]
    else:
        try:
            a.gpus=[int(g) for arg in a.gpus for g in arg.split()]
        except ValueError:
            p.error("--gpus requires indices or auto")
        if not a.gpus or min(a.gpus)<0 or len(set(a.gpus))!=len(a.gpus):
            p.error("GPU indices must be unique and nonnegative")
    if a.no_local_render and a.pool_mode!="coordinator":
        p.error("--no-local-render requires --pool-mode coordinator")
    if (not all(math.isfinite(x) and x>0 for x in (a.poll_interval,a.lease_ttl))
            or (a.max_gpus is not None and a.max_gpus<1)):
        p.error("invalid poll interval, TTL or capacity")
    return p,a


def main():
    p,a=parse_cli()
    out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    try:
        counts=resolve_counts(a.clean,a.recovery,a.eval,a.total_train,a.recovery_ratio,a.val)
        if a.val: counts=(*counts,a.val)
        if a.planner=="frozen" and (a.visual_dr,a.table_height_dr,a.space_preset)!=("on","on","default"):
            p.error("ablation switches require --planner reach")
        active_modes=resolve_modes(load_registry(a.recovery_config),a.recovery_modes)
    except ValueError as exc:
        p.error(str(exc))
    if min(a.cpu_workers,a.render_workers_per_gpu,a.export_workers)<1 or len(set(a.gpus))!=len(a.gpus):p.error("invalid counts/devices")
    train_total=counts[0]+counts[1]
    eff_ratio=round(counts[1]/train_total,6) if train_total>0 else 0.0
    identity=dict(counts=list(counts),recovery_ratio=eff_ratio,recovery_modes=active_modes,
                  recovery_config=str(a.recovery_config.resolve()),groups=a.groups,
                  planner=a.planner,speed_profile=a.speed_profile,exclude_skus=sorted(a.exclude_skus),base=a.seed_base,tier=a.tier)
    from roboras_full_dr import switch
    from sim2real_visual_cal import profile_sha256
    identity.update(visual_cal=os.getenv("RP_VISUAL_CAL","real_matched"),visual_cal_cam=os.getenv("RP_VISUAL_CAL_CAM","on"),
                    visual_cal_isp=os.getenv("RP_VISUAL_CAL_ISP","off"),wrist_mount_visual=os.getenv("RP_WRIST_MOUNT_VISUAL","shipped"),
                    profile_sha256=profile_sha256(),release_manifest_sha256=hashlib.sha256((PKG/"release-manifest.json").read_bytes()).hexdigest())
    stamp=out/"request.json"
    if a.roboras_dr is None and "R6_ROBORAS_DR" not in os.environ and stamp.is_file():
        a.roboras_dr = json.loads(stamp.read_text()).get("roboras_dr","off")
    a.roboras_dr = switch(a.roboras_dr if a.roboras_dr is not None or a.planner=="reach" else "off")
    if a.roboras_dr=="on" and a.planner!="reach":
        p.error("--roboras-dr on requires --planner reach")
    # Old requests without the field were collected with the overlay disabled.
    if a.roboras_dr=="on" or not stamp.exists() or "roboras_dr" in json.loads(stamp.read_text()):
        identity.update(roboras_dr=a.roboras_dr)
    if (a.visual_dr,a.table_height_dr,a.space_preset)!=("on","on","default"):
        identity.update(visual_dr=a.visual_dr,table_height_dr=a.table_height_dr,space_preset=a.space_preset)
    if a.pool_mode!="single" or a.gpus==["auto"]:
        return _run_pool_mode(a,out,counts,identity,active_modes)
    import fcntl
    if stamp.exists() and json.loads(stamp.read_text())!=identity:raise ValueError("incompatible output directory")
    dump(stamp,identity)
    lease_dir=Path(os.environ.get("RP_GPU_LEASE_DIR", str(out / "_gpu_leases")))
    lease_dir.mkdir(parents=True,exist_ok=True)
    report=out/"render"/"render_result.json"
    if not report.exists() and (out/"render/completions.json").exists() and (out/"physics.json").exists():
        rows=json.loads((out/"physics.json").read_text())
        missing=[r for r in rows if not (out/r["split"]/Path(r["case"]).parent.name/"COMPLETE.json").is_file()]
        run_dir=out/"render"/("resume-"+str(int(time.time())))
        if missing:
            with contextlib.ExitStack() as leases,cf.ThreadPoolExecutor(a.export_workers) as pool:
                for gpu in sorted(a.gpus):
                    lock=leases.enter_context((lease_dir/f"gpu-{gpu}.lock").open("a"))
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                futures=[]
                render(missing,a.gpus,a.render_workers_per_gpu,run_dir,on_done=lambda r:futures.append(pool.submit(export,r,out)))
                for f in futures:f.result()
        exported=[export(r,out) for r in rows]
        phases=[d for d in [out/"render",*sorted((out/"render").glob("resume-*"))] if (d/"completions.json").is_file()]
        complete={}
        phase_stats=[];samples=[];active_gpu_s=0.
        for path in phases:
            lanes=json.loads((path/"completions.json").read_text())
            for lane in lanes:
                for e in lane:complete[e["slot"]]=e
            chunk=[json.loads(x) for x in (path/"gpu.jsonl").read_text().splitlines()]
            devices=sorted({s["gpu"] for s in chunk})
            dt=max(s["t"] for s in chunk)-min(s["t"] for s in chunk)
            active_gpu_s+=dt*len(devices);samples.extend(chunk)
            phase_stats.append(dict(path=str(path),gpus=devices,concurrent_lanes=len(lanes),rendered=sum(map(len,lanes)),sampled_duration_s=dt))
        assert set(complete)=={Path(r["case"]).parent.name for r in rows}
        gpus=sorted({s["gpu"] for s in samples});dt=max(s["t"] for s in samples)-min(s["t"] for s in samples)
        dump(report,dict(W=a.render_workers_per_gpu,episodes=len(rows),gpus=gpus,elapsed_wall_s_including_retry=dt,
            ep_hr_gpu_active_phases=len(rows)*3600/active_gpu_s,phases=phase_stats,
            peak_sampled_MiB={g:max(s["used_MiB"] for s in samples if s["gpu"]==g) for g in gpus},
            camera_sync_max=max(e["peak_cam_err"] for e in complete.values()),verified_views=sum(e["views_verified"] for e in complete.values()),
            resumed_cases=len(missing),evidence=[str(p) for p in phases]))
    elif not report.exists():
        queue=out/"tickets";queue.mkdir(exist_ok=True)
        failed=queue/"failed.json"
        if failed.exists():failed.rename(queue/("failed-prior-"+str(failed.stat().st_mtime_ns)+".json"))
        def name(k,i):return queue/f"{k}-{i:05d}.json"
        tickets=[dict(ticket=str(name(k,i))) for k,n in zip(KINDS,counts) for i in range(n)]
        def produce():
            try:return prepare(out,counts,a.groups,a.cpu_workers,a.seed_base,lambda r:dump(name(r["kind"],r["index"]),r),
                               planner=a.planner,exclude_skus=a.exclude_skus,
                               recovery_modes=active_modes,recovery_config=a.recovery_config,
                               speed_profile=a.speed_profile,visual_dr=a.visual_dr,roboras_dr=a.roboras_dr,
                               table_height_dr=a.table_height_dr,space_preset=a.space_preset)
            except BaseException as exc:
                dump(failed,dict(error=repr(exc)));raise
        with contextlib.ExitStack() as leases:
            for gpu in sorted(a.gpus):
                lock=leases.enter_context((lease_dir/f"gpu-{gpu}.lock").open("a"))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with cf.ThreadPoolExecutor(1) as cpu,cf.ThreadPoolExecutor(a.export_workers) as exports:
                producer=cpu.submit(produce);futures={}
                def on_done(ticket):
                    row=json.loads(Path(ticket["ticket"]).read_text())
                    futures[row["kind"],row["index"]]=exports.submit(export,row,out)
                render(tickets,a.gpus,a.render_workers_per_gpu,out/"render",on_done=on_done)
                rows=producer.result()
                exported=[futures[r["kind"],r["index"]].result() for r in rows]
    else:
        rows=json.loads((out/"physics.json").read_text())
        with cf.ThreadPoolExecutor(a.export_workers) as pool: exported=list(pool.map(lambda r:export(r,out),rows))
    manifests(out,exported)
    print("Accepted",counts,out,flush=True)

def _run_pool_mode(a,out,counts,identity,active_modes):
    from spec_gpu_pool import PoolStore, GpuPoolRunner, atomic_write_json, read, resolve_case_rel
    store = PoolStore(out)
    compat = dict(identity, roboras_dr=a.roboras_dr, visual_dr=a.visual_dr,
                  table_height_dr=a.table_height_dr, space_preset=a.space_preset)
    runner = None if a.no_local_render else GpuPoolRunner(store,a)
    if a.pool_mode=="worker":
        store.validate_worker_compat(compat)
        return runner.run()

    epoch = store.acquire_coordinator(uuid.uuid4().hex)
    try:
        stamp = out/"request.json"
        with store.coordinator():
            if stamp.exists() and read(stamp)!=identity:
                raise ValueError("incompatible output directory")
            atomic_write_json(stamp,identity)
            for name in ("producer_done.json","failed.json"):
                old = store.pool_dir/name
                if old.exists():
                    old.rename(store.quarantine/f"{epoch}-{name}")
        store.write_pool_meta(compat)
        jobs = [(k,i) for k,n in zip(KINDS,counts) for i in range(n)]
        ready = {}
        for complete in out.glob("*/*/COMPLETE.json"):
            case = out/"attempts"/complete.parent.name/"case"
            row = read(case.parent/"outcome.json")
            ready[row["kind"],row["index"]] = dict(row,case=str(case))
        missing = [job for job in jobs if job not in ready]
        def publish(row):
            row = dict(row,case=str(out/"attempts"/Path(row["case"]).parent.name/"case"))
            store.publish_ticket(row)

        with cf.ThreadPoolExecutor(2) as bg, cf.ThreadPoolExecutor(a.export_workers) as exports:
            producer = bg.submit(prepare,out,counts,a.groups,a.cpu_workers,a.seed_base,publish,
                    planner=a.planner,exclude_skus=a.exclude_skus,recovery_modes=active_modes,
                    recovery_config=a.recovery_config,speed_profile=a.speed_profile,visual_dr=a.visual_dr,
                    roboras_dr=a.roboras_dr,table_height_dr=a.table_height_dr,space_preset=a.space_preset,jobs=missing)
            local = bg.submit(runner.run) if runner else None
            futures = {key:exports.submit(export,row,out) for key,row in ready.items()}
            produced = False
            seen = {}
            start = time.monotonic()
            try:
                while True:
                    store.touch_coordinator_heartbeat(epoch)
                    if local and local.done():
                        local.result()
                    if producer.done() and not produced:
                        rows = producer.result()
                        with store.coordinator():
                            atomic_write_json(store.pool_dir/"producer_done.json",dict(epoch=epoch))
                        produced = True
                    store.reap_stale_leases(a.lease_ttl)
                    for path in sorted(store.done.glob("*.json")):
                        store.promote_done(path,epoch)
                    for path in store.committed.glob("*.json"):
                        if path.stem in seen:
                            continue
                        obj = seen[path.stem] = read(path)
                        ticket = obj["ticket"]
                        key = ticket["kind"],ticket["index"]
                        if key not in futures:
                            row = dict(ticket,case=str(resolve_case_rel(out,ticket["case_rel"])))
                            futures[key] = exports.submit(export,row,out)
                    for future in futures.values():
                        if future.done():
                            future.result()
                    if produced and all(k in futures and futures[k].done() for k in jobs):
                        break
                    time.sleep(min(1,a.poll_interval))
                if local:
                    local.result()
                exported = [futures[k].result() for k in jobs]
                with store.coordinator():
                    physics = dict(ready)
                    physics.update({(r["kind"],r["index"]):dict(r,case=str(out/"attempts"/Path(r["case"]).parent.name/"case")) for r in rows})
                    atomic_write_json(out/"physics.json",[physics[k] for k in jobs])
                    report = pool_report(a,seen,len(jobs),time.monotonic()-start,store)
                    atomic_write_json(out/"render/render_result.json",report)
                    manifests(out,exported)
            except BaseException as exc:
                if runner:
                    runner.stop.set()
                with store.coordinator():
                    atomic_write_json(store.pool_dir/"failed.json",dict(error=repr(exc)))
                raise
    finally:
        store.release_coordinator(epoch)


def pool_report(a, seen, episodes, elapsed, store):
    from spec_gpu_pool import read
    jobs = {job:{**{k:r[k] for k in ("worker_id","gpu_uuid","gpu_name","lease_id")},
                 "wall_s":r["render_summary"]["wall_s"]} for job,r in seen.items()}
    summaries = [r["render_summary"] for r in seen.values()]
    now = store.fs_now()
    phases = [read(p) for p in (store.pool_dir/"phases").glob("*.json")]
    active = sum(max(0,p.get("end",now)-p["start"]) for p in phases)
    return dict(W=a.render_workers_per_gpu,episodes=episodes,gpus=sorted({r["gpu_uuid"] for r in jobs.values()}),
                elapsed_wall_s_including_retry=elapsed,ep_hr_gpu_active_phases=len(jobs)*3600/active if active else None,
                phases=phases,pool_jobs=jobs,camera_sync_max=max((r["peak_cam_err"] for r in summaries),default=None),
                verified_views=sum(r["views_verified"] for r in summaries))


if __name__=="__main__":main()
