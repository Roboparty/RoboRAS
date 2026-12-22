"""Materialize the current evidence, including partial coverage and external GPU ownership."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from spec_physics import ROOT,dump,PAIRS
from spec_render import boards,apps

def read(path):
    return json.loads(path.read_text()) if path.is_file() else None

def status():
    bench=ROOT/"bench"; spec=ROOT/"spec_G5"; tv=ROOT/"train_verify"
    b=boards();a=apps()
    attempts=[read(p) for p in sorted((spec/"attempts").glob("*/outcome.json"))]
    def counts(ok):return dict(Counter(r["kind"] for r in attempts if r["passed"]==ok))
    tiers=[]
    for w in range(1,5):
        folder=bench/f"sweep-W{w}"; trials=read(folder/"render_result.json")
        if not trials:
            ns=sum(sum(line.startswith("RENDER_DONE ") for line in p.open(errors="replace")) for p in folder.glob("lane-*/render.log"))
            trials=dict(W=w,completed=ns,requested=w*6,result="not measured" if not folder.exists() else "incomplete",evidence=str(folder))
        else:
            lanes=read(folder/"completions.json")
            last_cold=max(lane[0]["completed"] for lane in lanes)
            steady=[r["completed"] for lane in lanes for r in lane if r["completed"]>last_cold]
            trials["steady_wall_s_per_ep_gpu"]=(max(steady)-last_cold)/len(steady)
            trials["gpu_samples"]=str(folder/"gpu.jsonl")
            trials["camera_evidence"]=[str(p) for p in sorted(folder.glob("lane-*/render.log"))]
        tiers.append(trials)
    manifests={k:read(spec/(k+"_manifest.json")) for k in ("train","eval")}
    trainstate=read(tv/"runs/smoke500/run/status.json")
    report=dict(updated=datetime.now().astimezone().isoformat(),host="4090-6",embodiment="dual Piper",requested=[40,10,10],
       source_sync=[str(bench/"sync14.log"),str(bench/"synch20.log"),str(bench/"warm-sync.log")],
       collector=str(ROOT/"mj_code/collect_spec.py"),whitelist_seed_base=700000000,
       cpu_accepted=counts(True),cpu_rejected=counts(False),attempt_evidence=str(spec/"attempts"),
       benchmark=tiers,selection=read(bench/"sweep.json"),benchmark_notes="Cold includes process launch through first completed episode on prewarmed portable root. Steady is per-lane mean intercompletion time; ep/hr/GPU includes launch, teardown and staggering.",
       formal_render=read(spec/"render/render_result.json"),exports={k:len(v["records"]) if v else 0 for k,v in manifests.items()},
       normalization=str(spec/"normalization.json") if (spec/"normalization.json").exists() else None,
       training=trainstate,unit_test=read(tv/"unit_recovery.json"),offline=read(tv/"offline.json"),
       rollout=read(tv/"rollout/result.json"),prior_deploy_test_log=str(tv/"imported_golden3.log"),
       gpu_snapshot={g:dict(uuid=u,used_MiB=m,util_pct=v,pids=[p for p in a if a[p]==u]) for g,(u,m,v) in b.items()},
       release=read(bench/"release.json"),nas=read(bench/"nas.json"),
       logs=dict(spec_cpu=[str(p) for p in sorted(spec.glob("cpu*.log"))],benchmark=str(bench/"sweep.log"),formal=str(bench/"formal.log"),train=str(tv/"smoke500.log"),
                 recovery=str(tv/"unit_recovery.log"),rollout=str(tv/"rollout.log"),offline=str(tv/"offline.log")))
    committed=Counter(p.parent.name.split("-")[0] for split in ("train","evaluation") for p in (spec/split).glob("*/COMPLETE.json"))
    report.update(pipeline=read(bench/"pipeline.json"),committed_exports=dict(committed),
        interim_checks=read(bench/"interim_progress.json"),
        preflight_committed_recovery=read(tv/"preflight_committed/h5view/unit.json"),
        prior_48_action_pilot=read(tv/"pilot48/result.json"),
        first_formal_failure=read(bench/"formal-first-warmup-failure/pipeline-error.json"),
        frame_clock_retry=dict(committed_before_retry=53,missing_before_retry=7,
            cause="Warmup mixed the Kit update number with the native Hydra frame counter; two lanes failed the strictly increasing frame check.",
            correction="Require genuine Hydra counters on all cameras during warmup; no application-clock fallback or change to capture thresholds.",
            failure_logs=[str(spec/f"render/lane-{i}/render.log") for i in (10,14)],
            continuation_logs=[str(p) for p in sorted((spec/"render").glob("resume-*/lane-*/render.log"))]),
        formal_warmup_retry=dict(host_worker_affinity="partition allowed CPUs between 16 lanes",kit_threads=4,min_launch_gap_s=2,
            empty_rgb_deadline_s=240,cache_source=str(bench/"sweep-W4/lane-0/portable/cache"),
            original_failure_log=str(bench/"formal-first-warmup-failure/lane-8/render.log")),
        execution_environment=dict(python="/data/luohy/isaacsim_6_1_5090/bin/python",ffmpeg="/usr/bin/ffmpeg",
            eula="YES",launch_gap_seconds=2,portable_prewarmer=str(bench/"prewarmed"),physics_gpu=0),
        seed_blocks=dict(clean=[700000000,700999999],recovery=[701000000,701999999],eval=[702000000,702999999]),
        sku_coverage=[dict(skus=list(pair),attempted=sum(r["skus"]==list(pair) for r in attempts),
            passed={k:sum(r["passed"] and r["kind"]==k and r["skus"]==list(pair) for r in attempts) for k in ("clean","recovery","eval")}) for pair in PAIRS],
        split_contract="clean/recovery train seen, eval evaluation unseen; formal manifests are the source of accepted counts",
        training_config=read(tv/"runs/smoke500/config.json"),weights=str(tv/"runs/smoke500/run/checkpoints/weights_step_500.pt") if (tv/"runs/smoke500/run/checkpoints/weights_step_500.pt").exists() else None,
        deployment_scope="Piper simulation and hardware command interface; no physical-arm rollout",
        nas=dict(destination="NAS-H:/mnt/nas/yanqimai/ras_mj_isaac61_1325/4090-6",smoke_transfer=str(bench/"admit/nas-transfer.log"),
            stages={k:read(bench/("nas-"+k+".json")) for k in ("bench","spec","training")}),
        manifests={k:str(spec/(k+"_manifest.json")) if v else None for k,v in manifests.items()})
    dump(bench/"concurrency_and_spec_report.json",report)
    return report
if __name__=="__main__":status()
