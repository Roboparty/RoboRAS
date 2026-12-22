"""Benchmark persistent workers on one physical card; wait only for prepared CPU inputs."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path
from spec_physics import ROOT,dump
from spec_render import render,boards,apps

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",type=int,required=True)
    args=ap.parse_args();g=args.gpu
    results=[];base=ROOT/"bench"
    _ldir=Path(os.environ.get("RP_GPU_LEASE_DIR",str(ROOT/"_gpu_leases"))); _ldir.mkdir(parents=True,exist_ok=True)
    lock=(_ldir/f"gpu-{g}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for w in (1,2,3,4):
        folder=base/f"sweep-W{w}"
        if (folder/"render_result.json").exists():
            results.append(json.loads((folder/"render_result.json").read_text()));continue
        if w==4 and max(results[-1]["peak_sampled_MiB"].values())>21504:break
        while True:
            files=sorted((base/"inputs"/"attempts").glob("*/outcome.json"))
            rows=[x for f in files if (x:=json.loads(f.read_text()))["passed"]]
            if len(rows)>=6*w:break
            time.sleep(10)
        try:
            res=render(rows[:6*w],[g],w,folder,limit=21504 if w==4 else None,exclusive=True)
        except MemoryError as e:
            if w!=4:raise
            dump(base/"W4_limit.json",dict(reason=str(e)));break
        results.append(res)
        dump(base/"sweep_partial.json",results)
    dump(base/"sweep.json",dict(trials=results,best_W=max(results,key=lambda r:r["ep_hr_gpu"])["W"]))
if __name__=="__main__":main()
