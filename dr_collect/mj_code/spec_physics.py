"""Prepare an exact set of unique accepted trajectories, keeping all rejection logs."""
import concurrent.futures as cf
import json
import os
from pathlib import Path
import subprocess
import sys

from recovery_registry import load_registry, resolve_modes, select_recovery_spec

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
PKG = Path(os.environ.get("RP_PKG_DIR", str(ROOT / "packages/rp121-calib1204/fast/package")))
PAIRS = [(0,1),(8,16),(16,1),(12,0),(12,8),(0,8),(1,12),(16,12)]
KINDS = ("clean", "recovery", "eval", "val")

def package_env():
    # stage_b_env.sh can point at the older release. Bind helpers and scene to PKG.
    paths = [str(p) for p in (CODE, PKG/"code", PKG/"code/v3_helpers", PKG/"scene")]
    inherited = os.environ.get("PYTHONPATH","").split(os.pathsep)
    return dict(os.environ, RP_PKG_DIR=str(PKG), PYTHONPATH=os.pathsep.join(dict.fromkeys(paths+[p for p in inherited if p])))

def dump(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)

def prepare(out, counts, groups, workers, base, on_ready=None, planner="reach", exclude_skus=(),
            recovery_modes=None, recovery_config=None, speed_profile="medium", visual_dr="on",
            table_height_dr="on", space_preset="default", roboras_dr=None, *, jobs=None):
    from roboras_full_dr import switch
    roboras_dr = switch(roboras_dr if roboras_dr is not None or planner=="reach" else "off")
    if planner != "reach" and roboras_dr == "on":
        raise ValueError("RoboRAS full DR requires the reach composer")
    if speed_profile not in ("slow", "medium", "fast"):
        raise ValueError(f"Unsupported speed_profile={speed_profile!r}; expected 'slow', 'medium', or 'fast'")
    excl = {int(s) for s in exclude_skus}
    active_pairs = [p for p in PAIRS if not (set(p) & excl)]
    if not active_pairs:
        raise ValueError(f"exclude_skus={sorted(excl)} removes all SKU pairs")
    active_recovery_modes = resolve_modes(load_registry(recovery_config), recovery_modes)
    compose_bin = CODE / "reach_g5/compose_reach.py" if planner == "reach" else PKG / "code/compose_r6_case.py"
    physics_bin = CODE / "reach_g5/physics_reach.py" if planner == "reach" else CODE / "run_r6_mujoco.py"
    full_request = jobs is None
    if full_request:
        jobs = [(kind, i) for kind, n in zip(KINDS, counts) for i in range(n)]
    stride = max(counts)
    if not stride or stride >= 1_000_000:
        raise ValueError("empty or oversized request")
    def slot(job):
        kind, i = job
        split = {"eval": "evaluation", "val": "validation"}.get(kind, "train")
        for attempt in range((1_000_000-i+stride-1)//stride):
            seed = base + KINDS.index(kind)*1_000_000 + i + attempt*stride
            group = groups[i%len(groups)]
            pair = active_pairs[(i+attempt)%len(active_pairs)]
            name = f"{kind}-{i:05d}-{seed}"
            case = out/"attempts"/name/"case"
            rowfile = case.parent/"outcome.json"
            if rowfile.exists():
                row = json.loads(rowfile.read_text())
                if row.get("roboras_dr", "off") != roboras_dr:
                    raise ValueError(f"Existing physics attempt uses a different RoboRAS DR setting: {case}")
                if row["passed"]: return row
                continue
            case.parent.mkdir(parents=True, exist_ok=True)
            env = dict(package_env(), CUDA_VISIBLE_DEVICES="", R6_CALIB_DR_GROUP=group,
                       R6_CALIB_DR_CONFIG=str(PKG/"config/dr_main5_config.json"),
                       REACH_SPEED_PROFILE=speed_profile)
            if planner == "reach":
                env["REACH_VERTICAL"] = env.get("REACH_VERTICAL", "1")
            compose_args = [compose_bin,"--case",case,"--slot",name,
                "--seed",str(seed),"--split",split,"--skus",*map(str,pair)]
            if planner == "reach":
                compose_args.extend(["--roboras-dr",roboras_dr,"--visual-dr",visual_dr,"--table-height-dr",table_height_dr,"--space-preset",space_preset])
                compose_args.extend(["--appearance-slot",str(i + (counts[0] if kind=="recovery" else 0))])
            physics_args = [physics_bin,"--case",case,"--pkg",PKG,"--cache",os.getenv("RP_MJCF_CACHE",os.getenv("REACH_MJCF_CACHE",str(ROOT/"mjcf_cache_calib1204"))),"--speed-profile",speed_profile]
            row = dict(kind=kind,index=i,attempt=attempt,sku_schedule="cyclic_per_attempt",planner=planner,speed_profile=speed_profile,seed=seed,skus=pair,split=split,group=group,case=str(case),passed=False)
            row["roboras_dr"] = roboras_dr
            for stage, args in (("compose", compose_args), ("physics", physics_args)):
                if stage == "physics" and kind == "recovery":
                    sc = json.loads((case / "scene.json").read_text())
                    pl = json.loads((case / "plan.json").read_text())
                    rspec = select_recovery_spec(
                        i, attempt, sc, pl, seed,
                        modes=active_recovery_modes, config_path=recovery_config,
                    )
                    args = [*args, *rspec["cli_args"]]
                    row.update(
                        recovery_mode=rspec["mode"], recovery_family=rspec["family"],
                        recovery_obj_idx=rspec["obj_idx"], recovery_params=rspec["params"],
                    )
                log = case.parent/(stage+".log")
                with log.open("w") as fh:
                    rc = subprocess.call([sys.executable,"-B",*args],env=env,stdout=fh,stderr=subprocess.STDOUT)
                if rc:
                    tail = log.read_text(errors="replace")[-2400:]
                    errors=[s for s in tail.splitlines() if s.startswith(("ValueError:", "RuntimeError:", "DRError:"))]
                    reason=errors[-1] if errors else (tail.strip().splitlines() or [str(rc)])[-1]
                    # Do not burn seeds on dependency, device or code failures.
                    if rc != 42 and not any(x in reason.lower() for x in
                            ("fault ", "fault not", "fault rejected", "tipped", "untouched bottle",
                             "physical contact", "inside jaw", "lateral graze", "bottle tilt", "bottle shift",
                             "outside", "ik ", "ik:", "reach","collision",
                             "layout","grasp","opening/unloading","finger","limits", "overlap","corridor",
                             "not confirmed in", "settle failed", "drifted", "node a did not release",
                             "joint branch changes")):
                        raise RuntimeError(f"{stage} infrastructure/unclassified failure: {log}: {reason}")
                    row.update(stage=stage,reason=reason)
                    break
            else:
                meta = json.loads((case/"case.json").read_text())
                if meta["asset_split"] != ("unseen" if kind=="eval" else "seen"):
                    raise ValueError(f"incorrect asset split: {case}")
                row["passed"] = True
            dump(rowfile,row)
            print(name, "accepted" if row["passed"] else row["reason"],flush=True)
            if row["passed"]: return row
        raise RuntimeError("seed partition exhausted")
    def publish(job):
        row=slot(job)
        if on_ready:on_ready(row)
        return row
    with cf.ThreadPoolExecutor(workers) as pool:
        rows=list(pool.map(publish,jobs))
    if full_request:
        dump(out/"physics.json",rows)
    return rows


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--clean", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=627401001)
    p.add_argument("--groups", nargs="+", choices=["G1","G2","G3","G4","G5"], default=["G5"])
    p.add_argument("--roboras-dr", choices=["on","off"], default=os.getenv("R6_ROBORAS_DR","on"))
    a = p.parse_args()
    if a.clean < 1:
        p.error("--clean must be positive")
    a.out_dir.mkdir(parents=True, exist_ok=False)
    dump(a.out_dir/"request.json",dict(clean=a.clean, groups=a.groups, seed_base=a.seed_base, roboras_dr=a.roboras_dr))
    prepare(a.out_dir,(a.clean,0,0,0),a.groups,1,a.seed_base,roboras_dr=a.roboras_dr)
