#!/usr/bin/env python3
"""Zero-accuracy-loss parallelized RoboRAS layered calibration solver (uses exact native math)."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ras.align.robot.solve import solve_task
from ras.align.robot.solve._numeric import json_value
from ras.robots.piper.calibration.error_options import active, options
from ras.robots.piper.calibration.geometry import (
    Geometry,
    aggregate,
    fit_geometry,
    layout,
    prepare_wrist,
    score_geometry,
)
from ras.robots.piper.calibration.selection import (
    _canonical_rows,
    _rms,
    default_candidates,
    select_candidates,
    selection_recipe,
)

TOP4_IDS = {
    "M4_medium_h0.003",
    "M5G_strong_h0.0003",
    "M5B_strong_h0.0003",
    "M5GB_strong_h0.0003",
}

# Read-only worker context populated prior to fork()
_CTX = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cv_job(job):
    side, c_idx, kind, value = job
    ctx = _CTX[side]
    g = ctx["g"]
    wr = ctx["wr"]
    mr = ctx["mr"]
    baseline = ctx["baseline"]
    candidate = ctx["candidates"][c_idx]
    group_folds = ctx["group_folds"]
    max_nfev = ctx["max_nfev"]

    is_val = (lambda r: r["session"] == value) if kind == "sessions" else (lambda r: group_folds[r["case_group"]] == value)
    tr = [r for r in wr if not is_val(r)]
    tm = [r for r in mr if not is_val(r)]
    va = [r for r in wr if is_val(r) and r.get("moving", True)]
    vm = [r for r in mr if is_val(r)]
    fold = dict(
        split=value,
        training_wrist_keys=[r["key"] for r in tr],
        training_marker_keys=[r["key"] for r in tm],
        validation_wrist_keys=[r["key"] for r in va],
        validation_marker_keys=[r["key"] for r in vm],
    )
    failure = None
    try:
        corrections = {}
        p = fit_geometry(g, tr, tm, candidate, max_nfev=max_nfev, tag_corrections=corrections)
        score = score_geometry(g, va, vm, p, tag_corrections=corrections)
        bs = score_geometry(g, va, vm, baseline, tag_corrections=corrections)
        fold.update(parameters=p, candidate=score, baseline=bs)
        if not p["optimizer"]["success"] or not score["positive_depth"]:
            failure = f"{kind}/{value}: nonconvergence or negative depth"
        if score["markers"]:
            for metric in ("translation_mm", "rotation_deg"):
                if score["markers"][metric] > 1.05 * bs["markers"][metric] + 1e-9:
                    failure = f"{kind}/{value}: marker {metric} >105% baseline"
    except Exception as error:
        fold["error"] = str(error)
        failure = f"{kind}/{value}: {error}"
    return side, c_idx, kind, value, fold, failure


def _run_final_refit(args):
    side, winner_cand, wr, mr, hr, hm, max_nfev, g, enhanced, tag_corr_side = args
    p = fit_geometry(g, wr, mr, winner_cand, max_nfev=max_nfev, tag_corrections=tag_corr_side)
    training = score_geometry(g, wr, mr, p, tag_corrections=tag_corr_side)
    held = prepare_wrist([r for r in hr if r["role"] == side], g)
    holdout = score_geometry(g, held, [r for r in hm if r["role"] == side], p, tag_corrections=tag_corr_side)
    if enhanced:
        from ras.robots.piper.calibration.measurement import uncertainty
        holdout["prediction_uncertainty"] = uncertainty(g, held, p) if held else []
    return side, p, training, holdout


def solve_layered_fast(data, workers: int = 6, preset: str = "full"):
    t0 = time.perf_counter()
    data = copy.deepcopy(data)
    cfg = options(data["layered_error_model"]) if "layered_error_model" in data else options(False)
    enhanced = active(cfg)
    aliases = data.get("session_aliases", {})
    rows = _canonical_rows(data.get("wrist", []), aliases)
    marks = _canonical_rows(data.get("markers", []), aliases)
    holdout = data.get("holdout", {})
    hr = _canonical_rows(holdout.get("wrist", []), aliases)
    hm = _canonical_rows(holdout.get("markers", []), aliases)

    train_keys = [r["key"] for r in rows + marks]
    test_keys = [r["key"] for r in hr + hm]
    if len(set(train_keys)) != len(train_keys) or len(set(test_keys)) != len(test_keys):
        raise ValueError("Duplicate observation keys")
    if set(train_keys) & set(test_keys):
        raise ValueError("Train/holdout observation overlap")
    if {r["session"] for r in rows + marks} & {r["session"] for r in hr + hm}:
        raise ValueError("Train/holdout session overlap (after aliases)")
    if {(r["role"], r["case_group"]) for r in rows + marks} & {(r["role"], r["case_group"]) for r in hr + hm}:
        raise ValueError("Train/holdout pose-group overlap")

    sides = sorted(data["baseline"]["arms"])
    if not sides or any(r["role"] not in sides for r in rows + marks + hr + hm):
        raise ValueError("Observation role must have baseline arm geometry")

    candidates = data.get("candidates", default_candidates())
    if preset == "top4":
        filtered = [c for c in candidates if c["id"] in TOP4_IDS]
        if filtered:
            candidates = filtered

    tag_corrections = {
        side: {str(instance): value for instance, value in values.items()}
        for side, values in data.get("tag_corrections", {}).items()
    }
    if not candidates or len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Nonempty candidates with unique ids required")
    for candidate in candidates:
        layout(candidate["model"], candidate.get("level", "medium"))
    folds = data.get("pose_folds", 4)
    if not isinstance(folds, int) or folds < 2:
        raise ValueError("pose_folds must be at least two")

    result = dict(
        schema="ras/layered/1",
        accepted=False,
        deployed=False,
        complete=False,
        scope="partial numerical geometry with session selection",
        success=True,
        arms={},
        session_aliases=aliases,
        selection_policy=dict(
            split="whole-pose four-fold OOF",
            marker_max_ratio=1.05,
            objective="0.5*((OOF wrist corner RMS/baseline wrist RMS)^2+(OOF marker translation/baseline marker translation)^2)",
            baseline="M1 x=zeros on moving wrist rows and all arm markers",
            gate="each marker session translation_mm and rotation_deg <= 105% of same-session baseline; candidate converged",
            tie_break="tuple(value, id)",
            tag_corrections_in_selection=False,
            holdout_used_for_selection=False,
        ),
        input_sha256=hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest(),
        provenance=data.get("provenance", {}),
        partial_remaining=[],
    )

    _CTX.clear()
    all_jobs = []
    side_meta = {}
    max_nfev = data.get("max_nfev", 160)

    for side in sides:
        g = Geometry(data["baseline"], data["boards"], side)
        if enhanced:
            g.error_model = cfg
        wr = prepare_wrist([r for r in rows if r["role"] == side and r.get("moving", True)], g)
        if enhanced:
            for r in wr:
                r["session"] = r.get("camera_session", r["session"])
        mr = [r for r in marks if r["role"] == side]
        sessions = sorted({r["session"] for r in wr + mr})
        wrist_sessions = {r["session"] for r in wr}
        if len(wrist_sessions) < 2:
            raise ValueError(f"{side}: need at least two independent training wrist sessions")
        if any(not any(r.get("moving", True) for r in wr if r["session"] == s) for s in wrist_sessions):
            raise ValueError(f"{side}: every wrist session needs moving-pose validation support")
        groups = sorted(
            {r["case_group"] for r in wr + mr},
            key=lambda v: hashlib.sha256((selection_recipe()["fold_seed"] + v).encode()).hexdigest(),
        )
        nfold = min(folds, len(groups))
        if nfold < 2:
            raise ValueError("At least two independent pose groups required")
        group_folds = {v: i % nfold for i, v in enumerate(groups)}
        baseline = dict(model="M1", x=[0.0] * 6, gravity_center=[0.0] * 3)
        selection_wr = [r for r in wr if r.get("moving", True)]
        selection_baseline = score_geometry(g, selection_wr, mr, baseline)

        _CTX[side] = dict(
            g=g,
            wr=wr,
            mr=mr,
            baseline=baseline,
            candidates=candidates,
            group_folds=group_folds,
            max_nfev=max_nfev,
        )
        side_meta[side] = dict(
            sessions=sessions,
            nfold=nfold,
            group_folds=group_folds,
            selection_baseline=selection_baseline,
        )
        for c_idx in range(len(candidates)):
            for kind, values in (("sessions", sessions), ("folds", range(nfold))):
                for val in values:
                    all_jobs.append((side, c_idx, kind, val))

    print(f"[fast_layered_solve] preset={preset}, candidates={len(candidates)}, cv_jobs={len(all_jobs)}, workers={workers}", flush=True)

    # Execute all CV fits across forked workers in deterministic mapping
    reports_by_side = {
        side: {
            c_idx: dict(
                id=candidates[c_idx]["id"],
                candidate=candidates[c_idx],
                sessions={},
                folds={},
                eligible=True,
                failures=[],
            )
            for c_idx in range(len(candidates))
        }
        for side in sides
    }

    mp_ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        for side, c_idx, kind, val, fold, failure in pool.map(_run_cv_job, all_jobs):
            rep = reports_by_side[side][c_idx]
            rep[kind][val] = fold
            if failure is not None:
                rep["failures"].append(failure)

    # Assemble candidate reports and select winner per side identically to selection.py
    refit_tasks = []
    selected_winners = {}
    for side in sides:
        meta = side_meta[side]
        reports = []
        for c_idx in range(len(candidates)):
            rep = reports_by_side[side][c_idx]
            sessions_list = [rep["sessions"][v] for v in meta["sessions"]]
            folds_list = [rep["folds"][v] for v in range(meta["nfold"])]
            rep["sessions"] = sessions_list
            rep["folds"] = folds_list
            rep["session_rms_px"] = _rms(
                [f["candidate"]["wrist"]["corner_rms_px"] for f in sessions_list if "candidate" in f and f["candidate"]["wrist"]]
            )
            oof_wrist = [row for fold in folds_list for row in fold.get("candidate", {}).get("rows", [])]
            oof_markers = [row for fold in folds_list for row in fold.get("candidate", {}).get("marker_rows", [])]
            rep["selection_oof"] = aggregate(oof_wrist), aggregate(oof_markers)
            rep["selection_marker_rows"] = oof_markers
            rep["selection_converged"] = bool(folds_list) and all(
                fold.get("parameters", {}).get("optimizer", {}).get("success", False) for fold in folds_list
            )
            reports.append(rep)

        records = [
            dict(
                id=r["id"],
                oof=dict(wrist=r["selection_oof"][0], markers=r["selection_oof"][1]),
                marker_rows=r["selection_marker_rows"],
                converged=r["selection_converged"],
                selection_failures=[],
            )
            for r in reports
        ]
        winner_record, records = select_candidates(records, meta["selection_baseline"])
        by_id = {record["id"]: record for record in records}
        for rep in reports:
            rec = by_id[rep["id"]]
            rep.update(
                selection_v=rec["selection_v"],
                selection_session_checks=rec["selection_session_checks"],
                selection_failures=rec["selection_failures"],
                selection_eligible=rec["selection_eligible"],
                eligible=rec["selection_eligible"],
            )
        eligible = [r for r in reports if r["selection_eligible"]]
        arm = dict(candidates=reports, pose_group_folds=meta["group_folds"], selected=None, parameters=None)
        result["arms"][side] = arm
        if not eligible:
            result["success"] = False
            result["partial_remaining"].append(f"{side}: no eligible candidate; inspect retained folds/failures")
            continue
        winner = next(r for r in eligible if r["id"] == winner_record["id"])
        selected_winners[side] = winner["id"]
        ctx = _CTX[side]
        refit_tasks.append((side, winner["candidate"], ctx["wr"], ctx["mr"], hr, hm, max_nfev, ctx["g"], enhanced, tag_corrections.get(side, {})))

    if refit_tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(refit_tasks)), mp_context=mp_ctx) as pool:
            for side, p, training, holdout_sc in pool.map(_run_final_refit, refit_tasks):
                arm = result["arms"][side]
                arm.update(selected=selected_winners[side], parameters=p, training=training, holdout=holdout_sc)
                if not p["optimizer"]["success"] or not arm["training"]["positive_depth"]:
                    result["success"] = False
                    result["partial_remaining"].append(f"{side}: selected full-training refit failed")
                if not _CTX[side]["mr"]:
                    result["partial_remaining"].append(f"{side}: no independent marker observations; head-code nonregression untested")

    components = data.get("components", {})
    result["components"] = {}
    allowed = {"head": "head_pnp", "gripper": "gripper", "controller": "controller"}
    for name, mode in allowed.items():
        if name in components:
            task_c = dict(components[name])
            if task_c.get("mode", mode) != mode:
                raise ValueError(f"Component {name} must use mode {mode}")
            task_c["mode"] = mode
            result["components"][name] = solve_task(task_c)
            if result["components"][name].get("success") is False:
                result["success"] = False
                result["partial_remaining"].append(f"{name}: numerical fit failed")
        else:
            result["partial_remaining"].append(f"{name}: no raw component task supplied; not solved")
    result["partial_remaining"].extend([
        (
            "B-board MAP refinement is enabled; A/head and K/D remain fixed"
            if enhanced
            else "Joint head/board BA and intrinsic candidate CV are not orchestrated; supply independently registered boards and K/D"
        ),
        "Gripper selected-C rigid finger geometry and tag-installation fitting are not reproduced by monotone stroke mapping",
        "Numerical convergence does not establish physical qualification or reference reproduction",
    ])
    elapsed = time.perf_counter() - t0
    print(f"[fast_layered_solve] finished in {elapsed:.2f}s, selected={selected_winners}, success={result['success']}", flush=True)
    return json_value(result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--preset", choices=["full", "top4"], default="full")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    result = solve_layered_fast(data, workers=args.workers, preset=args.preset)
    payload = {
        "schema": "ras/calibration/1",
        "units": {"length": "m", "angle": "rad"},
        "accepted": False,
        "deployed": False,
        "source_sha256": _sha256_file(in_path),
        "mode": data["mode"],
        "solver_result": result,
        "cameras": {},
        "rigs": {},
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
