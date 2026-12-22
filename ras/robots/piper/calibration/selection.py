"""Layered offline calibration and audited whole-session model selection.

Only supplied training observations determine model choice. External holdout
is evaluated once after selection/refit. No production profiles are opened.
"""
from ras.core.compat import schema_id as _schema_id
import copy
import hashlib
import json
import numpy as np
from .geometry import (Geometry, MODELS, layout, prepare_wrist,
                               aggregate, fit_geometry, score_geometry)


def selection_recipe():
    from ras.robots.legacy_artifacts import LEGACY_SELECTION_FOLD_SEED
    return {'fold_seed': LEGACY_SELECTION_FOLD_SEED}


def default_candidates():
    # Original configured candidate sweep, identical for every arm.
    conditions = [(m, "medium", .003) for m in ("M1", "M2", "M3", "M4", "M5", "M5G", "M5B")]
    conditions += [(m, "strong", .003) for m in ("M5", "M5G", "M5B")]
    conditions += [("M5", "medium", .0003)]
    conditions += [(m, level, .0003) for m in ("M5G", "M5B", "M5GB") for level in ("medium", "strong")]
    return [dict(id=f"{model}_{level}_h{h:g}", model=model, level=level, headscale_m=h)
            for model, level, h in conditions]


def _canonical_rows(rows, aliases):
    out = []
    for original in rows:
        r = dict(original)
        for key in ("key", "role", "session", "case_group", "raw_q_rad"):
            if key not in r:
                raise ValueError(f"Missing observation field: {key}")
        if not all(isinstance(r[k], str) and r[k] for k in ("key", "role", "session", "case_group")):
            raise ValueError("Observation identities must be nonempty strings")
        seen = set()
        while r["session"] in aliases:
            if r["session"] in seen:
                raise ValueError("Cyclic session_aliases")
            seen.add(r["session"]); r["session"] = aliases[r["session"]]
        out.append(r)
    return out


def _rms(values):
    return None if not values else float(np.sqrt(np.mean(np.square(values))))


def select_candidates(records, baseline):
    """Apply the executable the frozen shortlist recipe rule to candidate OOF records.

    ``records`` contains one record per fitted candidate with ``oof`` scores,
    the OOF ``marker_rows``, and the historical final-fit ``converged`` flag.
    The baseline is scored on the same moving wrist rows and all marker rows.
    Tag-instance corrections are deliberately absent from both inputs: reference
    selected the optical chain before the later tag-installation calibration.
    """
    bw = (baseline or {}).get("wrist") or {}
    bm = (baseline or {}).get("markers") or {}
    bp = bw.get("corner_rms_px")
    bm_translation = bm.get("translation_mm")
    if not bp or not np.isfinite(bp):
        raise ValueError("reference selection requires a finite baseline wrist RMS")
    marker_sessions = sorted({row.get("session") for row in baseline.get("marker_rows", [])})
    selected = []
    for record in records:
        oof = record.get("oof") or {}
        ow = oof.get("wrist") or {}
        om = oof.get("markers") or {}
        failures = list(record.get("selection_failures", []))
        if not ow.get("corner_rms_px"):
            failures.append("missing OOF wrist score")
        if bm_translation and not om.get("translation_mm"):
            failures.append("missing OOF marker translation score")
        if bm_translation and not om.get("rotation_deg"):
            failures.append("missing OOF marker rotation score")
        by_session = {}
        for row in record.get("marker_rows", []):
            by_session.setdefault(row.get("session"), []).append(row)
        base_by_session = {}
        for row in baseline.get("marker_rows", []):
            base_by_session.setdefault(row.get("session"), []).append(row)
        session_checks = []
        for session in marker_sessions:
            candidate_score = aggregate(by_session.get(session, []))
            base_score = aggregate(base_by_session.get(session, []))
            if not candidate_score or not base_score:
                failures.append(f"session {session}: missing marker OOF rows")
                continue
            checks = {}
            for metric in ("translation_mm", "rotation_deg"):
                checks[metric] = bool(candidate_score.get(metric) is not None and
                                      base_score.get(metric) is not None and
                                      candidate_score[metric] <= 1.05 * base_score[metric])
                if not checks[metric]:
                    failures.append(f"session {session}: marker {metric} >105% baseline")
            session_checks.append(dict(session=session, candidate=candidate_score,
                                       baseline=base_score, checks=checks))
        # This is the exact scalar from the frozen shortlist recipe. Its tuple sort is
        # value then id; parameter count is intentionally not a tie breaker.
        if ow.get("corner_rms_px") and bm_translation and om.get("translation_mm"):
            value = .5 * ((ow["corner_rms_px"] / bp) ** 2 +
                          (om["translation_mm"] / bm_translation) ** 2)
        elif ow.get("corner_rms_px"):
            # Synthetic/no-marker tasks retain a useful wrist-only diagnostic;
            # real reference inputs always have the marker term and use the formula above.
            value = .5 * (ow["corner_rms_px"] / bp) ** 2
        else:
            value = float("inf")
        converged = bool(record.get("converged", False))
        if not converged:
            failures.append("candidate not converged")
        record["selection_v"] = float(value)
        record["selection_session_checks"] = session_checks
        record["selection_failures"] = failures
        record["selection_eligible"] = not failures
        if record["selection_eligible"]:
            selected.append(record)
    if not selected:
        return None, list(records)
    winner = min(selected, key=lambda record: (record["selection_v"], record["id"]))
    return winner, list(records)


def solve_layered(data, progress=None):
    """JSON task contract is documented in LAYERED.md beside this module."""
    from ras.align.robot.solve._numeric import json_value
    data = copy.deepcopy(data)
    from .error_options import options, active
    # Tasks serialized before this extension keep the exact original path.
    cfg = options(data['layered_error_model']) if 'layered_error_model' in data else options(False)
    enhanced = active(cfg)
    # reference the frozen shortlist recipe compares marker sessions by their recorded names;
    # in particular recorded acquisition groups stay separate. Callers may still
    # provide explicit aliases when their acquisition contract requires them.
    aliases = data.get("session_aliases", {})
    rows = _canonical_rows(data.get("wrist", []), aliases)
    marks = _canonical_rows(data.get("markers", []), aliases)
    holdout = data.get("holdout", {})
    hr = _canonical_rows(holdout.get("wrist", []), aliases)
    hm = _canonical_rows(holdout.get("markers", []), aliases)
    train_keys = [r["key"] for r in rows+marks]
    test_keys = [r["key"] for r in hr+hm]
    if len(set(train_keys)) != len(train_keys) or len(set(test_keys)) != len(test_keys):
        raise ValueError("Duplicate observation keys")
    if set(train_keys) & set(test_keys):
        raise ValueError("Train/holdout observation overlap")
    if {r["session"] for r in rows+marks} & {r["session"] for r in hr+hm}:
        raise ValueError("Train/holdout session overlap (after aliases)")
    if {(r["role"], r["case_group"]) for r in rows+marks} & {(r["role"], r["case_group"]) for r in hr+hm}:
        raise ValueError("Train/holdout pose-group overlap")
    sides = sorted(data["baseline"]["arms"])
    if not sides or any(r["role"] not in sides for r in rows+marks+hr+hm):
        raise ValueError("Observation role must have baseline arm geometry")
    candidates = data.get("candidates", default_candidates())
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
    # Selection rule is fixed in code. Diagnostics expose every failed gate.
    # This is the reference shortlist rule; tag corrections are applied only after
    # the optical candidate has been selected.
    result = dict(schema='ras/layered/1', accepted=False, deployed=False,
                  complete=False, scope="partial numerical geometry with session selection",
                  success=True, arms={}, session_aliases=aliases,
                  selection_policy=dict(split="whole-pose four-fold OOF",
                  marker_max_ratio=1.05,
                  objective="0.5*((OOF wrist corner RMS/baseline wrist RMS)^2+(OOF marker translation/baseline marker translation)^2)",
                  baseline="M1 x=zeros on moving wrist rows and all arm markers",
                  gate="each marker session translation_mm and rotation_deg <= 105% of same-session baseline; candidate converged",
                  tie_break="tuple(value, id)",
                  tag_corrections_in_selection=False,
                  holdout_used_for_selection=False),
                  input_sha256=hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                                        separators=(",", ":")).encode()).hexdigest(),
                  provenance=data.get("provenance", {}), partial_remaining=[])
    for side in sides:
        g = Geometry(data["baseline"], data["boards"], side)
        if enhanced:
            g.error_model = cfg
        # the frozen shortlist recipe constructs its complete candidate fits from moving
        # wrist rows. Stationary records remain in the raw audit but must not
        # enter either the candidate fit or the OOF selection score.
        wr = prepare_wrist([r for r in rows
                            if r["role"] == side and r.get("moving", True)], g)
        if enhanced:
            # Installation sessions are independent of physical B-board rounds.
            for r in wr:
                r['session'] = r.get('camera_session', r['session'])
        mr = [r for r in marks if r["role"] == side]
        sessions = sorted({r["session"] for r in wr+mr})
        wrist_sessions = {r["session"] for r in wr}
        if len(wrist_sessions) < 2:
            raise ValueError(f"{side}: need at least two independent training wrist sessions; external raw records is holdout only")
        if any(not any(r.get("moving", True) for r in wr if r["session"] == s) for s in wrist_sessions):
            raise ValueError(f"{side}: every wrist session needs moving-pose validation support")
        groups = sorted({r["case_group"] for r in wr+mr},
                        key=lambda v: hashlib.sha256((selection_recipe()["fold_seed"]+v).encode()).hexdigest())
        nfold = min(folds, len(groups))
        if nfold < 2:
            raise ValueError("At least two independent pose groups required")
        group_folds = {v: i % nfold for i, v in enumerate(groups)}
        baseline = dict(model="M1", x=[0.]*6, gravity_center=[0.]*3)
        selection_wr = [r for r in wr if r.get("moving", True)]
        # reference selection uses factory optical scoring, before tag installation.
        selection_baseline = score_geometry(g, selection_wr, mr, baseline)
        reports = []
        for candidate in candidates:
            report = dict(id=candidate["id"], candidate=candidate, sessions=[], folds=[], eligible=True,
                          failures=[])
            for kind, values in (("sessions", sessions), ("folds", range(nfold))):
                for value in values:
                    is_val = (lambda r: r["session"] == value) if kind == "sessions" else (
                        lambda r: group_folds[r["case_group"]] == value)
                    tr, tm = [r for r in wr if not is_val(r)], [r for r in mr if not is_val(r)]
                    va = [r for r in wr if is_val(r) and r.get("moving", True)]
                    vm = [r for r in mr if is_val(r)]
                    fold = dict(split=value, training_wrist_keys=[r["key"] for r in tr],
                                training_marker_keys=[r["key"] for r in tm],
                                validation_wrist_keys=[r["key"] for r in va],
                                validation_marker_keys=[r["key"] for r in vm])
                    try:
                        # Candidate selection is deliberately uncorrected. The
                        # selected candidate is refit with tag corrections below.
                        corrections = {}
                        p = fit_geometry(g, tr, tm, candidate, max_nfev=data.get("max_nfev", 160),
                                         tag_corrections=corrections)
                        score = score_geometry(g, va, vm, p, tag_corrections=corrections)
                        bs = score_geometry(g, va, vm, baseline, tag_corrections=corrections)
                        fold.update(parameters=p, candidate=score, baseline=bs)
                        if not p["optimizer"]["success"] or not score["positive_depth"]:
                            report["failures"].append(f"{kind}/{value}: nonconvergence or negative depth")
                        if score["markers"]:
                            for metric in ("translation_mm", "rotation_deg"):
                                if score["markers"][metric] > 1.05*bs["markers"][metric] + 1e-9:
                                    report["failures"].append(f"{kind}/{value}: marker {metric} >105% baseline")
                    except (ValueError, np.linalg.LinAlgError) as error:
                        fold["error"] = str(error)
                        report["failures"].append(f"{kind}/{value}: {error}")
                    report[kind].append(fold)
                    if progress is not None:
                        progress(dict(side=side, candidate=candidate["id"], kind=kind, fold=fold))
            report["session_rms_px"] = _rms([f["candidate"]["wrist"]["corner_rms_px"]
                for f in report["sessions"] if "candidate" in f and f["candidate"]["wrist"]])
            oof_wrist = [row for fold in report["folds"]
                         for row in fold.get("candidate", {}).get("rows", [])]
            oof_markers = [row for fold in report["folds"]
                           for row in fold.get("candidate", {}).get("marker_rows", [])]
            report["selection_oof"] = aggregate(oof_wrist), aggregate(oof_markers)
            report["selection_marker_rows"] = oof_markers
            report["selection_converged"] = bool(report["folds"]) and all(
                fold.get("parameters", {}).get("optimizer", {}).get("success", False)
                for fold in report["folds"])
            reports.append(report)
        records = [dict(id=report["id"], oof=dict(wrist=report["selection_oof"][0],
                                                   markers=report["selection_oof"][1]),
                         marker_rows=report["selection_marker_rows"],
                         converged=report["selection_converged"],
                         selection_failures=[])
                   for report in reports]
        winner_record, records = select_candidates(records, selection_baseline)
        by_id = {record["id"]: record for record in records}
        for report in reports:
            record = by_id[report["id"]]
            report.update(selection_v=record["selection_v"],
                          selection_session_checks=record["selection_session_checks"],
                          selection_failures=record["selection_failures"],
                          selection_eligible=record["selection_eligible"],
                          eligible=record["selection_eligible"])
        eligible = [r for r in reports if r["selection_eligible"]]
        arm = dict(candidates=reports, pose_group_folds=group_folds, selected=None, parameters=None)
        result["arms"][side] = arm
        if not eligible:
            result["success"] = False
            result["partial_remaining"].append(f"{side}: no eligible candidate; inspect retained folds/failures")
            continue
        winner = next(r for r in eligible if r["id"] == winner_record["id"])
        corrections = tag_corrections.get(side, {})
        p = fit_geometry(g, wr, mr, winner["candidate"], max_nfev=data.get("max_nfev", 160),
                         tag_corrections=corrections)
        arm.update(selected=winner["id"], parameters=p,
                   training=score_geometry(g, wr, mr, p, tag_corrections=corrections))
        arm["holdout"] = score_geometry(g, prepare_wrist([r for r in hr if r["role"] == side], g),
                                            [r for r in hm if r["role"] == side], p,
                                            tag_corrections=corrections)
        if enhanced:
            from .measurement import uncertainty
            held = prepare_wrist([r for r in hr if r['role'] == side], g)
            arm['holdout']['prediction_uncertainty'] = uncertainty(g, held, p) if held else []
        if not p["optimizer"]["success"] or not arm["training"]["positive_depth"]:
            result["success"] = False
            result["partial_remaining"].append(f"{side}: selected full-training refit failed")
        if not mr:
            result["partial_remaining"].append(f"{side}: no independent marker observations; head-code nonregression untested")
    # Optional upstream head PnP and downstream components are actual native
    # numerical solves. They do not silently substitute frozen coefficients.
    components = data.get("components", {})
    result["components"] = {}
    allowed = {"head": "head_pnp", "gripper": "gripper", "controller": "controller"}
    from ras.align.robot.solve import solve_task
    for name, mode in allowed.items():
        if name in components:
            task = dict(components[name])
            if task.get("mode", mode) != mode:
                raise ValueError(f"Component {name} must use mode {mode}")
            task["mode"] = mode
            result["components"][name] = solve_task(task)
            if result["components"][name].get("success") is False:
                result["success"] = False
                result["partial_remaining"].append(f"{name}: numerical fit failed")
        else:
            result["partial_remaining"].append(f"{name}: no raw component task supplied; not solved")
    result["partial_remaining"].extend([
        ("B-board MAP refinement is enabled; A/head and K/D remain fixed" if enhanced else
         "Joint head/board BA and intrinsic candidate CV are not orchestrated; supply independently registered boards and K/D"),
        "Gripper selected-C rigid finger geometry and tag-installation fitting are not reproduced by monotone stroke mapping",
        "Numerical convergence does not establish physical qualification or reference reproduction"])
    return json_value(result)
