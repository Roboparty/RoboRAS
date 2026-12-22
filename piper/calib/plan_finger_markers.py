"""Offline planner for dedicated head-facing fingertip-marker calibration poses (zero hardware motion)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
from scipy.optimize import least_squares

from ras.align.robot.capture.autoplan import (
    ARMS,
    AutoPlanConfig,
    ChainModel,
    SphereClearance,
    VisibilityModel,
    joint_bounds,
)
from ras.align.robot.capture.planning import PlanningGates
from ras.robots.spec import load_spec


def seg_point_dist(a: np.ndarray, b: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return np.linalg.norm(pts - a, axis=-1)
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=-1)


def solve_marker_ik(
    model: ChainModel,
    base: np.ndarray,
    p_local: np.ndarray,
    n_local: np.ndarray,
    target_p: np.ndarray,
    target_n: np.ndarray,
    q_init: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
):
    def res(q):
        F = base @ model.frames(q)[0, -1]
        p_w = F[:3, :3] @ p_local + F[:3, 3]
        n_w = F[:3, :3] @ n_local
        return np.r_[(p_w - target_p) / 0.01, (n_w - target_n) / 0.1]

    sol = least_squares(res, np.clip(q_init, lo, hi), bounds=(lo, hi), max_nfev=45, ftol=1e-4, xtol=1e-4)
    return sol.x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("."), help="Calibration working directory")
    ap.add_argument("--workcell", type=Path, default=None)
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--head-cal", type=Path, default=None)
    ap.add_argument("--arm-cal", type=Path, default=None)
    ap.add_argument("--head-image", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    G = args.work_dir.resolve()
    out_dir = (args.out_dir or G).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    w = json.loads((args.workcell or G / "workcell.json").read_text())
    p_orig = json.loads((args.plan or G / "plan.json").read_text())
    h_cal = json.loads((args.head_cal or G / "solve/head.json").read_text())
    c_cal = json.loads((args.arm_cal or G / "solve/calibration.json").read_text())
    spec = load_spec()

    cfg = AutoPlanConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in p_orig["config"].items()})
    gates = PlanningGates(**p_orig["gates"])

    T_wh = np.array(h_cal["solver_result"]["T_world_camera"], float)
    T_hw = np.linalg.inv(T_wh)
    head_pos = T_wh[:3, 3]
    head_K = np.array(w["cameras"]["head"]["K"], float)
    head_fx = float(head_K[0, 0])

    vis_tmp = VisibilityModel(w["cameras"]["left"], w["boards"], w.get("targets"), cfg)
    bb = vis_tmp.boards[1]
    ext = np.vstack([bb["world"].min(0), bb["world"].max(0)])
    obstacles = list(w["obstacles"]) + [
        dict(
            name="board_B_support",
            lower_m=(ext[0] - 0.03).tolist(),
            upper_m=[float(ext[1, 0]) + 0.03, float(ext[1, 1]) + 0.03, 0.0],
        )
    ]

    arm_data = {}
    home_sph = {}
    for arm in ARMS:
        m = ChainModel(spec.chain(arm))
        arm_par = c_cal["solver_result"]["arms"][arm]["parameters"]
        base = np.array(arm_par["T_world_base"], float)
        mount = np.array(arm_par["T_link_camera"], float)
        jz = np.array(arm_par.get("joint_zero_delta_rad", np.zeros(6)), float)
        lo_raw, hi_raw = joint_bounds(spec, arm, w["arms"][arm].get("joint_limits_rad"))
        lo, hi = lo_raw + 0.10, hi_raw - 0.10
        pr = SphereClearance(m, base, mount, w["table"], [], cfg, gates)
        home_sph[arm] = (pr.world_spheres(np.zeros(m.n))[0], pr.radii)
        arm_data[arm] = dict(model=m, base=base, mount=mount, jz=jz, lo=lo, hi=hi, lo_raw=lo_raw, hi_raw=hi_raw)

    marker_local = {
        "left": (np.array([0.0, -0.0615, 0.108]), np.array([0.0, -1.0, 0.0])),
        "right": (np.array([0.0, 0.0615, 0.108]), np.array([0.0, 1.0, 0.0])),
    }

    rng = np.random.default_rng(20261211)
    cos_inc_max = math.cos(math.radians(25.0))
    marker_size_m = 0.015

    selected_by_arm = {}
    pilot_by_arm = {}
    stats = {}

    for arm in ARMS:
        other = "right" if arm == "left" else "left"
        d = arm_data[arm]
        m, base, mount, jz, lo, hi = d["model"], d["base"], d["mount"], d["jz"], d["lo"], d["hi"]
        lo_raw, hi_raw = d["lo_raw"], d["hi_raw"]
        p_loc, n_loc = marker_local[arm]
        cl = SphereClearance(
            m, base, mount, w["table"], obstacles, cfg, gates,
            home=np.zeros(m.n), other=home_sph[other], bounds=(lo - 0.02, hi + 0.02)
        )

        # Start from 8000 random samples, keep collision-free ones to seed IK, plus 450 direct IK targets high above table
        q_rand = rng.uniform(lo, hi, size=(8000, 6))
        clear_seeds = q_rand[cl.margins(q_rand) > 0]
        if len(clear_seeds) < 20:
            clear_seeds = q_rand[:100]

        x_range = (-0.28, 0.35) if arm == "left" else (0.05, 0.65)
        ik_qs = []
        for i in range(450):
            # Target 3D point in head camera frame high enough above table (z_world in [-0.42, -0.18])
            u_t = rng.uniform(240, 1680)
            v_t = rng.uniform(160, 820)
            dist_t = rng.uniform(0.26, 0.54)
            ray_h = np.array([(u_t - head_K[0, 2]) / head_K[0, 0], (v_t - head_K[1, 2]) / head_K[1, 1], 1.0])
            ray_h = ray_h / np.linalg.norm(ray_h)
            p_w_t = T_wh[:3, :3] @ (ray_h * dist_t) + T_wh[:3, 3]
            if not (x_range[0] <= p_w_t[0] <= x_range[1] and 0.04 <= p_w_t[1] <= 0.56 and -0.44 <= p_w_t[2] <= -0.17):
                continue
            to_head = head_pos - p_w_t
            to_head /= np.linalg.norm(to_head)
            n_w_t = to_head + rng.normal(0.0, 0.14, size=3)
            n_w_t /= np.linalg.norm(n_w_t)
            q_seed = clear_seeds[rng.integers(0, len(clear_seeds))]
            q_sol = solve_marker_ik(m, base, p_loc, n_loc, p_w_t, n_w_t, q_seed, lo, hi)
            ik_qs.append(q_sol)

        ik_arr = np.array(ik_qs) if ik_qs else np.empty((0, 6))
        roll_qs = []
        for q0 in ik_arr[:200]:
            for dj6 in (-1.0, -0.5, 0.5, 1.0):
                q1 = q0.copy()
                q1[5] = np.clip(q1[5] + dj6, lo[5], hi[5])
                roll_qs.append(q1)

        qs_all = np.vstack([q_rand] + ([ik_arr] if len(ik_arr) else []) + ([np.array(roll_qs)] if roll_qs else []))
        funnel = {"sampled": int(len(qs_all))}

        frames = m.frames(qs_all)
        F6 = base @ frames[:, -1]
        p_w = np.einsum("nij,j->ni", F6[:, :3, :3], p_loc) + F6[:, :3, 3]
        n_w = np.einsum("nij,j->ni", F6[:, :3, :3], n_loc)

        p_h = np.einsum("ij,nj->ni", T_hw[:3, :3], p_w) + T_hw[:3, 3]
        d_cam = np.linalg.norm(p_h, axis=1)
        z_ok = p_h[:, 2] > 0.20
        u = head_K[0, 0] * (p_h[:, 0] / np.maximum(p_h[:, 2], 1e-6)) + head_K[0, 2]
        v = head_K[1, 1] * (p_h[:, 1] / np.maximum(p_h[:, 2], 1e-6)) + head_K[1, 2]

        dist_ok = (d_cam >= 0.26) & (d_cam <= 0.58)
        fov_ok = z_ok & (u >= 180.0) & (u <= 1740.0) & (v >= 160.0) & (v <= 880.0)
        to_head_vec = (head_pos[None, :] - p_w) / np.maximum(d_cam[:, None], 1e-6)
        cos_inc = np.sum(n_w * to_head_vec, axis=1)
        inc_ok = cos_inc >= cos_inc_max

        mask = dist_ok & fov_ok & inc_ok
        funnel["dist_fov_ok"] = int(np.sum(dist_ok & fov_ok))
        funnel["incidence_ok"] = int(np.sum(mask))

        idx_vis = np.flatnonzero(mask)
        # Filter occlusion first
        keep_occ = []
        for idx_i in idx_vis:
            q_row = qs_all[idx_i]
            fs = base @ m.frames(q_row)[0]
            cam_w = (fs[-1] @ mount)[:3, 3]
            occ_pts = np.vstack([fs[3, :3, 3], fs[4, :3, 3], fs[5, :3, 3], cam_w])
            pw_i = p_w[idx_i]
            seg_start = pw_i + 0.07 * (head_pos - pw_i) / np.linalg.norm(head_pos - pw_i)
            if float(seg_point_dist(seg_start, head_pos, occ_pts).min()) >= 0.055:
                keep_occ.append(idx_i)
        idx_occ = np.array(keep_occ, dtype=int)
        funnel["no_self_occlusion"] = int(len(idx_occ))

        # Vectorized clearance filter via cl.margins on both nominal q and q+jz, plus other_arm >= 0.12 m
        clear_idx = []
        cand_info = {}
        if len(idx_occ):
            qs_occ = qs_all[idx_occ]
            m1 = cl.margins(qs_occ)
            m2 = cl.margins(np.clip(qs_occ + jz[None, :], lo_raw, hi_raw))
            for pos_idx, j in enumerate(idx_occ):
                if m1[pos_idx] <= 0.0 or m2[pos_idx] <= 0.0:
                    continue
                q_row = qs_all[j]
                dists = {}
                for name, group, val in cl._distances(np.atleast_2d(q_row)):
                    if name == "table" and group <= 2:
                        continue  # link2 base height is physically ~6.1cm and checked via cl.margins relaxed gate
                    key = name if not name.startswith("self:") else "self"
                    dists[key] = min(dists.get(key, np.inf), float(val[0]))
                if dists.get("other_arm", 99) < 0.12 or dists.get("table", 99) < 0.08:
                    continue
                clear_idx.append(int(j))
                inc_deg = float(math.degrees(math.acos(np.clip(cos_inc[j], -1.0, 1.0))))
                side_px = float((head_fx * marker_size_m / p_h[j, 2]) * cos_inc[j])
                F6_j = F6[j]
                x_w = F6_j[:3, :3] @ np.array([1.0, 0.0, 0.0])
                x_h = T_hw[:3, :3] @ x_w
                roll_deg = float(math.degrees(math.atan2(x_h[1], x_h[0])))
                cand_info[int(j)] = dict(
                    q_rad=q_row.tolist(),
                    p_world=p_w[j].tolist(),
                    u=float(u[j]),
                    v=float(v[j]),
                    dist_m=float(d_cam[j]),
                    incidence_deg=inc_deg,
                    pred_min_side_px=side_px,
                    head_roll_deg=roll_deg,
                    min_raw=dists,
                )

        funnel["strict_clear"] = int(len(clear_idx))
        print(f"{arm} funnel:", funnel)
        if len(clear_idx) < 24:
            raise RuntimeError(f"{arm}: only {len(clear_idx)} valid poses (< 24)")

        def seg_ok(qa, qb):
            n_step = max(2, int(np.ceil(np.max(np.abs(qb - qa)) / 0.01)) + 1)
            qs_seg = np.array([(1 - t) * qa + t * qb for t in np.linspace(0, 1, n_step)])
            for q_chk_arr in (qs_seg, np.clip(qs_seg + jz[None, :], lo_raw, hi_raw)):
                if float(cl.margins(q_chk_arr).min()) <= 0.0:
                    return False
                for name, group, val in cl._distances(q_chk_arr):
                    if name == "other_arm" and float(val.min()) < 0.11:
                        return False
            return True

        pool = [k for k in clear_idx if seg_ok(np.zeros(6), np.array(cand_info[k]["q_rad"]))]
        funnel["home_seg_ok"] = len(pool)
        print(f"  {arm} home_seg_ok: {len(pool)}")
        if len(pool) < 24:
            raise RuntimeError(f"{arm}: only {len(pool)} home-reachable poses (< 24)")

        def feat(idx_k):
            info = cand_info[idx_k]
            pw = info["p_world"]
            rr = math.radians(info["head_roll_deg"])
            qr = info["q_rad"]
            return np.array([pw[0] / 0.12, pw[1] / 0.12, pw[2] / 0.08, 0.8 * math.sin(rr), 0.8 * math.cos(rr), qr[3], qr[4], qr[5]])

        feats = {k: feat(k) for k in pool}
        def pilot_score(k):
            info = cand_info[k]
            return info["incidence_deg"] + 25.0 * abs(info["dist_m"] - 0.42) + 0.015 * math.hypot(info["u"] - 960.0, info["v"] - 480.0)

        first = min(pool, key=pilot_score)
        chosen = [first]
        while len(chosen) < 24:
            best_k, best_d = None, -1.0
            for k in pool:
                if k in chosen:
                    continue
                qk = np.array(cand_info[k]["q_rad"])
                if any(float(np.linalg.norm(qk - np.array(cand_info[c]["q_rad"]))) < 0.25 for c in chosen):
                    continue
                md = min(float(np.linalg.norm(feats[k] - feats[c])) for c in chosen)
                if md > best_d:
                    best_d = md
                    best_k = k
            if best_k is None:
                raise RuntimeError(f"{arm}: could not select 24 poses with >= 0.25 rad separation (got {len(chosen)})")
            chosen.append(best_k)

        holdout_idx_set = {chosen[3], chosen[7], chosen[11], chosen[15], chosen[19], chosen[23]}

        # Order into collision-free tour; if a direct hop cur->k clips an obstacle, fall back to a greedy-connected pose or route cleanly
        remaining = list(chosen)
        cur = np.zeros(6)
        ordered = []
        while remaining:
            remaining.sort(key=lambda k: float(np.max(np.abs(np.array(cand_info[k]["q_rad"]) - cur))))
            picked = next((k for k in remaining if seg_ok(cur, np.array(cand_info[k]["q_rad"]))), None)
            if picked is None:
                # Replace blocked remaining pose with another diverse home-reachable pose from pool that links safely from cur
                used = set(ordered) | set(remaining)
                cand_repl = [k for k in pool if k not in used and not any(float(np.linalg.norm(np.array(cand_info[k]["q_rad"]) - np.array(cand_info[c]["q_rad"]))) < 0.25 for c in used)]
                cand_repl.sort(key=lambda k: -min(float(np.linalg.norm(feats[k] - feats[c])) for c in ordered))
                repl = next((k for k in cand_repl if seg_ok(cur, np.array(cand_info[k]["q_rad"]))), None)
                if repl is None:
                    raise RuntimeError(f"{arm}: segment clearance failed on remaining {len(remaining)} poses!")
                drop_k = remaining.pop(0)
                if drop_k in holdout_idx_set:
                    holdout_idx_set.remove(drop_k)
                    holdout_idx_set.add(repl)
                picked = repl
            else:
                remaining.remove(picked)
            ordered.append(picked)
            cur = np.array(cand_info[picked]["q_rad"])

        assert seg_ok(cur, np.zeros(6)), f"{arm}: return segment margin failed!"

        tour = [np.zeros(6)] + [np.array(cand_info[k]["q_rad"]) for k in ordered] + [np.zeros(6)]
        tour_mind = {}
        all_sph = []
        for a, b in zip(tour[:-1], tour[1:]):
            n_s = max(2, int(np.ceil(np.max(np.abs(b - a)) / 0.01)) + 1)
            qs_s = np.array([(1 - t) * a + t * b for t in np.linspace(0, 1, n_s)])
            all_sph.append(cl.world_spheres(qs_s).reshape(-1, 3))
            for name, group, val in cl._distances(qs_s):
                if name == "table" and group <= 2:
                    continue
                key = name if not name.startswith("self:") else "self"
                tour_mind[key] = min(tour_mind.get(key, np.inf), float(val.min()))

        rows_out = []
        for idx_ord, k in enumerate(ordered):
            info = cand_info[k]
            cid = f"{arm}_fmark_{idx_ord:02d}"
            rows_out.append(
                dict(
                    id=cid,
                    pose_id=cid,
                    side=arm,
                    split="holdout" if k in holdout_idx_set else "train",
                    is_pilot=(k == first),
                    q_rad=info["q_rad"],
                    pred_u_px=round(info["u"], 2),
                    pred_v_px=round(info["v"], 2),
                    pred_dist_m=round(info["dist_m"], 4),
                    pred_incidence_deg=round(info["incidence_deg"], 2),
                    pred_min_side_px=round(info["pred_min_side_px"], 2),
                    pred_head_roll_deg=round(info["head_roll_deg"], 1),
                    p_world_m=[round(x, 4) for x in info["p_world"]],
                )
            )
        selected_by_arm[arm] = rows_out
        pilot_row = next(r for r in rows_out if r["is_pilot"])
        pilot_by_arm[arm] = pilot_row
        stats[arm] = dict(
            funnel=funnel,
            count=len(rows_out),
            train=sum(1 for r in rows_out if r["split"] == "train"),
            holdout=sum(1 for r in rows_out if r["split"] == "holdout"),
            min_raw_tour_m={k: round(v, 3) for k, v in tour_mind.items()},
            dist_range_m=[min(r["pred_dist_m"] for r in rows_out), max(r["pred_dist_m"] for r in rows_out)],
            inc_range_deg=[min(r["pred_incidence_deg"] for r in rows_out), max(r["pred_incidence_deg"] for r in rows_out)],
            side_px_range=[min(r["pred_min_side_px"] for r in rows_out), max(r["pred_min_side_px"] for r in rows_out)],
            roll_range_deg=[min(r["pred_head_roll_deg"] for r in rows_out), max(r["pred_head_roll_deg"] for r in rows_out)],
            all_spheres=np.concatenate(all_sph),
        )

    accepted = selected_by_arm["left"] + selected_by_arm["right"]
    plan_doc = dict(
        schema="ras/auto-plan/1",
        mode="offline",
        plan_mode="finger_marker_batch",
        status="planned",
        robot="piper",
        hardware=w["hardware"],
        boards=w["boards"],
        T_world_head=T_wh.tolist(),
        marker_spec=dict(dictionary="DICT_4X4_50", id=1, black_size_m=0.015),
        accepted=accepted,
        stats={k: {kk: vv for kk, vv in v.items() if kk != "all_spheres"} for k, v in stats.items()},
    )
    (out_dir / "marker_plan.json").write_text(json.dumps(plan_doc, indent=2))
    pilot_doc = dict(plan_doc, plan_mode="finger_marker_pilot", accepted=[pilot_by_arm["left"], pilot_by_arm["right"]])
    (out_dir / "marker_pilot_plan.json").write_text(json.dumps(pilot_doc, indent=2))
    (out_dir / "marker_plan_stats.json").write_text(json.dumps(plan_doc["stats"], indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle, Polygon
    except ImportError:
        plt = None

    if plt is None:
        print("Note: skipping marker_plan_review.png (install optional viz extra: pip install -e '.[viz]')")
    else:
        fig = plt.figure(figsize=(20, 7))
        ax0 = fig.add_subplot(1, 3, 1)
        ax1 = fig.add_subplot(1, 3, 2)
        ax2 = fig.add_subplot(1, 3, 3)

        for arm, col in (("left", "tab:blue"), ("right", "tab:red")):
            allc = stats[arm]["all_spheres"]
            pts = np.array([r["p_world_m"] for r in selected_by_arm[arm]])
            base_xyz = arm_data[arm]["base"][:3, 3]
            for ax, (i, j, title) in ((ax0, (0, 1, "Top view: x vs y (m)")), (ax1, (0, 2, "Front view: x vs height (m)"))):
                sgn = -1.0 if j == 2 else 1.0
                ax.scatter(allc[::10, i], sgn * allc[::10, j], s=2, c=col, alpha=0.05)
                ax.scatter(pts[:, i], sgn * pts[:, j], s=32, c=col, edgecolors="k", linewidths=0.5, label=f"{arm} marker (24)")
                pp = np.array(pilot_by_arm[arm]["p_world_m"])
                ax.scatter([pp[i]], [sgn * pp[j]], s=180, marker="*", c="yellow", edgecolors="k", linewidths=0.9, zorder=5, label=f"{arm} pilot")
                ax.plot(base_xyz[i], sgn * base_xyz[j], "s", c=col, ms=9)
                ax.set_title(title)

        for ax, j in ((ax0, 1), (ax1, 2)):
            for o in obstacles:
                lo_o, hi_o = np.array(o["lower_m"]), np.array(o["upper_m"])
                if j == 1:
                    ax.add_patch(Rectangle((max(lo_o[0], -0.75), lo_o[1]), hi_o[0] - max(lo_o[0], -0.75), hi_o[1] - lo_o[1], fc="gray", alpha=0.4))
                    ax.text(max(lo_o[0], -0.75), hi_o[1] + 0.01, o["name"], fontsize=8)
                else:
                    ax.add_patch(Rectangle((max(lo_o[0], -0.75), -hi_o[2]), hi_o[0] - max(lo_o[0], -0.75), hi_o[2] - lo_o[2], fc="gray", alpha=0.4))
            for name, b in zip(("A", "B"), vis_tmp.boards):
                hull = cv2.convexHull(b["world"][:, [0, j]].astype(np.float32)).reshape(-1, 2)
                hull[:, 1] *= (-1 if j == 2 else 1)
                ax.add_patch(Polygon(hull, fc="k", alpha=0.6))
                ax.text(*hull.mean(0), name, color="w", ha="center")
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.set_xlim(-0.75, 0.95)
        ax0.invert_yaxis()
        ax0.legend(loc="lower center", fontsize=8, ncol=2)
        ax1.axhline(0, c="k", lw=1)

        head_img_p = args.head_image or (G / "workcell.frames/frame_00/head.png")
        head_bgr = cv2.imread(str(head_img_p)) if head_img_p.is_file() else None
        if head_bgr is not None:
            ax2.imshow(cv2.cvtColor(head_bgr, cv2.COLOR_BGR2RGB))
        for arm, col, label in (("left", "deepskyblue", "left (24)"), ("right", "tomato", "right (24)")):
            rows = selected_by_arm[arm]
            us = [r["pred_u_px"] for r in rows]
            vs = [r["pred_v_px"] for r in rows]
            ax2.scatter(us, vs, s=55, c=col, edgecolors="k", linewidths=0.7, label=label)
            pr = pilot_by_arm[arm]
            ax2.scatter([pr["pred_u_px"]], [pr["pred_v_px"]], s=240, marker="*", c="yellow", edgecolors="k", linewidths=1.0, zorder=6, label=f"{arm} pilot")
            for r in rows:
                ax2.text(r["pred_u_px"] + 10, r["pred_v_px"] - 6, r["id"].split("_")[-1], color="white", fontsize=7,
                         bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.45, lw=0))
        ax2.set_xlim(0, 1920)
        ax2.set_ylim(1080, 0)
        ax2.set_title("Head camera FOV overlay (24 left + 24 right, stars = pilot)")
        ax2.legend(loc="lower center", fontsize=8, ncol=2)

        fig.suptitle("2026-12-11 Fingertip-Marker Plan: 48 Head-Facing Poses (link3-6>=8cm, inc<=25deg, 3D+roll diverse)")
        fig.tight_layout()
        fig.savefig(out_dir / "marker_plan_review.png", dpi=120)
    print("\nSTATS:")
    print(json.dumps(plan_doc["stats"], indent=2))
    print("PILOT POSES:")
    print(json.dumps(pilot_by_arm, indent=2))


if __name__ == "__main__":
    main()
