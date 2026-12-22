#!/usr/bin/env python3
"""Collision-checked joint-space L-inf TSP tour optimizer for RoboRAS plan.json.

Keeps ALL accepted poses intact (zero pruning; preserves id, pose_id, split, q_rad)
and reorders each arm into a minimum joint-travel tour starting & ending at Home,
verifying every segment against RoboRAS SphereClearance.
"""
import argparse
import copy
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from ras.align.robot.capture.autoplan import (
    ARMS,
    AutoPlanConfig,
    ChainModel,
    SphereClearance,
    VisibilityModel,
    _transform,
    joint_bounds,
)
from ras.align.robot.capture.planning import PlanningGates, check_path
from ras.align.robot.io import read, write
from ras.robots.spec import load_spec


def _build_arm_clearance(workcell, spec, plan, arm, home_spheres):
    config = AutoPlanConfig(**plan['config'])
    gates = PlanningGates(**plan['gates'])
    entry = workcell['arms'][arm]
    camera = workcell['cameras'][arm]
    base = _transform(entry['T_world_base'])
    mount = _transform(entry['T_link_camera'])
    chain = spec.chain(arm)
    model = ChainModel(chain)
    home = np.asarray(spec.arms[arm].home_rad or np.zeros(model.n), float)
    bounds = joint_bounds(spec, arm, entry.get('joint_limits_rad'))
    visibility = VisibilityModel(camera, workcell['boards'], workcell.get('targets'), config)
    obstacles = list(workcell.get('obstacles', []))
    board_b = visibility.boards[1]
    extent = np.vstack([board_b['world'].min(axis=0), board_b['world'].max(axis=0)])
    obstacles.append(
        dict(
            name='board_B_support',
            lower_m=(extent[0] - 0.03).tolist(),
            upper_m=[float(extent[1, 0]) + 0.03, float(extent[1, 1]) + 0.03, 0.0],
        )
    )
    other_arm = 'right' if arm == 'left' else 'left'
    clearance = SphereClearance(
        model,
        base,
        mount,
        workcell['table'],
        obstacles,
        config,
        gates,
        home=home,
        other=home_spheres[other_arm],
        bounds=bounds,
    )
    return clearance, home


def _tour_metrics(order_idx, dist_mat, dist_home):
    if not order_idx:
        return 0.0, 0.0
    steps = [dist_home[order_idx[0]]]
    for i in range(len(order_idx) - 1):
        steps.append(dist_mat[order_idx[i], order_idx[i + 1]])
    steps.append(dist_home[order_idx[-1]])
    return float(sum(steps)), float(max(steps))


def optimize_arm_tour(rows, clearance, home, step_rad=0.025, fine_step_rad=0.01):
    """Optimize tour order [0..N-1] starting & ending at home, checking clearance on every edge."""
    n = len(rows)
    if n <= 1:
        return list(range(n)), {}

    qs = np.asarray([r['q_rad'] for r in rows], float)
    dist_mat = np.max(np.abs(qs[:, None, :] - qs[None, :, :]), axis=2)
    dist_home = np.max(np.abs(qs - home[None, :]), axis=1)

    seg_cache = {}

    def is_safe(u, v, step):
        # u, v in -1 (home) or 0..N-1
        a, b = (u, v) if u <= v else (v, u)
        key = (a, b, float(step))
        if key in seg_cache:
            return seg_cache[key]
        qa = home if a == -1 else qs[a]
        qb = home if b == -1 else qs[b]
        d = float(dist_home[b] if a == -1 else dist_mat[a, b])
        count = max(2, int(np.ceil(d / step)) + 1)
        seg = np.linspace(qa, qb, count)
        m = clearance.margins(seg)
        res = (bool(np.all(m >= 0.0)), float(np.min(m)), int(count))
        seg_cache[key] = res
        return res

    def tour_safe(order_idx, step):
        prev = -1
        min_m = float('inf')
        for idx in order_idx:
            ok, m, _ = is_safe(prev, idx, step)
            if not ok:
                return False, m
            if m < min_m:
                min_m = m
            prev = idx
        ok, m, _ = is_safe(prev, -1, step)
        if not ok:
            return False, m
        return True, min(min_m, m)

    def obj(order_idx):
        tot, mx = _tour_metrics(order_idx, dist_mat, dist_home)
        return tot + 0.05 * mx, tot, mx

    orig_order = list(range(n))
    best_order = orig_order
    best_score, _, _ = obj(best_order)

    # Multi-start nearest neighbor: start from home, plus closest 12 poses as first step
    ranked_starts = list(np.argsort(dist_home)[: min(12, n)])
    candidates = [None] + [int(s) for s in ranked_starts]

    for first_node in candidates:
        unvisited = set(range(n))
        if first_node is None:
            order = []
            curr = -1
        else:
            ok_first, _, _ = is_safe(-1, first_node, step_rad)
            if not ok_first:
                continue
            order = [first_node]
            unvisited.remove(first_node)
            curr = first_node

        failed = False
        while unvisited:
            if curr == -1:
                sorted_cand = sorted(unvisited, key=lambda j: dist_home[j])
            else:
                sorted_cand = sorted(unvisited, key=lambda j: dist_mat[curr, j])
            chosen = None
            for cand in sorted_cand:
                ok, _, _ = is_safe(curr, cand, step_rad)
                if ok:
                    chosen = cand
                    break
            if chosen is None:
                failed = True
                break
            order.append(chosen)
            unvisited.remove(chosen)
            curr = chosen

        if failed or len(order) != n:
            continue
        ok_end, _, _ = is_safe(order[-1], -1, step_rad)
        if not ok_end:
            continue

        sc, _, _ = obj(order)
        if sc < best_score - 1e-9:
            best_order = order
            best_score = sc

    # Local search: 2-opt + Or-opt (block size 1 and 2) with exact segment clearance checks
    order = list(best_order)
    improved = True
    while improved:
        improved = False
        curr_score, _, _ = obj(order)

        # 2-opt: reverse order[i:j+1]
        for i in range(n - 1):
            a = -1 if i == 0 else order[i - 1]
            b = order[i]
            dab = dist_home[b] if a == -1 else dist_mat[a, b]
            for j in range(i + 1, n):
                c = order[j]
                d = -1 if j == n - 1 else order[j + 1]
                dcd = dist_home[c] if d == -1 else dist_mat[c, d]
                dac = dist_home[c] if a == -1 else dist_mat[a, c]
                dbd = dist_home[b] if d == -1 else dist_mat[b, d]
                if (dac + dbd) > (dab + dcd) + 0.05 * max(dab, dcd) + 1e-9:
                    continue
                new_order = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
                new_score, _, _ = obj(new_order)
                if new_score >= curr_score - 1e-9:
                    continue
                ok1, _, _ = is_safe(a, c, step_rad)
                if not ok1:
                    continue
                ok2, _, _ = is_safe(b, d, step_rad)
                if not ok2:
                    continue
                order = new_order
                curr_score = new_score
                improved = True
                break
            if improved:
                break

        if improved:
            continue

        # Or-opt: relocate block [i : i+blk] after/before another position
        for blk in (1, 2):
            if n <= blk + 1:
                continue
            for i in range(n - blk + 1):
                seg_nodes = order[i : i + blk]
                prev_i = -1 if i == 0 else order[i - 1]
                next_i = -1 if i + blk == n else order[i + blk]
                ok_bridge, _, _ = is_safe(prev_i, next_i, step_rad)
                if not ok_bridge:
                    continue
                rest = order[:i] + order[i + blk :]
                for pos in range(len(rest) + 1):
                    if pos == i:
                        continue
                    before = -1 if pos == 0 else rest[pos - 1]
                    after = -1 if pos == len(rest) else rest[pos]
                    cand = rest[:pos] + seg_nodes + rest[pos:]
                    new_score, _, _ = obj(cand)
                    if new_score >= curr_score - 1e-9:
                        continue
                    ok1, _, _ = is_safe(before, seg_nodes[0], step_rad)
                    if not ok1:
                        continue
                    ok2, _, _ = is_safe(seg_nodes[-1], after, step_rad)
                    if not ok2:
                        continue
                    order = cand
                    curr_score = new_score
                    improved = True
                    break
                if improved:
                    break
            if improved:
                break

    # Final fine audit on all transitions at fine_step_rad (default 0.01 rad)
    ok_fine, min_margin_fine = tour_safe(order, fine_step_rad)
    if not ok_fine:
        raise RuntimeError(
            f'Fine collision check at {fine_step_rad} rad failed after TSP optimization (min_margin={min_margin_fine:.4f} m)!'
        )

    tot_before, max_before = _tour_metrics(orig_order, dist_mat, dist_home)
    tot_after, max_after = _tour_metrics(order, dist_mat, dist_home)
    switches_before = sum(1 for k in range(n - 1) if rows[orig_order[k]]['split'] != rows[orig_order[k + 1]]['split'])
    switches_after = sum(1 for k in range(n - 1) if rows[order[k]]['split'] != rows[order[k + 1]]['split'])

    stats = dict(
        pose_count=n,
        train_count=sum(1 for r in rows if r['split'] == 'train'),
        holdout_count=sum(1 for r in rows if r['split'] == 'holdout'),
        total_linf_rad_before=tot_before,
        total_linf_rad_after=tot_after,
        reduction_rad=tot_before - tot_after,
        reduction_pct=100.0 * (tot_before - tot_after) / max(tot_before, 1e-9),
        max_step_rad_before=max_before,
        max_step_rad_after=max_after,
        split_switches_before=switches_before,
        split_switches_after=switches_after,
        min_path_margin_m_step=float(step_rad),
        min_path_margin_m_fine=float(min_margin_fine),
        fine_step_rad=float(fine_step_rad),
        all_segments_safe=True,
    )
    return order, stats


def main():
    parser = argparse.ArgumentParser(description='Collision-checked joint-space L_inf TSP tour optimizer for plan.json')
    parser.add_argument('--plan', default='plan.json')
    parser.add_argument('--workcell', default='workcell.json')
    parser.add_argument('--out', default='plan_tsp.json')
    parser.add_argument('--step-rad', type=float, default=0.025)
    parser.add_argument('--fine-step-rad', type=float, default=0.01)
    args = parser.parse_args()

    t0 = time.monotonic()
    plan = read(args.plan)
    workcell = read(args.workcell)
    spec = load_spec()

    gates = PlanningGates(**plan['gates'])
    config = AutoPlanConfig(**plan['config'])

    home_spheres = {}
    for arm in ARMS:
        model = ChainModel(spec.chain(arm))
        entry = workcell['arms'][arm]
        q0 = np.asarray(spec.arms[arm].home_rad or np.zeros(model.n), float)
        probe = SphereClearance(
            model,
            _transform(entry['T_world_base']),
            _transform(entry['T_link_camera']),
            workcell['table'],
            [],
            config,
            gates,
        )
        home_spheres[arm] = (probe.world_spheres(q0)[0], probe.radii)

    accepted = plan['accepted']
    new_accepted = []
    new_checks = copy.deepcopy(plan.get('checks', {}))
    arm_stats = {}

    for arm in ARMS:
        rows = [copy.deepcopy(r) for r in accepted if r['side'] == arm]
        clearance, home = _build_arm_clearance(workcell, spec, plan, arm, home_spheres)
        order, stats = optimize_arm_tour(rows, clearance, home, step_rad=args.step_rad, fine_step_rad=args.fine_step_rad)
        reordered = [rows[idx] for idx in order]

        start_check = check_path(home, reordered[0]['q_rad'], clearance.clearance, step_rad=args.step_rad)
        final_return = check_path(reordered[-1]['q_rad'], home, clearance.clearance, step_rad=args.step_rad)
        prev_q = home
        for k, row in enumerate(reordered):
            pc = start_check if k == 0 else check_path(prev_q, row['q_rad'], clearance.clearance, step_rad=args.step_rad)
            assert pc['safe'], f"{arm} pose {row['id']} path_check failed!"
            row['path_check'] = pc
            rc = check_path(row['q_rad'], home, clearance.clearance, step_rad=args.step_rad)
            assert rc['safe'], f"{arm} pose {row['id']} return_check failed!"
            row['return_check'] = rc
            row['tsp_order_index'] = k
            prev_q = np.asarray(row['q_rad'], float)

        assert final_return['safe'], f'{arm} final_return failed!'
        new_checks[arm] = dict(start=start_check, final_return=final_return)
        new_accepted.extend(reordered)
        arm_stats[arm] = stats

    orig_sig = sorted((r['id'], r['side'], r['split'], tuple(round(float(x), 12) for x in r['q_rad'])) for r in accepted)
    new_sig = sorted((r['id'], r['side'], r['split'], tuple(round(float(x), 12) for x in r['q_rad'])) for r in new_accepted)
    assert orig_sig == new_sig, 'Invariant violation: pose set changed during TSP reordering!'

    out_plan = copy.deepcopy(plan)
    out_plan['accepted'] = new_accepted
    out_plan['checks'] = new_checks

    tot_before = sum(arm_stats[a]['total_linf_rad_before'] for a in ARMS)
    tot_after = sum(arm_stats[a]['total_linf_rad_after'] for a in ARMS)
    combined_stats = dict(
        pose_count=len(new_accepted),
        total_linf_rad_before=tot_before,
        total_linf_rad_after=tot_after,
        reduction_rad=tot_before - tot_after,
        reduction_pct=100.0 * (tot_before - tot_after) / max(tot_before, 1e-9),
        max_step_rad_before=max(arm_stats[a]['max_step_rad_before'] for a in ARMS),
        max_step_rad_after=max(arm_stats[a]['max_step_rad_after'] for a in ARMS),
        min_path_margin_m_fine=min(arm_stats[a]['min_path_margin_m_fine'] for a in ARMS),
        elapsed_s=time.monotonic() - t0,
    )
    out_plan['tsp_optimization'] = dict(arms=arm_stats, combined=combined_stats)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write(out_path, out_plan)

    elapsed = combined_stats['elapsed_s']
    print(f'=== TSP Tour Optimization Complete ({elapsed:.2f} s) -> {out_path} ===')
    for arm in ARMS:
        s = arm_stats[arm]
        print(
            f"  [{arm:5s}] poses={s['pose_count']} (train={s['train_count']}, holdout={s['holdout_count']}): "
            f"L_inf travel {s['total_linf_rad_before']:.2f} -> {s['total_linf_rad_after']:.2f} rad "
            f"(-{s['reduction_pct']:.1f}%), max_step {s['max_step_rad_before']:.3f} -> {s['max_step_rad_after']:.3f} rad, "
            f"min_margin@{s['fine_step_rad']}rad={s['min_path_margin_m_fine']*1000:.2f} mm"
        )
    c = combined_stats
    print(
        f"  [TOTAL] poses={c['pose_count']}: "
        f"L_inf travel {c['total_linf_rad_before']:.2f} -> {c['total_linf_rad_after']:.2f} rad "
        f"(-{c['reduction_pct']:.1f}%), max_step {c['max_step_rad_before']:.3f} -> {c['max_step_rad_after']:.3f} rad, "
        f"min_margin={c['min_path_margin_m_fine']*1000:.2f} mm"
    )


if __name__ == '__main__':
    main()
