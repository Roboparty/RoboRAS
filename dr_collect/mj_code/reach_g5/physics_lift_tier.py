"""Opt-in runner overriding lift speed tier via LIFT_TIER env var without editing reach_dense.py."""
import os, runpy, sys
from pathlib import Path
import reach_dense, level_plan

TIER = os.environ.get('LIFT_TIER', 'v3_baseline')
_orig_sample = reach_dense.sample_dense_commands

def _patched_sample(plan_obj, start_q6, start_w_m):
    rows = _orig_sample(plan_obj, start_q6, start_w_m)
    if TIER == 'v3_baseline':
        return rows
    sku = plan_obj.get('v3_sku')
    # Re-time any lift segments cleanly using exact phase boundary q & tcp
    q_prev = None
    prev_tcp = None
    p_rows = [dict(r) for r in plan_obj['phases']]
    # Track q and prev_tcp at end of close_hold (or close/approach right before lift)
    lift_group = [r for r in p_rows if r['phase'] == 'lift']
    if not lift_group:
        return rows
    pre_lift = None
    for r in p_rows:
        if r['phase'] == 'lift':
            break
        pre_lift = r
    q_start = pre_lift['q']
    prev_tcp = pre_lift.get('tcp')

    if TIER == 'sku8_070':
        if sku == 8:
            cruise = reach_dense._tcp_capped_cruise(q_start, prev_tcp, lift_group, 0.70, 0.25, min_cruise=0.55)
        elif sku == 16:
            cruise = reach_dense._tcp_capped_cruise(q_start, prev_tcp, lift_group, 1.35, 0.34, min_cruise=0.55)
        else:
            return rows
    elif TIER == 'unified_095':
        cruise = reach_dense._tcp_capped_cruise(q_start, prev_tcp, lift_group, 0.95, 0.32, min_cruise=0.55)
    elif TIER == 'unified_115':
        cruise = reach_dense._tcp_capped_cruise(q_start, prev_tcp, lift_group, 1.15, 0.33, min_cruise=0.55)
    elif TIER == 'unified_135':
        cruise = reach_dense._tcp_capped_cruise(q_start, prev_tcp, lift_group, 1.35, 0.34, min_cruise=0.55)
    else:
        raise ValueError(f'Unknown LIFT_TIER={TIER}')

    rep_list = reach_dense._sample_group(q_start, lift_group, False, cruise)
    assert len(rep_list) == 1 and rep_list[0]['phase'] == 'lift'
    rep = rep_list[0]
    for seg in rows:
        if seg['phase'] == 'lift':
            w = seg['w']
            seg.clear()
            seg.update(rep, w=w)
    return rows

reach_dense.sample_dense_commands = _patched_sample
sys.modules['dense_motion'] = reach_dense
sys.modules['sampled_plan'] = level_plan
runner = Path(__file__).resolve().parents[1] / 'run_r6_mujoco.py'
sys.path.insert(0, str(runner.parent))
runpy.run_path(str(runner), run_name='__main__')
