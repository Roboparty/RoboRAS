"""v3 smooth motion kernel (InSpatio horizontal_motion + 0001-hayfung gripper timing).

Shared by sampled_plan.py (offline timing) and physics.py (execution + metrics).

* Adaptive speed limit on the largest joint displacement ``delta`` of a segment:
  free segments (ready/pregrasp/lift/carry/retreat/return_home) 0.9 rad/s with
  ``min_s = max(0.5, 1.875 * delta / 0.9)``; contact feed segments
  (approach/lower) 0.3 rad/s with ``min_s = max(0.5, 1.875 * delta / 0.3)``.
  Converted to 120 Hz ticks.
* Every segment is a clamped cubic spline (``CubicSpline(..., bc_type='clamped')``),
  i.e. zero joint velocity at its first and last knot. The commanded peak joint
  speed of the sampled spline is verified against the limit; if a multi-knot
  spline would exceed it, the segment is stretched (never the limit relaxed).
* Gripper: linear constant-speed ``width_ramp`` for close/release (hayfung),
  followed by closed-loop ``close_hold`` / ``release_hold`` in physics.py.
"""
import math

import numpy as np

HZ = 120
VMAX_FREE = 0.9
VMAX_CONTACT = 0.3
MIN_SEGMENT_S = 0.5
FREE_PHASES = ('ready', 'pregrasp', 'lift', 'carry', 'retreat', 'return_home')
CONTACT_PHASES = ('approach', 'lower')
GRIPPER_PHASES = ('close', 'release')
HOLD_PHASES = ('close_hold', 'release_hold')
# Interaction = the arm owns / is acting on its bottle. Everything else must be fully open.
INTERACTION_PHASES = ('close', 'close_hold', 'lift', 'carry', 'lower', 'release', 'release_hold')
# Phases in which both arms may legitimately be motionless for > 0.3 s.
# initial/final_settle are the episode-boundary rest windows required unchanged by
# the initial_stable (first 80 ticks) and stable/released (last 120 ticks) gates.
STALL_ALLOWED_PHASES = ('close', 'close_hold', 'release', 'release_hold', 'initial', 'final_settle')
STALL_LIMIT_S = 0.3

GRIPPER_OPEN_M = 0.070
GRIPPER_CLOSED_CMD_M = 0.0
GRIPPER_RAMP_SPEED_M_S = 0.12          # constant-speed width_ramp (Piper ~0.1-0.15 m/s)
CLOSE_HOLD_MIN_TICKS = 24             # 0.20 s minimum still hold after closing
CLOSE_HOLD_CONFIRM_TICKS = 12         # bilateral force > threshold for 0.10 s consecutive
CLOSE_HOLD_MAX_TICKS = 96             # 0.80 s, otherwise hard error
RELEASE_HOLD_MIN_TICKS = 24
RELEASE_HOLD_CONFIRM_TICKS = 12       # open >= 69.5 mm and no finger force for 0.10 s
RELEASE_HOLD_MAX_TICKS = 96


def vmax_for(phase):
    if phase in FREE_PHASES:
        return VMAX_FREE
    if phase in CONTACT_PHASES:
        return VMAX_CONTACT
    return None


def adaptive_ticks(delta_rad, vmax_rad_s):
    """InSpatio rule: duration = max(0.5 s, 1.875 * delta / vmax) at 120 Hz."""
    seconds = max(MIN_SEGMENT_S, 1.875 * float(delta_rad) / float(vmax_rad_s))
    return int(math.ceil(seconds * HZ - 1e-9))


def width_ramp_ticks(w0, w1, speed=GRIPPER_RAMP_SPEED_M_S):
    return max(24, int(math.ceil(abs(float(w1) - float(w0)) / speed * HZ - 1e-9)))


def width_ramp(w0, w1, ticks):
    """Linear constant-speed width ramp (hayfung width_ramp); excludes w0, ends exactly at w1."""
    return np.linspace(float(w0), float(w1), int(ticks) + 1)[1:]


def clamped_samples(start, goals, steps):
    """Sample a clamped cubic spline through start + goals at integer ticks 1..sum(steps).

    start: (D,), goals: (K, D), steps: K ints. Returns (sum(steps), D)."""
    from scipy.interpolate import CubicSpline
    start = np.asarray(start, dtype=float)
    goals = np.atleast_2d(np.asarray(goals, dtype=float))
    knots = np.r_[0, np.cumsum(np.asarray(steps, dtype=int))].astype(float)
    if np.any(np.diff(knots) <= 0):
        raise ValueError(f'Non-increasing spline knots {knots}')
    values = np.vstack([start, goals])
    spline = CubicSpline(knots, values, axis=0, bc_type='clamped')
    samples = spline(np.arange(1, int(knots[-1]) + 1, dtype=float))
    samples[-1] = values[-1]
    return samples


def peak_tick_speed(start, samples):
    """Max commanded |dq| per tick * HZ over the arm joints (first 6 columns)."""
    path = np.vstack([np.asarray(start, dtype=float)[None, :6], np.asarray(samples)[:, :6]])
    return float(np.max(np.abs(np.diff(path, axis=0)))) * HZ if len(path) > 1 else 0.


def _allocate(total, deltas):
    deltas = np.maximum(np.asarray(deltas, dtype=float), 1e-6)
    m = len(deltas)
    total = max(int(total), 2 * m)
    cum = np.round(np.cumsum(deltas) / deltas.sum() * total).astype(int)
    steps = np.diff(np.r_[0, cum])
    # every knot gets at least two ticks; borrow from the longest segment
    for k in range(m):
        while steps[k] < 2:
            j = int(np.argmax(steps)); steps[j] -= 1; steps[k] += 1
    return [int(s) for s in steps]


def time_group(start_q, goal_qs, phase, given_steps=None):
    """Return (steps, info) for one phase group of joint goals (arm joints only).

    Duration follows the adaptive rule on the summed largest-joint displacement;
    the clamped spline is then verified (and stretched if needed) so that the
    commanded peak joint speed never exceeds the phase limit."""
    vmax = vmax_for(phase)
    goal_qs = np.atleast_2d(np.asarray(goal_qs, dtype=float))[:, :6]
    start_q = np.asarray(start_q, dtype=float)[:6]
    path = np.vstack([start_q, goal_qs])
    deltas = np.max(np.abs(np.diff(path, axis=0)), axis=1)
    if vmax is None:
        steps = [int(s) for s in given_steps]
        return steps, dict(phase=phase, vmax_rad_s=None, delta_rad=float(deltas.sum()))
    total = adaptive_ticks(float(deltas.sum()), vmax)
    for _ in range(40):
        steps = _allocate(total, deltas) if len(goal_qs) > 1 else [total]
        if phase == 'ready' and len(steps) == 2 and steps[1] < 24:
            # Give the level pre-hover -> hover tail at least 0.20 s so wrist pitch
            # settles within 2 deg before horizontal approach starts.
            shift = 24 - steps[1]
            if steps[0] > shift + 24:
                steps = [steps[0] - shift, 24]
            else:
                steps = [steps[0], 24]
        peak = peak_tick_speed(start_q, clamped_samples(start_q, goal_qs, steps))
        if peak <= vmax * 0.995:
            break
        total = int(math.ceil(total * peak / (vmax * 0.97)))
    else:
        raise RuntimeError(f'{phase}: could not time spline under {vmax} rad/s')
    return steps, dict(phase=phase, vmax_rad_s=vmax, delta_rad=float(deltas.sum()),
                       ticks=int(sum(steps)), seconds=sum(steps) / HZ, peak_cmd_rad_s=peak)


def continuous_entry_samples(start_q, rows, command_period_s=0.060):
    """Sample ready/pregrasp/approach on one C1, monotone time axis.

    Preserve every IK waypoint and the phase speed limits. Only the outer
    endpoints stop; internal phase boundaries share one velocity. Quantizing
    knots to the command clock avoids repeating a near-start sample at a
    phase transition. Exact cubic derivative extrema enforce each interval's
    speed limit before any commands are returned.
    """
    return _continuous_samples(start_q, rows, command_period_s,
                               ('ready', 'pregrasp', 'approach'), 'entry')


def continuous_withdrawal_samples(start_q, rows, command_period_s=0.060):
    """Retreat and return home on one C1 clock; only the outer ends stop."""
    rows = list(rows)
    labels = [r['phase'] for r in rows]
    if not labels or labels[0] != 'retreat' or labels[-1] != 'return_home' or labels.count('return_home') != 1:
        raise ValueError('continuous withdrawal requires retreat waypoints followed by one return_home')
    return _continuous_samples(start_q, rows, command_period_s,
                               ('retreat', 'return_home'), 'withdrawal')


def _continuous_samples(start_q, rows, command_period_s, allowed_phases, label):
    from itertools import groupby
    from scipy.interpolate import PchipInterpolator, CubicHermiteSpline

    rows = list(rows)
    if not rows or any(r['phase'] not in allowed_phases for r in rows):
        raise ValueError(f'continuous {label} requires phases {allowed_phases}')
    start_q = np.asarray(start_q, dtype=float)[:6]
    values = np.vstack([start_q, [np.asarray(r['q'], dtype=float)[:6] for r in rows]])
    counts, previous = [], start_q
    for phase, group in groupby(rows, key=lambda r: r['phase']):
        group = list(group)
        goals = np.asarray([r['q'] for r in group], dtype=float)
        steps, _ = time_group(previous, goals, phase, [r['steps'] for r in group])
        counts.extend(max(2, int(math.ceil(s / HZ / command_period_s - 1e-9))) for s in steps)
        previous = goals[-1]
    counts = np.asarray(counts, dtype=int)
    limits = np.asarray([vmax_for(r['phase']) for r in rows], dtype=float)
    for _ in range(40):
        knots = np.r_[0, np.cumsum(counts)] * command_period_s
        tangent = PchipInterpolator(knots, values, axis=0).derivative()(knots)
        tangent[[0, -1]] = 0.0
        curve = CubicHermiteSpline(knots, values, tangent, axis=0)
        a, b, c = curve.c[:3]
        duration = np.diff(knots)[:, None]
        vertex = np.zeros_like(a)
        np.divide(-b, 3.0 * a, out=vertex, where=np.abs(a) > 1e-15)
        vertex = np.clip(vertex, 0.0, duration)
        endpoint_v = (3.0 * a * duration + 2.0 * b) * duration + c
        vertex_v = (3.0 * a * vertex + 2.0 * b) * vertex + c
        peaks = np.maximum.reduce([np.abs(c), np.abs(endpoint_v), np.abs(vertex_v)]).max(axis=1)
        over = peaks > limits * 0.995
        if not np.any(over):
            break
        counts[over] = np.maximum(counts[over] + 1,
                                 np.ceil(counts[over] * peaks[over] / (limits[over] * .97)).astype(int))
    else:
        raise RuntimeError(f'Could not enforce continuous {label} speed limits')

    commands = curve(np.arange(1, int(counts.sum()) + 1) * command_period_s)
    commands[-1] = values[-1]
    output, offset = [], 0
    for phase, group in groupby(enumerate(rows), key=lambda item: item[1]['phase']):
        indices = [i for i, _ in group]
        n = int(counts[indices].sum())
        output.append(dict(phase=phase, qs=commands[offset:offset + n].copy(),
                           **{'continuous_'+label: True},
                           peak_curve_rad_s=float(peaks[indices].max()),
                           duration_s=n * command_period_s))
        offset += n
    return output


def retime_rows(q_init, rows):
    """Apply time_group to consecutive same-phase rows of a sampled plan (in place)."""
    from itertools import groupby
    prev = np.asarray(q_init, dtype=float)
    out, report = [], []
    for phase, group in groupby(rows, key=lambda r: r['phase']):
        group = list(group)
        goals = np.asarray([r['q'] for r in group], dtype=float)
        steps, info = time_group(prev, goals, phase, [r['steps'] for r in group])
        out.extend(dict(r, steps=int(s)) for r, s in zip(group, steps))
        report.append(info)
        prev = goals[-1]
    rows[:] = out
    return report


def motion_metrics(cmd, phase, object_index, arms, state=None):
    """Commanded joint-speed and stall metrics from a 120 Hz trace.

    cmd: (T, 2, 7) dual command; phase: (T,) str; object_index: (T,); arms: list of
    'left'/'right' per object; state: optional (T, 2, 7) measured joints (reported only).
    Returns dict with violations (empty == pass)."""
    from itertools import groupby
    cmd = np.asarray(cmd, dtype=float); phase = np.asarray(phase).astype(str)
    object_index = np.asarray(object_index)
    dq = np.abs(np.diff(cmd[:, :, :6], axis=0)) * HZ           # (T-1, 2, 6), dq[t] = cmd[t+1]-cmd[t]
    dqs = None if state is None else np.abs(np.diff(np.asarray(state, dtype=float)[:, :, :6], axis=0)) * HZ
    segments, violations = [], []
    k = 0
    for (label, obj), g in groupby(zip(phase, object_index)):
        n = len(list(g))
        lo = max(k - 1, 0)
        peak = float(dq[lo:k + n - 1].max()) if k + n - 1 > lo else 0.
        peak_state = float(dqs[lo:k + n - 1].max()) if dqs is not None and k + n - 1 > lo else None
        vmax = vmax_for(label)
        segments.append(dict(phase=label, object=int(obj), start=k, ticks=n, seconds=n / HZ,
                             peak_cmd_rad_s=peak, peak_state_rad_s=peak_state, limit_rad_s=vmax))
        if vmax is not None and peak > vmax + 1e-6:
            violations.append(f'{label}[obj {obj}] commanded {peak:.3f} rad/s > {vmax}')
        if vmax is None and label not in ('initial', 'final_settle') + GRIPPER_PHASES + HOLD_PHASES + ('settle',) and peak > 1e-6:
            violations.append(f'{label}[obj {obj}] unexpected arm motion {peak:.3f} rad/s')
        k += n
    # stalls: neither arm nor gripper command of either side changes, excluding the
    # fixed episode-boundary settle windows (initial, final_settle).
    moving = np.abs(np.diff(cmd, axis=0)).max(axis=(1, 2)) > 1e-4   # moving[t]: between t and t+1
    boundary = np.isin(phase[:-1], ('initial', 'final_settle')) & np.isin(phase[1:], ('initial', 'final_settle'))
    stalls = []
    k = 0
    for (val, is_bnd), g in groupby(zip(moving, boundary)):
        n = len(list(g))
        if not val and not is_bnd and n > STALL_LIMIT_S * HZ:
            labels = sorted(set(phase[k + 1:k + n + 1].tolist()))
            item = dict(start=k + 1, ticks=n, seconds=n / HZ, phases=labels,
                        allowed=all(l in STALL_ALLOWED_PHASES for l in labels))
            stalls.append(item)
            if not item['allowed']:
                violations.append(f'stall {n / HZ:.2f}s in {labels}')
        k += n
    first_ready = [s for s in segments if s['phase'] == 'ready']
    start_peak = first_ready[0]['peak_cmd_rad_s'] if first_ready else None
    start_peak_state = first_ready[0]['peak_state_rad_s'] if first_ready else None
    free_peak = max([s['peak_cmd_rad_s'] for s in segments if s['phase'] in FREE_PHASES] or [0.])
    contact_peak = max([s['peak_cmd_rad_s'] for s in segments if s['phase'] in CONTACT_PHASES] or [0.])
    return dict(schema='rp-ras-v3-motion-metrics/1', hz=HZ,
                start_ready_peak_cmd_rad_s=start_peak, start_ready_peak_state_rad_s=start_peak_state,
                free_peak_cmd_rad_s=free_peak,
                contact_peak_cmd_rad_s=contact_peak,
                limits=dict(free=VMAX_FREE, contact=VMAX_CONTACT, stall_s=STALL_LIMIT_S),
                stalls_over_limit=stalls, segments=segments, violations=violations,
                passed=not violations)
