"""Retiming of the existing joint waypoint curves, with actual 4ms commands.

No IK, grasp goals, collision model or success predicate is defined here.
The underlying waypoint order and cubic/Hermite geometric curve families
are retained. Limits below cover the actual digital command sequence;
they are not a certification of measured motion or all continuous derivatives.
"""
from itertools import groupby
import math

import numpy as np
from scipy.interpolate import CubicSpline, CubicHermiteSpline, PchipInterpolator

from common_parameters import LIMITS

DT = .004
CRUISE_RAD_S = 2.57
LEVEL_ENTRY_RAD_S = 1.0
LIMIT_VALUES = np.array(list(LIMITS.values()))


def derivative_peaks(start, commands):
    commands = np.asarray(commands, dtype=float)
    path = np.vstack([np.repeat(np.asarray(start)[None], 3, axis=0),
                      commands, np.repeat(commands[-1:], 3, axis=0)])
    return np.array([np.abs(np.diff(path, n=k, axis=0)).max() / DT**k
                     for k in (1, 2, 3)])


def original_curve(start, rows, continuous):
    """Read-only reconstruction of the baseline geometric spline."""
    import smooth_motion as original
    values = np.vstack([np.asarray(start), [r['q'] for r in rows]])[:, :6]
    # Freeze the old geometric curve before assigning new execution times.
    # The old .9/.3 timing is used only to identify that curve's parameter;
    # it is not the clock on which the new commands are executed.
    source_steps = []
    previous = values[0]
    for phase, group in groupby(rows, key=lambda r:r['phase']):
        group = list(group)
        steps, _ = original.time_group(previous, [r['q'] for r in group],
                                        phase, [r['steps'] for r in group])
        source_steps.extend(max(2, math.ceil(s/original.HZ/.060-1e-9))*.060
                            if continuous else s/original.HZ for s in steps)
        previous = np.asarray(group[-1]['q'])
    source_knots = np.r_[0., np.cumsum(source_steps)]
    if continuous:
        counts = np.rint(np.asarray(source_steps)/.060).astype(int)
        limits = np.asarray([original.vmax_for(r['phase']) for r in rows])
        for _ in range(40):
            source_knots = np.r_[0,np.cumsum(counts)]*.060
            tangent = PchipInterpolator(source_knots,values,axis=0).derivative()(source_knots)
            tangent[[0,-1]]=0.
            curve=CubicHermiteSpline(source_knots,values,tangent,axis=0)
            a,b,c=curve.c[:3]
            duration=np.diff(source_knots)[:,None]
            vertex=np.zeros_like(a)
            np.divide(-b,3.*a,out=vertex,where=np.abs(a)>1e-15)
            vertex=np.clip(vertex,0.,duration)
            end=(3.*a*duration+2.*b)*duration+c
            middle=(3.*a*vertex+2.*b)*vertex+c
            peaks=np.maximum.reduce([np.abs(c),np.abs(end),np.abs(middle)]).max(axis=1)
            over=peaks>limits*.995
            if not np.any(over):break
            counts[over]=np.maximum(counts[over]+1,
                                   np.ceil(counts[over]*peaks[over]/(limits[over]*.97)).astype(int))
        else:raise RuntimeError('Cannot reconstruct original curve')
    else:
        curve = CubicSpline(source_knots, values, axis=0, bc_type='clamped')
    return curve,source_knots


def _time_curve(curve, knots, approach_start=None):
    """Run a velocity/acceleration constrained clock, then bound digital jerk."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    # Uniform arc-length samples avoid singular speed bounds at clamped ends.
    u = np.unique(np.r_[knots, np.linspace(knots[0], knots[-1], 3001)])
    q = curve(u)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if arc[-1] < 1e-10:
        return np.repeat(q[-1:], len(knots)-1, axis=0), np.ones(len(knots)-1, dtype=int)
    keep = np.r_[True, np.diff(arc) > 1e-13]
    s = np.linspace(0., arc[-1], max(8, int(np.ceil(arc[-1] / .015)) + 1))
    nodes = curve(np.interp(s, arc[keep], u[keep]))
    ds = s[1] - s[0]
    tangent = np.gradient(nodes, ds, axis=0, edge_order=2)
    curvature = np.gradient(tangent, ds, axis=0, edge_order=2)
    count = len(s)
    # With b = path_speed**2, joint acceleration is q'' b + q' b'/2.
    # Enforce both signs at each cell midpoint under the same joint limits.
    mid_tangent = (tangent[1:] + tangent[:-1]) / (2 * ds)
    mid_curve = (curvature[1:] + curvature[:-1]) / 4
    left, right = mid_curve - mid_tangent/2, mid_curve + mid_tangent/2
    cells = np.repeat(np.arange(count-1), nodes.shape[1])
    rows = np.arange(len(cells))
    matrix = coo_matrix((np.r_[left.ravel(), right.ravel(), -left.ravel(), -right.ravel()],
                         (np.r_[rows, rows, rows+len(rows), rows+len(rows)],
                          np.r_[cells, cells+1, cells, cells+1])), shape=(2*len(rows),count)).tocsr()
    speed_caps = np.full(count, CRUISE_RAD_S)
    if approach_start is not None:
        # Brake before leveling the wrist. The horizontal entry keeps the
        # validated rate so the calibrated actuators can track the TCP height.
        approach_arc = np.interp(approach_start, u, arc)
        # Begin braking earlier for the faster free-motion cruise.
        # Reach the contact cap before the pregrasp waypoint.
        brake = np.clip((s - (approach_arc - .57)) / .28, 0., 1.)
        speed_caps -= (CRUISE_RAD_S - LEVEL_ENTRY_RAD_S) * brake**2 * (3. - 2.*brake)
        tail_length = max(.025, .25 * (arc[-1] - approach_arc))
        tail_progress = np.clip((s - (arc[-1] - tail_length)) / tail_length, 0., 1.)
        speed_caps -= .5 * LEVEL_ENTRY_RAD_S * tail_progress**2 * (3. - 2.*tail_progress)
    joint_slope = np.maximum(np.max(np.abs(tangent), axis=1), 1e-9)
    bounds = np.stack([np.zeros(count), (speed_caps * .993 / joint_slope)**2], axis=1)
    bounds[[0,-1],1] = 0
    fit = linprog(-np.ones(count), A_ub=matrix, b_ub=np.full(matrix.shape[0], LIMIT_VALUES[1]*.987),
                  bounds=bounds, method='highs')
    if not fit.success:
        raise ValueError('Unable to time the geometric path: '+fit.message)
    rates = np.sqrt(np.maximum(fit.x, 0))
    clock = np.r_[0., np.cumsum(2*ds / np.maximum(rates[:-1]+rates[1:],1e-12))]
    knot_clock = np.interp(np.interp(knots,u,arc),s,clock)
    # A symmetric FIR over raw joint positions rounds acceleration changes.
    # Constant endpoint padding preserves the exact start and final targets.
    window = int(np.ceil(2*LIMIT_VALUES[1]/(LIMIT_VALUES[2]*DT))) + 2
    sampled_limits = np.array([CRUISE_RAD_S, LIMIT_VALUES[1], LIMIT_VALUES[2]])
    stretch = 1.
    for _ in range(12):
        ticks = int(np.ceil(stretch*clock[-1]/DT))
        actual = np.minimum(np.arange(ticks+1)*DT/stretch, clock[-1])
        cell = np.clip(np.searchsorted(clock,actual,side='right')-1,0,count-2)
        elapsed = actual-clock[cell]
        accel = (rates[cell+1]**2-rates[cell]**2)/(2*ds)
        distance = s[cell]+rates[cell]*elapsed+.5*accel*elapsed**2
        original = curve(np.interp(distance, arc[keep], u[keep]))
        original[[0,-1]]=q[[0,-1]]
        padded = np.pad(original,((window-1,window-1),(0,0)),mode='edge')
        smooth = np.stack([np.convolve(col,np.ones(window)/window,'valid') for col in padded.T],axis=1)
        commands = smooth[1:]
        commands[-1] = q[-1]
        peaks = derivative_peaks(q[0],commands)
        ratio = np.max((peaks/sampled_limits)**(1/np.arange(1,4)))
        if ratio <= .9999:
            ends = np.rint(knot_clock[1:]*stretch/DT+(window-1)/2).astype(int)
            ends[-1] = len(commands)
            # Clamp short phases to at least one tick while preserving ordering.
            for i in range(len(ends)-1):
                preceding = ends[i-1] if i else 0
                ends[i] = np.clip(ends[i], preceding+1, len(commands)-len(ends)+i+1)
            return commands, np.diff(np.r_[0, ends])
        stretch *= ratio*1.004
    raise RuntimeError('4 ms derivative limits could not be satisfied')


def _sample_group(start, rows, continuous):
    # Retiming uses the same cruise target on all moving groups, including
    # the placement and the continuous withdrawal back to home.
    approach = next((i for i, row in enumerate(rows) if row['phase'] == 'approach'), None)
    curve, source_knots = original_curve(start, rows, continuous)
    start_of_approach = source_knots[approach] if approach is not None else None
    qs, counts = _time_curve(curve, source_knots, approach_start=start_of_approach)
    peaks = derivative_peaks(start, qs)
    output = []
    offset = 0
    for phase, group in groupby(enumerate(rows), key=lambda item:item[1]['phase']):
        indices = [i for i, _ in group]
        n = int(counts[indices].sum())
        output.append(dict(phase=phase, kind='fixed', qs=qs[offset:offset+n].copy(),
                           duration_s=n*DT, dense_command_period_s=DT,
                           command_derivative_peaks=dict(zip(LIMITS, peaks.tolist())), cruise_target_rad_s=CRUISE_RAD_S,
                           continuous_entry=continuous and phase in ('ready','pregrasp','approach'),
                           continuous_withdrawal=continuous and phase in ('retreat','return_home')))
        offset += n
    return output


def sample_dense_commands(plan_obj, start_q6, start_w_m):
    rows = [dict(r) for r in plan_obj['phases']]
    rows.append(dict(phase='return_home', q=[0.]*6, width=.070, steps=0))
    result = []
    q = np.asarray(start_q6, dtype=float).copy()
    w = float(start_w_m)
    entry = []
    for row in rows:
        if row['phase'] not in ('ready','pregrasp','approach'):break
        entry.append(row)
    if entry:
        for seg in _sample_group(q, entry, True):
            result.append(dict(seg, w=w))
        q = np.asarray(entry[-1]['q']).copy()
        rows = rows[len(entry):]
    retreat = next((i for i,r in enumerate(rows) if r['phase']=='retreat'), None)
    tail = []
    if retreat is not None:
        tail = rows[retreat:]
        if any(r['phase'] not in ('retreat','settle','return_home') for r in tail):
            raise ValueError('Unexpected original withdrawal sequence')
        tail = [r for r in tail if r['phase']!='settle']
        rows = rows[:retreat]
    for phase, group in groupby(rows, key=lambda r:r['phase']):
        group = list(group)
        if phase in ('close','release'):
            w = float(group[-1]['width'])
            result.append(dict(phase=phase, kind='ramp', target_q6=q.copy(), target_w=w))
        elif phase in ('close_hold','release_hold'):
            result.append(dict(phase=phase, kind='hold', target_q6=q.copy(), target_w=w))
        elif phase=='settle':
            result.append(dict(phase=phase, kind='fixed', qs=np.repeat(q[None],60,axis=0), w=w))
        else:
            if phase=='pregrasp_hold':raise ValueError('Forbidden pregrasp_hold')
            result.extend(dict(s, w=w) for s in _sample_group(q, group, False))
            q = np.asarray(group[-1]['q']).copy()
    if tail:
        result.extend(dict(s,w=w) for s in _sample_group(q,tail,True))
    # Let the arm settle after lowering, before the gripper opens.
    for seg in result:
        if seg['phase'] == 'lower' and seg['kind'] == 'fixed':
            seg['qs'] = np.vstack([seg['qs'], np.repeat(seg['qs'][-1:],30,axis=0)])
    return result
