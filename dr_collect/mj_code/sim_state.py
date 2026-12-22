"""In-process rollback at a 4 ms command boundary."""
from copy import deepcopy
from dataclasses import dataclass, field, fields
from pathlib import Path

import mujoco
import numpy as np

# Roll back append-only streams by length. Lock rows are mutable even after append:
# keep those in the deep-copied graph so active_lock['event'] retains its alias.
STREAMS = ('dense_rows obs_times obs_ticks obs_q14 obs_usd_q12 obs_phases obs_all_objs '
           'pose_link_mats pose_bottle_mats pose_clutter_mats pose_robot_q12 '
           'pose_robot_slides4 events timeline hold_log entry_motion recoveries').split()
MODEL_FIELDS = ('jnt_range actuator_gainprm actuator_biasprm actuator_forcerange '
                'eq_data eq_solref eq_solimp').split()


@dataclass
class RunState:
    cmd_idx: int = 0
    phys_tick: int = 0
    cmd14: np.ndarray = field(default_factory=lambda: np.zeros(14))
    controllers: dict = field(default_factory=dict)
    gripper_controllers: dict = field(default_factory=dict)
    command_limits: object = None
    active_lock: dict | None = None
    releasing_lock: dict | None = None
    policy_locks: list = field(default_factory=lambda: [None, None])
    policy_unlocks: list = field(default_factory=lambda: [None, None])
    policy_bilat_streak: list = field(default_factory=lambda: [0, 0])
    finger_center_stats: dict = field(default_factory=dict)
    plan_objects: list = field(default_factory=list)
    entry_poses: dict = field(default_factory=dict)
    clip_state: dict = field(default_factory=dict)
    lock_events: list = field(default_factory=list)
    policy_lock_events: list = field(default_factory=list)
    dense_rows: list = field(default_factory=list)
    obs_times: list = field(default_factory=list)
    obs_ticks: list = field(default_factory=list)
    obs_q14: list = field(default_factory=list)
    obs_usd_q12: list = field(default_factory=list)
    obs_phases: list = field(default_factory=list)
    obs_all_objs: list = field(default_factory=list)
    pose_link_mats: list = field(default_factory=list)
    pose_bottle_mats: list = field(default_factory=list)
    pose_clutter_mats: list = field(default_factory=list)
    pose_robot_q12: list = field(default_factory=list)
    pose_robot_slides4: list = field(default_factory=list)
    events: list = field(default_factory=list)
    timeline: list = field(default_factory=list)
    hold_log: list = field(default_factory=list)
    entry_motion: list = field(default_factory=list)
    recoveries: list = field(default_factory=list)


@dataclass(frozen=True)
class SimStateSnapshot:
    tick: int
    cmd_idx: int
    data: mujoco.MjData
    model_dyn: dict
    py: dict
    lens: dict


def capture_sim_state(m, d, rs):
    data = mujoco.MjData(m)
    mujoco.mj_copyData(data, m, d)
    dyn = {k: getattr(m, k).copy() for k in MODEL_FIELDS}
    dyn['timestep'] = m.opt.timestep
    return SimStateSnapshot(rs.phys_tick, rs.cmd_idx, data, dyn,
        deepcopy({f.name: getattr(rs, f.name) for f in fields(rs) if f.name not in STREAMS}),
        {k: len(getattr(rs, k)) for k in STREAMS})


def restore_sim_state(m, d, rs, snap, *, cleanup_paths=()):
    m.opt.timestep = snap.model_dyn['timestep']
    for k in MODEL_FIELDS:
        getattr(m, k)[:] = snap.model_dyn[k]
    mujoco.mj_copyData(d, m, snap.data)
    for k, n in snap.lens.items():
        val = getattr(rs, k)
        if len(val) < n:
            raise ValueError('missing snapshot prefix: '+k)
        del val[n:]
    for k, val in deepcopy(snap.py).items():
        original = getattr(rs, k)
        if isinstance(original, list):
            original[:] = val
        else:
            setattr(rs, k, val)
    for p in cleanup_paths:
        Path(p).unlink(missing_ok=True)


def selfcheck_replay15(m, d, rs, step_fn):
    snap = capture_sim_state(m, d, rs)
    def sample():
        for _ in range(15):
            step_fn()
        traces = {key: getattr(d, key).copy() for key in
                  ('qpos', 'qvel', 'act', 'qacc_warmstart', 'xpos')}
        for i, row in enumerate(rs.dense_rows[snap.lens['dense_rows']:]):
            for k, val in (row.items() if isinstance(row, dict) else [('value',row)]):
                traces[f'row{i}/{k}'] = np.asarray(val).copy()
        return traces
    try:
        a = sample()
        restore_sim_state(m, d, rs, snap)
        b = sample()
        assert a.keys() == b.keys()
        for k in a:
            assert (a[k].shape, a[k].dtype, a[k].tobytes()) == (b[k].shape,b[k].dtype,b[k].tobytes()), k
        return {'ticks': 15, 'max_diff': 0.0}
    finally:
        restore_sim_state(m, d, rs, snap)


def retune_a_layer(ctrl, vmax, amax, *, verify_ticks=30):
    mdl = ctrl.model
    state = {'tick','times','commands','velocity','position','precursor','precursor_velocity'}
    config = {'initial','delay','fast','slow','vmax','amax'}
    outer = {'model','commands','position','velocity','elapsed_ticks','grid_ticks','low','high','last_target'}
    if set(vars(mdl)) != state | config or set(vars(ctrl)) != outer:
        raise ValueError('unreviewed A-model fields; recheck for derived caches')
    args = dict(delay_s=mdl.delay,tau_fast_s=mdl.fast,tau_slow_s=mdl.slow,
                max_velocity=vmax,max_acceleration=amax)
    reference = type(ctrl)(type(mdl)(args, mdl.initial))
    for k in state:
        setattr(reference.model, k, deepcopy(getattr(mdl, k)))
    for k in outer - {'model'}:
        setattr(reference, k, deepcopy(getattr(ctrl, k)))
    mdl.vmax[:] = vmax
    mdl.amax[:] = amax
    candidate = deepcopy(ctrl)
    for _ in range(verify_ticks):
        for c in (candidate, reference):
            c.command(ctrl.last_target + 0.4)
            c.advance()
        for k in ('position','velocity'):
            assert getattr(reference,k).tobytes() == getattr(candidate,k).tobytes(), k
    return {'verified_ticks': verify_ticks}


def takeover_commands(a_prev14, servo, sweep_free, amax=15., hold_tol=.08, limits=None):
    from common_parameters import LIMITS
    start = np.asarray(a_prev14, float)
    end, modes = start.copy(), {}
    bounds = np.asarray(list(LIMITS.values())) * .98 if limits is None else np.asarray(limits)
    for i,side in enumerate(('left','right')):
        arm = slice(7*i,7*i+6)
        p, v = map(np.asarray, servo[side])
        a = start[arm]
        hold = sweep_free[side] and max(abs(p-a)) <= hold_tol
        modes[side] = 'hold' if hold else 'pullback'
        if not hold:
            end[arm] = np.clip(p + v*abs(v)/(2*amax), np.minimum(p,a), np.maximum(p,a))
    n = 1
    while True:
        u = np.arange(1,n+1) / n
        path = start + (u**3*(10+u*(-15+6*u)))[:,None]*(end-start)
        full = np.vstack(([start]*3,path,[end]*3))
        if all(np.abs(np.diff(full,n=k,axis=0)).max() <= b*.004**k for k,b in enumerate(bounds,1)):
            return path, modes
        n = int(n*1.25)+1
