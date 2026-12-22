"""Stage B: plan against a live bottle, without editing the simulated actor."""
import json
from pathlib import Path

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdGeom


def snapshot_A(path, m, d, cmd, tick):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, state, spec)
    np.savez_compressed(path, integration=state, spec=int(spec), tick=tick, cmd14=cmd,
                        eq_data=m.eq_data, eq_solimp=m.eq_solimp, jnt_range=m.jnt_range,
                        actuator_gainprm=m.actuator_gainprm, actuator_biasprm=m.actuator_biasprm,
                        actuator_forcerange=m.actuator_forcerange, timestep=m.opt.timestep)


def save_controller_state(path, controllers, grippers):
    state = {}
    for side, arm in controllers.items():
        state[side] = dict(movej={k:v for k,v in vars(arm).items() if k != 'model'},
                           accel=vars(arm.model), gripper=vars(grippers[side]))
    path.write_text(json.dumps(state, default=lambda v: v.tolist(), allow_nan=False))


def sample_dense_commands(plan_obj, cmd14):
    """Retain the inactive arm; retime entry from the active arm's last rest command."""
    from dense_motion import sample_dense_commands as sample
    col = 7 * ('left', 'right').index(plan_obj['arm'])
    return sample(plan_obj, cmd14[col:col+6], cmd14[col+6])


class LivePlanner:
    def __init__(self, case, obj, template, coordinates):
        self.case, self.obj, self.p, self.coordinates = case, obj, template, coordinates

    def waypoints(self, cmd14, O_prime, name, offset=(0., 0., 0.)):
        from sampled_plan import plan

        p, obj = self.p, self.obj
        col = 7 * ('left', 'right').index(p['arm'])
        start = np.asarray(cmd14[col:col+6]).copy()
        h = obj['grasp_height']
        # Frozen IK adds world-Z height to the actor origin. Place a planner-only
        # target so that its grasp point lies on the *live* bottle's local Y axis.
        origin = O_prime[:3, 3] + h * (O_prime[:3, 1] - [0, 0, 1]) + offset
        layer = self.case / 'episode' / (name + '.usda')
        stage = Usd.Stage.CreateNew(str(layer))
        stage.GetRootLayer().subLayerPaths = ['../scene.usda']
        target = UsdGeom.Xform.Define(stage, '/World/Objects/RecoveryTarget')
        target.SetResetXformStack(True)
        target.AddTranslateOp().Set(Gf.Vec3d(*origin))
        stage.GetRootLayer().Save()
        out = layer.with_suffix('.json')
        carry = next(row['tcp'][2] for row in p['phases'] if row['phase'] == 'carry')
        rel_h = p.get(
            'release_height_m',
            p['release_tcp_height_m'] + p.get('placement_tcp_offset_m', 0.) * np.cos(np.deg2rad(p.get('placement_pitch_deg', 90.0))),
        )
        base_gp = float(p.get('pitch', 90.0))
        base_pp = float(p.get('placement_pitch_deg', base_gp))
        base_d = float(p['approach_distance_m'])
        candidates = [(base_gp, base_pp, base_d)]
        extra_cands = [(85.0, 85.0, base_d), (85.0, 85.0, 0.046), (85.0, 85.0, 0.036)]
        if name == 'fault_grasp':
            extra_cands.extend([(85.0, 85.0, 0.024), (85.0, 85.0, 0.016)])
        for cand in extra_cands:
            if cand not in candidates:
                candidates.append(cand)
        last_err = None
        for gp, pp, dist in candidates:
            try:
                plan(layer, out, p['arm'], 'RecoveryTarget', p['bin_xy'], gp, p['depth'],
                     p['lateral'], p['roll'], p['deposit'], h, rel_h,
                     p['inner_half_size'], carry, lower_segments=sum(row['phase']=='lower' for row in p['phases']),
                     approach_distance=dist, horizontal=True,
                     approach_yaw_offset=p['approach_yaw_offset_deg'], place_pitch=pp,
                     start_q=start, retract_distance=p['retract_distance_m'],
                     placement_yaw_offset=p['placement_yaw_offset_deg'], release_hold_steps=25,
                     smooth_motion=True, placement_tcp_offset_m=p.get('placement_tcp_offset_m', 0.),
                     sku=p['v3_sku'], basket_kind=p['basket_kind'], grasp_height_mm=p['grasp_height_mm'],
                     coordinates=self.coordinates)
                break
            except ValueError as e:
                msg = str(e)
                if 'Unreachable' in msg or 'joint branch changes' in msg:
                    last_err = e
                    continue
                raise
        else:
            raise last_err
        return json.loads(out.read_text())

    def replan_from_state(self, cmd14, O_prime, name='replan', offset=(0., 0., 0.)):
        live = self.waypoints(cmd14, O_prime, name, offset)
        return live, sample_dense_commands(live, cmd14)


def interpolate_rest(start, end, ticks):
    """Quintic rest-to-rest command for short fault and retreat movements."""
    from dense_motion import derivative_peaks, LIMIT_VALUES
    while True:
        u = np.arange(1, ticks+1) / ticks
        path = start + (end-start) * (u**3 * (10 + u*(-15 + 6*u)))[:, None]
        peaks = derivative_peaks(start, path)
        if np.all(peaks < LIMIT_VALUES):
            return path
        ticks = int(ticks * 1.25) + 1


def fault_metrics(origin, current):
    shift = float(np.linalg.norm(current[:3, 3] - origin[:3, 3]))
    tilt = float(np.degrees(np.arccos(np.clip(current[2, 1], -1, 1))))
    return shift, tilt
