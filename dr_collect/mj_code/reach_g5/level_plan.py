"""Compute joint-space waypoints from the supplied USD axes and joint limits."""
import argparse
import os
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation


def joint_frame(joint, i):
    q = joint.GetAttribute(f"physics:localRot{i}").Get()
    m=np.eye(4)
    m[:3,:3]=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
    m[:3,3]=joint.GetAttribute(f"physics:localPos{i}").Get()
    return m


def plan(stage_path, out, arm, fruit, bin_xy, pitch, depth, lateral, wrist_roll, deposit="drop",
         grasp_height=.071, release_height=.092, inner_half_size=(.116,.076), carry_height=.255, lower_segments=1, approach_distance=.115, horizontal=False,
         approach_yaw_offset=0., place_pitch=None, start_q=None, retract_distance=.125, placement_yaw_offset=0.,
         release_hold_steps=0, smooth_motion=False, placement_tcp_offset_m=0.,
         sku=None, basket_kind=None, grasp_height_mm=None, coordinates=None, steady_partner=None):
    steady_lift = bool((sku in (8, 16)) or steady_partner)
    if horizontal and abs(wrist_roll % 180.)>1e-6:
        raise ValueError("Level entry requires the two fingers at matching height")
    if sku is not None or basket_kind is not None or grasp_height_mm is not None:
        # v3 SKU whitelist + per-bottle grasp band (Piper 70 mm). Never degrade: raise.
        if sku is None or basket_kind is None or grasp_height_mm is None:
            raise ValueError("sku, basket_kind and grasp_height_mm must be given together")
        import v3_config
        v3_config.check_grasp_height(int(sku), str(basket_kind), float(grasp_height_mm))
    import smooth_motion as sm
    stage=Usd.Stage.Open(str(stage_path.resolve()))
    root=f"/World/Robots/{arm}/Joints/"
    joints=[stage.GetPrimAtPath(root+f'joint{i}') for i in range(1,7)]
    fixed=stage.GetPrimAtPath(root+'fixed_base')
    base=joint_frame(fixed,0)@np.linalg.inv(joint_frame(fixed,1))
    t0=[joint_frame(j,0) for j in joints]
    ti=[np.linalg.inv(joint_frame(j,1)) for j in joints]
    wrist=stage.GetPrimAtPath(root+'joint6_to_gripper_base')
    tool=joint_frame(wrist,0)@np.linalg.inv(joint_frame(wrist,1))
    j7_p, j8_p = stage.GetPrimAtPath(root + 'joint7'), stage.GetPrimAtPath(root + 'joint8')
    lo7, hi7 = float(j7_p.GetAttribute('physics:lowerLimit').Get()), float(j7_p.GetAttribute('physics:upperLimit').Get())
    lo8, hi8 = float(j8_p.GetAttribute('physics:lowerLimit').Get()), float(j8_p.GetAttribute('physics:upperLimit').Get())
    c0_sync = float(np.clip(hi7 + lo8, 2.0 * lo7 + 1e-4, 2.0 * hi8 - 1e-4))
    tip=np.eye(4);tip[:3,3]=[0.0, -0.5 * c0_sync, .1358]
    tool=tool@tip
    usd_limits=np.deg2rad([[j.GetAttribute(f'physics:{k}Limit').Get() for j in joints] for k in ('lower','upper')])
    limits=usd_limits if coordinates is None else coordinates.limits.T
    def fk(q):
        t=base.copy()
        native_q = q if coordinates is None else coordinates.forward(q)
        for a,u,v in zip(native_q,t0,ti):
            z=np.eye(4); c,s=np.cos(a),np.sin(a);z[:2,:2]=[[c,-s],[s,c]]
            t=t@u@z@v
        return t@tool
    def goal_rotation(position, tilt_deg, yaw_offset=0.):
        r=np.r_[position[:2]-base[:2,3],0];r/=np.linalg.norm(r)
        r=Rotation.from_euler('z',yaw_offset,degrees=True).apply(r)
        tilt=np.deg2rad(tilt_deg)
        d=np.sin(tilt)*r+np.array([0,0,-np.cos(tilt)])
        y=np.cross([0,0,1],r)
        orient=np.column_stack((np.cross(y,d),y,d))
        return orient@Rotation.from_euler('z',wrist_roll,degrees=True).as_matrix()
    def solve(q, p, rot):
        def err(a):
            pose=fk(a)
            return np.r_[8*(pose[:3,3]-p),Rotation.from_matrix(rot@pose[:3,:3].T).as_rotvec(),.001*(a-q)]
        best=None
        j1 = float(np.arctan2(p[1] - base[1, 3], p[0] - base[0, 3]))
        restarts = [
            q,
            np.deg2rad([0,50,-65,0,25,0]),
            np.deg2rad([0,80,-50,0,55,0]),
            np.r_[j1, np.deg2rad([35,-90,0,55,0])],
            np.r_[j1, np.deg2rad([60,-80,0,65,0])],
        ]
        for restart in restarts:
            sol=least_squares(err,np.clip(restart,limits[0]+1e-8,limits[1]-1e-8),bounds=limits,max_nfev=200)
            if best is None or np.linalg.norm(err(sol.x)[:6])<np.linalg.norm(err(best)[:6]):best=sol.x
            if np.linalg.norm(err(best)[:6])<.012:break
        res=err(best)
        pos_tol, rot_tol = 8 * .003, .035  # translation in err() is weighted by 8
        def accepted(r):
            return (np.isfinite(r).all() and np.linalg.norm(r[:3]) <= pos_tol
                    and np.linalg.norm(r[3:6]) <= rot_tol)
        if not accepted(res):
            def squared_ratios(angles):
                r = err(angles)
                return np.array([(r[:3] @ r[:3]) / pos_tol**2,
                                 (r[3:6] @ r[3:6]) / rot_tol**2])
            # Minimize the larger fraction of the two independent FK tolerances (1312-hayfung-rp121-g3-ik).
            initial = np.r_[best, max(squared_ratios(best))]
            refined = minimize(lambda z: z[-1], initial, method='SLSQP',
                               bounds=[*zip(*limits), (0., None)],
                               constraints=[dict(type='ineq', fun=lambda z: z[-1] - squared_ratios(z[:-1]))],
                               options=dict(ftol=1e-11, maxiter=120))
            angles = refined.x[:-1]
            if (not np.isfinite(angles).all() or np.any(angles < limits[0])
                    or np.any(angles > limits[1]) or not accepted(err(angles))):
                raise ValueError(f'Unreachable {p}: {res[:6]} (SLSQP failed)')
            best = angles
        native_best = best if coordinates is None else coordinates.forward(best)
        if np.any(native_best < usd_limits[0]-1e-7) or np.any(native_best > usd_limits[1]+1e-7):
            raise ValueError('IK solution outside native USD joint limits')
        return best
    xf=UsdGeom.XformCache()
    apple=stage.GetPrimAtPath('/World/Objects/'+fruit)
    origin=np.asarray(xf.GetLocalToWorldTransform(apple).ExtractTranslation())
    p=origin+[0,0,grasp_height]
    u=goal_rotation(p,pitch,approach_yaw_offset)
    d=u[:,2]
    grasp=p+d*depth+u[:,0]*lateral
    entry_dir=d.copy()
    if horizontal:
        entry_dir[2]=0.
        entry_dir/=np.linalg.norm(entry_dir)
    hover=grasp-entry_dir*approach_distance
    if horizontal:
        # InSpatio kernel: enter level approach directly after ready without pregrasp_hold idle pause.
        # Add a level pre-hover waypoint behind hover so Z-axis PD lag settles before approach.
        pre_hover = hover - entry_dir * 0.030
        ready_segs = [('ready', 55, pre_hover, u, .07), ('pregrasp', 60, hover, u, .07)]
        approach = [('approach', 15, hover + (grasp - hover) * (i / 6), u, .07) for i in range(1, 7)]
    else:
        ready_segs = [('ready', 70, hover, u, .07)]
        approach=[('approach',110,grasp,u,.07)]
    destination=np.r_[bin_xy,carry_height]; turn=goal_rotation(destination,pitch if place_pitch is None else place_pitch,placement_yaw_offset)
    # Deeper entry moves the bottle center back along the tool axis. Carry
    # that offset through the deposit so the bottle keeps its original slot.
    placement_offset = turn[:, 2] * placement_tcp_offset_m
    destination += placement_offset
    if deposit == "seat":
        # Rest the object on the real floor before opening. Withdraw along the
        # finger axis to prevent the open fingertips from carrying the fruit.
        seat=np.r_[bin_xy,release_height] + placement_offset
        retract=seat-turn[:,2]*retract_distance+np.array([0.0,0.0,0.040])
        lower=[('lower',max(1,145//lower_segments),
                destination+(seat-destination)*(i/lower_segments),turn,0.0)
               for i in range(1,lower_segments+1)]
        if smooth_motion:
            # hayfung timing: release ramp then a closed-loop still hold (physics.py
            # extends it until opening >= 69.5 mm and the bottle is free).
            hold = [('release_hold', max(int(release_hold_steps), sm.RELEASE_HOLD_MIN_TICKS), seat, turn, .07)]
            close_cmd = ('close', sm.width_ramp_ticks(sm.GRIPPER_OPEN_M, sm.GRIPPER_CLOSED_CMD_M),
                         grasp, u, sm.GRIPPER_CLOSED_CMD_M)
            close_hold_steps = sm.CLOSE_HOLD_MIN_TICKS
        else:
            hold = [('release_hold', release_hold_steps, seat, turn, .07)] if release_hold_steps else []
            close_cmd = ('close', 72, grasp, u, 0.0)
            close_hold_steps = 15
        retreat_segments = 5 if smooth_motion else 1
        withdrawal = [
            ('retreat', 110, seat+(retract-seat)*(i/retreat_segments), turn, .07)
            for i in range(1, retreat_segments+1)
        ]
        instructions = [
            *ready_segs, *approach, close_cmd,
            ("close_hold", close_hold_steps, grasp, u, 0.0),
            *[('lift', 170, grasp+[0,0,z], u, 0.0) for z in
              ((.005,.015,.035,.065,.11,.167) if steady_lift and os.getenv('REACH_VERTICAL','1')=='1' else (.167,))],
            ('carry', 200, destination, turn, 0.0), *lower,
            ('release', 100, seat, turn, .07), *hold, *withdrawal,
            ('settle', 30, retract, turn, .07),
        ]
    else:
        instructions = [
            *ready_segs, *approach,
            ('close',72,grasp,u,0.0),('lift',140,grasp+[0,0,.167],u,0.0),
            ('carry',180,destination,turn,0.0),('lower',80,destination+[0,0,-.054],turn,0.0),
            ('release',64,destination+[0,0,-.054],turn,.07),('retreat',90,destination+[0,0,.033],turn,.07),
            ('settle',100,destination+[0,0,.033],turn,.07),
        ]
    q_init=np.zeros(6) if start_q is None else np.asarray(start_q)
    q=q_init; rows=[]
    for idx_i, (phase,steps,xyz,orientation,width) in enumerate(instructions):
        previous=q
        try:
            q=solve(q,xyz,orientation)
            if horizontal and (phase in ("approach","close") or (phase=="pregrasp" and rows)) and np.max(abs(q-previous))>.45:
                raise ValueError("joint branch changes during the level entry")
        except ValueError as error:
            if horizontal and phase == "pregrasp":
                try:
                    q = solve(q_init, xyz, orientation)
                    if rows and np.max(abs(q-previous))>.45:
                        raise ValueError("joint branch changes during the level entry")
                except ValueError:
                    raise ValueError(f"{phase}: {error}") from error
            elif horizontal and phase == "ready" and idx_i == 0 and len(ready_segs) > 1:
                # pre_hover 30 mm back was outside reach; try shorter level lead-ins or fall back to direct hover
                solved = None
                for d_back in (0.025, 0.020, 0.012, 0.006, 0.003):
                    try:
                        xyz = hover - entry_dir * d_back
                        solved = solve(previous, xyz, orientation)
                        break
                    except ValueError:
                        continue
                if solved is None:
                    q = previous
                    continue
                q = solved
            else:
                raise ValueError(f"{phase}: {error}") from error
        rows.append(dict(phase=phase,steps=int(steps),q=q.tolist(),width=width,tcp=xyz.tolist()))

    timing = None
    if smooth_motion:
        # v3 / InSpatio kernel: adaptive limits on the largest joint displacement
        # (free 0.9 rad/s, approach/lower 0.3 rad/s) with clamped cubic splines whose
        # commanded peak speed is verified; no pregrasp_hold, ready -> level approach.
        if any(r['phase'] == 'pregrasp_hold' for r in rows):
            raise ValueError('pregrasp_hold must not appear in a v3 smooth plan')
        timing = sm.retime_rows(q_init, rows)
    result=dict(arm=arm,fruit=fruit,bin_xy=list(bin_xy),pitch=pitch,depth=depth,lateral=lateral,
                roll=wrist_roll,deposit=deposit,source_can=origin.tolist(),inner_half_size=list(inner_half_size),phases=rows)
    result['coordinate_space'] = 'usd_native_radians' if coordinates is None else coordinates.metadata()['command_observation_space']
    if horizontal:
        result.update(approach_mode="horizontal", approach_distance_m=approach_distance,
                      planned_approach_direction_world=entry_dir.tolist(),
                      approach_tool_axis_world=d.tolist(), approach_yaw_offset_deg=approach_yaw_offset,
                      placement_pitch_deg=pitch if place_pitch is None else place_pitch,
                      placement_yaw_offset_deg=placement_yaw_offset,
                      release_height_m=float(release_height),
                      release_tcp_height_m=float(release_height + placement_offset[2]),
                      retract_distance_m=retract_distance,
                      grasp_tcp_tool_offset_m=.1358)
    if smooth_motion:
        result["smooth_motion"] = True
        result["motion_kernel"] = dict(
            schema="rp-ras-v3-motion/1", spline="CubicSpline(bc_type='clamped')", hz=sm.HZ,
            free_phases=list(sm.FREE_PHASES), free_vmax_rad_s=sm.VMAX_FREE,
            contact_phases=list(sm.CONTACT_PHASES), contact_vmax_rad_s=sm.VMAX_CONTACT,
            duration_rule="max(0.5, 1.875*delta/vmax) s", gripper_ramp_speed_m_s=sm.GRIPPER_RAMP_SPEED_M_S,
            close_hold=dict(min_ticks=sm.CLOSE_HOLD_MIN_TICKS, confirm_ticks=sm.CLOSE_HOLD_CONFIRM_TICKS,
                            max_ticks=sm.CLOSE_HOLD_MAX_TICKS),
            release_hold=dict(min_ticks=sm.RELEASE_HOLD_MIN_TICKS, confirm_ticks=sm.RELEASE_HOLD_CONFIRM_TICKS,
                              max_ticks=sm.RELEASE_HOLD_MAX_TICKS),
            pregrasp_hold=False, timing=timing)
    if sku is not None:
        result.update(v3_sku=int(sku), basket_kind=str(basket_kind), grasp_height_mm=float(grasp_height_mm))
        result['steady_lift'] = steady_lift
        result['steady_partner_lift'] = bool(steady_partner)
    if placement_tcp_offset_m:
        result["placement_tcp_offset_m"] = placement_tcp_offset_m
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2),'utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--arm',default='right');p.add_argument('--fruit',default='green_apple')
    p.add_argument('--bin-xy',type=float,nargs=2,default=(.47,-.30))
    p.add_argument('--pitch',type=float,default=30.);p.add_argument('--depth',type=float,default=.009)
    p.add_argument('--lateral',type=float,default=0.);p.add_argument('--roll',type=float,default=0.)
    p.add_argument('--deposit',choices=['drop','seat'],default='drop')
    a=p.parse_args();plan(a.stage,a.out,a.arm,a.fruit,a.bin_xy,a.pitch,a.depth,a.lateral,a.roll,a.deposit)
