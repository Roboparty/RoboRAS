"""Episode-local RoboRAS calibration. USD is authoritative for physical geometry."""
import copy
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ('left', 'right')
HEAD = '/World/Visual/cam_high/cam_high'
CV_GL = np.diag([1., -1., -1., 1.])


def switch(value=None):
    value = os.getenv('R6_ROBORAS_DR', 'on') if value is None else value
    if value not in ('on', 'off'):
        raise ValueError(f"Invalid R6_ROBORAS_DR: {value!r}")
    return value


def sample(seed, group, skus):
    if group not in ('off', 'G1', 'G2', 'G3', 'G4', 'G5'):
        raise ValueError(group)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x52415331]))
    def tn(sigma, bound, n):
        x = rng.normal(0, sigma, n)
        while (bad := abs(x) > bound).any():
            x[bad] = rng.normal(0, sigma, bad.sum())
        return x.tolist()
    def uniform(lo, hi, n):
        return rng.uniform(lo, hi, n).tolist()
    active = group not in ('G1', 'off')
    arms, cams = {}, {}
    for side in SIDES:
        bias = tn(.002, .005, 6)
        if active:
            bias[1:5] = [0.] * 4
        span = .003 if side == 'left' else .006
        slope, zero = float(rng.uniform(.95, 1.05)), float(rng.uniform(-.0015, .0015))
        arms[side] = dict(encoder_bias_rad=bias,
            tool=dict(translation_m=uniform(-span, span, 3), rotation_vector_deg=uniform(-1, 1, 3)),
            gripper=dict(slope_scale=[slope, slope], zero_m=[zero, zero]),
            controller=dict(delay_delta_s=(rng.integers(-2, 3, 6)*.005).tolist(),
                vmax_scale=uniform(.95, 1.05, 6), amax_scale=uniform(.9, 1.1, 6),
                tau_fast_scale=uniform(.8, 1.2, 6), tau_slow_scale=uniform(.8, 1.2, 6)))
    for cam in ('head_camera', 'left_wrist', 'right_wrist'):
        high = cam == 'head_camera'
        cams[cam] = dict(focal_scale=rng.uniform(.99, 1.01))
        if high or not active:
            cams[cam].update(translation_m=tn(.002 if high else .003, .005 if high else .009, 3),
                             rotation_vector_deg=tn(.2 if high else 1., .5 if high else 3., 3))
    return dict(schema='roboras-full-dr/1', seed=int(seed), calib_group=group, arms=arms, cameras=cams,
                object_mass_scale={str(s):rng.uniform(.9, 1.1) for s in sorted(skus)})


def load_case(path, meta):
    record = path / 'roboras_dr.json'
    if not record.exists() and 'roboras_dr' not in meta:
        return None
    rec = json.loads(record.read_text())
    if rec != meta['roboras_dr'] or rec['schema'] != 'roboras-full-dr/1' or rec['seed'] != meta['seed']:
        raise ValueError('RoboRAS episode record mismatch')
    return rec


def transform(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.deg2rad(p['rotation_vector_deg'])).as_matrix()
    T[:3, 3] = p['translation_m']
    return T


def checked(got, want, tol=1e-7):
    np.testing.assert_allclose(got, want, atol=tol, rtol=1e-7)
    return np.asarray(got).tolist()


def mapping(original, change):
    out = copy.deepcopy(original)
    for i, link in enumerate(('link7', 'link8')):
        scale, zero = change['slope_scale'][i], change['zero_m'][i]
        for branch, c in out[link].items():
            if isinstance(c, dict):
                c['output_m'] = (zero + scale*np.asarray(c['output_m'])).tolist()
            elif len(c) in (2, 3):
                # Frozen SelectedC inverse unpacks a quadratic; zero curvature is linear.
                out[link][branch] = [c[0]+1000*zero, c[1]*scale, (c[2] if len(c)==3 else 0.)*scale]
            else:
                raise ValueError(f'Unknown gripper calibration: {c}')
    return out


def apply_runtime(rt, rec):
    if getattr(rt, '_full_dr', False):
        raise ValueError('RoboRAS calibration already applied')
    group = rt.model.get('_calib_dr16_applied', {}).get('group', 'off')
    if group != rec['calib_group']:
        raise ValueError(f'CalibDR16 ownership mismatch: {group}')
    rt._full_dr = True
    out = {}
    for side, r in rec['arms'].items():
        arm = rt.model['baseline']['arms'][side]
        nominal = np.asarray(arm['offset'])
        arm['offset'] = (nominal + r['encoder_bias_rad']).tolist()
        g = rt.gripper['arms'][side]
        g['mapping_mm'] = mapping(g['mapping_mm'], r['gripper'])
        cam = rec['cameras'][side+'_wrist']
        frozen = rt.model['layer_frozen']['arms'][side]
        if 'translation_m' in cam:
            frozen['T_link_camera'] = (frozen['T_link_camera'] @ transform(cam)).tolist()
        out[side] = dict(encoder_delta_rad=checked(arm['offset']-nominal, r['encoder_bias_rad']),
                         offset_rad=arm['offset'], mapping_mm=g['mapping_mm'], wrist_mount=frozen['T_link_camera'])
    return out


def apply_geometry(stage, rt, rec, cdr):
    from pxr import Gf, Sdf, UsdPhysics
    from package_runtime import joint_frame, world
    from calib_dr16_r6 import CalibDR16
    root_prim = stage.GetPrimAtPath('/World')
    if root_prim.GetAttribute('ras:roborasFullGeometry').Get() is not None:
        raise ValueError('Physical calibration already authored')
    root_prim.CreateAttribute('ras:roborasFullGeometry', Sdf.ValueTypeNames.Int64).Set(rec['seed'])
    result = {}
    for side in SIDES:
        root = '/World/Robots/'+side
        joint = lambda name: stage.GetPrimAtPath(root+'/Joints/'+name)
        mount = UsdPhysics.Joint(joint('joint6_to_gripper_base'))
        # Shake calibration defines the delta in the nominal mount frame.
        before = joint_frame(mount, 0)
        f0 = before @ transform(rec['arms'][side]['tool'])
        q = Rotation.from_matrix(f0[:3,:3]).as_quat()
        mount.GetLocalPos0Attr().Set(Gf.Vec3f(*f0[:3,3]))
        mount.GetLocalRot0Attr().Set(Gf.Quatf(q[3], *q[:3]))
        lo, hi = CalibDR16.native_limits(rt.model, side, rt.assembly['unified'][side]['semantic_limits'][:6])
        for i in range(6):
            prim = joint('joint'+str(i+1))
            prim.GetAttribute('physics:lowerLimit').Set(float(lo[i]))
            prim.GetAttribute('physics:upperLimit').Set(float(hi[i]))
        for i, link in enumerate(('link7', 'link8')):
            widths = {0., 70.}
            for c in rt.gripper['arms'][side]['mapping_mm'][link].values():
                if isinstance(c, dict):
                    widths.update(float(x)*1000 for x in c['input_m'] if 0 <= x <= .07)
                elif len(c)==3 and c[2]:
                    widths.add(float(np.clip(-c[1]/(2*c[2]),0,70)))
            vals = [rt.slides(side, w, b)[i] for w in widths for b in ('up', 'down')]
            prim = joint('joint'+str(7+i))
            for field, val, fn in [('lower', min(vals)-.002, min), ('upper', max(vals)+.002, max)]:
                a = prim.GetAttribute('physics:'+field+'Limit')
                a.Set(fn(a.Get(), val))
        result[side] = dict(mount_before=before.tolist(), mount_frame0=checked(joint_frame(mount,0), f0))
    # Write the final fixed_base, encoder home, slides, and all distal poses together.
    if cdr is not None:
        cdr_usd = cdr.apply_usd(stage, rt)
    else:
        cdr_usd = None
        for side in SIDES:
            rt.apply_feedback(side, np.zeros(6), 70. if side=='left' else 69.86)
    for side in SIDES:
        root = '/World/Robots/'+side
        for i in range(1,9):
            kind = 'angular' if i<=6 else 'linear'
            prim = stage.GetPrimAtPath(root+'/Joints/joint'+str(i))
            state = prim.GetAttribute('state:'+kind+':physics:position')
            if state:
                state.Set(prim.GetAttribute('drive:'+kind+':physics:targetPosition').Get())
        mount = UsdPhysics.Joint(stage.GetPrimAtPath(root+'/Joints/joint6_to_gripper_base'))
        result[side]['tool_local'] = checked(np.linalg.solve(world(stage,root+'/link6'), world(stage,root+'/gripper_base')),
                                            joint_frame(mount,0) @ np.linalg.inv(joint_frame(mount,1)))
    return result, cdr_usd


def author_cameras(stage, rt, rec):
    from pxr import UsdGeom
    from package_runtime import world, set_world
    if 'camera_usd' in rec or getattr(rt, '_full_cameras', False):
        raise ValueError('Camera calibration already authored')
    rt._full_cameras = True
    result = {}
    for key, spec in rec['cameras'].items():
        path = HEAD if key=='head_camera' else rt.cameras[key]['path']
        cam = UsdGeom.Camera.Get(stage,path)
        f = cam.GetFocalLengthAttr()
        nominal = f.Get()
        f.Set(nominal*spec['focal_scale'])
        # OpenCV lens schema and pinhole projection must use the same scaling.
        for axis in ('fx','fy'):
            attr = cam.GetPrim().GetAttribute('omni:lensdistortion:opencvPinhole:'+axis)
            if attr and attr.HasAuthoredValueOpinion():
                attr.Set(attr.Get()*spec['focal_scale'])
        result[key] = dict(nominal_focal=nominal, focal=checked(f.Get(),nominal*spec['focal_scale'],1e-6),
                           horizontal_aperture=cam.GetHorizontalApertureAttr().Get(),
                           vertical_aperture=cam.GetVerticalApertureAttr().Get(),
                           horizontal_offset=cam.GetHorizontalApertureOffsetAttr().Get(),
                           vertical_offset=cam.GetVerticalApertureOffsetAttr().Get())
        if key=='head_camera':
            nominal_T = world(stage,path).copy()
            target = nominal_T @ transform(spec)
            set_world(stage,path,target)
            result[key].update(nominal_world=nominal_T.tolist(), world=checked(world(stage,path),target))
    return result


def apply_render(stage, rt, rec):
    from pxr import UsdGeom
    from package_runtime import world
    out = apply_runtime(rt,rec)
    rt.update_cameras()
    for side in SIDES:
        checked(out[side]['wrist_mount'],rec['runtime'][side]['wrist_mount'])
        checked(out[side]['offset_rad'],rec['runtime'][side]['offset_rad'])
        if out[side]['mapping_mm'] != rec['runtime'][side]['mapping_mm']:
            raise ValueError('Render/physics gripper calibration mismatch')
    checked(world(stage,HEAD),rec['camera_usd']['head_camera']['world'])
    for key, info in rec['camera_usd'].items():
        cam = UsdGeom.Camera.Get(stage, HEAD if key=='head_camera' else rt.cameras[key]['path'])
        checked(cam.GetFocalLengthAttr().Get(), info['focal'])
    return out


def rendered_pose(rt, rec, calib16, name, view):
    """Recover observed CV pose from RTX; compare at the same physical link6 posture."""
    from package_runtime import world, pose
    observed = np.linalg.inv(np.asarray(view).T) @ CV_GL
    if name == 'head_camera':
        nominal = np.asarray(rec['camera_usd'][name]['nominal_world'])
        delta = np.linalg.solve(nominal, observed @ CV_GL)
        wanted = transform(rec['cameras'][name])
    else:
        side = name.split('_')[0]
        link = world(rt.stage, '/World/Robots/'+side+'/link6')
        # Strip the package's posture-dependent bracket flex at this exact frame.
        mount = np.asarray(rt.model['layer_frozen']['arms'][side]['T_link_camera'])
        flex = np.linalg.solve(link @ mount, rt.camera_from_link(side,link))
        nominal = np.asarray(rec['nominal_wrist_mount'][side])
        delta = np.linalg.solve(link @ nominal, observed) @ np.linalg.inv(flex)
        if rec['calib_group'] in ('G1','off'):
            wanted = transform(rec['cameras'][side+'_wrist'])
        else:
            row = calib16['arms'][side]
            wanted = pose(row['delta16'][10:16]) @ pose(row['b6'])
    return dict(pose_delta=checked(delta,wanted,1e-5), translation_mm=(1000*delta[:3,3]).tolist(),
                angle_deg=float(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude())))


def verify_projection(params, rec, name):
    key = name if name=='head_camera' else name.replace('_camera','_wrist')
    usd = rec['camera_usd'][key]
    ha, va = usd['horizontal_aperture'], usd['vertical_aperture']
    scales = np.abs([params[0,0], params[1,1]]) * np.array([ha, va]) / (2*usd['nominal_focal'])
    checked(scales, rec['cameras'][key]['focal_scale'], 1e-5)
    checked(params[2,:2], [2*usd['horizontal_offset']/ha, 2*usd['vertical_offset']/va], 1e-5)
    return float(scales[0])


def controller_params(model, spec):
    out = {}
    for field, key in [('vmax','vmax_scale'),('amax','amax_scale'),('fast','tau_fast_scale'),('slow','tau_slow_scale')]:
        out[field] = getattr(model,field)*np.asarray(spec[key])
    out['delay'] = np.maximum(0,model.delay+np.asarray(spec['delay_delta_s']))
    return out


def apply_controls(controllers, grippers, rt, rec):
    out = {}
    if getattr(rt, '_full_controls', False):
        raise ValueError('Controller calibration already applied')
    rt._full_controls = True
    for side, ctrl in controllers.items():
        if ctrl.grid_ticks or ctrl.commands:
            raise ValueError('Controller must be fresh')
        model = ctrl.model
        params = controller_params(model, rec['arms'][side]['controller'])
        nominal = {k:getattr(model,k).tolist() for k in params}
        for key,val in params.items():
            getattr(model,key)[:] = val
        grippers[side].arm = copy.deepcopy(rt.gripper['arms'][side])
        out[side] = dict(nominal=nominal, effective={k:checked(getattr(model,k),v) for k,v in params.items()},
                         mapping_mm=grippers[side].arm['mapping_mm'])
    return out


def verify_mj(model, rec):
    out = dict(tool_local={}, bottles={})
    for side in SIDES:
        body = model.body(side+'_gripper_base')
        T = np.eye(4)
        T[:3,3] = body.pos
        T[:3,:3] = Rotation.from_quat(np.roll(body.quat,-1)).as_matrix()
        out['tool_local'][side] = checked(T,rec['geometry'][side]['tool_local'])
    for sku, values in rec['mass_usd'].items():
        body = model.body('Bottle_'+sku)
        out['bottles'][sku] = dict(mass=checked(body.mass[0],values['mass']),
                                   inertia=checked(body.inertia,values['inertia'],1e-10))
    return out
