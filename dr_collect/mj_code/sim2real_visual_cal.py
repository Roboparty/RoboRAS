"""Sim2Real visual calibration for Piper Dual-Arm in Isaac Sim 6.1.

Applied strictly in USD SessionLayer + post-render camera ISP (never mutating
frozen `scene.usdc` or wrist optical camera `T_link_camera` extrinsics):
1. `apply_sim2real_usd_calibration(stage, mode=..., profile_path=...)`:
   - Coaxially centers `/World/Robots/{left,right}/gripper_base/Visual` onto `link6`.
   - Rebinds ONLY `link3`'s silver `Piper_machined_side_plates` GeomSubset to
     `Piper_black_anodized` (preserving `link2`'s real silver side plates).
   - Tunes `Piper_black_anodized` and `Gray_photo_screen` materials.
   - Applies independent per-side 6-DOF visual deltas (`wrist_bracket_delta_6dof`)
     to the shipped 20-deg bracket & D435 housing when `RP_WRIST_MOUNT_VISUAL`
     is active, never moving `cam_{side}_wrist/cam_{side}_wrist`.
   - When `mode == 'real_matched'` and `RP_VISUAL_CAL_CAM != 'off'`, applies
     head camera micro-extrinsic delta (`cam_high_delta_6dof`) and wrist
     camera intrinsics (`wrist_camera_intrinsics`, fallback `use_right_wrist_real_fx`).
2. `apply_sim2real_runtime_calibration(ras_runtime, mode=..., profile_path=...)`:
   - Anchors `PackageRuntime.model['layer_frozen']['arms'][side]['T_link_camera']`
     using `wrist_camera_delta_6dof` (when `mode == 'real_matched'` and `RP_VISUAL_CAL_CAM != 'off'`).
3. `apply_realsense_isp(rgb_uint8, cam_name, mode=..., profile_path=...)`:
   - Per-camera white-balance / exposure / gamma curve loaded from profile.

Controlled by `RP_VISUAL_CAL` (`real_matched` default | `geometry_only` | `off`)
and `RP_VISUAL_CAL_PROFILE` (optional path override to profile JSON).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent / 'assets' / 'sim2real_cal_profile.json'
_PROFILE_CACHE: dict[tuple[str, int, int], dict] = {}

DEFAULT_ISP_PARAMS = {
    'head_camera': {'gamma': 1.0141, 'gain': [0.8945, 0.8914, 0.8734], 'offset': [-1.8, 1.43, 4.15]},
    'left_camera': {'gamma': 0.95, 'gain': [0.94, 0.96, 0.97], 'offset': [0.0, 0.0, 0.0]},
    'right_camera': {'gamma': 0.95, 'gain': [0.90, 0.92, 0.93], 'offset': [0.0, 0.0, 0.0]},
}


def _resolve_mode(mode: Optional[str]) -> str:
    val = (mode if mode is not None else os.environ.get('RP_VISUAL_CAL', 'real_matched')).strip().lower()
    if val in ('off', '0', 'false', 'none', 'legacy'):
        return 'off'
    if val in ('geom', 'geometry', 'geometry_only', 'geom_only'):
        return 'geometry_only'
    return 'real_matched'


def _load_profile(profile_path: Optional[Path | str] = None) -> dict:
    if profile_path == '':
        return {}
    raw = profile_path if profile_path is not None else os.environ.get('RP_VISUAL_CAL_PROFILE', str(DEFAULT_PROFILE_PATH))
    if not raw:
        return {}
    p = Path(raw).resolve()
    if not p.is_file():
        return {}
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    if key in _PROFILE_CACHE:
        return _PROFILE_CACHE[key]
    data = json.loads(p.read_text(encoding='utf-8'))
    _PROFILE_CACHE[key] = data
    return data


def _profile_path(profile_path=None):
    raw = os.environ.get('RP_VISUAL_CAL_PROFILE', str(DEFAULT_PROFILE_PATH)) if profile_path is None else profile_path
    return Path(raw).resolve() if raw else None


def profile_sha256(profile_path=None) -> str | None:
    p = _profile_path(profile_path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p and p.is_file() else None


def matches_target_package(scene_dir: Path, prof: dict) -> bool:
    """Return True if scene_dir matches profile target_pkg_id via path name or manifest.json id."""
    target = prof.get('target_pkg_id') if prof else None
    if not target:
        return True
    resolved = Path(scene_dir).resolve()
    if any(p.name == target for p in (resolved, *resolved.parents)):
        return True
    manifest_path = resolved / 'manifest.json'
    if manifest_path.is_file():
        try:
            manifest_id = str(json.loads(manifest_path.read_text(encoding='utf-8')).get('id', ''))
        except (OSError, ValueError, TypeError):
            manifest_id = ''
        if target in manifest_id or manifest_id == 'ras-rp-bottles-20261204-calib1204':
            return True
    return False


def _world_mat(stage: Usd.Stage, path: str) -> np.ndarray:
    prim = stage.GetPrimAtPath(path)
    return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64).T


def _se3_from_6dof(vec6) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(np.asarray(vec6[3:6], dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(vec6[0:3], dtype=np.float64)
    return T


def nominal_finger_transforms(stage, arm, side):
    """Register each visual mesh to the packaged CAD vertices; move its collider rigidly with it."""
    result = {}
    for link in ('link7', 'link8'):
        body = '/World/Robots/' + side + '/' + link
        row = arm['finger_geometry'][link]
        path = row['mesh_path']
        B = _world_mat(stage, body)
        M = np.linalg.inv(B) @ _world_mat(stage, path)
        pts = np.asarray(UsdGeom.Mesh.Get(stage, path).GetPointsAttr().Get())
        current = pts @ M[:3,:3].T + M[:3,3]
        cad = np.asarray(row['vertices_local'])
        rot, _ = Rotation.align_vectors(cad-cad.mean(0), current-current.mean(0))
        D = np.eye(4)
        D[:3,:3] = rot.as_matrix()
        D[:3,3] = cad.mean(0) - rot.apply(current.mean(0))
        if np.max(np.abs(rot.apply(current) + D[:3,3] - cad)) > 1e-6:
            raise ValueError('Finger CAD correspondence failed: ' + path)
        for mesh in Usd.PrimRange(stage.GetPrimAtPath(body)):
            if mesh.IsA(UsdGeom.Mesh):
                key = str(mesh.GetPath())
                parent = _world_mat(stage, str(mesh.GetParent().GetPath()))
                result[key] = (np.linalg.inv(parent) @ B @ D @ np.linalg.inv(B) @ _world_mat(stage,key)).tolist()
    return result


def set_finger_transforms(stage, transforms):
    for path, matrix in transforms.items():
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        attr = xf.GetPrim().GetAttribute('xformOp:transform:sim2realFinger')
        op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp(opSuffix='sim2realFinger')
        op.Set(Gf.Matrix4d(np.asarray(matrix).T.tolist()))
        xf.SetXformOpOrder([op])


def _set_shader_input(stage: Usd.Stage, shader_path: str, input_name: str, value) -> bool:
    prim = stage.GetPrimAtPath(shader_path)
    if not prim or not prim.IsValid():
        return False
    attr = prim.GetAttribute(f'inputs:{input_name}')
    if not attr or not attr.IsValid():
        return False
    attr.Set(value)
    return True


def rebind_link3_black(stage: Usd.Stage) -> dict:
    """Rebind only link3 machined side plates to Piper_black_anodized (keep link2 silver)."""
    mat_black = UsdShade.Material.Get(stage, '/World/Visual/_materials/Piper_black_anodized')
    if not mat_black:
        return {'rebound': []}
    done = []
    for p_str in (
        '/World/Robots/left/link3/Visual/link3/Piper_machined_side_plates',
        '/World/Robots/right/link3/Visual/link3_001/Piper_machined_side_plates',
    ):
        prim = stage.GetPrimAtPath(p_str)
        if prim and prim.IsValid():
            UsdShade.MaterialBindingAPI(prim).Bind(mat_black)
            done.append(p_str)
    return {'rebound': done}


def apply_bracket_6dof_visuals(stage: Usd.Stage, bracket_6dof: dict) -> dict:
    """Apply per-side rigid 6-DOF visual adjustments on bracket & D435 shell only (idempotent)."""
    applied = {}
    for side in ('left', 'right'):
        if side not in bracket_6dof:
            continue
        l6_path = f'/World/Robots/{side}/link6'
        mount_prim = stage.GetPrimAtPath(f'{l6_path}/{side}_nominal_CAD_wrist_mount')
        if not mount_prim or not mount_prim.IsValid():
            continue
        marker = mount_prim.GetAttribute('ras:sim2realBracket6DofApplied')
        if marker and marker.Get():
            applied[side] = 'already_applied'
            continue
        T_delta = _se3_from_6dof(bracket_6dof[side])
        if abs(np.linalg.det(T_delta[:3, :3]) - 1.0) > 1e-6:
            raise ValueError(f'Non-rigid bracket transform for {side}')
        for nm in (
            f'{side}_nominal_CAD_wrist_mount',
            f'cam_{side}_wrist_D435_official_body',
            f'cam_{side}_wrist_optical_glass_nominal',
            f'cam_{side}_wrist_lens_0',
            f'cam_{side}_wrist_lens_1',
            f'cam_{side}_wrist_lens_2',
            f'cam_{side}_wrist_lens_3',
        ):
            vp = stage.GetPrimAtPath(f'{l6_path}/{nm}')
            if not vp or not vp.IsValid():
                continue
            xf = UsdGeom.Xformable(vp)
            T_cur = np.asarray(xf.GetLocalTransformation(), dtype=np.float64).T
            gf_mat = Gf.Matrix4d((T_delta @ T_cur).T.tolist())
            ops = xf.GetOrderedXformOps()
            if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
                ops[0].Set(gf_mat)
            else:
                xf.ClearXformOpOrder()
                xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(gf_mat)
        mount_prim.CreateAttribute('ras:sim2realBracket6DofApplied', Sdf.ValueTypeNames.Bool, custom=True).Set(True)
        applied[side] = 'applied'
    return applied


def apply_wrist_camera_intrinsics(stage: Usd.Stage, wrist_intrinsics: dict) -> dict:
    """Apply real calibrated wrist camera pinhole intrinsics onto USD cameras (idempotent)."""
    applied = {}
    for side in ('left', 'right'):
        cfg = wrist_intrinsics.get(side)
        if not cfg:
            continue
        cam_path = f'/World/Robots/{side}/link6/cam_{side}_wrist/cam_{side}_wrist'
        cam_prim = stage.GetPrimAtPath(cam_path)
        if not cam_prim or not cam_prim.IsValid():
            continue
        marker = cam_prim.GetAttribute('ras:sim2realWristIntrinsicsApplied')
        if marker and marker.Get():
            applied[side] = 'already_applied'
            continue
        cam = UsdGeom.Camera(cam_prim)
        fl = float(cam.GetFocalLengthAttr().Get())
        rw = float(cfg['width'])
        rh = float(cfg['height'])
        fx = float(cfg['fx'])
        fy = float(cfg['fy'])
        cx = float(cfg['cx'])
        cy = float(cfg['cy'])
        f_mean = 0.5 * (fx + fy)
        ha = fl * rw / f_mean
        va = fl * rh / f_mean
        hao = (rw * 0.5 - cx) * ha / rw
        vao = (cy - rh * 0.5) * va / rh
        cam.GetHorizontalApertureAttr().Set(float(ha))
        cam.GetVerticalApertureAttr().Set(float(va))
        cam.GetHorizontalApertureOffsetAttr().Set(float(hao))
        cam.GetVerticalApertureOffsetAttr().Set(float(vao))
        if 'coeffs' in cfg:
            prefix = 'omni:lensdistortion:opencvPinhole:'
            values = dict(fx=fx, fy=fy, cx=cx, cy=cy, imageSize=Gf.Vec2i(int(rw),int(rh)))
            values.update(zip(('k1','k2','p1','p2','k3'),cfg['coeffs']))
            for name,value in values.items():
                attr=cam_prim.GetAttribute(prefix+name)
                if attr and attr.IsValid():
                    attr.Set(value)
        cam_prim.CreateAttribute('ras:sim2realWristIntrinsicsApplied', Sdf.ValueTypeNames.Bool, custom=True).Set(True)
        applied[side] = {'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy}
    return applied


def apply_sim2real_runtime_calibration(
    ras_runtime,
    *,
    mode: Optional[str] = None,
    profile_path: Optional[Path | str] = None,
) -> dict:
    """Anchor PackageRuntime wrist camera extrinsics `T_link_camera` to profile (idempotent)."""
    active = _resolve_mode(mode)
    path = _profile_path(profile_path)
    if active != 'real_matched':
        return {'applied': False, 'mode': active, 'reason': 'mode', 'profile_path': str(path) if path else None, 'profile_sha256': None}
    audit = {'profile_path': str(path) if path else None, 'profile_sha256': profile_sha256(profile_path)}
    prof = _load_profile(profile_path)
    if not prof:
        return {'applied': False, 'mode': active, 'reason': 'no_profile', **audit}
    if not matches_target_package(ras_runtime.root, prof):
        return {'applied': False, 'mode': active, 'reason': 'package_mismatch', **audit}
    if getattr(ras_runtime, '_sim2real_runtime_cal_applied', False):
        same = getattr(ras_runtime, '_sim2real_profile_sha256', None) == audit['profile_sha256']
        return {'applied': same, 'mode': active, 'status': 'already_applied' if same else 'different_profile', **audit}
    cam_on = os.environ.get('RP_VISUAL_CAL_CAM', 'on').lower() not in ('off', '0', 'false', 'none')
    arms = ras_runtime.model['layer_frozen']['arms']
    changed = False
    for side, arm in arms.items():
        if prof.get('disable_posture_gravity_flex'):
            baseline = ras_runtime.model['baseline']['arms'][side]
            baseline['posture'] = [0., 0.]
            for key in ('gravity', 'bracket'):
                if key in arm['layout']:
                    start, end = arm['layout'][key]
                    arm['x'][start:end] = [0.] * (end - start)
            changed = True
        if side in prof.get('baseline_offset_delta_rad', {}) or side in prof.get('baseline_offset_anchored_rad', {}):
            baseline = ras_runtime.model['baseline']['arms'][side]
            if side in prof.get('baseline_offset_anchored_rad', {}):
                baseline['offset'] = list(prof['baseline_offset_anchored_rad'][side])
            else:
                baseline['offset'] = (np.asarray(baseline['offset']) + prof['baseline_offset_delta_rad'][side]).tolist()
            changed = True
        if side in prof.get('gripper_mapping_mm', {}):
            ras_runtime.gripper['arms'][side]['mapping_mm'] = copy.deepcopy(prof['gripper_mapping_mm'][side])
            changed = True
        if side in prof.get('finger_offsets', {}):
            ras_runtime.gripper['arms'][side]['finger_offsets'] = copy.deepcopy(prof['finger_offsets'][side])
            changed = True
        # v3 deltas are relative to the package actually in use.
        if cam_on and 'T_link_camera_anchored' in prof:
            arm['T_link_camera'] = copy.deepcopy(prof['T_link_camera_anchored'][side])
            changed = True
        elif cam_on and side in prof.get('wrist_camera_delta_6dof', {}):
            arm['T_link_camera'] = (np.asarray(arm['T_link_camera']) @ _se3_from_6dof(prof['wrist_camera_delta_6dof'][side])).tolist()
            changed = True
    if changed:
        ras_runtime.update_cameras()
        ras_runtime._sim2real_runtime_cal_applied = True
        ras_runtime._sim2real_profile_sha256 = audit['profile_sha256']
    return {'applied': changed, 'mode': active, **audit}


def apply_sim2real_usd_calibration(
    stage: Usd.Stage,
    *,
    include_bracket_6dof: bool = True,
    mode: Optional[str] = None,
    profile_path: Optional[Path | str] = None,
) -> dict:
    """Apply Sim2Real USD visual, bracket 6-DOF, material, and camera calibration in SessionLayer."""
    active = _resolve_mode(mode)
    prof = _load_profile(profile_path)
    for matrices in prof.get('finger_mesh_local_transforms', {}).values():
        set_finger_transforms(stage, matrices)
    if active == 'off':
        return {'applied': False, 'mode': active}

    if active == 'real_matched' and not prof and profile_path != '':
        return {'applied': False, 'mode': active, 'reason': 'missing_profile'}
    out = {'applied': True, 'mode': active, 'gripper_visual': {}, 'materials': {}, 'link3_black': {}, 'bracket_6dof': {}, 'camera_cal': {}}

    # 1. Coaxially align `/World/Robots/{left,right}/gripper_base/Visual` onto `link6` (idempotent).
    for side in ('left', 'right'):
        l6_path = f'/World/Robots/{side}/link6'
        gb_path = f'/World/Robots/{side}/gripper_base'
        vis_prim = stage.GetPrimAtPath(f'{gb_path}/Visual')
        if vis_prim and vis_prim.IsValid():
            marker = vis_prim.GetAttribute('ras:sim2realGripperCentered')
            if marker and marker.Get():
                out['gripper_visual'][side] = 'already_applied'
            else:
                T_l6 = _world_mat(stage, l6_path)
                T_gb = _world_mat(stage, gb_path)
                T_l6_gb = np.linalg.inv(T_l6) @ T_gb
                xf = UsdGeom.Xformable(vis_prim)
                T_cur_local = np.asarray(xf.GetLocalTransformation(), dtype=np.float64).T
                gf_mat = Gf.Matrix4d((np.linalg.inv(T_l6_gb) @ T_cur_local).T.tolist())
                ops = xf.GetOrderedXformOps()
                if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
                    ops[0].Set(gf_mat)
                else:
                    xf.ClearXformOpOrder()
                    xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, opSuffix='sim2realVisual').Set(gf_mat)
                vis_prim.CreateAttribute('ras:sim2realGripperCentered', Sdf.ValueTypeNames.Bool, custom=True).Set(True)
                out['gripper_visual'][side] = {'removed_offset_mm': np.round(T_l6_gb[:3, 3] * 1000.0, 2).tolist()}

    # 2. Lift crushed black on Piper anodized metal + tune backdrop screen albedo + darken link3 stripe only.
    arm_shader = '/World/Visual/_materials/Piper_black_anodized/Principled_BSDF'
    if _set_shader_input(stage, arm_shader, 'diffuseColor', Gf.Vec3f(0.062, 0.064, 0.068)):
        _set_shader_input(stage, arm_shader, 'metallic', 0.28)
        _set_shader_input(stage, arm_shader, 'roughness', 0.40)
        _set_shader_input(stage, arm_shader, 'specular', 0.55)
        out['materials']['piper_black_anodized'] = 'tuned'

    wall_shader = '/World/Visual/_materials/Gray_photo_screen/Principled_BSDF'
    if _set_shader_input(stage, wall_shader, 'diffuseColor', Gf.Vec3f(0.31, 0.32, 0.31)):
        out['materials']['gray_photo_screen'] = 'tuned'

    if profile_path != '':
        out['link3_black'] = rebind_link3_black(stage)

    # 3. Apply per-side 6-DOF wrist bracket delta (when shipped mount is active).
    mount_mode = os.environ.get('RP_WRIST_MOUNT_VISUAL', 'shipped').strip().lower()
    if include_bracket_6dof and mount_mode not in ('legacy', 'off', '0', 'false', 'none') and 'wrist_bracket_delta_6dof' in prof:
        out['bracket_6dof'] = apply_bracket_6dof_visuals(stage, prof['wrist_bracket_delta_6dof'])

    # 4. Camera micro-calibration (real_matched mode only, unless disabled via RP_VISUAL_CAL_CAM=off).
    cam_flag = os.environ.get('RP_VISUAL_CAL_CAM', 'on').strip().lower()
    if active == 'real_matched' and cam_flag not in ('off', '0', 'false', 'none') and prof:
        if 'cam_high_delta_6dof' in prof:
            cam_path = '/World/Visual/cam_high/cam_high'
            cam_prim = stage.GetPrimAtPath(cam_path)
            if cam_prim and cam_prim.IsValid():
                marker = cam_prim.GetAttribute('ras:sim2realCamHighApplied')
                if not (marker and marker.Get()):
                    CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])
                    T_wh_cv0 = _world_mat(stage, cam_path) @ CV_TO_GL
                    T_wh_new_gl = T_wh_cv0 @ _se3_from_6dof(prof['cam_high_delta_6dof']) @ CV_TO_GL
                    parent_inv = np.linalg.inv(_world_mat(stage, str(cam_prim.GetParent().GetPath())))
                    xf = UsdGeom.Xformable(cam_prim)
                    op_attr = cam_prim.GetAttribute('xformOp:transform:packageRuntime')
                    op = UsdGeom.XformOp(op_attr) if op_attr else xf.AddTransformOp(opSuffix='packageRuntime')
                    op.Set(Gf.Matrix4d((parent_inv @ T_wh_new_gl).T.tolist()))
                    xf.SetXformOpOrder([op])
                    cam_prim.CreateAttribute('ras:sim2realCamHighApplied', Sdf.ValueTypeNames.Bool, custom=True).Set(True)
                    out['camera_cal']['cam_high'] = 'applied'
        if 'wrist_camera_intrinsics' in prof:
            out['camera_cal']['wrist_intrinsics'] = apply_wrist_camera_intrinsics(stage, prof['wrist_camera_intrinsics'])
        elif prof.get('use_right_wrist_real_fx', False):
            rcam_path = '/World/Robots/right/link6/cam_right_wrist/cam_right_wrist'
            rcam_prim = stage.GetPrimAtPath(rcam_path)
            if rcam_prim and rcam_prim.IsValid():
                marker = rcam_prim.GetAttribute('ras:sim2realRightFxApplied')
                if not (marker and marker.Get()):
                    fl_attr = UsdGeom.Camera(rcam_prim).GetFocalLengthAttr()
                    fl_attr.Set(float(fl_attr.Get()) * (455.09967041015625 / 443.24511465729805))
                    rcam_prim.CreateAttribute('ras:sim2realRightFxApplied', Sdf.ValueTypeNames.Bool, custom=True).Set(True)
                    out['camera_cal']['right_wrist_fx'] = 'applied'

    return out


def apply_realsense_isp(
    rgb_uint8: np.ndarray,
    cam_name: str,
    *,
    mode: Optional[str] = None,
    profile_path: Optional[Path | str] = None,
) -> np.ndarray:
    """Apply per-camera RealSense D435 white-balance, exposure, and contrast matching."""
    active = _resolve_mode(mode)
    if active != 'real_matched':
        return rgb_uint8
    if os.environ.get('RP_VISUAL_CAL_ISP', 'on').strip().lower() in ('off', '0', 'false', 'none'):
        return rgb_uint8
    prof = _load_profile(profile_path)
    isp_map = prof.get('realsense_isp', DEFAULT_ISP_PARAMS)
    cfg = isp_map.get(cam_name)
    if not cfg:
        return rgb_uint8
    gain = np.asarray(cfg['gain'], dtype=np.float32).reshape(1, 1, 3)
    offset = np.asarray(cfg['offset'], dtype=np.float32).reshape(1, 1, 3)
    gamma = float(cfg.get('gamma', 1.0))
    if np.allclose(gain, 1.0) and np.allclose(offset, 0.0) and abs(gamma - 1.0) < 1e-4:
        return rgb_uint8
    x = rgb_uint8.astype(np.float32)
    if abs(gamma - 1.0) >= 1e-4:
        x = 255.0 * np.power(np.clip(x / 255.0, 0.0, 1.0), gamma)
    y = x * gain + offset
    return np.clip(np.rint(y), 0.0, 255.0).astype(np.uint8)
