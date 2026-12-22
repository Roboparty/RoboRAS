"""Isaac Sim 6.1 verification & pass/fail gate on unseen holdout spot-check poses."""
from __future__ import annotations

import argparse
import importlib
import table_edge
import json
import os
import sys
import subprocess
import time
import tempfile
from pathlib import Path

import cv2
import numpy as np

RENDER_WH = (640, 360)
CAMERAS = {
    'head_camera': '/World/Visual/cam_high/cam_high',
    'left_camera': '/World/Robots/left/link6/cam_left_wrist/cam_left_wrist',
    'right_camera': '/World/Robots/right/link6/cam_right_wrist/cam_right_wrist',
}
REAL_CAM_MAP = [('head_camera', 'head'), ('left_camera', 'left_wrist'), ('right_camera', 'right_wrist')]


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-dir', type=Path, required=True)
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--out-dir', type=Path, required=True)
    _bundle_root = Path(__file__).resolve().parents[2]
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--subframes', type=int, default=4)
    ap.add_argument('--cal-projection-check', action='store_true',help='Compare analytical projection to rendered home/cal table edges only')
    ap.add_argument('--promote-to', type=Path, default=None, help='Promote profile JSON here if all holdout & safety gates PASS')
    ap.add_argument('--wrist-pass-tolerances',type=Path)
    ap.add_argument('--daily-recal', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--check-thresholds', type=Path)
    ap.add_argument('--base-profile', type=Path, default=Path(__file__).resolve().parents[1]/'assets/sim2real_cal_profile.json')
    args = ap.parse_args()
    if args.promote_to:
        importlib.import_module('4_daily_recal_guard').safe_output(args.promote_to,args.base_profile)
    if args.daily_recal and args.check_only:
        raise ValueError('Choose one of --daily-recal or --check-only')
    if args.check_only:
        if args.promote_to or args.cal_projection_check:
            raise ValueError('Check-only verification cannot promote or run projection-only checks')
        if args.profile is not None:
            raise ValueError('--check-only cannot combine with --profile')
        args.profile = args.base_profile
        os.environ.update(RP_VISUAL_CAL_ISP='off',RP_VISUAL_CAL_CAM='on',RP_WRIST_MOUNT_VISUAL='shipped')
    elif args.profile is None:
        ap.error('--profile is required unless --check-only is set')
    if args.daily_recal:
        if args.promote_to or args.cal_projection_check:
            raise ValueError('Daily verification cannot promote or run projection-only checks')
        os.environ.update(RP_VISUAL_CAL_ISP='off',RP_VISUAL_CAL_CAM='on',RP_WRIST_MOUNT_VISUAL='shipped')
    return args


ARGS = _parse_args()

from isaacsim import SimulationApp

app = SimulationApp(
    {
        'headless': True,
        'active_gpu': ARGS.gpu,
        'physics_gpu': int(os.environ.get('RP_PHYSICS_GPU', ARGS.gpu)),
        'multi_gpu': False,
        'limit_cpu_threads': int(os.environ.get('RP_KIT_THREADS', '16')),
        'renderer': 'RaytracedLighting',
        'width': RENDER_WH[0],
        'height': RENDER_WH[1],
        'extra_args': [
            '--portable-root',
            os.environ.get('RP_PORTABLE_ROOT', str(Path(__file__).resolve().parents[1] / 'runtime/portable')),
            '--/rtx-transient/resourcemanager/texturestreaming/enabled=false',
        ],
    },
    experience=os.environ.get('BYC_KIT', ''),
)

import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from pxr import Usd, UsdGeom, UsdShade
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

PKG_DIR = ARGS.pkg.resolve()
R6_SCENE_DIR = PKG_DIR / 'scene'
MJ_CODE = Path(__file__).resolve().parents[1]
for _p in (MJ_CODE, PKG_DIR / 'code/v3_helpers', PKG_DIR / 'code', R6_SCENE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from camera_sync import CV_TO_GL, take_matching_frames
from gripper_geometry import restore_finger_assembly
from head_camera_visibility import hide_head_camera_visuals
from package_runtime import PackageRuntime, set_world, world as pr_world
from sim2real_visual_cal import (
    apply_bracket_6dof_visuals,
    apply_sim2real_runtime_calibration,
    apply_sim2real_usd_calibration,
    apply_wrist_camera_intrinsics,
    rebind_link3_black,
)
from wrist_mount_visual import apply_shipped_wrist_mount_visuals


def se3_from_6dof(vec6):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(np.asarray(vec6[3:6], dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(vec6[0:3], dtype=np.float64)
    return T


geo = importlib.import_module('2_solve_alignment')


class VerifySession:
    def __init__(self, rt_subframes=4):
        self.rt_subframes = rt_subframes
        self.ctx = omni.usd.get_context()
        self.stage = None
        self.rt = None
        self.products, self.sensors = {}, {}
        self.last_frame = dict.fromkeys(CAMERAS, -1)

    def _teardown(self):
        for cam_anns in self.sensors.values():
            for ann in cam_anns.values():
                try:
                    ann.detach()
                except Exception:
                    pass
        for prod in self.products.values():
            try:
                prod.destroy()
            except Exception:
                pass
        self.sensors, self.products = {}, {}

    def _frame_number(self, name):
        try:
            ht = getattr(self.products[name], 'hydra_texture', None)
            if ht is not None:
                info = ht.get_frame_info()
                fn = info.get('frame_number') if isinstance(info, dict) else None
                if isinstance(fn, int) and fn >= 0:
                    return int(fn)
        except Exception:
            pass
        return -1

    def open_variant(self, *, use_shipped_mount=True, profile=None, profile_path=None):
        self._teardown()
        self.ctx.open_stage(str(R6_SCENE_DIR / 'scene.usdc'))
        for _ in range(10):
            app.update()
        self.stage = self.ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.table_yz = table_edge.top_back_edge(self.stage)
        if profile and 'table_edge_world_m' in profile:
            np.testing.assert_allclose(self.table_yz,profile['table_edge_world_m'],rtol=0,atol=1e-9)

        hide_head_camera_visuals(self.stage)
        restore_finger_assembly(self.stage, R6_SCENE_DIR)
        if use_shipped_mount:
            apply_shipped_wrist_mount_visuals(self.stage)
        mode = 'off' if profile is None else 'real_matched'
        if profile_path is not None:
            if profile != json.loads(Path(profile_path).read_bytes()):
                raise ValueError('Profile dict differs from supplied file')
        elif profile is not None:
            with tempfile.NamedTemporaryFile(mode='w',suffix='.json',dir=ARGS.out_dir,delete=False,encoding='utf-8') as f:
                json.dump(profile,f,allow_nan=False)
                profile_path = Path(f.name)
        usd_status = apply_sim2real_usd_calibration(self.stage, mode=mode, profile_path=profile_path)
        if profile is not None and not usd_status['applied']:
            raise ValueError(f'USD calibration inactive: {usd_status}')
        reference = R6_SCENE_DIR
        if profile is None and (reference/'manifest.json.orig.bak').is_file():
            # The original manifest authenticates both backed-up JSONs and unchanged files.
            self.reference_dir = tempfile.TemporaryDirectory(dir=ARGS.out_dir)
            root = Path(self.reference_dir.name)
            (root/'calibration').mkdir()
            for src in [reference/n for n in ('manifest.json','assembly.json','cameras.json')] + list((reference/'calibration').glob('*.json')):
                saved = src.with_name(src.name+'.orig.bak')
                (root/src.relative_to(reference)).symlink_to(saved if saved.exists() else src)
            reference = root
        self.rt = PackageRuntime(self.stage, reference, allow_unaccepted=True)
        status = apply_sim2real_runtime_calibration(self.rt, mode=mode, profile_path=profile_path)
        if profile and not status['applied']:
            raise ValueError(f'Runtime override inactive: {status}')
        self.meshes = {}
        if use_shipped_mount:
            for side in ('left','right'):
                for link in geo.DARK_LINKS:
                    path=f'/World/Robots/{side}/{link}'
                    ex=('nominal_CAD_wrist_mount','D435_official_body','optical_glass','_lens_') if link=='link6' else ()
                    self.meshes[side,link]=geo.load_link_meshes(self.stage,self.stage.GetPrimAtPath(path),ex)[1]
                items=[]
                for sub in (f'{side}_nominal_CAD_wrist_mount',f'cam_{side}_wrist_D435_official_body'):
                    path=f'/World/Robots/{side}/link6/{sub}'
                    T=np.linalg.inv(pr_world(self.stage,f'/World/Robots/{side}/link6')) @ pr_world(self.stage,path)
                    for pts,tri in geo.load_link_meshes(self.stage,self.stage.GetPrimAtPath(path))[1]:
                        items.append((pts @ T[:3,:3].T+T[:3,3],tri))
                self.meshes[side,'white']=items
        rep.set_global_seed(42)
        rep.orchestrator.set_capture_on_play(False)
        for name, path in CAMERAS.items():
            prod = rep.create.render_product(path, RENDER_WH)
            self.products[name] = prod
            self.sensors[name] = {k: rep.AnnotatorRegistry.get_annotator(k) for k in ('rgb', 'CameraParams')}
            for ann in self.sensors[name].values():
                ann.attach(prod)
        for _ in range(6):
            app.update()
        ready = set()
        for _ in range(180):
            ready.clear()
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0, pause_timeline=True, wait_for_render=True)
            app.update()
            for name in self.products:
                try:
                    rgb = np.asarray(self.sensors[name]['rgb'].get_data())
                    params = self.sensors[name]['CameraParams'].get_data()
                    fn = self._frame_number(name)
                    if rgb.shape[:2] == (RENDER_WH[1], RENDER_WH[0]) and isinstance(params, dict) and 'cameraViewTransform' in params and fn >= 0:
                        ready.add(name)
                except Exception:
                    pass
            if len(ready) == len(self.products):
                break
            time.sleep(0.05)
        if len(ready) != len(self.products):
            raise RuntimeError(f'Warmup incomplete: {ready}')
        for name in self.products:
            self.last_frame[name] = int(self._frame_number(name))

    def render_raw(self, arm_states, profile=None, is_first=False, measurements=None):

        for side in ('left', 'right'):
            q = np.asarray(arm_states[side]['q_rad'], dtype=np.float64).copy()
            if profile is not None and 'q_zero_delta_rad' in profile:
                q += np.asarray(profile['q_zero_delta_rad'][side], dtype=np.float64)
            self.rt.apply_feedback(side, q, float(arm_states[side]['gripper_m']) * 1000.0)
            if profile is not None and 'base_delta_6dof' in profile:
                Tb = se3_from_6dof(profile['base_delta_6dof'][side])
                if not np.allclose(Tb, np.eye(4)):
                    for lnk in ['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'gripper_base', 'link7', 'link8']:
                        p = f'/World/Robots/{side}/{lnk}'
                        set_world(self.stage, p, Tb @ pr_world(self.stage, p))
                    self.rt.update_cameras()

        for side in ('left', 'right'):
            T_l6 = pr_world(self.stage, f'/World/Robots/{side}/link6')
            diff = float(np.max(np.abs(pr_world(self.stage, CAMERAS[f'{side}_camera']) - (self.rt.camera_from_link(side, T_l6) @ CV_TO_GL))))
            assert diff < 1e-6, f'{side} wrist optical camera modified: {diff}'

        xc = UsdGeom.XformCache()
        expected = {n: np.asarray(xc.GetLocalToWorldTransform(self.stage.GetPrimAtPath(p)), dtype=float).T @ CV_TO_GL for n, p in CAMERAS.items()}
        if measurements is not None:
            Kh=np.array(self.rt.cameras['high']['authored_pinhole']['pinhole_K'])/2.
            Kh[2,2]=1.
            head_inv=np.linalg.inv(expected['head_camera'])
            for side in ('left','right'):
                mat={l:pr_world(self.stage,f'/World/Robots/{side}/{l}') for l in geo.DARK_LINKS}
                dark=geo.rasterize_solid([(mat[l],self.meshes[side,l]) for l in mat],head_inv,Kh)
                white=geo.rasterize_solid([(mat['link6'],self.meshes[side,'white'])],head_inv,Kh)
                c=f'{side}_camera'
                cam_prim=self.stage.GetPrimAtPath(CAMERAS[c])
                cam=UsdGeom.Camera(cam_prim)
                ha,va=cam.GetHorizontalApertureAttr().Get(),cam.GetVerticalApertureAttr().Get()
                fl=cam.GetFocalLengthAttr().Get()
                K=np.array([[fl*640/ha,0,320-cam.GetHorizontalApertureOffsetAttr().Get()*640/ha],[0,fl*360/va,180+cam.GetVerticalApertureOffsetAttr().Get()*360/va],[0,0,1]],dtype=np.float64)
                D=None
                dist_model=cam_prim.GetAttribute('omni:lensdistortion:model')
                if dist_model and dist_model.Get()=='opencvPinhole':
                    img_sz=cam_prim.GetAttribute('omni:lensdistortion:opencvPinhole:imageSize').Get()
                    iw=float(img_sz[0]) if img_sz else 640.
                    ih=float(img_sz[1]) if img_sz else 360.
                    sx,sy=640./iw,360./ih
                    fx_d=float(cam_prim.GetAttribute('omni:lensdistortion:opencvPinhole:fx').Get())*sx
                    fy_d=float(cam_prim.GetAttribute('omni:lensdistortion:opencvPinhole:fy').Get())*sy
                    cx_d=float(cam_prim.GetAttribute('omni:lensdistortion:opencvPinhole:cx').Get())*sx
                    cy_d=float(cam_prim.GetAttribute('omni:lensdistortion:opencvPinhole:cy').Get())*sy
                    K=np.array([[fx_d,0.,cx_d],[0.,fy_d,cy_d],[0.,0.,1.]],dtype=np.float64)
                    D=np.array([float(cam_prim.GetAttribute(f'omni:lensdistortion:opencvPinhole:{nm}').Get() or 0.)
                                for nm in ('k1','k2','p1','p2','k3')],dtype=np.float64)
                before=white
                if profile and side in profile.get('wrist_bracket_delta_6dof',{}):
                    undo=np.linalg.inv(se3_from_6dof(profile['wrist_bracket_delta_6dof'][side]))
                    before=geo.rasterize_solid([(mat['link6'] @ undo,self.meshes[side,'white'])],head_inv,Kh)
                measurements[side]=(dark,white,table_edge.project(self.table_yz,expected[c],K,dist_coeffs=D),before)
        if is_first:
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0, pause_timeline=True, wait_for_render=True)
            for name in self.products:
                self.last_frame[name] = max(self.last_frame[name], self._frame_number(name))

        def _render():
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0, pause_timeline=True, wait_for_render=True)
            return {n: (self._frame_number(n), p['cameraViewTransform'], (p, np.array(self.sensors[n]['rgb'].get_data(), copy=True))) for n in CAMERAS for p in (self.sensors[n]['CameraParams'].get_data(),)}

        frames, _ = take_matching_frames(expected, self.last_frame, _render)
        out = {}
        for ck, (fn, _, (_, fr)) in frames.items():
            out[ck] = np.array(fr[:, :, :3], copy=True)
            self.last_frame[ck] = int(fn)
        return out


def _clean_wrist_mask(rgb: np.ndarray) -> np.ndarray:
    """Keep clean white table / gray screen / dark finger pixels, excluding Charuco black-white checkerboard tiles."""
    g = rgb.mean(axis=2)
    spread = rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32)
    bright_table = (g > 135) & (spread < 28)
    # Exclude high-frequency checkerboard regions via local std/gradient
    gx = np.abs(np.diff(g.astype(np.float32), axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g.astype(np.float32), axis=0, prepend=g[:1, :]))
    smooth = cv2.dilate(((gx + gy) > 12).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    yy = np.arange(rgb.shape[0])[:, None]
    fingers = (yy >= 275) & (g < 70) & (spread < 22)
    return (bright_table & smooth) | fingers


def fit_isp_clean_cal(raw_sim_by_pose, real_bgr_by_pose, cal_poses):
    H, W = 360, 640
    head_roi = np.zeros((H, W), dtype=bool)
    head_roi[15:70, 20:180] = True
    head_roi[15:70, 460:620] = True
    head_roi[195:245, 20:170] = True
    head_roi[195:245, 470:620] = True
    head_roi[90:155, 60:150] = True
    head_roi[90:155, 490:580] = True

    isp = {}
    qs = np.linspace(10, 90, 17)
    for ck, _ in REAL_CAM_MAP:
        s_list, r_list = [], []
        for p in cal_poses:
            sr = raw_sim_by_pose[p][ck].astype(np.float32)
            rr = cv2.cvtColor(real_bgr_by_pose[p][ck], cv2.COLOR_BGR2RGB).astype(np.float32)
            if ck == 'head_camera':
                s_list.append(sr[head_roi])
                r_list.append(rr[head_roi])
            else:
                mr = _clean_wrist_mask(rr)
                ms = _clean_wrist_mask(sr)
                if mr.sum() > 1500 and ms.sum() > 1500:
                    s_list.append(sr[ms])
                    r_list.append(rr[mr])
        sq = np.percentile(np.concatenate(s_list, axis=0), qs, axis=0)
        rq = np.percentile(np.concatenate(r_list, axis=0), qs, axis=0)

        def loss(v):
            gamma = float(np.clip(v[0], 0.65, 1.30))
            gain = np.clip(v[1:4], 0.60, 1.65)
            off = np.clip(v[4:7], -35.0, 40.0)
            pred = 255.0 * np.power(np.clip(sq / 255.0, 0.0, 1.0), gamma) * gain + off
            return float(np.mean(np.abs(pred - rq))) + 0.03 * float(np.sum((v - np.array([1, 1, 1, 1, 0, 0, 0])) ** 2))

        v = minimize(loss, np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), method='Powell', options={'maxfev': 600}).x
        isp[ck] = {
            'gamma': round(float(np.clip(v[0], 0.65, 1.30)), 4),
            'gain': [round(float(x), 4) for x in np.clip(v[1:4], 0.60, 1.65)],
            'offset': [round(float(x), 2) for x in np.clip(v[4:7], -35.0, 40.0)],
        }
    return isp


def apply_isp(rgb_uint8, cfg):
    gain = np.asarray(cfg['gain'], dtype=np.float32).reshape(1, 1, 3)
    offset = np.asarray(cfg['offset'], dtype=np.float32).reshape(1, 1, 3)
    gamma = float(cfg['gamma'])
    x = 255.0 * np.power(np.clip(rgb_uint8.astype(np.float32) / 255.0, 0.0, 1.0), gamma)
    return np.clip(np.rint(x * gain + offset), 0.0, 255.0).astype(np.uint8)


def eval_clean_mae_detail(sim_bgr, real_bgr, ck):
    if ck == 'head_camera':
        mask = np.zeros((360, 640), dtype=bool)
        mask[15:70, 20:180] = True; mask[15:70, 460:620] = True
        mask[195:245, 20:170] = True; mask[195:245, 470:620] = True
        n = int(mask.sum())
        return dict(sim_px=n, real_px=n, value=float(np.abs(sim_bgr[mask].astype(np.float32) - real_bgr[mask].astype(np.float32)).mean()) if n>=50 else None)
    sr = cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rr = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    ms, mr = _clean_wrist_mask(sr), _clean_wrist_mask(rr)
    ns,nr = int(ms.sum()),int(mr.sum())
    return dict(sim_px=ns, real_px=nr, value=float(np.mean(np.abs(sr[ms].mean(axis=0) - rr[mr].mean(axis=0)))) if min(ns,nr)>=50 else None)


def eval_clean_mae(sim_bgr, real_bgr, ck):
    return eval_clean_mae_detail(sim_bgr,real_bgr,ck)['value']


def mean_mae(values):
    return round(float(np.mean(values)),2) if values and None not in values else None


def _extract_bottom_fingers(
    bgr: np.ndarray,
    *,
    gray_thr: int,
    roi_mask: np.ndarray | None = None,
    neutral_only: bool = False,
    suppress_charuco: bool = False,
) -> np.ndarray:
    H, W = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cand = np.zeros((H, W), dtype=np.uint8)
    valid = g[185:, :] < gray_thr
    if neutral_only:
        b = bgr[185:, :, 0].astype(np.int16)
        gr = bgr[185:, :, 1].astype(np.int16)
        r = bgr[185:, :, 2].astype(np.int16)
        valid &= (np.maximum(np.maximum(b, gr), r) - np.minimum(np.minimum(b, gr), r)) < 35
    if roi_mask is not None:
        valid &= roi_mask[185:, :]
    cand[185:, :] = valid.astype(np.uint8) * 255
    if suppress_charuco:
        b_frac = cv2.boxFilter((g > 125).astype(np.float32), -1, (19, 19))
        for ksize in (15, 9):
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            er = cv2.erode(cand, ker)
            num, labels, stats, _ = cv2.connectedComponentsWithStats(er, connectivity=8)
            core = np.zeros_like(cand)
            for i in range(1, num):
                if stats[i, cv2.CC_STAT_AREA] >= 80 and np.any((labels == i)[342:, :]):
                    core[labels == i] = 255
            rec = cv2.bitwise_and(cv2.dilate(core, ker), cand)
            rec[b_frac > 0.42] = 0
            num2, labels2, stats2, _ = cv2.connectedComponentsWithStats(rec, connectivity=8)
            out = np.zeros((H, W), dtype=np.uint8)
            for i in range(1, num2):
                if stats2[i, cv2.CC_STAT_AREA] >= 200 and np.any((labels2 == i)[350:, :]):
                    out[labels2 == i] = 255
            if np.any(out):
                return out
        return np.zeros((H, W), dtype=np.uint8)
    for ksize in (5, 3):
        opened = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((ksize, ksize), np.uint8))
        num, labels, stats, _ = cv2.connectedComponentsWithStats((opened > 0).astype(np.uint8), connectivity=8)
        out = np.zeros((H, W), dtype=np.uint8)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] < 220:
                continue
            comp = labels == i
            if np.any(comp[H - 8 :, :]):
                out[comp] = 255
        if np.any(out):
            return out
    return np.zeros((H, W), dtype=np.uint8)


def _inner_boundary(mask_u8: np.ndarray) -> np.ndarray:
    H, W = mask_u8.shape
    bnd = (mask_u8 > 0) & (cv2.erode(mask_u8, np.ones((3, 3), np.uint8)) == 0)
    bnd[H - 3 :, :] = False
    bnd[:, :2] = False
    bnd[:, W - 2 :] = False
    return bnd


def compute_rendered_wrist_finger_dt(sim_bgr: np.ndarray, real_bgr: np.ndarray, real_mask: np.ndarray | None = None) -> tuple[float, float]:
    sm = _extract_bottom_fingers(sim_bgr, gray_thr=75, neutral_only=True)
    if real_mask is None:
        roi = cv2.dilate(sm, np.ones((75, 75), np.uint8)) > 0 if np.any(sm) else None
        real_mask = _extract_bottom_fingers(real_bgr, gray_thr=82, roi_mask=roi, suppress_charuco=True)
    sb, rb = _inner_boundary(sm), _inner_boundary(real_mask)
    if not np.any(sb) or not np.any(rb):
        return 25.0, 0.0
    dt_r = np.minimum(cv2.distanceTransform(255 - (rb.astype(np.uint8) * 255), cv2.DIST_L2, 3), 25.0)
    dt_s = np.minimum(cv2.distanceTransform(255 - (sb.astype(np.uint8) * 255), cv2.DIST_L2, 3), 25.0)
    dt_sym = 0.5 * (float(dt_r[sb].mean()) + float(dt_s[rb].mean()))
    iou = float(np.logical_and(real_mask > 0, sm > 0).sum() / max(1, np.logical_or(real_mask > 0, sm > 0).sum()))
    return dt_sym, iou


def compute_rendered_arm_dt(sim_bgr, real_bgr, home_real_bgr):
    can_bg = cv2.dilate(cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(home_real_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 40, 110), np.ones((5, 5), np.uint8)) > 0
    can_r_fg = np.where(can_bg, 0, cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 35, 100)).astype(np.uint8)
    can_s = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 35, 100)
    roi = np.zeros_like(can_s, dtype=bool); roi[10:230, 0:215] = True; roi[10:230, 425:640] = True
    dt_r = np.minimum(cv2.distanceTransform(255 - np.where(roi, can_r_fg, 0).astype(np.uint8), cv2.DIST_L2, 3), 25.0)
    vals = dt_r[(can_s > 0) & roi]
    return (float(vals.mean()), float(np.median(vals))) if len(vals) else (25.0, 25.0)


def make_overlay(real_bgr, sim_bgr):
    g1 = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 35, 100)
    g2 = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 35, 100)
    ov = (real_bgr.astype(np.float32) * 0.45 + sim_bgr.astype(np.float32) * 0.25).astype(np.uint8)
    ov[g1 > 0] = [0, 255, 0]; ov[g2 > 0] = [255, 0, 255]; ov[(g1 > 0) & (g2 > 0)] = [255, 255, 255]
    return ov


def put_label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (20, 20, 20), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 255), 1, cv2.LINE_AA)
    return out


def mask_pair(sim, real, *, wrist=False):
    boundary = _inner_boundary if wrist else geo.outer_boundary
    sb, rb = (boundary(np.uint8(m>0)*255) for m in (sim,real))
    ns, nr = (int(np.count_nonzero(m)) for m in (sim,real))
    row = dict(sim_px=ns,real_px=nr,dt=None,median=None,iou=None)
    if min(ns,nr)<50 or not sb.any() or not rb.any():
        return row
    def distances(source, target):
        return cv2.distanceTransform(np.uint8(~target),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[source]
    a,b = distances(sb,rb),distances(rb,sb)
    row.update(dt=float((a.mean()+b.mean())/2),median=float((np.median(a)+np.median(b))/2),
               iou=float(np.logical_and(sim,real).sum()/np.logical_or(sim,real).sum()))
    return row


def verify_daily(cap, candidate, cap_path):
    guard = geo.guard
    cal, holdout = geo.infer_splits(cap)
    poses = list(cap['poses'])
    out = ARGS.out_dir
    policy = guard.wrist_tolerances(json.loads(ARGS.wrist_pass_tolerances.read_bytes()) if ARGS.wrist_pass_tolerances else None)
    report = dict(wrist_pass_tolerances=policy,profile_sha256=guard.sha256(ARGS.profile),base_profile_sha256=guard.sha256(ARGS.base_profile),
                  real_capture_sha256=guard.sha256(cap_path),daily_recal_summary={},daily_gate={})
    def finish():
        report['passed'] = bool(report['daily_gate']) and all(report['daily_gate'].values())
        (out/'verification_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print('Daily verification:', report['daily_gate'],flush=True)
        return 0 if report['passed'] else 2
    if 'home' not in poses or not holdout or set(holdout)&set(candidate['cal_poses']):
        report['daily_gate']['independent_holdout_and_home'] = False
        return finish()
    real = {p:{ck:cv2.imread(str(ARGS.real_dir/f'{p}_{rk}.png')) for ck,rk in REAL_CAM_MAP} for p in poses}
    if any(im is None or im.shape!=(360,640,3) for cams in real.values() for im in cams.values()):
        report['daily_gate']['all_images'] = False
        return finish()
    sess = VerifySession(ARGS.subframes)
    images,geom = {},{}
    variants = ('base_same_xyz','cand_same_xyz')
    for label,path,profile in zip(variants,(ARGS.base_profile,ARGS.profile),(json.loads(ARGS.base_profile.read_bytes()),candidate)):
        # The runtime always receives the exact profile; replay deltas only affect render_raw.
        sess.open_variant(profile=profile,profile_path=path)
        zero = {s:[0.]*6 for s in guard.SIDES}
        replay = dict(profile,base_delta_6dof=zero,q_zero_delta_rad=zero)
        images[label],geom[label] = {},{}
        for i,p in enumerate(poses):
            g = geom[label][p] = {}
            rgb = sess.render_raw(cap['poses'][p]['arms'],replay,is_first=i==0,measurements=g)
            images[label][p] = {ck:cv2.cvtColor(im,cv2.COLOR_RGB2BGR) for ck,im in rgb.items()}
    report['cal_poses'],report['holdout_poses']=cal,holdout
    bg = real['home']['head_camera']
    for label in variants:
        head,wrists,edges = {},{},{}
        for p in poses:
            for side in guard.SIDES:
                key,ck = p+'_'+side,side+'_camera'
                finger = _extract_bottom_fingers(images[label][p][ck],gray_thr=75,neutral_only=True)
                observed = _extract_bottom_fingers(real[p][ck],gray_thr=82,suppress_charuco=True)
                wrists[key] = mask_pair(finger,observed,wrist=True)
                if p!='home':
                    # Use the same broad R2 support for both real masks. No central-column cutout.
                    ref_dark,ref_white,*_ = geom[variants[0]][p][side]
                    roi = cv2.dilate(ref_dark|ref_white,np.ones((65,65),np.uint8))>0
                    im = real[p]['head_camera']
                    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                    diff = np.max(np.abs(im.astype(np.int16)-bg),axis=2)
                    real_arm = geo.largest_cc(np.uint8(roi & (gray<95) & (diff>14))*255,min_area=100)
                    dark,white,*_ = geom[label][p][side]
                    head[key] = mask_pair(np.where(white,0,dark),real_arm)
                if key in ('home_left','home_right','holdout_2_twist_grip_left','holdout_2_twist_grip_right'):
                    roi = ((15,170,260,308) if side=='left' else (385,170,625,308)) if p=='home' else (5,0,635,255)
                    def edge(im,eq):
                        return table_edge.detect(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),eq,roi)
                    r=edge(real[p][ck],geom[variants[0]][p][side][2])
                    v=edge(images[label][p][ck],geom[label][p][side][2])
                    d,a=table_edge.residual(r,table_edge.line(v['ends'])) if r and v else (None,None)
                    edges[key]=dict(dt=abs(d) if d is not None else None,angle=abs(a) if a is not None else None)
        def aggregate(values,fn):
            return float(fn(values)) if values and None not in values else None
        report['daily_recal_summary'][label]=dict(head=head,wrists=wrists,edges=edges,
            head_med=aggregate([head[p+'_'+s]['median'] for p in holdout for s in guard.SIDES],np.median),
            left_arm_iou=aggregate([head[p+'_left']['iou'] for p in holdout],np.mean),
            right_arm_dt=aggregate([head[p+'_right']['dt'] for p in holdout],np.mean),
            home_edge_dt=aggregate([edges['home_'+s]['dt'] for s in guard.SIDES],max))
    for p in ['home',*holdout]:
        rows = [np.hstack([put_label(real[p][ck],p+' '+rk) for ck,rk in REAL_CAM_MAP])]
        rows.extend(np.hstack([put_label(make_overlay(real[p][ck],images[label][p][ck]),label) for ck in CAMERAS]) for label in variants)
        cv2.imwrite(str(out/f'daily_{p}.png'),np.vstack(rows))
    try:
        report['daily_gate']=guard.daily_gates(report['daily_recal_summary'],policy)
    except ValueError as exc:
        report['daily_gate']['complete_metrics']=False
        report['failure']=str(exc)
    return finish()


def _measure_base_variant(cap, real, poses, cal, holdout, sess, variants_dict, out, prefix='daily'):
    guard = geo.guard
    images, geom = {}, {}
    bg = real['home']['head_camera']
    zero = {s: [0.] * 6 for s in guard.SIDES}
    summary = {}
    for label, path, profile in variants_dict:
        sess.open_variant(profile=profile, profile_path=path)
        replay = dict(profile, base_delta_6dof=zero, q_zero_delta_rad=zero)
        images[label], geom[label] = {}, {}
        for i, p in enumerate(poses):
            g = geom[label][p] = {}
            rgb = sess.render_raw(cap['poses'][p]['arms'], replay, is_first=i == 0, measurements=g)
            images[label][p] = {ck: cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for ck, im in rgb.items()}
    ref_label = variants_dict[0][0]
    for label, _, _ in variants_dict:
        head, wrists, edges = {}, {}, {}
        clean_mae = {ck: [] for ck in CAMERAS}
        for p in poses:
            for ck in CAMERAS:
                if p != 'home':
                    clean_mae[ck].append(eval_clean_mae(images[label][p][ck], real[p][ck], ck))
            for side in guard.SIDES:
                key, ck = p + '_' + side, side + '_camera'
                finger = _extract_bottom_fingers(images[label][p][ck], gray_thr=75, neutral_only=True)
                observed = _extract_bottom_fingers(real[p][ck], gray_thr=82, suppress_charuco=True)
                wrists[key] = mask_pair(finger, observed, wrist=True)
                if p != 'home':
                    ref_dark, ref_white, *_ = geom[ref_label][p][side]
                    roi = cv2.dilate(ref_dark | ref_white, np.ones((65, 65), np.uint8)) > 0
                    im = real[p]['head_camera']
                    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    diff = np.max(np.abs(im.astype(np.int16) - bg), axis=2)
                    real_arm = geo.largest_cc(np.uint8(roi & (gray < 95) & (diff > 14)) * 255, min_area=100)
                    dark, white, *_ = geom[label][p][side]
                    head[key] = mask_pair(np.where(white, 0, dark), real_arm)
                if key in ('home_left', 'home_right', 'holdout_2_twist_grip_left', 'holdout_2_twist_grip_right'):
                    roi = ((15, 170, 260, 308) if side == 'left' else (385, 170, 625, 308)) if p == 'home' else (5, 0, 635, 255)
                    def edge(im, eq):
                        return table_edge.detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), eq, roi)
                    r = edge(real[p][ck], geom[ref_label][p][side][2])
                    v = edge(images[label][p][ck], geom[label][p][side][2])
                    d, a = table_edge.residual(r, table_edge.line(v['ends'])) if r and v else (None, None)
                    edges[key] = dict(dt=abs(d) if d is not None else None, angle=abs(a) if a is not None else None)
        def aggregate(values, fn):
            return float(fn(values)) if values and None not in values else None
        summary[label] = dict(
            head=head,
            wrists=wrists,
            edges=edges,
            clean_roi_mae_raw={ck: mean_mae(clean_mae[ck]) for ck in CAMERAS},
            head_med=aggregate([head[p + '_' + s]['median'] for p in holdout for s in guard.SIDES], np.median),
            left_arm_iou=aggregate([head[p + '_left']['iou'] for p in holdout], np.mean),
            right_arm_dt=aggregate([head[p + '_right']['dt'] for p in holdout], np.mean),
            home_edge_dt=aggregate([edges['home_' + s]['dt'] for s in guard.SIDES], max),
        )
    for p in ['home', *holdout]:
        rows = [np.hstack([put_label(real[p][ck], p + ' ' + rk) for ck, rk in REAL_CAM_MAP])]
        rows.extend(np.hstack([put_label(make_overlay(real[p][ck], images[label][p][ck]), label) for ck in CAMERAS]) for label, _, _ in variants_dict)
        cv2.imwrite(str(out / f'{prefix}_{p}.png'), np.vstack(rows))
    return summary


def verify_check_only(cap, base_prof, cap_path):
    guard = geo.guard
    cal, holdout = geo.infer_splits(cap)
    poses = list(cap['poses'])
    out = ARGS.out_dir
    thr = guard.merge_check_thresholds(json.loads(ARGS.check_thresholds.read_bytes()) if ARGS.check_thresholds else None)
    report = dict(
        check_thresholds=thr,
        base_profile_sha256=guard.sha256(ARGS.base_profile),
        real_capture_sha256=guard.sha256(cap_path),
        cal_poses=cal,
        holdout_poses=holdout,
        daily_recal_summary={},
        green_gates={},
        yellow_gates={},
        metrics={},
    )
    def finish(status_code):
        report['status'] = 'GREEN_SKIP_RECAL' if status_code == 0 else ('YELLOW_NEED_VISUAL_RECAL' if status_code == 10 else 'RED_ESCALATE_METRIC_RECAL')
        report['passed'] = status_code == 0
        (out / 'daily_check_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print('Check-only:', report['status'], report['green_gates'], flush=True)
        return status_code
    if 'home' not in poses or not holdout:
        report['failure'] = 'Missing home or holdout poses'
        return finish(2)
    real = {p: {ck: cv2.imread(str(ARGS.real_dir / f'{p}_{rk}.png')) for ck, rk in REAL_CAM_MAP} for p in poses}
    if any(im is None or im.shape != (360, 640, 3) for cams in real.values() for im in cams.values()):
        report['failure'] = 'Missing or corrupt 640x360 capture images'
        return finish(2)
    sess = VerifySession(ARGS.subframes)
    report['daily_recal_summary'] = _measure_base_variant(
        cap, real, poses, cal, holdout, sess, [('base_same_xyz', ARGS.base_profile, base_prof)], out, prefix='daily_check'
    )
    try:
        green, yellow, derived = guard.check_only_gates(report['daily_recal_summary']['base_same_xyz'], holdout, thr)
        report['green_gates'], report['yellow_gates'], report['metrics'] = green, yellow, derived
        if all(green.values()):
            return finish(0)
        if all(yellow.values()):
            return finish(10)
        return finish(2)
    except ValueError as exc:
        report['failure'] = str(exc)
        return finish(2)


def main() -> int:
    real_dir, out_dir = ARGS.real_dir.resolve(), ARGS.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_path = real_dir / 'real_capture.json'
    if not cap_path.exists():
        cap_path = real_dir / 'real_capture_v2.json'
    real_cap = json.loads(cap_path.read_text(encoding='utf-8'))
    if ARGS.check_only:
        base_prof = json.loads(ARGS.base_profile.resolve().read_text(encoding='utf-8'))
        try:
            return verify_check_only(real_cap, base_prof, cap_path)
        finally:
            app.close()
    prof = json.loads(ARGS.profile.resolve().read_text(encoding='utf-8'))
    if ARGS.daily_recal:
        try:
            return verify_daily(real_cap, prof, cap_path)
        finally:
            app.close()
    cal_poses, holdout_poses = geo.infer_splits(real_cap)
    if 'home' not in real_cap['poses'] or not cal_poses or not holdout_poses:
        raise ValueError('Verification requires home, calibration, and unseen holdout poses')
    if ARGS.cal_projection_check:
        sess=VerifySession(ARGS.subframes)
        sess.open_variant(profile=prof, profile_path=ARGS.profile)
        rows={}
        for p in (p for p in ('home','cal_4_roll_asym') if p in real_cap['poses']):
            g={}
            frames=sess.render_raw(real_cap['poses'][p]['arms'],prof,is_first=p=='home',measurements=g)
            for s in ('left','right'):
                ref=prof['table_edge_targets'][s][p]
                eq=g[s][2]
                im=cv2.cvtColor(frames[s+'_camera'],cv2.COLOR_RGB2GRAY)
                x0,y0=map(int,np.maximum(0,np.min(ref['ends'],axis=0)-40))
                x1,y1=map(int,np.minimum([640,360],np.max(ref['ends'],axis=0)+40))
                obs=table_edge.detect(im,eq,(x0,y0,x1,y1))
                rows[p+'_'+s]=dict(predicted=table_edge.residual(ref,eq),rendered=table_edge.residual(ref,table_edge.line(obs['ends'])) if obs else None)
        print('CAL_PROJECTION',json.dumps(rows),flush=True)
        app.close()
        return 0
    all_poses = ['home'] + cal_poses + holdout_poses
    real_bgr = {p: {ck: cv2.imread(str(real_dir / f'{p}_{rk}.png')) for ck, rk in REAL_CAM_MAP} for p in all_poses}

    sess = VerifySession(rt_subframes=ARGS.subframes)
    geom={v:{p:{} for p in all_poses} for v in ('v1','v2','same_xyz')}
    sess.open_variant(use_shipped_mount=True, profile=None)
    raw_v1 = {p: sess.render_raw(real_cap['poses'][p]['arms'], None, is_first=(i == 0),measurements=geom['v1'][p]) for i, p in enumerate(all_poses)}
    sess.open_variant(use_shipped_mount=True, profile=prof, profile_path=ARGS.profile)
    slide_audit={}
    for s in ('left','right'):
        limits=[]
        for i in (7,8):
            prim=sess.stage.GetPrimAtPath(f'/World/Robots/{s}/Joints/joint{i}')
            limits.append([1000*prim.GetAttribute('physics:'+k).Get() for k in ('lowerLimit','upperLimit')])
        cases={}
        admissible=True
        for branch in ('up','down'):
            for w in (0,28,40,70):
                mm=1000*np.array(sess.rt.slides(s,w,branch))
                cases[f'{branch}_{w}']=mm.tolist()
                admissible &= all(lo < v < hi for v,(lo,hi) in zip(mm,limits))
        slide_audit[s]=dict(limits_mm=limits,cases_mm=cases,strictly_inside=bool(admissible))
    raw_v2 = {p: sess.render_raw(real_cap['poses'][p]['arms'], prof, is_first=(i == 0),measurements=geom['v2'][p]) for i, p in enumerate(all_poses)}
    prof_no_dq = dict(prof)
    prof_no_dq['base_delta_6dof'] = {'left':[0.]*6,'right':[0.]*6}
    prof_no_dq['q_zero_delta_rad'] = {'left': [0.0] * 6, 'right': [0.0] * 6}
    raw_same_xyz = {}
    tcp_xyz_cmp = {}
    for p in ['home'] + holdout_poses:
        raw_same_xyz[p] = sess.render_raw(real_cap['poses'][p]['arms'], prof_no_dq, is_first=False,measurements=geom['same_xyz'][p])
        tcp_xyz_cmp[p] = {}
        for s in ('left', 'right'):
            T_b_l6 = np.linalg.inv(pr_world(sess.stage, f'/World/Robots/{s}/base_link')) @ pr_world(sess.stage, f'/World/Robots/{s}/link6')
            sim_xyz = np.round(T_b_l6[:3, 3] * 1000.0, 2).tolist()
            ep = real_cap['poses'][p]['arms'][s].get('end_pose', {})
            real_xyz = [ep.get('x_mm'), ep.get('y_mm'), ep.get('z_mm')]
            diff_xyz = [round(a - b, 2) for a, b in zip(sim_xyz, real_xyz)] if None not in real_xyz else None
            tcp_xyz_cmp[p][s] = {'real_end_xyz_mm': real_xyz, 'sim_link6_xyz_mm': sim_xyz, 'diff_mm': diff_xyz}
    sess.open_variant(use_shipped_mount=False, profile=prof, profile_path=ARGS.profile)
    raw_leg = {p: sess.render_raw(real_cap['poses'][p]['arms'], prof, is_first=(i == 0)) for i, p in enumerate(holdout_poses)}

    isp_v2 = fit_isp_clean_cal(raw_v2, real_bgr, cal_poses)
    bgr_v1 = {p: {ck: cv2.cvtColor(raw_v1[p][ck], cv2.COLOR_RGB2BGR) for ck in CAMERAS} for p in all_poses}
    bgr_v2 = {p: {ck: cv2.cvtColor(apply_isp(raw_v2[p][ck], isp_v2[ck]), cv2.COLOR_RGB2BGR) for ck in CAMERAS} for p in all_poses}
    bgr_same_xyz = {p: {ck: cv2.cvtColor(apply_isp(raw_same_xyz[p][ck], isp_v2[ck]), cv2.COLOR_RGB2BGR) for ck in CAMERAS} for p in ['home'] + holdout_poses}
    bgr_leg = {p: {ck: cv2.cvtColor(apply_isp(raw_leg[p][ck], isp_v2[ck]), cv2.COLOR_RGB2BGR) for ck in CAMERAS} for p in holdout_poses}

    occ = {
        f'{p}_{ck}': {
            'mean_abs_diff': round(float(np.abs(bgr_v2[p][ck].astype(np.int16) - bgr_leg[p][ck].astype(np.int16)).mean()), 3),
            'pct_gt15': round(float((np.abs(bgr_v2[p][ck].astype(np.int16) - bgr_leg[p][ck].astype(np.int16)).max(axis=2) > 15).mean() * 100.0), 4),
        }
        for p in holdout_poses for ck in ('left_camera', 'right_camera')
    }

    home_r = real_bgr['home']['head_camera']
    splits = {}
    per_pose = {p:{} for p in all_poses}
    reference_masks={}
    for sname, plist in (('cal_split', cal_poses), ('holdout_split', holdout_poses)):
        dt1_m, dt1_md, dt2_m, dt2_md = [], [], [], []
        mae_raw, mae_isp = {ck: [] for ck in CAMERAS}, {ck: [] for ck in CAMERAS}
        wf1_dt, wf2_dt = {ck: [] for ck in ('left_camera', 'right_camera')}, {ck: [] for ck in ('left_camera', 'right_camera')}
        wf1_iou, wf2_iou = {ck: [] for ck in ('left_camera', 'right_camera')}, {ck: [] for ck in ('left_camera', 'right_camera')}
        for p in plist:
            m1, md1 = compute_rendered_arm_dt(bgr_v1[p]['head_camera'], real_bgr[p]['head_camera'], home_r)
            m2, md2 = compute_rendered_arm_dt(bgr_v2[p]['head_camera'], real_bgr[p]['head_camera'], home_r)
            dt1_m.append(m1); dt1_md.append(md1); dt2_m.append(m2); dt2_md.append(md2)
            for ck in CAMERAS:
                mae_raw[ck].append(eval_clean_mae(cv2.cvtColor(raw_v2[p][ck], cv2.COLOR_RGB2BGR), real_bgr[p][ck], ck))
                mae_isp[ck].append(eval_clean_mae(bgr_v2[p][ck], real_bgr[p][ck], ck))
            for ck in ('left_camera', 'right_camera'):
                sm1 = _extract_bottom_fingers(bgr_v1[p][ck], gray_thr=75, neutral_only=True)
                sm2 = _extract_bottom_fingers(bgr_v2[p][ck], gray_thr=75, neutral_only=True)
                sm_s = _extract_bottom_fingers(bgr_same_xyz[p][ck],gray_thr=75,neutral_only=True) if p in bgr_same_xyz else sm2
                roi = cv2.dilate((sm1 | sm2 | sm_s), np.ones((75, 75), np.uint8)) > 0
                rm = _extract_bottom_fingers(real_bgr[p][ck], gray_thr=82, roi_mask=roi, suppress_charuco=True)
                reference_masks[p,ck]=rm
                wdt1, wiou1 = compute_rendered_wrist_finger_dt(bgr_v1[p][ck], real_bgr[p][ck], rm)
                wdt2, wiou2 = compute_rendered_wrist_finger_dt(bgr_v2[p][ck], real_bgr[p][ck], rm)
                per_pose[p][ck]={'width_mm':real_cap['poses'][p]['arms'][ck.split('_')[0]]['gripper_m']*1000.,'v1':dict(dt=wdt1,iou=wiou1),'v2':dict(dt=wdt2,iou=wiou2)}
                wf1_dt[ck].append(wdt1); wf2_dt[ck].append(wdt2)
                wf1_iou[ck].append(wiou1); wf2_iou[ck].append(wiou2)
        splits[sname] = {
            'rendered_arm_dt_mean_px': {'v1': round(float(np.mean(dt1_m)), 2), 'v2': round(float(np.mean(dt2_m)), 2)},
            'rendered_arm_dt_median_px': {'v1': round(float(np.mean(dt1_md)), 2), 'v2': round(float(np.mean(dt2_md)), 2)},
            'rendered_wrist_finger_dt_px': {
                ck: {'v1': round(float(np.mean(wf1_dt[ck])), 2), 'v2': round(float(np.mean(wf2_dt[ck])), 2)}
                for ck in ('left_camera', 'right_camera')
            },
            'rendered_wrist_finger_iou': {
                ck: {'v1': round(float(np.mean(wf1_iou[ck])), 3), 'v2': round(float(np.mean(wf2_iou[ck])), 3)}
                for ck in ('left_camera', 'right_camera')
            },
            'clean_roi_mae_raw': {ck: mean_mae(mae_raw[ck]) for ck in CAMERAS},
            'clean_roi_mae_isp': {ck: mean_mae(mae_isp[ck]) for ck in CAMERAS},
        }

    # Rendered home wrist horizon check (v1 vs v2)
    def _detect_rendered_horizon(bgr_img, x0, x1):
        g = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        patch = cv2.GaussianBlur(g, (5, 5), 0)[170:310, x0:x1].astype(np.float32)
        grad = patch[4:, :] - patch[:-4, :]
        valid = np.max(grad, axis=0) >= 6.0
        if int(valid.sum()) < max(30, int(0.4 * (x1 - x0))):
            return None
        xs = np.arange(x0, x1, dtype=np.float64)[valid] - 320.0
        ys = 170.0 + np.argmax(grad, axis=0)[valid].astype(np.float64) + 2.5
        best_inl = None
        for i in range(0, len(xs) - 1, max(1, len(xs) // 18)):
            for j in range(i + max(1, len(xs) // 18), len(xs), max(1, len(xs) // 18)):
                if abs(xs[j] - xs[i]) < 20.0:
                    continue
                sl = (ys[j] - ys[i]) / (xs[j] - xs[i])
                if abs(sl) > 0.35:
                    continue
                inl = np.abs(ys - (sl * xs + (ys[i] - sl * xs[i]))) < 2.5
                if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
                    best_inl = inl
        if best_inl is None or float(best_inl.sum()) / float(x1 - x0) < 0.65:
            return None
        sl, ic = np.polyfit(xs[best_inl], ys[best_inl], 1)
        if float(np.mean(np.abs(ys[best_inl] - (sl * xs[best_inl] + ic)))) >= 2.5:
            return None
        return float(ic), float(np.rad2deg(np.arctan(sl)))

    home_wrist_horizon = {}
    for ck, side, wins in (
        ('left_camera', 'left', ((20, 260), (20, 180))),
        ('right_camera', 'right', ((480, 620), (380, 620))),
    ):
        real_h = None
        win_used = None
        for x0, x1 in wins:
            real_h = _detect_rendered_horizon(real_bgr['home'][ck], x0, x1)
            if real_h is not None:
                win_used = (x0, x1)
                break
        if real_h is not None and win_used is not None:
            h1 = next((res for res in (_detect_rendered_horizon(bgr_v1['home'][ck], x0, x1) for x0, x1 in wins) if res is not None), None)
            h2 = next((res for res in (_detect_rendered_horizon(bgr_v2['home'][ck], x0, x1) for x0, x1 in wins) if res is not None), None)
            home_wrist_horizon[side] = {
                'real_v_ang': [round(real_h[0], 2), round(real_h[1], 3)],
                'v1_dv_dang': [round(h1[0] - real_h[0], 2), round(h1[1] - real_h[1], 3)] if h1 else None,
                'v2_dv_dang': [round(h2[0] - real_h[0], 2), round(h2[1] - real_h[1], 3)] if h2 else None,
            }

    images={'v1':bgr_v1,'v2':bgr_v2,'same_xyz':bgr_same_xyz}
    def as_gray(img):
        return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    edge_report={}
    for p,s in [('home',s) for s in ('left','right')]+[(p,s) for p in holdout_poses for s in ('left','right') if p.startswith('holdout_2') or (p.startswith('holdout_1') and s=='right')]:
        ck=s+'_camera'
        roi=(5,0,635,255) if p!='home' else ((15,170,260,308) if s=='left' else (385,170,625,308))
        row={}
        audit_dir=out_dir/'edge_frames'
        audit_dir.mkdir(exist_ok=True)
        for label,im in [('real',real_bgr[p][ck])]+[(v,imgs[p][ck]) for v,imgs in images.items()]:
            cv2.imwrite(str(audit_dir/f'{p}_{s}_{label}.png'),im)
        real=table_edge.detect(as_gray(real_bgr[p][ck]),geom['v2'][p][s][2],roi)
        row['real']=real
        for v in images:
            obs=table_edge.detect(as_gray(images[v][p][ck]),geom[v][p][s][2],roi)
            if obs and real:
                d,a=table_edge.residual(real,table_edge.line(obs['ends']))
                row[v]=dict(**obs,d_perp_px=d,dang_deg=a)
            else:
                row[v]=None
        edge_report[p+'_'+s]=row

    targets=geo.build_real_targets({p:real_bgr[p]['head_camera'] for p in all_poses},cal_poses+holdout_poses,
        {p:{s:geom['v1'][p][s][0]|geom['v1'][p][s][1] for s in ('left','right')} for p in all_poses})
    head={}
    for v,imgs in images.items():
        head[v]={}
        for name,plist in [('holdout',holdout_poses),('cal',cal_poses)]:
            if name=='cal' and v=='same_xyz':
                continue
            row={}
            for s in ('left','right'):
                vals=[]
                for p in plist:
                    dark,white,_,before=geom[v][p][s]
                    tar=targets[p]['sides'][s]
                    sd=np.where(white,0,dark).astype('uint8')
                    sw=np.where(dark,0,white).astype('uint8')
                    def scores(mask,real):
                        b=geo.outer_boundary(mask)
                        return (float(tar['dt_side'][b].mean()) if b.any() else 25.,np.count_nonzero((mask>0)&real)/max(1,np.count_nonzero((mask>0)|real)))
                    vals.append([*scores(sd,tar['dark_mask']),*scores(sw,tar['white_mask']),*scores(np.where(dark,0,before).astype('uint8'),tar['white_mask'])])
                row[s]=dict(zip(['arm_dt','arm_dark_iou','bracket_dt','bracket_iou','bracket_dt_without_delta','bracket_iou_without_delta'],np.mean(vals,axis=0).tolist()))
            head[v][name]=row
        g=as_gray(imgs['home']['head_camera'])
        head[v]['horizon_v']=float(np.mean([40.5+np.argmax(np.diff(g[40:140,x0:x1].mean(axis=1))) for x0,x1 in ((20,180),(460,620))]))
    # Gate checks
    ho_dt = splits['holdout_split']['rendered_arm_dt_median_px']
    wf_ho = splits['holdout_split']['rendered_wrist_finger_dt_px']
    wfi_ho = splits['holdout_split']['rendered_wrist_finger_iou']
    bm = head
    horizon_ok = len(home_wrist_horizon)==2
    for side, hv in home_wrist_horizon.items():
        if hv['v2_dv_dang'] is None:
            horizon_ok = False
        else:
            dv, dang = hv['v2_dv_dang']
            if abs(dv) > 6.0 or abs(dang) > 1.2:
                horizon_ok = False
    gate = {
        'holdout_dt_improved': ho_dt['v2'] < ho_dt['v1'] and ho_dt['v2'] <= 4.5,
        'left_wrist_finger_holdout_improved': wf_ho['left_camera']['v2'] < wf_ho['left_camera']['v1'] * 0.80 and wf_ho['left_camera']['v2'] <= 8.5 and wfi_ho['left_camera']['v2'] > wfi_ho['left_camera']['v1'],
        'right_wrist_finger_holdout_improved': wf_ho['right_camera']['v2'] < wf_ho['right_camera']['v1'] * 0.80 and wf_ho['right_camera']['v2'] <= 10.0 and wfi_ho['right_camera']['v2'] > wfi_ho['right_camera']['v1'],
        'left_bracket_holdout_improved': bm['v2']['holdout']['left']['bracket_dt'] < bm['v1']['holdout']['left']['bracket_dt'],
        'right_bracket_holdout_improved': bm['v2']['holdout']['right']['bracket_dt'] < bm['v1']['holdout']['right']['bracket_dt'],
        'bracket_delta_improves_at_fixed_chain':all(head['v2']['holdout'][s]['bracket_dt']<head['v2']['holdout'][s]['bracket_dt_without_delta'] for s in ('left','right')),
        'wrist_zero_occlusion': all(v['mean_abs_diff'] < 2.0 for v in occ.values()),
        'wrist_home_horizon_ok': horizon_ok,
        'slide_range':all(row['strictly_inside'] for row in slide_audit.values()),
        'table_edges': all(row['v1'] and row['v2'] and row['same_xyz'] and abs(row['v2']['d_perp_px'])<=6 and abs(row['v2']['dang_deg'])<=1.2 for row in edge_report.values()),
        'head_arm_dark_iou':sum(head['v2']['holdout'][s]['arm_dark_iou']-head['v1']['holdout'][s]['arm_dark_iou'] for s in ('left','right'))>=0,
        'head_horizon': abs(head['v2']['horizon_v']-targets['horizon_v'])<=max(2.,abs(head['v1']['horizon_v']-targets['horizon_v'])),
        'isp_holdout': all(splits['holdout_split']['clean_roi_mae_isp'][c] is not None and splits['holdout_split']['clean_roi_mae_raw'][c] is not None and splits['holdout_split']['clean_roi_mae_isp'][c]<=splits['holdout_split']['clean_roi_mae_raw'][c] for c in CAMERAS),
    }
    if 'finger_mesh_local_transforms' in prof:
        hand = per_pose.get('holdout_2_twist_grip',{}).get('right_camera',{}).get('v2')
        left, right = (head['v2']['holdout'][s] for s in ('left','right'))
        smoke_cmd = [os.environ['PY'] if 'PY' in os.environ else sys.executable,
            str(Path(__file__).with_name('check_package_overlay.py')),
            '--pkg',str(ARGS.pkg),'--profile',str(ARGS.profile.resolve()),
            '--real-dir',str(real_dir),'--work',str(out_dir)]
        result = subprocess.run(smoke_cmd,capture_output=True,text=True)
        (out_dir/'overlay_smoke.txt').write_text(' '.join(smoke_cmd)+'\n'+result.stdout+result.stderr)
        gate.update(head_left_limits=left['arm_dt']<=4.0 and left['arm_dark_iou']>=.59,
                    head_right_limit=right['arm_dt']<=5.2,
                    overlay_identical=result.returncode==0)
        if hand is not None:
            gate['right_half_width'] = hand['dt']<11.6 and hand['iou']>.46
    passed = bool(gate) and all(gate.values())

    for p in holdout_poses + ['home']:
        rows = [
            np.hstack([put_label(real_bgr[p][ck], f'REAL {p} | {rk}') for ck, rk in REAL_CAM_MAP]),
            np.hstack([put_label(bgr_v1[p][ck], f'SIM v1 | {rk}') for ck, rk in REAL_CAM_MAP]),
            np.hstack([put_label(bgr_v2[p][ck], f'SIM v2 | {rk}') for ck, rk in REAL_CAM_MAP]),
            np.hstack([put_label(make_overlay(real_bgr[p][ck], bgr_v1[p][ck]), f'Real(G) vs v1(M) | {rk}') for ck, rk in REAL_CAM_MAP]),
            np.hstack([put_label(make_overlay(real_bgr[p][ck], bgr_v2[p][ck]), f'Real(G) vs v2(M) | {rk}') for ck, rk in REAL_CAM_MAP]),
        ]
        cv2.imwrite(str(out_dir / f'verify_{p}_3views.png'), np.vstack(rows))

    wr_rows = []
    for p in ['home'] + holdout_poses:
        for ck, rk in (('left_camera', 'left_wrist'), ('right_camera', 'right_wrist')):
            rc, c1, c2 = real_bgr[p][ck], bgr_v1[p][ck], bgr_v2[p][ck]
            wr_rows.append(
                np.hstack([
                    put_label(rc, f'{p} {rk}: REAL'),
                    put_label(c1, 'v1'),
                    put_label(c2, 'v2'),
                    put_label(make_overlay(rc, c1), 'OVERLAY v1'),
                    put_label(make_overlay(rc, c2), 'OVERLAY v2'),
                ])
            )
    cv2.imwrite(str(out_dir / 'verify_holdout_wrists_zoom.png'), np.vstack(wr_rows))

    ho_rows = []
    for p in holdout_poses:
        for side, (y0, y1, x0, x1) in (('right', (0, 220, 340, 640)), ('left', (0, 220, 0, 300))):
            rc, c1, c2 = real_bgr[p]['head_camera'][y0:y1, x0:x1], bgr_v1[p]['head_camera'][y0:y1, x0:x1], bgr_v2[p]['head_camera'][y0:y1, x0:x1]
            ho_rows.append(np.hstack([put_label(rc, f'{p} {side}: REAL'), put_label(c1, 'v1'), put_label(c2, 'v2'), put_label(make_overlay(rc, c1), 'OVERLAY v1'), put_label(make_overlay(rc, c2), 'OVERLAY v2')]))
    cv2.imwrite(str(out_dir / 'verify_holdout_arms_zoom.png'), np.vstack(ho_rows))

    # Explicit Same-XYZ (dq=0 production runtime) Holdout metrics & comparison sheet
    s_m, s_md = [], []
    s_wf = {ck: [] for ck in ('left_camera', 'right_camera')}
    s_wi = {ck: [] for ck in ('left_camera', 'right_camera')}
    s_mae = {ck: [] for ck in CAMERAS}
    s_rows = []
    for p in holdout_poses:
        m_s, md_s = compute_rendered_arm_dt(bgr_same_xyz[p]['head_camera'], real_bgr[p]['head_camera'], home_r)
        s_m.append(m_s); s_md.append(md_s)
        for ck in CAMERAS:
            s_mae[ck].append(eval_clean_mae(bgr_same_xyz[p][ck], real_bgr[p][ck], ck))
        for ck in ('left_camera', 'right_camera'):
            wdt_s, wiou_s = compute_rendered_wrist_finger_dt(bgr_same_xyz[p][ck], real_bgr[p][ck], reference_masks[p,ck])
            per_pose[p][ck]['same_xyz']=dict(dt=wdt_s,iou=wiou_s)
            s_wf[ck].append(wdt_s); s_wi[ck].append(wiou_s)
        s_rows.extend([
            np.hstack([put_label(real_bgr[p][ck], f'REAL {p} | {rk}') for ck, rk in REAL_CAM_MAP]),
            np.hstack([put_label(bgr_same_xyz[p][ck], f'SIM same-XYZ (dq=0) | {rk}') for ck, rk in REAL_CAM_MAP]),
            np.hstack([put_label(make_overlay(real_bgr[p][ck], bgr_same_xyz[p][ck]), f'Real(G) vs Same-XYZ(M) | {rk}') for ck, rk in REAL_CAM_MAP]),
        ])
    cv2.imwrite(str(out_dir / 'verify_same_xyz_holdout_3views.png'), np.vstack(s_rows))
    same_xyz_holdout = {
        'rendered_arm_dt_mean_px': round(float(np.mean(s_m)), 2),
        'rendered_arm_dt_median_px': round(float(np.mean(s_md)), 2),
        'rendered_wrist_finger_dt_px': {ck: round(float(np.mean(s_wf[ck])), 2) for ck in ('left_camera', 'right_camera')},
        'rendered_wrist_finger_iou': {ck: round(float(np.mean(s_wi[ck])), 3) for ck in ('left_camera', 'right_camera')},
        'clean_roi_mae_isp': {ck: mean_mae(s_mae[ck]) for ck in CAMERAS},
    }

    prof_out = dict(prof)
    prof_out['realsense_isp'] = isp_v2
    prof_out['gate_passed'] = passed
    (out_dir / 'sim2real_cal_profile_verified.json').write_text(json.dumps(prof_out, indent=2) + '\n', encoding='utf-8')
    wc_m = prof.get('metrics', {}).get('wrist_camera', {})
    report = {
        'passed': passed,
        'package':str(ARGS.pkg),
        'table_back_edges':edge_report,
        'table_edge_world_m':sess.table_yz,
        'table_edge_gate_details': {
            name: {'baseline_measurable':row['v1'] is not None,
                   'same_xyz_measurable':row['same_xyz'] is not None,
                   'candidate_within_limits':bool(row['v2'] and abs(row['v2']['d_perp_px'])<=6
                                                  and abs(row['v2']['dang_deg'])<=1.2)}
            for name,row in edge_report.items()},
        'slide_limits':slide_audit,
        'per_pose_fingers':per_pose,
        'head_geometry':head,
        'real_head_horizon_v':targets['horizon_v'],
        'gate': gate,
        'realsense_isp': isp_v2,
        'home_wrist_horizon': home_wrist_horizon,
        'home_wrist_horizon_stage0_runtime': {s: wc_m.get(s, {}).get('home_horizon_stage0') for s in ('left', 'right')},
        'wrist_occlusion_vs_legacy': occ,
        'rendered_metrics': splits,
        'same_xyz_production_holdout': same_xyz_holdout,
        'tcp_xyz_comparison_mm': tcp_xyz_cmp,
    }
    (out_dir / 'verification_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('ISP:', isp_v2, flush=True)
    print('GATE:', gate, 'PASSED=', passed, flush=True)
    print('METRICS:', json.dumps(splits, indent=2), flush=True)

    if ARGS.promote_to is not None:
        if not passed:
            raise RuntimeError(f'Refusing promotion; gate failed: {gate}')
        ARGS.promote_to.parent.mkdir(parents=True, exist_ok=True)
        tmp = ARGS.promote_to.with_suffix('.tmp')
        tmp.write_text(json.dumps(prof_out, indent=2) + '\n', encoding='utf-8')
        tmp.replace(ARGS.promote_to)
        print('PROMOTED profile to', ARGS.promote_to, flush=True)

    app.close()
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
