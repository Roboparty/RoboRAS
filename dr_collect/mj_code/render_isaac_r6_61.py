"""Persistent Isaac Sim 6.1 3-view kinematic replay renderer for RAS-Scene r6 dual-arm Piper.

Replaces per-episode PhysX + rendering in `run_r6_episode.py`:
- Pure kinematic replay (NO PhysX simulation!) of MuJoCo-generated `episode/poses.npz`.
- Persistent Isaac Sim 6.1 process across multiple episodes (amortizes ~25 s startup).
- Exact `PackageRuntime.update_cameras()` pose-dependent wrist camera calibration,
  `hide_head_camera_visuals()`, `restore_finger_assembly()`, `hayfung_r6_dr.LightSequence`,
  `camera_sync.take_matching_frames()` sync verification, and `640x360 -> 320x240` INTER_AREA Q95 JPEG.
- Writes exact `rgb_snapshots.npz`, `camera_calibration.json`, `raw-episode.hdf5`, `review.mp4`,
  and updates `identity.json` so frozen `export_and_audit_111data.py` & `verify_cruise248.py` pass 100%.
- Also supports `--serve PORT` closed-loop evaluation over TCP length-prefixed NPZ.
"""
import tempfile
import argparse
import io
import json
import os
os.environ.setdefault('RP_VISUAL_CAL', 'real_matched')
os.environ.setdefault('RP_VISUAL_CAL_CAM', 'on')
os.environ.setdefault('RP_VISUAL_CAL_ISP', 'off')
os.environ.setdefault('RP_WRIST_MOUNT_VISUAL', 'shipped')
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

RENDER_WH = (640, 360)
OUT_WH = (320, 240)
OBS_STEPS = 15
CAMERAS = {
    'head_camera': '/World/Visual/cam_high/cam_high',
    'left_camera': '/World/Robots/left/link6/cam_left_wrist/cam_left_wrist',
    'right_camera': '/World/Robots/right/link6/cam_right_wrist/cam_right_wrist',
}


def _parse_args():
    ap = argparse.ArgumentParser()
    _bundle_root = Path(__file__).resolve().parent.parent
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    ap.add_argument('--case', type=Path, nargs='*', default=[])
    ap.add_argument('--tickets', type=Path, nargs='+',
                    help='Ordered live physics tickets, published atomically per accepted slot')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--subframes', type=int, default=4)
    ap.add_argument('--serve', type=int, default=0,
                    help='Closed-loop eval server mode: connect to 127.0.0.1:PORT')
    ap.add_argument('--verify-serve', action='store_true',
                    help='After batch rendering, run an in-process TCP --serve self-test on the same cases')
    ap.add_argument('--skip-video', action='store_true')
    ap.add_argument('--tex-streaming', action='store_true')
    ap.add_argument('--pool-dir', type=Path)
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--worker-id', default='')
    ap.add_argument('--lease-ttl', type=float, default=600)
    ap.add_argument('--poll-interval', type=float, default=5)
    ap.add_argument('--drain-file', type=Path)
    ap.add_argument('--gpu-uuid', default='')
    ap.add_argument('--gpu-name', default='')
    args = ap.parse_args()
    if args.pool_dir and (not args.out_dir or args.case or args.tickets or args.serve or args.verify_serve):
        ap.error('--pool-dir requires --out-dir and is exclusive with case/ticket/serve modes')
    return args


def _probe_active_gpu_identity(requested_gpu, expected_uuid, expected_name):
    import csv
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible else []
    token = devices[requested_gpu].strip() if 0 <= requested_gpu < len(devices) else str(requested_gpu)
    try:
        rows = csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name',
                          '--format=csv,noheader'], text=True, timeout=8, stdin=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).splitlines(),skipinitialspace=True)
        found = next(((u,n) for i,u,n in rows if token in (i,u)), None)
    except (OSError, subprocess.SubprocessError, ValueError):
        found = None
    if not found:
        for p in Path('/proc/driver/nvidia/gpus').glob('*/information'):
            fields = dict(line.split(':',1) for line in p.read_text().splitlines() if ':' in line)
            u = fields.get('GPU UUID','').strip()
            if u and token in (u,fields.get('Device Minor','').strip()):
                found = u,fields.get('Model','').strip()
                break
    u,n = found or ('','')
    for expected in (expected_uuid, os.getenv('RP_GPU_UUID')):
        if expected and devices and len(devices) == 1 and devices[0].strip().startswith('GPU-') and devices[0].strip() != expected:
            raise RuntimeError(f'CUDA_VISIBLE_DEVICES mismatch: expected {expected}, got {devices[0]}')
        if expected and u and u != expected:
            raise RuntimeError(f'GPU binding mismatch: expected {expected}, found {u}')
    return dict(schema='handover-standard-active-gpu/1', verified=bool(u),
                requested_uuid=expected_uuid or os.getenv('RP_GPU_UUID') or u,
                requested_renderer_gpu=requested_gpu, active=dict(renderer_gpu=requested_gpu,
                name=n, active=bool(u), uuid=u, uuid_prefix=u.removeprefix('GPU-')[:8]),
                source='driver inventory + configured active_gpu')


ARGS = _parse_args()
BINDING = _probe_active_gpu_identity(ARGS.gpu, ARGS.gpu_uuid, ARGS.gpu_name) if ARGS.pool_dir else None

# Launch Isaac Sim 6.1 headless with BYC_KIT (never set CUDA_VISIBLE_DEVICES; select via active_gpu)
from isaacsim import SimulationApp
app = SimulationApp(
    {
        'headless': True,
        'active_gpu': ARGS.gpu,
        'physics_gpu': int(os.environ.get('RP_PHYSICS_GPU', ARGS.gpu)),
        'multi_gpu': False,
        'limit_cpu_threads': int(os.environ.get('RP_KIT_THREADS','16')),
        'renderer': 'RaytracedLighting',
        'width': RENDER_WH[0],
        'height': RENDER_WH[1],
        'extra_args': ['--portable-root', os.environ.get('RP_PORTABLE_ROOT', str(Path(__file__).resolve().parents[1] / 'portable'))] +
                      ([] if ARGS.tex_streaming else ['--/rtx-transient/resourcemanager/texturestreaming/enabled=false']),
    },
    experience=os.environ.get('BYC_KIT', ''),
)

import cv2
import h5py
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.version import get_version
from pxr import Gf, Sdf, Usd, UsdGeom

PKG_DIR = ARGS.pkg.resolve()
R6_SCENE_DIR = PKG_DIR / 'scene'
for _p in (Path(__file__).resolve().parent, PKG_DIR / 'code/v3_helpers', PKG_DIR / 'code', R6_SCENE_DIR, Path(__file__).resolve().parent / 'pkg_override'):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

from camera_sync import CV_TO_GL, CaptureSyncError, audit_calibration, take_matching_frames
from common_parameters import IDENTITY
from gripper_geometry import restore_finger_assembly
from head_camera_visibility import hide_head_camera_visuals
import hayfung_r6_dr as HDR
from joint_coordinates import ENCODER_SPACE
from package_runtime import PackageRuntime, world as pr_world
from wrist_mount_visual import apply_shipped_wrist_mount_visuals
from sim2real_visual_cal import _resolve_mode, apply_realsense_isp, apply_sim2real_runtime_calibration, apply_sim2real_usd_calibration


def _check_calibration_status(usd_status, rt_status):
    if _resolve_mode(None) == 'real_matched':
        if not usd_status.get('applied'):
            raise RuntimeError(f'USD calibration inactive: {usd_status}')
        if os.environ.get('RP_VISUAL_CAL_CAM', 'on').strip().lower() not in ('off','0','false','none') and not rt_status.get('applied'):
            raise RuntimeError(f'Runtime calibration inactive: {rt_status}')


def _calibrated_camera_intrinsics(stage, cam_name: str, rw: float, rh: float, scale: np.ndarray):
    from sim2real_visual_cal import _load_profile
    cam_flag = os.environ.get('RP_VISUAL_CAL_CAM', 'on').strip().lower()
    if _resolve_mode(None) != 'real_matched' or cam_flag in ('off', '0', 'false', 'none'):
        return None
    if stage is None or cam_name not in ('left_camera', 'right_camera'):
        return None
    cam_prim = stage.GetPrimAtPath(CAMERAS[cam_name])
    if not cam_prim or not cam_prim.IsValid():
        return None
    marker = cam_prim.GetAttribute('ras:sim2realWristIntrinsicsApplied')
    if not (marker and marker.Get()):
        return None

    def _attr_val(attr_name: str):
        attr = cam_prim.GetAttribute('omni:lensdistortion:opencvPinhole:' + attr_name)
        return attr.Get() if (attr and attr.IsValid()) else None

    fx, fy, cx, cy = (_attr_val(k) for k in ('fx', 'fy', 'cx', 'cy'))
    if any(v is None for v in (fx, fy, cx, cy)):
        return None
    side = 'left' if cam_name == 'left_camera' else 'right'
    prof_cfg = (_load_profile() or {}).get('wrist_camera_intrinsics', {}).get(side, {})
    img_size = _attr_val('imageSize')
    if img_size is not None and len(img_size) >= 2:
        cw, ch = float(img_size[0]), float(img_size[1])
    elif prof_cfg.get('width') and prof_cfg.get('height'):
        cw, ch = float(prof_cfg['width']), float(prof_cfg['height'])
    else:
        cw, ch = float(rw), float(rh)
    if not (np.isfinite(cw) and np.isfinite(ch) and cw > 0.0 and ch > 0.0):
        raise RuntimeError(f'Invalid opencvPinhole imageSize on {cam_name}: {(cw, ch)}')
    coeff_keys = ('k1', 'k2', 'p1', 'p2', 'k3')
    raw_coeffs = [_attr_val(k) for k in coeff_keys]
    missing_coeffs = [k for k, v in zip(coeff_keys, raw_coeffs) if v is None]
    if missing_coeffs:
        raise RuntimeError(f'Missing opencvPinhole distortion coeffs on {cam_name}: {missing_coeffs}')
    coeffs = [float(v) for v in raw_coeffs]
    fx_f, fy_f, cx_f, cy_f = float(fx), float(fy), float(cx), float(cy)
    if not (all(np.isfinite(v) for v in (fx_f, fy_f, cx_f, cy_f)) and all(np.isfinite(c) for c in coeffs)):
        raise RuntimeError(f'Non-finite opencvPinhole intrinsics/coeffs on {cam_name}')
    sx, sy = float(rw) / cw, float(rh) / ch
    k_cal_render = np.array([
        [fx_f * sx, 0.0, cx_f * sx],
        [0.0, fy_f * sy, cy_f * sy],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    k_cal_out = scale @ k_cal_render
    out = {
        'model': 'opencvPinhole',
        'source': 'usd_opencv_pinhole_live',
        'native_wh': [int(cw), int(ch)],
        'fx': fx_f,
        'fy': fy_f,
        'cx': cx_f,
        'cy': cy_f,
        'coeffs': coeffs,
        'K_calibrated_render': k_cal_render.tolist(),
        'K_calibrated_out': k_cal_out.tolist(),
    }
    if prof_cfg:
        out['nominal_profile_intrinsics'] = {
            'fx': float(prof_cfg['fx']),
            'fy': float(prof_cfg['fy']),
            'cx': float(prof_cfg['cx']),
            'cy': float(prof_cfg['cy']),
            'coeffs': [float(x) for x in prof_cfg.get('coeffs', [])],
        }
    return out


def _ffmpeg() -> str:
    for cand in (os.environ.get('RP_FFMPEG'), shutil.which('ffmpeg'), '/usr/bin/ffmpeg'):
        if cand and Path(cand).is_file():
            return str(cand)
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path: Path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def _vlen_jpegs(items):
    arr = np.empty(len(items), dtype=object)
    for idx, payload in enumerate(items):
        arr[idx] = np.frombuffer(payload, dtype=np.uint8)
    return arr


class R6Isaac61Renderer:
    """Persistent Isaac Sim 6.1 3-view kinematic replay renderer."""

    def __init__(self, r6_scene_dir: Path, rt_subframes: int = 4):
        self.r6_scene_dir = Path(r6_scene_dir).resolve()
        self.rt_subframes = int(rt_subframes)
        self.ctx = omni.usd.get_context()
        self.stage = None
        self.ras_runtime = None
        self.light_seq = None
        self.last_light_tick = None
        self.products = {}
        self.sensors = {}
        self.last_render_frame = dict.fromkeys(CAMERAS, -1)
        self.xform_cache_ops = {}
        self.parent_inv_cache = {}
        self.case_dir = None
        self._cold_geometry = True

    def _teardown_replicator(self):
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
        self.sensors = {}
        self.products = {}

    def _ensure_xform_handle(self, prim_path: str):
        if prim_path in self.xform_cache_ops:
            return self.xform_cache_ops[prim_path], self.parent_inv_cache[prim_path]
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f'Missing prim on USD stage: {prim_path}')
        parent_path = str(prim.GetParent().GetPath())
        parent_inv = np.linalg.inv(pr_world(self.stage, parent_path))
        xf = UsdGeom.Xformable(prim)
        op_attr = prim.GetAttribute('xformOp:transform:mjReplay')
        op = UsdGeom.XformOp(op_attr) if op_attr else xf.AddTransformOp(
            UsdGeom.XformOp.PrecisionDouble, opSuffix='mjReplay'
        )
        xf.SetXformOpOrder([op])
        self.xform_cache_ops[prim_path] = op
        self.parent_inv_cache[prim_path] = parent_inv
        return op, parent_inv

    def load_case(self, case_dir: Path):
        case_dir = Path(case_dir).resolve()
        self._teardown_replicator()
        self.xform_cache_ops = {}
        self.parent_inv_cache = {}
        self.case_dir = case_dir

        case_meta = _load_json(case_dir / 'case.json')
        dr_applied = _load_json(case_dir / 'domain_randomization.json')

        self.ctx.open_stage(str(case_dir / 'scene.usda'))
        for _ in range(10):
            app.update()
        self.stage = self.ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())

        hide_head_camera_visuals(self.stage)
        restore_finger_assembly(self.stage, self.r6_scene_dir)
        apply_shipped_wrist_mount_visuals(self.stage)
        usd_status = apply_sim2real_usd_calibration(self.stage)
        self.ras_runtime = PackageRuntime(self.stage, self.r6_scene_dir, allow_unaccepted=True)
        rt_status = apply_sim2real_runtime_calibration(self.ras_runtime)
        self.sim2real_cal_status = {'usd': usd_status, 'runtime': rt_status}
        _check_calibration_status(usd_status, rt_status)
        # 1325/1557 16-dim + 6-dim geometric calibration DR: apply exact perturbed wrist cameras & base model
        if (case_dir / 'calibration_dr16.json').exists():
            import calib_dr16_r6 as CDR
            calib_rec = _load_json(case_dir / 'calibration_dr16.json')
            calib_dr16 = CDR.CalibDR16(PKG_DIR / 'config/dr_main5_config.json', calib_rec['group'])
            if calib_dr16.config_sha256 != calib_rec['config_sha256']:
                raise ValueError('calibration DR config changed since the case was composed')
            calib_dr16.apply_model(self.ras_runtime, calib_rec)

        import roboras_full_dr as full
        self.full_dr = full.load_case(case_dir, case_meta)
        self.first_pose = {}
        self.full_calib16 = calib_rec if (case_dir/'calibration_dr16.json').is_file() else None
        if self.full_dr:
            self.full_runtime = full.apply_render(self.stage, self.ras_runtime, self.full_dr)
        lighting = dr_applied['plan']['lighting']
        self.light_seq = HDR.LightSequence(lighting) if lighting['enabled'] else None
        self.last_light_tick = None
        self.update_lighting(0.0)

        # Initialize Replicator 3-view render products (640x360)
        rep.set_global_seed(int(case_meta['seed']))
        rep.orchestrator.set_capture_on_play(False)
        for name, path in CAMERAS.items():
            if not UsdGeom.Camera.Get(self.stage, path):
                raise RuntimeError(f'Missing r6 camera: {path}')
            prod = rep.create.render_product(path, RENDER_WH)
            self.products[name] = prod
            self.sensors[name] = {k: rep.AnnotatorRegistry.get_annotator(k) for k in ('rgb', 'CameraParams')}
            for ann in self.sensors[name].values():
                ann.attach(prod)

        for _ in range(6):
            app.update()
        ready = set()
        last_diag = {}
        warm_deadline=time.monotonic()+float(os.environ.get('RP_RGB_WARMUP_S','240'))
        w_i=-1
        while w_i<59 or time.monotonic()<warm_deadline:
            w_i+=1
            ready.clear()
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0,
                                  pause_timeline=True, wait_for_render=True)
            app.update()
            for name, prod in self.products.items():
                try:
                    rgb = np.asarray(self.sensors[name]['rgb'].get_data())
                    params = self.sensors[name]['CameraParams'].get_data()
                    has_rgb = (rgb.ndim == 3 and rgb.shape[0] == RENDER_WH[1] and rgb.shape[1] == RENDER_WH[0])
                    has_cam = (isinstance(params, dict) and 'cameraViewTransform' in params and 'cameraProjection' in params)
                    fn = self._frame_number(name)
                    last_diag[name] = (rgb.shape, has_cam, fn)
                    if has_rgb and has_cam and isinstance(fn, int) and fn>=0:
                        ready.add(name)
                except Exception as exc:
                    last_diag[name] = repr(exc)
            if len(ready) == len(self.products):
                print(f'RENDER_WARMUP_OK [{case_dir.parent.name}] iter={w_i + 1} diag={last_diag}', flush=True)
                break
            if w_i>=59:time.sleep(.1)
        if ready != set(self.products):
            raise RuntimeError(f'Render warmup incomplete for {case_dir}: ready={ready} diag={last_diag}')

        # Reset last_render_frame to current frame numbers so first capture strictly advances
        for name in self.products:
            self.last_render_frame[name] = int(self._frame_number(name))
        return case_meta, dr_applied

    def _frame_number(self, name: str) -> int:
        prod = self.products[name]
        try:
            ht = getattr(prod, 'hydra_texture', None)
            if ht is not None:
                info = ht.get_frame_info()
                fn = info.get('frame_number') if isinstance(info, dict) else None
                if isinstance(fn, int) and fn >= 0:
                    return int(fn)
        except Exception:
            pass
        # Kit updates and Hydra render frames are different clocks. Wait for the sensor.
        return -1

    def update_lighting(self, t_s: float):
        if self.light_seq is None:
            return
        st = self.light_seq.at(max(0.0, float(t_s)))
        if st['tick'] != self.last_light_tick:
            HDR.apply_light_values(self.stage, st)
            self.last_light_tick = st['tick']

    def set_poses(self, link_names, link_mats, bottle_prims, bottle_mats, clutter_prims, clutter_mats, time_s: float):
        # Pre-resolve xform handles outside ChangeBlock on first frame
        link_paths = []
        for ln in link_names:
            side, lname = str(ln).split('_', 1)
            p = f'/World/Robots/{side}/{lname}'
            self._ensure_xform_handle(p)
            link_paths.append(p)
        b_paths = [str(p) for p in bottle_prims]
        for p in b_paths:
            self._ensure_xform_handle(p)
        c_paths = [str(p) for p in clutter_prims]
        for p in c_paths:
            self._ensure_xform_handle(p)

        with Sdf.ChangeBlock():
            for p, T in zip(link_paths, link_mats):
                op, pinv = self.xform_cache_ops[p], self.parent_inv_cache[p]
                local = pinv @ T
                op.Set(Gf.Matrix4d(local.T.tolist()))
            for p, T in zip(b_paths, bottle_mats):
                op, pinv = self.xform_cache_ops[p], self.parent_inv_cache[p]
                local = pinv @ T
                op.Set(Gf.Matrix4d(local.T.tolist()))
            for p, T in zip(c_paths, clutter_mats):
                op, pinv = self.xform_cache_ops[p], self.parent_inv_cache[p]
                local = pinv @ T
                op.Set(Gf.Matrix4d(local.T.tolist()))

        # Calibrated posture-dependent wrist cameras (uses /World/Robots/{side}/link6)
        self.ras_runtime.update_cameras()
        self.update_lighting(time_s)

    def _resync_cold_forearms(self):
        """Make Hydra repopulate both visual meshes after the first RTX products are ready."""
        meshes = []
        for side, name in (('left', 'link3'), ('right', 'link3_001')):
            path = f'/World/Robots/{side}/link3/Visual/{name}'
            mesh = self.stage.GetPrimAtPath(path)
            if mesh and mesh.IsActive():
                meshes.append(mesh)
        # Hydra must consume the removal and the addition on different frames.
        # Clear the transient session opinions to recover the composed prims and bindings.
        try:
            for mesh in meshes:
                mesh.SetActive(False)
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0,
                                  pause_timeline=True, wait_for_render=True)
            app.update()
        finally:
            for mesh in meshes:
                mesh.ClearActive()
        self._cold_geometry = False

    def capture_frame(self, is_first: bool = False):
        xc = UsdGeom.XformCache()
        expected = {
            name: np.asarray(xc.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path)), dtype=float).T @ CV_TO_GL
            for name, path in CAMERAS.items()
        }

        if is_first:
            if self._cold_geometry:
                self._resync_cold_forearms()
            # Extra settle render on frame 0 so RTX textures/materials are 100% resident
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0,
                                  pause_timeline=True, wait_for_render=True)
            for name in self.products:
                fn = self._frame_number(name)
                self.last_render_frame[name] = max(self.last_render_frame[name], fn)

        def _render():
            rep.orchestrator.step(rt_subframes=self.rt_subframes, delta_time=0.0,
                                  pause_timeline=True, wait_for_render=True)
            return {
                name: (
                    self._frame_number(name),
                    params['cameraViewTransform'],
                    (params, np.array(self.sensors[name]['rgb'].get_data(), copy=True)),
                )
                for name in CAMERAS
                for params in (self.sensors[name]['CameraParams'].get_data(),)
            }

        frames, attempts = take_matching_frames(expected, self.last_render_frame, _render)

        rgbs = {}
        jpegs = {}
        cams_cal = {}
        rw, rh = RENDER_WH
        ow, oh = OUT_WH
        scale = np.diag([ow / rw, oh / rh, 1.0])
        for cam_name, (frame_number, view, (params, frame)) in frames.items():
            rgb = frame[:, :, :3]
            if rgb.shape != (rh, rw, 3) or rgb.dtype != np.uint8:
                raise RuntimeError(f'Invalid RGB from {cam_name}: {rgb.shape} {rgb.dtype}')
            rgb = apply_realsense_isp(rgb, cam_name)
            resized = cv2.resize(rgb, OUT_WH, interpolation=cv2.INTER_AREA)
            rgbs[cam_name] = resized
            ok, buf = cv2.imencode('.jpg', cv2.cvtColor(resized, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise RuntimeError(f'JPEG encode failed for {cam_name}')
            jpegs[cam_name] = buf.tobytes()

            proj = np.asarray(params['cameraProjection'], dtype=float).reshape(4, 4)
            view_m = np.asarray(view, dtype=float).reshape(4, 4)
            k_render = np.array([
                [abs(rw * 0.5 * proj[0, 0]), 0.0, rw * (1.0 - proj[2, 0]) / 2.0],
                [0.0, abs(rh * 0.5 * proj[1, 1]), rh * (1.0 + proj[2, 1]) / 2.0],
                [0.0, 0.0, 1.0],
            ], dtype=float)
            if self.full_dr:
                from roboras_full_dr import verify_projection
                verify_projection(proj, self.full_dr, cam_name)
                if is_first:
                    from roboras_full_dr import rendered_pose
                    self.first_pose[cam_name] = rendered_pose(self.ras_runtime, self.full_dr, self.full_calib16, cam_name, view_m)
            k_out = scale @ k_render
            cam_entry = {
                'K': k_out.tolist(),
                'K_render': k_render.tolist(),
                'native_wh': [1280, 720],
                'render_wh': [rw, rh],
                'output_wh': [ow, oh],
                'resize_policy': 'full_frame_area_resize_640x360_to_320x240',
                'world_from_cv': expected[cam_name].tolist(),
                'rtx_view': view_m.tolist(),
                'rtx_projection': proj.tolist(),
                'render_frame_number': int(frame_number),
            }
            cal_intr = _calibrated_camera_intrinsics(self.stage, cam_name, rw, rh, scale)
            if cal_intr is not None:
                cam_entry['calibrated_intrinsics'] = cal_intr
            cams_cal[cam_name] = cam_entry
            self.last_render_frame[cam_name] = int(frame_number)
        return rgbs, jpegs, cams_cal, attempts

    def render_case_batch(self, case_dir: Path, skip_video: bool = False, output_dir: Path | None = None):
        if output_dir is None:
            return self._render_batch(case_dir, skip_video)
        # Keep writer-native extensions (NumPy and ffmpeg infer formats).
        with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
            summary = self._render_batch(case_dir, skip_video, Path(tmp))
            for src in Path(tmp).iterdir():
                with src.open('rb+') as f:
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(src, output_dir/src.name)
            return summary

    def _render_batch(self, case_dir, skip_video, stage=None):
        t0 = time.time()
        case_dir = Path(case_dir).resolve()
        ep = case_dir / 'episode'
        self.load_case(case_dir)

        poses = np.load(ep / 'poses.npz', allow_pickle=False)
        obs_times = poses['obs_times']
        obs_phases = poses['obs_phases']
        link_names = [str(x) for x in poses['link_names']]
        link_mats = poses['link_mats']
        bottle_prims = [str(x) for x in poses['bottle_prims']]
        bottle_mats = poses['bottle_mats']
        clutter_prims = [str(x) for x in poses['clutter_prims']]
        clutter_mats = poses['clutter_mats']

        n_frames = len(obs_times)
        obs_jpegs = {cam: [] for cam in CAMERAS}
        obs_calib = []
        strip_frames = []

        for idx in range(n_frames):
            t_s = float(obs_times[idx])
            phase_label = str(obs_phases[idx])
            c_mats_i = clutter_mats[idx] if len(clutter_prims) else np.zeros((0, 4, 4), dtype=np.float64)
            self.set_poses(link_names, link_mats[idx], bottle_prims, bottle_mats[idx], clutter_prims, c_mats_i, t_s)
            rgbs, jpegs, cams_cal, attempts = self.capture_frame(is_first=(idx == 0))
            for cam in CAMERAS:
                obs_jpegs[cam].append(jpegs[cam])
            obs_calib.append({
                'time_s': t_s,
                'phase': phase_label,
                'cameras': cams_cal,
                'capture_attempts': int(attempts),
            })
            if not skip_video:
                strip_frames.append(np.hstack([rgbs['head_camera'], rgbs['left_camera'], rgbs['right_camera']]))
            if idx == 29:
                if not any(obs_jpegs[c][-1] != obs_jpegs[c][0] for c in CAMERAS):
                    raise RuntimeError('Stale Replicator frame detected at frame 30')
            if (idx + 1) % 50 == 0 or idx == n_frames - 1:
                print(f'RENDER_PROGRESS [{case_dir.parent.name}] {idx + 1}/{n_frames} ({time.time() - t0:.1f}s)', flush=True)

        # Self-audit camera sync before writing outputs
        sync_summary = audit_calibration(obs_calib, list(CAMERAS))

        if self.full_dr:
            from roboras_full_dr import verify_projection
            if sync_summary['peak_pose_matrix_error'] >= 1e-5:
                raise ValueError(f'RoboRAS camera sync exceeds 1e-5: {sync_summary}')
            cameras = {}
            for name,row in obs_calib[0]['cameras'].items():
                cameras[name] = dict(**self.first_pose[name], view=row['rtx_view'],
                    projection=row['rtx_projection'], focal_scale=verify_projection(np.asarray(row['rtx_projection']),self.full_dr,name))
            _write_json((stage or ep) / 'roboras_dr_render_readback.json', dict(cameras=cameras, sync=sync_summary))

        # 1. rgb_snapshots.npz
        snap_dict = {}
        for cam_name, frames in obs_jpegs.items():
            snap_dict[f'{cam_name}_bytes'] = np.frombuffer(b''.join(frames), dtype=np.uint8)
            snap_dict[f'{cam_name}_offsets'] = np.array([0, *np.cumsum([len(x) for x in frames])], dtype=np.int64)
        np.savez_compressed((stage or ep) / 'rgb_snapshots.npz', **snap_dict)

        # 2. camera_calibration.json
        _write_json((stage or ep) / 'camera_calibration.json', obs_calib)

        # 3. raw-episode.hdf5 (matches run_r6_episode.py contract verbatim)
        traj = np.load(ep / 'trajectory.npz', allow_pickle=False)
        raw_p = np.load(ep / 'raw_physics.npz', allow_pickle=False)
        obs_times_arr = traj['time_s']
        obs_q14_arr = traj['q14']
        phys_tick = len(raw_p['timestamp'])
        n_actions = phys_tick // OBS_STEPS
        obs_ticks = np.arange(0, phys_tick, OBS_STEPS, dtype=np.int64)
        assert len(obs_ticks) == n_actions and len(obs_times_arr) == n_actions + 1 == n_frames

        with h5py.File((stage or case_dir) / 'raw-episode.hdf5', 'w') as hf:
            if self.full_dr:
                hf.attrs['roboras_dr'] = json.dumps(self.full_dr)
                hf.attrs['roboras_dr_readback'] = (ep/'roboras_dr_readback.json').read_text()
                hf.attrs['roboras_dr_render_readback'] = ((stage or ep)/'roboras_dr_render_readback.json').read_text()
            hf.attrs.update(
                action_semantics='absolute_joint_target_same_row',
                domain='RoboRAS',
                A_enabled=True,
                ab=True,
                C_adapter='C',
                A_model_source='r6/scene/calibration/{left,right}_100.json',
                control_mode=IDENTITY,
                joint_coordinate_space=ENCODER_SPACE,
            )
            hf.create_dataset('timestamp/observation', data=obs_times_arr[:-1])
            hf.create_dataset('observation/qpos', data=obs_q14_arr[:-1].astype(np.float32))
            hf.create_dataset('provenance/physics_tick', data=obs_ticks)
            hf.create_dataset('provenance/command_tick', data=raw_p['command_tick'][obs_ticks])
            hf.create_dataset('action/qpos_target', data=raw_p['action_qpos_target'][obs_ticks])
            hf.create_dataset('reference/servo_qpos_target', data=raw_p['servo_qpos_target'][obs_ticks])
            for cam_name in CAMERAS:
                hf.create_dataset(
                    f'observation/{cam_name}/rgb',
                    data=_vlen_jpegs(obs_jpegs[cam_name][:-1]),
                    dtype=h5py.vlen_dtype(np.uint8),
                )
            raw_g = hf.create_group('raw_250hz')
            raw_g.create_dataset('timestamp', data=raw_p['timestamp'])
            raw_g.create_dataset('physical_home_qpos', data=raw_p['physical_home_qpos'])
            raw_g.create_dataset('command_tick', data=raw_p['command_tick'])
            raw_g.create_dataset('action_qpos_target', data=raw_p['action_qpos_target'])
            raw_g.create_dataset('servo_qpos_target', data=raw_p['servo_qpos_target'])
            raw_g.create_dataset('gripper_model_feedback_mm', data=raw_p['gripper_model_feedback_mm'])
            raw_g.create_dataset('gripper_slide_target4', data=raw_p['gripper_slide_target4'])
            raw_g.create_dataset(
                'gripper_branch',
                data=raw_p['gripper_branch'].astype(object),
                dtype=h5py.string_dtype('utf-8'),
            )
            for name in ('measured_usd_q12', 'servo_usd_q12', 'servo_usd_velocity12', 'servo_raw_velocity12'):
                raw_g.create_dataset(name, data=raw_p[name])

        # 4. Update identity.json with exact Isaac 6.1 version and write gpu_binding_readback.json
        ident = {} if stage else _load_json(ep / 'identity.json')
        ident['isaac_version'] = list(get_version())
        ident['rt_subframes'] = self.rt_subframes
        ident['renderer_backend'] = 'isaacsim-6.1-kinematic-replay'
        _write_json(stage/'identity_render_patch.json' if stage else ep/'identity.json', ident)
        _write_json((stage or case_dir)/'gpu_binding_readback.json',
                    BINDING or _probe_active_gpu_identity(ARGS.gpu, ARGS.gpu_uuid, ARGS.gpu_name))

        # 5. Write 960x240 3-view review.mp4
        if not skip_video:
            ffmpeg_cmd = [
                _ffmpeg(), '-y', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-s', '960x240', '-r', '16.6667', '-i', 'pipe:0',
                '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str((stage or case_dir) / 'review.mp4'),
            ]
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            for strip in strip_frames:
                proc.stdin.write(strip.tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError('ffmpeg review.mp4 failed')

        wall_s = time.time() - t0
        summary = {
            'slot': case_dir.parent.name,
            'frames': n_frames,
            'views_verified': sync_summary['views_verified'],
            'retry_obs': sync_summary['retry_observations'],
            'peak_cam_err': sync_summary['peak_pose_matrix_error'],
            'wall_s': round(wall_s, 2),
            'fps': round(n_frames / max(wall_s, 1e-6), 2),
        }
        print('RENDER_DONE', json.dumps(summary), flush=True)
        return summary

    def serve(self, port: int):
        """Closed-loop TCP server mode (length-prefixed NPZ)."""
        sock = socket.create_connection(('127.0.0.1', int(port)))
        fh = sock.makefile('rwb')

        def recv():
            head = fh.read(4)
            if len(head) < 4:
                return None
            nbytes = struct.unpack('<I', head)[0]
            with np.load(io.BytesIO(fh.read(nbytes)), allow_pickle=False) as z:
                return {k: z[k] for k in z.files}

        def send(**kwargs):
            buf = io.BytesIO()
            np.savez(buf, **kwargs)
            payload = buf.getvalue()
            fh.write(struct.pack('<I', len(payload)))
            fh.write(payload)
            fh.flush()

        fresh = True
        while True:
            req = recv()
            if req is None or str(req['cmd']) == 'quit':
                break
            cmd = str(req['cmd'])
            if cmd == 'episode':
                try:
                    self.load_case(Path(str(req['case_dir'])))
                    fresh = True
                    send(ok=np.int32(1))
                except Exception as exc:
                    send(ok=np.int32(0), error=np.asarray(repr(exc)))
                    raise
            elif cmd == 'render_batch':
                try:
                    summary = self.render_case_batch(Path(str(req['case_dir'])),
                                                     skip_video=bool(int(req.get('skip_video', 0))))
                    fresh = True
                    send(ok=np.int32(1), summary=np.asarray(json.dumps(summary)))
                except Exception as exc:
                    send(ok=np.int32(0), error=np.asarray(repr(exc)))
                    raise
            elif cmd in ('frame', 'jpeg'):
                try:
                    if 'case_dir' in req and Path(str(req['case_dir'])).resolve() != self.case_dir:
                        send(ok=np.int32(0), error=np.asarray('case_dir differs from active stage'))
                        continue
                    link_names = [str(x) for x in req['link_names']]
                    bottle_prims = [str(x) for x in req['bottle_prims']]
                    clutter_prims = [str(x) for x in req['clutter_prims']]
                    self.set_poses(
                        link_names, req['link_mats'],
                        bottle_prims, req['bottle_mats'],
                        clutter_prims, req['clutter_mats'],
                        float(req['time_s']),
                    )
                    rgbs, jpegs, _, attempts = self.capture_frame(is_first=fresh)
                    fresh = False
                    if cmd == 'jpeg':
                        send(
                            ok=np.int32(1),
                            head_camera=np.frombuffer(bytes(jpegs['head_camera']), dtype=np.uint8),
                            left_camera=np.frombuffer(bytes(jpegs['left_camera']), dtype=np.uint8),
                            right_camera=np.frombuffer(bytes(jpegs['right_camera']), dtype=np.uint8),
                            attempts=np.int32(attempts),
                        )
                    else:
                        send(
                            ok=np.int32(1),
                            head_camera=rgbs['head_camera'],
                            left_camera=rgbs['left_camera'],
                            right_camera=rgbs['right_camera'],
                            attempts=np.int32(attempts),
                        )
                except Exception as exc:
                    send(ok=np.int32(0), error=np.asarray(repr(exc)))
                    raise
            else:
                send(ok=np.int32(0), error=np.asarray(f'Unknown command: {cmd}'))
                raise RuntimeError(f'Unknown command: {cmd}')
        sock.close()


def _verify_serve_parity(renderer: R6Isaac61Renderer, cases):
    import threading
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    results = []
    err_holder = []

    def client_fn():
        try:
            conn, _ = srv.accept()
            fh = conn.makefile('rwb')

            def send(**kw):
                b = io.BytesIO()
                np.savez(b, **kw)
                p = b.getvalue()
                fh.write(struct.pack('<I', len(p)))
                fh.write(p)
                fh.flush()

            def recv():
                h = fh.read(4)
                if len(h) < 4:
                    return None
                n = struct.unpack('<I', h)[0]
                with np.load(io.BytesIO(fh.read(n)), allow_pickle=False) as z:
                    return {k: z[k] for k in z.files}

            def decode_snap(npz_p, cam, idx):
                with np.load(npz_p, allow_pickle=False) as z:
                    offs = z[f'{cam}_offsets']
                    raw = z[f'{cam}_bytes'][int(offs[idx]):int(offs[idx + 1])]
                return cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            for cdir in cases:
                cdir = Path(cdir).resolve()
                slot = cdir.parent.name
                ep = cdir / 'episode'
                t0 = time.time()
                send(cmd=np.asarray('episode'), case_dir=np.asarray(str(cdir)))
                ack = recv()
                assert ack is not None and int(ack['ok']) == 1
                load_s = time.time() - t0
                poses = np.load(ep / 'poses.npz', allow_pickle=False)
                n_tot = len(poses['obs_times'])
                check_idx = [i for i in (0, 50, 100, n_tot - 1) if i < n_tot]
                snap_p = ep / 'rgb_snapshots.npz'
                t_f0 = time.time()
                per_f = []
                for idx in check_idx:
                    cm = poses['clutter_mats'][idx] if len(poses['clutter_prims']) else np.zeros((0, 4, 4), dtype=np.float64)
                    send(
                        cmd=np.asarray('frame'),
                        link_names=poses['link_names'],
                        link_mats=poses['link_mats'][idx],
                        bottle_prims=poses['bottle_prims'],
                        bottle_mats=poses['bottle_mats'][idx],
                        clutter_prims=poses['clutter_prims'],
                        clutter_mats=cm,
                        time_s=np.float64(poses['obs_times'][idx]),
                    )
                    resp = recv()
                    diffs = {}
                    for cam in CAMERAS:
                        im_b = decode_snap(snap_p, cam, idx)
                        diffs[cam] = round(float(np.mean(np.abs(resp[cam].astype(np.float32) - im_b.astype(np.float32)))), 3)
                    per_f.append({'frame': int(idx), 'attempts': int(resp['attempts']), 'vs_batch': diffs})
                results.append({
                    'slot': slot,
                    'load_s': round(load_s, 2),
                    'ms_per_3view': round(1000.0 * (time.time() - t_f0) / max(len(check_idx), 1), 1),
                    'first_frame_vs_batch': per_f[0]['vs_batch'],
                    'frames': per_f,
                })
            send(cmd=np.asarray('quit'))
            fh.close()
            conn.close()
        except Exception as exc:
            err_holder.append(exc)
        finally:
            srv.close()

    th = threading.Thread(target=client_fn, daemon=True)
    th.start()
    renderer.serve(port)
    th.join(timeout=30)
    if err_holder:
        raise err_holder[0]
    print('SERVE_PARITY', json.dumps(results, indent=2), flush=True)


def main():
    renderer = R6Isaac61Renderer(R6_SCENE_DIR, rt_subframes=ARGS.subframes)
    if ARGS.serve:
        renderer.serve(ARGS.serve)
    elif ARGS.pool_dir:
        from spec_gpu_pool import PoolStore, run_lane
        store = PoolStore(ARGS.out_dir)
        if ARGS.pool_dir.resolve() != store.pool_dir:
            raise ValueError('pool directory does not match --out-dir')
        try:
            run_lane(store, ARGS, renderer)
        except BaseException as exc:
            renderer._teardown_replicator()
            app.close()
            raise exc
    else:
        for case_dir in ARGS.case:
            renderer.render_case_batch(case_dir, skip_video=ARGS.skip_video)
        for ticket in ARGS.tickets or ():
            while not ticket.is_file():
                if (ticket.parent/'failed.json').exists():
                    raise RuntimeError('Physics preparation failed: '+str(ticket.parent/'failed.json'))
                time.sleep(.5)
            renderer.render_case_batch(Path(json.loads(ticket.read_text())['case']), skip_video=ARGS.skip_video)
        if ARGS.verify_serve and ARGS.case:
            _verify_serve_parity(renderer, ARGS.case)
    renderer._teardown_replicator()
    app.close()


if __name__ == '__main__':
    main()
