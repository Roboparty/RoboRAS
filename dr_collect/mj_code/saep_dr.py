"""Paper-exact RoboRAS SAEP Domain Randomization (arXiv:2612.12589, Sec. III-B, Eq. s2r_domain).

Implements the tuning-free posterior-driven Gaussian working distribution:

    theta   ~ N(theta_hat_eff, gamma^2 * Sigma_eff)            # 16-D SAEP per arm (default gamma=1.0)
    b_c     ~ N(0, kappa_max_c^2 * Sigma_b_c + Sigma_rem_c)    # 6-D camera-only right perturbation
    eta_dyn ~ N(eta_hat_dyn, Sigma_dyn)                        # optional dynamic posterior (log-space positive params,
                                                               # discrete delay rounded to sim_dt)

No hand-tuned uniform or truncated-normal heuristic ranges are injected here.
Optional head-camera bias (`head_camera.cov_b`) and dynamic covariance (`dynamic.arms.<side>.cov_dyn`)
are drawn strictly from calibrated posterior covariance blocks when present in the config JSON;
otherwise those components stay at their calibrated point estimates (zero delta).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = 'roboras-saep-dr/1'
SIDES = ('left', 'right')
HEAD = '/World/Visual/cam_high/cam_high'
CV_GL = np.diag([1.0, -1.0, -1.0, 1.0])
DEFAULT_SIM_DT = 0.004
DYN_ORDER = ('delay_s', 'ln_tau_fast', 'ln_tau_slow', 'ln_vmax', 'ln_amax')


def _default_config_path() -> Path:
    pkg_dir = Path(
        os.environ.get(
            'RP_PKG_DIR',
            str(Path(__file__).resolve().parent.parent / 'packages' / 'rp121-calib1204' / 'fast' / 'package'),
        )
    )
    return Path(os.environ.get('R6_CALIB_DR_CONFIG', str(pkg_dir / 'config' / 'dr_main5_config.json')))


def _import_calib_dr16():
    try:
        from calib_dr16_r6 import CalibDR16  # type: ignore
        return CalibDR16
    except ImportError:
        pkg_code = _default_config_path().parent.parent / 'code'
        if str(pkg_code) not in sys.path:
            sys.path.insert(0, str(pkg_code))
        from calib_dr16_r6 import CalibDR16  # type: ignore
        return CalibDR16


def _rng(seed: int, tag: str) -> np.random.Generator:
    digest = hashlib.sha256(f'{tag}:{int(seed)}'.encode('utf-8')).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, 'little'))


def _chol_psd(cov: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    c = np.asarray(cov, dtype=float)
    c = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(c)
    if float(vals.min()) < -1e-9:
        raise ValueError(f'Posterior covariance is not PSD (min eigenvalue {vals.min()})')
    vals = np.maximum(vals, 0.0)
    if float(vals.min()) <= eps:
        return vecs * np.sqrt(vals)[None, :]
    return np.linalg.cholesky(c)


def switch(value=None) -> str:
    if value is None:
        value = os.environ.get('R6_SAEP_DR', os.environ.get('R6_ROBORAS_DR', 'on'))
    if value not in ('on', 'off'):
        raise ValueError(f'Invalid SAEP DR switch: {value!r} (expected "on" or "off")')
    return value


def transform(vec6) -> np.ndarray:
    """Convert [rotvec(3) rad, trans(3) m] to a 4x4 SE(3) matrix."""
    v = np.asarray(vec6, dtype=float)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:6]
    return T


def checked(got, want, tol: float = 1e-7):
    np.testing.assert_allclose(got, want, atol=tol, rtol=1e-7)
    return np.asarray(got).tolist()


def _zero_dyn(n_joints: int = 6) -> dict:
    zeros = [0.0] * n_joints
    return {
        'delay_delta_s': list(zeros),
        'log_tau_fast_delta': list(zeros),
        'log_tau_slow_delta': list(zeros),
        'log_vmax_delta': list(zeros),
        'log_amax_delta': list(zeros),
        'source': 'point_estimate',
    }


def _sample_dynamic_arm(side: str, seed: int, dyn_cfg: dict | None, n_joints: int = 6) -> dict:
    """Sample calibrated dynamic posterior in log space for positive parameters."""
    if not dyn_cfg:
        return _zero_dyn(n_joints)
    arm_cfg = (dyn_cfg.get('arms') or {}).get(side)
    if not arm_cfg:
        return _zero_dyn(n_joints)
    rng = _rng(seed, f'c2-dyn:{side}')
    if 'cov_dyn' in arm_cfg:
        # Full coupled covariance over (n_joints * 5) entries in DYN_ORDER per joint.
        cov = np.asarray(arm_cfg['cov_dyn'], dtype=float)
        expected = n_joints * len(DYN_ORDER)
        if cov.shape != (expected, expected):
            raise ValueError(f'{side}: cov_dyn shape {cov.shape} != {(expected, expected)}')
        draw = (_chol_psd(cov) @ rng.standard_normal(expected)).reshape(n_joints, len(DYN_ORDER))
        return {
            'delay_delta_s': draw[:, 0].tolist(),
            'log_tau_fast_delta': draw[:, 1].tolist(),
            'log_tau_slow_delta': draw[:, 2].tolist(),
            'log_vmax_delta': draw[:, 3].tolist(),
            'log_amax_delta': draw[:, 4].tolist(),
            'source': 'posterior_coupled',
        }
    if 'joints' in arm_cfg:
        # Per-joint 5x5 covariance blocks matching DYN_ORDER.
        joints = arm_cfg['joints']
        if len(joints) != n_joints:
            raise ValueError(f'{side}: expected {n_joints} dynamic joint blocks, got {len(joints)}')
        rows = []
        for j, jcfg in enumerate(joints):
            cov_j = np.asarray(jcfg['cov'], dtype=float)
            if cov_j.shape != (len(DYN_ORDER), len(DYN_ORDER)):
                raise ValueError(f'{side} J{j + 1}: cov shape {cov_j.shape} != (5, 5)')
            rows.append(_chol_psd(cov_j) @ rng.standard_normal(len(DYN_ORDER)))
        draw = np.stack(rows, axis=0)
        return {
            'delay_delta_s': draw[:, 0].tolist(),
            'log_tau_fast_delta': draw[:, 1].tolist(),
            'log_tau_slow_delta': draw[:, 2].tolist(),
            'log_vmax_delta': draw[:, 3].tolist(),
            'log_amax_delta': draw[:, 4].tolist(),
            'source': 'posterior_per_joint',
        }
    return _zero_dyn(n_joints)


def sample(
    seed: int,
    group: str = 'G5',
    gamma: float = 1.0,
    config_path: str | Path | None = None,
    sim_dt: float = DEFAULT_SIM_DT,
) -> dict:
    """Draw one episode-level SAEP posterior sample matching paper Eq. (s2r_domain)."""
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f'gamma must be finite and positive, got {gamma!r}')
    sim_dt = float(sim_dt)
    if not np.isfinite(sim_dt) or sim_dt <= 0.0:
        raise ValueError(f'sim_dt must be finite and positive, got {sim_dt!r}')

    if group == 'off':
        zero16 = [0.0] * 16
        zero6 = [0.0] * 6
        return {
            'schema': SCHEMA,
            'seed': int(seed),
            'calib_group': 'off',
            'gamma': gamma,
            'sim_dt_s': sim_dt,
            'applied': False,
            'arms': {
                s: {
                    'delta16': list(zero16),
                    'b6': list(zero6),
                    'z16': list(zero16),
                    'z6': list(zero6),
                    'dynamic': _zero_dyn(6),
                }
                for s in SIDES
            },
            'cameras': {'head_camera': {'b6': list(zero6), 'source': 'point_estimate'}},
        }

    cfg_path = Path(config_path) if config_path is not None else _default_config_path()
    CalibDR16 = _import_calib_dr16()
    cdr = CalibDR16(cfg_path, group, gamma=gamma)
    rec16 = cdr.sample(int(seed))
    cfg = cdr.config

    arms = {}
    dyn_cfg = cfg.get('dynamic') if group != 'G1' else None
    for side in SIDES:
        entry = rec16['arms'][side]
        arms[side] = {
            'delta16': entry['delta16'],
            'b6': entry['b6'],
            'z16': entry['z16'],
            'z6': entry['z6'],
            'dynamic': _sample_dynamic_arm(side, int(seed), dyn_cfg),
        }

    head_cfg = (cfg.get('head_camera') or {}) if group != 'G1' else {}
    if head_cfg.get('cov_b') is not None:
        cov_head = np.asarray(head_cfg['cov_b'], dtype=float)
        if cov_head.shape != (6, 6):
            raise ValueError(f'head_camera.cov_b shape {cov_head.shape} != (6, 6)')
        b_head = (_chol_psd(cov_head) @ _rng(seed, 'c2-head-b').standard_normal(6)).tolist()
        head_src = 'posterior_cov_b'
    else:
        b_head = [0.0] * 6
        head_src = 'point_estimate'

    return {
        'schema': SCHEMA,
        'seed': int(seed),
        'calib_group': group,
        'gamma': gamma,
        'sim_dt_s': sim_dt,
        'config_sha256': rec16['config_sha256'],
        'applied': group != 'G1',
        'arms': arms,
        'cameras': {'head_camera': {'b6': b_head, 'source': head_src}},
    }


def load_case(case_dir: Path, meta: dict):
    """Load and verify case/saep_dr.json against case metadata."""
    record_path = Path(case_dir) / 'saep_dr.json'
    if not record_path.exists() and 'saep_dr' not in meta:
        return None
    rec = json.loads(record_path.read_text(encoding='utf-8'))
    if rec != meta.get('saep_dr') or rec.get('schema') != SCHEMA or rec.get('seed') != meta.get('seed'):
        raise ValueError('SAEP DR episode record mismatch')
    return rec


def apply_runtime(rt, rec: dict) -> dict:
    """Verify SAEP geometric/camera perturbation is active on runtime (no extra hand-tuned noise)."""
    if getattr(rt, '_saep_dr_applied', False):
        raise ValueError('SAEP DR already applied to this runtime')
    expected_group = rec['calib_group']
    applied_group = rt.model.get('_calib_dr16_applied', {}).get('group', 'off')
    if expected_group != 'off' and applied_group != expected_group:
        raise ValueError(f'CalibDR16 group mismatch: runtime={applied_group!r}, saep_dr={expected_group!r}')
    rt._saep_dr_applied = True
    out = {}
    for side in SIDES:
        arm = rt.model['baseline']['arms'][side]
        frozen = rt.model['layer_frozen']['arms'][side]
        out[side] = {
            'offset_rad': np.asarray(arm['offset'], dtype=float).tolist(),
            'wrist_mount': np.asarray(frozen['T_link_camera'], dtype=float).tolist(),
        }
    return out


def author_cameras(stage, rt, rec: dict) -> dict:
    """Apply optional calibrated head-camera bias b_head (zero when absent)."""
    from pxr import UsdGeom
    from package_runtime import world, set_world

    if 'camera_usd' in rec or getattr(rt, '_saep_cameras_applied', False):
        raise ValueError('SAEP camera perturbation already authored')
    rt._saep_cameras_applied = True

    nominal_head = world(stage, HEAD).copy()
    b_head = np.asarray(rec['cameras']['head_camera']['b6'], dtype=float)
    # b_head is parameterized in OpenCV camera frame (+X right, +Y down, +Z forward);
    # USD/OpenGL camera frame satisfies T_gl = T_cv @ CV_GL with CV_GL = diag(1, -1, -1, 1).
    target_head = (nominal_head @ CV_GL) @ transform(b_head) @ CV_GL
    if np.any(b_head != 0.0):
        set_world(stage, HEAD, target_head)
    result = {
        'head_camera': {
            'nominal_world': nominal_head.tolist(),
            'world': checked(world(stage, HEAD), target_head),
            'b6': b_head.tolist(),
        }
    }
    for side in SIDES:
        key = f'{side}_wrist'
        cam = UsdGeom.Camera.Get(stage, rt.cameras[key]['path'])
        result[key] = {'focal': float(cam.GetFocalLengthAttr().Get())}
    return result


def apply_usd_and_runtime(stage, rt, rec: dict, calib_dr) -> tuple[dict, dict | None]:
    """Apply SAEP USD base/joint-limit updates and optional calibrated head-camera bias."""
    cdr_usd = calib_dr.apply_usd(stage, rt) if calib_dr is not None else None
    camera_usd = author_cameras(stage, rt, rec)
    return camera_usd, cdr_usd


def controller_params(model, dyn_spec: dict, sim_dt: float = DEFAULT_SIM_DT) -> dict:
    """Apply log-space positive dynamic perturbations and round discrete delays to sim_dt."""
    sim_dt = float(sim_dt)
    out = {
        'vmax': np.asarray(model.vmax, dtype=float) * np.exp(np.asarray(dyn_spec['log_vmax_delta'], dtype=float)),
        'amax': np.asarray(model.amax, dtype=float) * np.exp(np.asarray(dyn_spec['log_amax_delta'], dtype=float)),
        'fast': np.asarray(model.fast, dtype=float) * np.exp(np.asarray(dyn_spec['log_tau_fast_delta'], dtype=float)),
        'slow': np.asarray(model.slow, dtype=float) * np.exp(np.asarray(dyn_spec['log_tau_slow_delta'], dtype=float)),
    }
    raw_delay = np.asarray(model.delay, dtype=float) + np.asarray(dyn_spec['delay_delta_s'], dtype=float)
    out['delay'] = np.maximum(0.0, np.round(raw_delay / sim_dt) * sim_dt)
    return out


def apply_controls(controllers: dict, grippers: dict, rt, rec: dict, sim_dt: float | None = None) -> dict:
    """Apply calibrated dynamic posterior (or exact nominal point estimate when cov_dyn absent)."""
    if getattr(rt, '_saep_controls_applied', False):
        raise ValueError('SAEP controller parameters already applied')
    rt._saep_controls_applied = True
    dt = float(rec.get('sim_dt_s', DEFAULT_SIM_DT) if sim_dt is None else sim_dt)
    out = {}
    for side, ctrl in controllers.items():
        if ctrl.grid_ticks or ctrl.commands:
            raise ValueError('Controller must be fresh')
        model = ctrl.model
        params = controller_params(model, rec['arms'][side]['dynamic'], sim_dt=dt)
        nominal = {k: np.asarray(getattr(model, k), dtype=float).tolist() for k in params}
        for key, val in params.items():
            getattr(model, key)[:] = val
        grippers[side].arm = copy.deepcopy(rt.gripper['arms'][side])
        out[side] = {
            'nominal': nominal,
            'effective': {k: checked(getattr(model, k), v) for k, v in params.items()},
            'dynamic_source': rec['arms'][side]['dynamic'].get('source', 'point_estimate'),
        }
    return out


def apply_render(stage, rt, rec: dict) -> dict:
    """Update cameras from runtime and verify wrist mount & head camera match the composed episode."""
    from package_runtime import world

    out = apply_runtime(rt, rec)
    rt.update_cameras()
    for side in SIDES:
        checked(out[side]['wrist_mount'], rec['runtime'][side]['wrist_mount'])
        checked(out[side]['offset_rad'], rec['runtime'][side]['offset_rad'])
    checked(world(stage, HEAD), rec['camera_usd']['head_camera']['world'])
    return out


def rendered_pose(rt, rec: dict, calib16: dict | None, name: str, view) -> dict:
    """Verify rendered RTX camera pose matches SAEP delta16 + camera bias b6 within 1e-5."""
    from package_runtime import world, pose

    observed = np.linalg.inv(np.asarray(view, dtype=float).T) @ CV_GL
    if name == 'head_camera':
        nominal_cv = np.asarray(rec['camera_usd'][name]['nominal_world'], dtype=float) @ CV_GL
        delta = np.linalg.solve(nominal_cv, observed)
        wanted = transform(rec['cameras']['head_camera']['b6'])
    else:
        side = name.split('_')[0]
        link = world(rt.stage, f'/World/Robots/{side}/link6')
        mount = np.asarray(rt.model['layer_frozen']['arms'][side]['T_link_camera'], dtype=float)
        flex = np.linalg.solve(link @ mount, rt.camera_from_link(side, link))
        nominal = np.asarray(rec['nominal_wrist_mount'][side], dtype=float)
        delta = np.linalg.solve(link @ nominal, observed) @ np.linalg.inv(flex)
        if calib16 is not None:
            row = calib16['arms'][side]
            wanted = pose(row['delta16'][10:16]) @ pose(row['b6'])
        else:
            row = rec['arms'][side]
            wanted = pose(row['delta16'][10:16]) @ pose(row['b6'])
    return {
        'pose_delta': checked(delta, wanted, 1e-5),
        'translation_mm': (1000.0 * delta[:3, 3]).tolist(),
        'angle_deg': float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())),
    }
