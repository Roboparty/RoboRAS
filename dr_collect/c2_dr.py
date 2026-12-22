"""C2 / SAEP 16-D (+ 6-D camera) geometric DR sampler aligned with RoboRAS paper Eq. (s2r_domain).
Supports modes 'G1'..'G5' (G5 with gamma=1.0 is the paper SAEP posterior; G1..G4 are Table 4 baselines).
The same seed uses the same standard normal draw z16/z6 across groups and gamma values."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
F = np.diag([1., -1., -1., 1.])
GROUPS = ('G1', 'G2', 'G3', 'G4', 'G5')


def _pose(v):
    m = np.eye(4); m[:3, :3] = R.from_rotvec(v[:3]).as_matrix(); m[:3, 3] = v[3:]; return m


def _rng(seed, side, tag='c2-dr16'):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'{tag}:{seed}:{side}'.encode()).digest()[:8], 'little'))


def _resolve_main5_path():
    pkg_dir = Path(os.environ.get(
        'RP_PKG_DIR',
        str(Path(__file__).resolve().parent / 'packages' / 'rp121-calib1204' / 'fast' / 'package'),
    ))
    candidates = [
        os.environ.get('ROBORAS_DR_MAIN5_JSON'),
        os.environ.get('R6_CALIB_DR_CONFIG'),
        str(Path(__file__).resolve().parent / 'dr_main5.json'),
        str(pkg_dir / 'config' / 'dr_main5_config.json'),
    ]
    for raw in candidates:
        if raw and Path(raw).is_file():
            return Path(raw), pkg_dir
    raise FileNotFoundError(f'No dr_main5 config JSON found in {candidates}')


def _main5(seed, mode, gamma=1.0):
    """主实验五组（G1..G5，dr_main5_config.json）。按论文 Eq. (s2r_domain) 叠加在标定基准上：
    基座  T_base_ep = pose(d[0:6]) @ T_base_pkg（MODEL.json / runtime_model.json 的 candidate_bases，求解坐标系）→ 仿真里等价于右乘 B^-1 pose(d) B；
    零位  joint_zero[J2..J5] += d[6:10]；相机 T_link6_cam_ep = T_pkg @ pose(d[10:16]) @ pose(b)（b 只作用于相机）。
    gamma > 0 缩放 theta 协方差（默认 gamma=1.0，对应 Theorem 1 最紧下界）；b_c 保持 kappa_max^2 Sigma_b + Sigma_rem。
    同一个 seed 在各组用同一组标准正态数 z16 / z6（成对抽样）；G3 的均匀分布由同一 z 经正态分布函数换算。"""
    from scipy.stats import norm
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f'gamma must be finite and positive, got {gamma!r}')
    m5_path, pkg_dir = _resolve_main5_path()
    M5 = json.loads(m5_path.read_text(encoding='utf-8'))
    grp = M5['groups'][mode]
    if 'package_base' in M5:
        pkg_base = M5['package_base']
    else:
        rt_model_path = pkg_dir / 'scene' / 'calibration' / 'runtime_model.json'
        pkg_base = json.loads(rt_model_path.read_text(encoding='utf-8'))['candidate_bases']
    rec = dict(schema='shake-calibration-dr/1', group='calib-dr', applied=mode != 'G1',
               c2_dr=dict(mode=mode, gamma=gamma, dims_per_arm=16, schema=M5['schema'], order=M5['order']), arms={}, cameras={},
               omitted=['controller', 'gripper', 'tool mount', 'head camera', 'focal'])
    zero3 = [0.] * 3
    for side in ('left', 'right'):
        g = grp[side]; z = _rng(seed, side).standard_normal(16); zb = _rng(seed, side, 'c2-main5-b').standard_normal(6); shift = np.array(g['shift'], float)
        if g['kind'] == 'none': d = shift.copy()
        elif g['kind'] == 'gaussian': d = shift + gamma * (np.linalg.cholesky(np.array(g['cov_theta'])) @ z)
        elif g['kind'] == 'uniform': d = shift + gamma * np.array(g['half_width']) * (2 * norm.cdf(z) - 1)
        else: raise ValueError(g['kind'])
        b = np.linalg.cholesky(np.array(g['cov_b'])) @ zb if g.get('cov_b') is not None else np.zeros(6)
        B = np.array(pkg_base[side], float); D = np.linalg.inv(B) @ _pose(d[:6]) @ B
        C = F @ _pose(d[10:]) @ _pose(b) @ F
        bias = np.zeros(6); bias[1:5] = d[6:10]
        rec['arms'][side] = dict(encoder_bias_rad=bias.tolist(), base=dict(local_matrix=D.tolist(), translation_m=zero3, rotation_vector_deg=zero3),
            tool=dict(translation_m=zero3, rotation_vector_deg=zero3), gripper=dict(slope_scale=[1., 1.], zero_m=[0., 0.]),
            controller=dict(delay_delta_s=[0.] * 6, vmax_scale=[1.] * 6, amax_scale=[1.] * 6, tau_fast_scale=[1.] * 6, tau_slow_scale=[1.] * 6),
            z16=z.tolist(), z6=zb.tolist(), delta16=d.tolist(), b6=b.tolist())
        rec['cameras'][side + '_wrist'] = dict(translation_m=C[:3, 3].tolist(), rotation_vector_deg=np.degrees(R.from_matrix(C[:3, :3]).as_rotvec()).tolist(), focal_scale=1.)
    rec['cameras']['high'] = dict(translation_m=zero3, rotation_vector_deg=zero3, focal_scale=1.)
    return rec


def record(seed, mode, gamma=1.0):
    if mode not in GROUPS:
        raise ValueError(f'Unknown calibration DR group {mode!r}; expected one of {GROUPS}')
    return _main5(seed, mode, gamma=gamma)
