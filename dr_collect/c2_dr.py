"""C2 域随机化：每条轨迹的 16 维几何扰动（每臂：基座 6 + J2–J5 零位 4 + 腕部相机安装 6）。
mode: '0' / '1' / '2' / '4' …（标定协方差的倍数 γ）或 'hand'（人工范围，同样只作用在这 16 维）。
同一个 seed 在各 γ 下用同一组标准正态数，只是倍数不同。'fix1'…'fix6'：固定偏差，所有 seed 相同。"""
import hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
F = np.diag([1., -1., -1., 1.])


def _load_rt():
    path = Path(os.environ.get('ROBORAS_DR16_RUNTIME', Path(__file__).resolve().parent / 'dr16_runtime.json'))
    return json.loads(path.read_text())


def _pose(v):
    m = np.eye(4); m[:3, :3] = R.from_rotvec(v[:3]).as_matrix(); m[:3, 3] = v[3:]; return m


def _rng(seed, side, tag='c2-dr16'):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'{tag}:{seed}:{side}'.encode()).digest()[:8], 'little'))


def _trunc(rng, sigma, bound, n):
    a = rng.normal(0., sigma, n); bad = abs(a) > bound
    while bad.any():
        a[bad] = rng.normal(0., sigma, bad.sum()); bad = abs(a) > bound
    return a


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
    if mode in ('G1', 'G2', 'G3', 'G4', 'G5'):
        return _main5(seed, mode, gamma=gamma)
    hand = mode == 'hand'; fixed = None
    if mode.startswith('f') and '@' in mode:
        # 'f<k>@<γ>' / 'f<k>@hand'：第 k 组固定偏差（与 seed 无关），幅度取该策略自己的训练宽度
        k, w = mode[1:].split('@'); fixed = int(k); assert 1 <= fixed <= 6; hand = w == 'hand'; gamma = None if hand else float(w)
    elif mode.startswith('fix'):
        # 固定偏差（"假想真机"）：与 seed 无关。fix1–4 = 从 N(0, Σ̂) 抽的 4 组；fix5/6 = fix1/2 的同方向 2 倍
        k = int(mode[3:]); assert 1 <= k <= 6; fixed = k if k <= 4 else k-4; gamma = 1. if k <= 4 else 2.
    else:
        gamma = None if hand else float(mode)
    RT = _load_rt()
    rec = dict(schema='shake-calibration-dr/1', group='calib-dr', applied=hand or gamma > 0,
               c2_dr=dict(mode=mode, dims_per_arm=16, calibrated_params_per_arm=73, runtime=RT['note']), arms={}, cameras={},
               omitted=['link 18', 'gravity 2', 'backlash 6', 'intrinsics 7', 'controller', 'gripper', 'tool mount', 'head camera', 'focal'])
    zero3 = [0.] * 3
    for side in ('left', 'right'):
        bias = np.zeros(6)
        if hand:
            rng = _rng(f'fixed{fixed}' if fixed else seed, side, 'c2-hand')
            base = dict(translation_m=_trunc(rng, .002, .005, 3).tolist(), rotation_vector_deg=_trunc(rng, .2, .5, 3).tolist())
            bias[1:5] = _trunc(rng, .002, .005, 4)
            cam = dict(translation_m=_trunc(rng, .003, .009, 3).tolist(), rotation_vector_deg=_trunc(rng, 1., 3., 3).tolist(), focal_scale=1.)
            extra = {}
        else:
            a = RT['arms'][side]; x = np.array(a['mean']); xi = (_rng(f'fixed{fixed}', side, 'c2-fixed') if fixed else _rng(seed, side)).standard_normal(16)
            d = gamma * (np.linalg.cholesky(np.array(a['cov'])) @ xi); Tn = np.array(a['base_nominal'])
            D = np.linalg.inv(_pose(x[:6]) @ Tn) @ _pose(x[:6] + d[:6]) @ Tn
            bias[1:5] = d[6:10]
            C = F @ np.linalg.inv(_pose(x[10:])) @ _pose(x[10:] + d[10:]) @ F
            base = dict(local_matrix=D.tolist(), translation_m=zero3, rotation_vector_deg=zero3)
            cam = dict(translation_m=C[:3, 3].tolist(), rotation_vector_deg=np.degrees(R.from_matrix(C[:3, :3]).as_rotvec()).tolist(), focal_scale=1.)
            extra = dict(xi=xi.tolist(), delta16=d.tolist())
        rec['arms'][side] = dict(encoder_bias_rad=bias.tolist(), base=base, tool=dict(translation_m=zero3, rotation_vector_deg=zero3),
            gripper=dict(slope_scale=[1., 1.], zero_m=[0., 0.]),
            controller=dict(delay_delta_s=[0.] * 6, vmax_scale=[1.] * 6, amax_scale=[1.] * 6, tau_fast_scale=[1.] * 6, tau_slow_scale=[1.] * 6), **extra)
        rec['cameras'][side + '_wrist'] = cam
    rec['cameras']['high'] = dict(translation_m=zero3, rotation_vector_deg=zero3, focal_scale=1.)
    return rec
