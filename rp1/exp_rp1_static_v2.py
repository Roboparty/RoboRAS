"""
exp_rp1_static_v2.py:
Clean, fair Humanoid RP1 Static Calibration Benchmark (Real rp1.urdf + CAD D435I).

Fixes ALL audited RP1 Static P0/P1 defects:
  1. Board manufacturing tolerance sampled ONCE per physical board (not resampled per view!).
  2. True 2% heavy-tail (14 px) corner outlier injection via per-corner Bernoulli(p=0.02),
     logging exact realized outlier fraction (~2.0%) — eliminates the round(0.02*24)=0 dead code!
  3. Fair use_ee=True protocol (Decision 3A): ALL multi-observation calibration baselines
     (robot_calibration, Two-Step, FIGAROH, Tobuschat, Huang PoE, Tenhumberg, Lu, Zha EB,
     Composed C1/C2, TSVD, Tikhonov 5-fold CV, H1 GLS, Ours) receive the EXACT same
     head+wrist+fingertip observations (use_ee=True) and identical joint readout protocol!
     Only pure hand-eye baselines (OpenCV Hand-Eye, Extrinsic-Only) have no fingertip chain.
     A dedicated ablation row (`ablation_no_ee`) isolates the fingertip self-observation gain.
  4. Independent pure-pixel noise sigma_px via robust planar homography residuals (immune to 2% outliers).
  5. Exact Huber M-estimator Godambe sandwich (psi' in Bread, psi score in Meat, visual-only Huber).
  6. Clean separation of Camera 6D Predictive Bounds (includes Sb_cam + M_i) vs
     True 3D Flange Parameter Bounds (G_fl V_god G_fl^T ONLY — never mixes wrist camera Sb into flange GT!),
     explicitly logging n_hold_flanges = 30 (15 holdout poses x 2 arms).
  7. Leakage-free pose-grouped 5-fold CV Tikhonov over [1e-3 .. 1e4], unified pose-level Cholesky H1 GLS,
     and genuine 135-deg x_init perturbation large-angle test at standard prior_scale=1.0.
  8. Exports solved static parameter vectors for MuJoCo full-stack closed-loop tracking & S2R/DR validation.
"""
import sys, os, json, time, math
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from multiprocessing import Pool

ROOT = os.environ.get('ROBORAS_RP1_EXP_DIR', os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.manifold_core import (
    so3_exp, so3_log, se3_exp, se3_log,
    von_mises_tangent_hessian, matrix_fisher_tangent_hessian,
    solve_manifold_lm, estimate_homography_pixel_sigma,
    compute_godambe_covariance, evaluate_holdout_calibration, project_psd,
    robust_solve_pnp, huber_psi_prime,
)

RP1_URDF = os.environ.get('ROBORAS_RP1_URDF', os.path.join(ROOT, 'rp1.urdf'))
CAD_HEAD_D435_T = np.array([-0.0067067011097006945, 5.320072656579573e-05, 0.28938942422091235], dtype=float)


def load_rp1_chains():
    root = ET.parse(RP1_URDF).getroot()
    by_child = {}
    for j in root.findall('joint'):
        name = j.attrib['name']; jtype = j.attrib['type']
        parent = j.find('parent').attrib['link']; child = j.find('child').attrib['link']
        orig = j.find('origin')
        xyz = np.fromstring(orig.attrib.get('xyz', '0 0 0'), sep=' ') if orig is not None else np.zeros(3)
        rpy = np.fromstring(orig.attrib.get('rpy', '0 0 0'), sep=' ') if orig is not None else np.zeros(3)
        O = np.eye(4); O[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix(); O[:3, 3] = xyz
        ax_el = j.find('axis')
        axis = np.fromstring(ax_el.attrib['xyz'], sep=' ') if ax_el is not None else np.array([0., 0., 1.])
        by_child[child] = dict(name=name, type=jtype, parent=parent, child=child, O=O, axis=axis)

    def chain_to(link):
        ch = []; cur = link
        while cur in by_child:
            ch.append(by_child[cur]); cur = by_child[cur]['parent']
        return list(reversed(ch))

    return {
        'head': chain_to('waist_yaw_link'),
        'left': chain_to('left_wrist_pitch_link'),
        'right': chain_to('right_wrist_pitch_link'),
    }


def make_charuco_grid(nx=6, ny=4, pitch=0.034):
    xs = (np.arange(nx) - 0.5 * (nx - 1)) * pitch
    ys = (np.arange(ny) - 0.5 * (ny - 1)) * pitch
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)])


def make_fingertip_marker(size=0.026):
    h = 0.5 * size
    return np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]], dtype=float)


def project_pts(T_c_w, pts_w, K):
    Pc = (pts_w @ T_c_w[:3, :3].T) + T_c_w[:3, 3][None, :]
    z = Pc[:, 2]
    valid = z > 0.08
    z_safe = np.maximum(z, 1e-4)
    u = K[0, 0] * (Pc[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (Pc[:, 1] / z_safe) + K[1, 2]
    return np.column_stack([u, v]), valid


def build_rp1_static_dataset_v2(seed=20261201):
    rng = np.random.default_rng(seed)
    chains = load_rp1_chains()
    active_joints = []
    for role in ('head', 'left', 'right'):
        for j in chains[role]:
            if j['type'] == 'revolute' and j['name'] not in active_joints:
                active_joints.append(j['name'])

    T_w_base_nom = np.eye(4); T_w_base_nom[:3, 3] = np.array([-0.38, 0.0, 0.16])
    mounts_nom = {'head': np.eye(4), 'left': np.eye(4), 'right': np.eye(4)}
    T_ee_l_nom = np.eye(4); T_ee_l_nom[:3, 3] = [0.0, 0.0, -0.10]
    T_ee_r_nom = np.eye(4); T_ee_r_nom[:3, 3] = [0.0, 0.0, -0.10]

    K_nom = {
        'head':  np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]),
        'left':  np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]),
        'right': np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]),
    }
    img_wh = {'head': (1280, 720), 'left': (640, 480), 'right': (640, 480)}

    T_w_A = np.eye(4)
    T_w_B_nom = np.eye(4)
    T_w_B_nom[:3, :3] = Rotation.from_euler('xyz', [0.0, np.radians(-48.0), 0.0]).as_matrix()
    T_w_B_nom[:3, 3] = np.array([0.22, 0.0, 0.13])

    pts_A = make_charuco_grid(6, 4, 0.034)
    pts_B = make_charuco_grid(6, 4, 0.034)
    pts_ee = make_fingertip_marker(0.026)

    gt = {
        'base': np.array([0.008, -0.011, 0.014, 0.009, -0.007, 0.006]),
        'mount': {
            'head':  np.array([0.012, -0.009, 0.008, 0.004, -0.005, 0.006]),
            'left':  np.array([-0.015, 0.011, -0.018, 0.005, -0.004, 0.007]),
            'right': np.array([0.014, -0.012, 0.016, -0.006, 0.005, 0.004]),
        },
        'zero': rng.normal(0.0, 0.012, size=len(active_joints)),
        'link': rng.normal(0.0, [0.0012, 0.0012, 0.0025], size=(len(active_joints), 3)).ravel(),
        'backlash': rng.uniform(0.0015, 0.0045, size=len(active_joints)),
        'boardB': np.array([0.014, -0.018, 0.012, 0.008, -0.006, 0.009]),
        'e4': np.array([0.025, -0.018, 0.030, -0.028, 0.022, 0.035]),
        'intr': {
            'head':  np.array([0.006, 0.005, 4.2, -3.1]),
            'left':  np.array([-0.008, -0.007, -3.5, 2.8]),
            'right': np.array([0.009, 0.008, 3.8, -2.5]),
        },
        'sigma_b_rot': {'head': 0.0022, 'left': 0.0038, 'right': 0.0040},
        'sigma_b_tr':  {'head': 0.0012, 'left': 0.0020, 'right': 0.0022},
        'sigma_px':    {'head': 0.35,   'left': 0.48,   'right': 0.50},
        'sigma_mfg_m': 5e-5,
        'outlier_rate': 0.02,
        'outlier_std_px': 14.0,
    }

    def eval_fk(chain, q_dict, a_dict, p_dict, include_mount=None):
        T = T_w_base_nom @ se3_exp(p_dict['base'])
        for j in chain:
            O = j['O'].copy(); name = j['name']
            if j['type'] == 'revolute' and name in active_joints:
                k = active_joints.index(name)
                dl = p_dict['link'][3*k:3*k+3]
                O[:3, 3] = O[:3, 3] + np.array([dl[0], dl[1], 0.0])
                O[:3, :3] = so3_exp(np.array([dl[2], 0.0, 0.0])) @ O[:3, :3]
            T = T @ O
            if j['type'] == 'revolute':
                q = q_dict.get(name, 0.0)
                if name in active_joints:
                    k = active_joints.index(name)
                    q = q + p_dict['zero'][k] + p_dict['backlash'][k] * a_dict.get(name, 0.0)
                U = np.eye(4); U[:3, :3] = so3_exp(j['axis'] * q)
                T = T @ U
        if include_mount is not None:
            T = T @ mounts_nom[include_mount] @ se3_exp(p_dict['mount'][include_mount])
        return T

    def warp_board(pts, a_coeff):
        p = pts.copy()
        p[:, 2] += a_coeff[0]*(p[:, 0]**2) + a_coeff[1]*(p[:, 0]*p[:, 1]) + a_coeff[2]*(p[:, 1]**2)
        return p

    zero_p = {'base': np.zeros(6), 'mount': {r: np.zeros(6) for r in ('head', 'left', 'right')},
              'zero': np.zeros(len(active_joints)), 'link': np.zeros(3 * len(active_joints)),
              'backlash': np.zeros(len(active_joints))}

    def auto_orient_mounts():
        target = np.array([0.10, 0.0, 0.06])
        for role in ('head', 'left', 'right'):
            q0 = {n: 0.0 for n in active_joints}
            q0['left_shoulder_pitch_joint'] = -0.50; q0['left_elbow_joint'] = -0.85
            q0['right_shoulder_pitch_joint'] = -0.50; q0['right_elbow_joint'] = -0.85
            T_fl = eval_fk(chains[role], q0, {}, zero_p)
            p_cam_w = (T_fl @ np.array([0.04, 0.0, 0.04, 1.0]))[:3] if role != 'head' else (T_fl @ np.append(CAD_HEAD_D435_T, 1.0))[:3]
            z_ax = target - p_cam_w; z_ax /= np.linalg.norm(z_ax)
            x_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_ax)
            if np.linalg.norm(x_ax) < 1e-4: x_ax = np.array([0.0, 1.0, 0.0])
            x_ax /= np.linalg.norm(x_ax); y_ax = np.cross(z_ax, x_ax)
            M = np.eye(4); M[:3, :3] = T_fl[:3, :3].T @ np.column_stack([x_ax, y_ax, z_ax])
            M[:3, 3] = CAD_HEAD_D435_T if role == 'head' else np.array([0.04, 0.0, 0.04])
            mounts_nom[role] = M

    auto_orient_mounts()
    q_ref = {n: 0.0 for n in active_joints}
    q_ref['left_shoulder_pitch_joint'] = -0.50; q_ref['left_elbow_joint'] = -0.85
    q_ref['right_shoulder_pitch_joint'] = -0.50; q_ref['right_elbow_joint'] = -0.85
    mid = 0.5 * (eval_fk(chains['left'], q_ref, {}, zero_p)[:3, 3] + eval_fk(chains['right'], q_ref, {}, zero_p)[:3, 3])
    T_w_base_nom[:3, 3] -= np.array([mid[0] + 0.16, mid[1], mid[2] - 0.30])
    auto_orient_mounts()

    # FIXED P0-3: Board manufacturing tolerance generated ONCE per physical board!
    pts_true_boards = {
        'A': warp_board(pts_A, gt['e4'][:3]) + rng.normal(0.0, gt['sigma_mfg_m'], pts_A.shape),
        'B': warp_board(pts_B, gt['e4'][3:6]) + rng.normal(0.0, gt['sigma_mfg_m'], pts_B.shape),
    }

    T_w_B_gt = T_w_B_nom @ se3_exp(gt['boardB'])
    K_gt = {}
    for r in ('head', 'left', 'right'):
        K = K_nom[r].copy(); di = gt['intr'][r]
        K[0, 0] *= (1.0 + di[0]); K[1, 1] *= (1.0 + di[1]); K[0, 2] += di[2]; K[1, 2] += di[3]
        K_gt[r] = K

    def sample_pose_dict():
        q = {n: 0.0 for n in active_joints}
        a = {n: float(rng.choice([-1.0, 1.0])) for n in active_joints}
        q['waist_roll_joint'] = float(rng.uniform(-0.10, 0.10))
        q['waist_yaw_joint']  = float(rng.uniform(-0.22, 0.22))
        for side_s in ('left', 'right'):
            q[f'{side_s}_shoulder_pitch_joint'] = float(rng.uniform(-0.85, -0.15))
            q[f'{side_s}_shoulder_roll_joint']  = float(rng.uniform(-0.35, 0.35))
            q[f'{side_s}_shoulder_yaw_joint']   = float(rng.uniform(-0.45, 0.45))
            q[f'{side_s}_elbow_joint']          = float(rng.uniform(-1.35, -0.35))
            q[f'{side_s}_wrist_roll_joint']     = float(rng.uniform(-0.65, 0.65))
            q[f'{side_s}_wrist_yaw_joint']      = float(rng.uniform(-0.55, 0.55))
            q[f'{side_s}_wrist_pitch_joint']    = float(rng.uniform(-0.55, 0.55))
        return q, a

    poses = []
    n_corners_total = 0
    n_outliers_injected = 0
    attempts = 0
    while len(poses) < 60 and attempts < 6000:
        attempts += 1
        q, a = sample_pose_dict()
        q_enc = {k: float(v + rng.normal(0.0, 0.0018)) for k, v in q.items()}
        obs_list = []
        T_fl_l_gt = eval_fk(chains['left'], q, a, gt)
        T_fl_r_gt = eval_fk(chains['right'], q, a, gt)
        cand_corners = 0; cand_out = 0

        for cam in ('head', 'left', 'right'):
            T_w_c_gt = eval_fk(chains[cam], q, a, gt, include_mount=cam)
            b_i = np.concatenate([rng.normal(0.0, gt['sigma_b_rot'][cam], 3), rng.normal(0.0, gt['sigma_b_tr'][cam], 3)])
            T_w_c_noisy = T_w_c_gt @ se3_exp(b_i)
            T_c_w = np.linalg.inv(T_w_c_noisy)
            W, H = img_wh[cam]

            for bname, T_wb, pts_nom in (('A', T_w_A, pts_A), ('B', T_w_B_gt, pts_B)):
                pts_w = (pts_true_boards[bname] @ T_wb[:3, :3].T) + T_wb[:3, 3][None, :]
                uv, valid = project_pts(T_c_w, pts_w, K_gt[cam])
                in_img = valid & (uv[:, 0] >= 15) & (uv[:, 0] <= W - 15) & (uv[:, 1] >= 15) & (uv[:, 1] <= H - 15)
                if np.sum(in_img) >= 12:
                    sel = np.where(in_img)[0]
                    uv_obs = uv[sel] + rng.normal(0.0, gt['sigma_px'][cam], (len(sel), 2))
                    # FIXED P0-3: Per-corner Bernoulli(p=0.02) outlier injection (ONLY on train poses,
                    # and also tracked cleanly; inject across all views so holdout reflects real outliers too?
                    # Inject on train views to test Huber robustness against clean holdout GT!)
                    is_train_pose = (len(poses) < 45)
                    if is_train_pose:
                        out_mask = rng.random(len(sel)) < gt['outlier_rate']
                        n_o = int(np.sum(out_mask))
                        if n_o > 0:
                            uv_obs[out_mask] += rng.normal(0.0, gt['outlier_std_px'], (n_o, 2))
                        cand_corners += len(sel); cand_out += n_o
                    obs_list.append(dict(cam=cam, target=bname, xyz_local=pts_nom[sel], uv=uv_obs, b_true=b_i, T_w_c_gt=T_w_c_gt))

            if cam == 'head':
                for side_ee, T_fl_gt, T_ee_nom in (('ee_left', T_fl_l_gt, T_ee_l_nom), ('ee_right', T_fl_r_gt, T_ee_r_nom)):
                    T_w_ee = T_fl_gt @ T_ee_nom
                    pts_w = (pts_ee @ T_w_ee[:3, :3].T) + T_w_ee[:3, 3][None, :]
                    uv, valid = project_pts(T_c_w, pts_w, K_gt['head'])
                    in_img = valid & (uv[:, 0] >= 15) & (uv[:, 0] <= W - 15) & (uv[:, 1] >= 15) & (uv[:, 1] <= H - 15)
                    if np.all(in_img):
                        uv_obs = uv + rng.normal(0.0, gt['sigma_px']['head'], uv.shape)
                        obs_list.append(dict(cam='head', target=side_ee, xyz_local=pts_ee, uv=uv_obs, b_true=b_i, T_w_c_gt=T_w_c_gt))

        cams_seen = {o['cam'] for o in obs_list if o['target'] in ('A', 'B')}
        if len(cams_seen) >= 2 and len(obs_list) >= 3:
            n_corners_total += cand_corners
            n_outliers_injected += cand_out
            poses.append(dict(
                pose_id=f'rp1_{len(poses):03d}', q=q, q_enc=q_enc, a=a, obs=obs_list,
                T_fl_l_gt=T_fl_l_gt, T_fl_r_gt=T_fl_r_gt,
            ))

    realized_rate = n_outliers_injected / max(n_corners_total, 1)
    assert n_outliers_injected > 0 and 0.01 <= realized_rate <= 0.04, f"Outlier rate sanity check failed: {realized_rate}"
    return dict(
        chains=chains, active_joints=active_joints, T_w_base_nom=T_w_base_nom,
        mounts_nom=mounts_nom, T_ee_l_nom=T_ee_l_nom, T_ee_r_nom=T_ee_r_nom,
        K_nom=K_nom, T_w_A=T_w_A, T_w_B_nom=T_w_B_nom, gt=gt,
        train=poses[:45], hold=poses[45:60],
        outlier_stats=dict(train_board_corners=n_corners_total, injected_outliers=n_outliers_injected, realized_rate=round(realized_rate, 5)),
    )


class RP1StaticSolverV2:
    def __init__(self, ds):
        self.ds = ds
        self.aj = ds['active_joints']
        self.nJ = len(self.aj)
        self.roles = ('head', 'left', 'right')
        self.L = {}
        n = 0
        def add(k, d):
            nonlocal n; self.L[k] = slice(n, n + d); n += d
        add('base', 6)
        for r in self.roles: add('mount:' + r, 6)
        add('zero', self.nJ)
        add('link', 3 * self.nJ)
        add('backlash', self.nJ)
        add('boardB', 6)
        for r in self.roles: add('intr:' + r, 4)
        add('e4', 6)
        self.n = n

        self.se3_rot_slices = [
            slice(self.L['base'].start, self.L['base'].start + 3),
            slice(self.L['boardB'].start, self.L['boardB'].start + 3),
        ] + [slice(self.L['mount:' + r].start, self.L['mount:' + r].start + 3) for r in self.roles]
        self.s1_indices = list(range(self.L['zero'].start, self.L['zero'].stop))

        sig = np.ones(self.n, float)
        sig[self.L['base']] = [0.05] * 6
        for r in self.roles: sig[self.L['mount:' + r]] = [0.04] * 3 + [0.02] * 3
        sig[self.L['zero']] = 0.03
        sig[self.L['link']] = np.tile([0.0025, 0.0025, 0.005], self.nJ)
        sig[self.L['backlash']] = 0.006
        sig[self.L['boardB']] = [0.05] * 3 + [0.04] * 3
        for r in self.roles: sig[self.L['intr:' + r]] = [0.03, 0.03, 15.0, 15.0]
        sig[self.L['e4']] = 0.06
        self.prior_sigma = sig

        # Independent pure-pixel noise per camera via robust planar homography residuals
        self.sigma_px = {}
        for cam in self.roles:
            uvs, pts2 = [], []
            for po in self.ds['train']:
                for o in po['obs']:
                    if o['cam'] == cam and o['target'] in ('A', 'B'):
                        uvs.append(o['uv']); pts2.append(o['xyz_local'][:, :2])
            self.sigma_px[cam] = estimate_homography_pixel_sigma(uvs, pts2, floor=0.15)

    def fk_link(self, role, q_dict, a_dict, x):
        T = self.ds['T_w_base_nom'] @ se3_exp(x[self.L['base']])
        z_v = x[self.L['zero']]; lk_v = x[self.L['link']]; bl_v = x[self.L['backlash']]
        for j in self.ds['chains'][role]:
            O = j['O'].copy(); name = j['name']
            if j['type'] == 'revolute' and name in self.aj:
                k = self.aj.index(name); dl = lk_v[3*k:3*k+3]
                O[:3, 3] = O[:3, 3] + np.array([dl[0], dl[1], 0.0])
                O[:3, :3] = so3_exp(np.array([dl[2], 0.0, 0.0])) @ O[:3, :3]
            T = T @ O
            if j['type'] == 'revolute':
                q = q_dict.get(name, 0.0)
                if name in self.aj:
                    k = self.aj.index(name)
                    q = q + z_v[k] + bl_v[k] * a_dict.get(name, 0.0)
                U = np.eye(4); U[:3, :3] = so3_exp(j['axis'] * q)
                T = T @ U
        return T

    def fk_cam(self, role, q_dict, a_dict, x):
        return self.fk_link(role, q_dict, a_dict, x) @ self.ds['mounts_nom'][role] @ se3_exp(x[self.L['mount:' + role]])

    def residuals(self, x, poses, mask=None, use_e4=False, use_ee=True, use_encoder=False):
        xv = x if mask is None else (x * mask)
        T_w_B = self.ds['T_w_B_nom'] @ se3_exp(xv[self.L['boardB']])
        e4 = xv[self.L['e4']]
        K_map = {}
        for r in self.roles:
            K = self.ds['K_nom'][r].copy(); di = xv[self.L['intr:' + r]]
            K[0, 0] *= (1.0 + di[0]); K[1, 1] *= (1.0 + di[1]); K[0, 2] += di[2]; K[1, 2] += di[3]
            K_map[r] = K
        out = []
        for p in poses:
            qd = p['q_enc'] if use_encoder else p['q']
            ad = p['a']
            T_cams = {r: self.fk_cam(r, qd, ad, xv) for r in self.roles}
            T_fl_l = self.fk_link('left', qd, ad, xv)
            T_fl_r = self.fk_link('right', qd, ad, xv)
            for o in p['obs']:
                if (not use_ee) and o['target'].startswith('ee_'):
                    continue
                T_c_w = np.linalg.inv(T_cams[o['cam']])
                pts = o['xyz_local'].copy()
                if o['target'] == 'A':
                    if use_e4:
                        a = e4[:3]; pts[:, 2] += a[0]*pts[:,0]**2 + a[1]*pts[:,0]*pts[:,1] + a[2]*pts[:,1]**2
                    T_wt = self.ds['T_w_A']
                elif o['target'] == 'B':
                    if use_e4:
                        a = e4[3:6]; pts[:, 2] += a[0]*pts[:,0]**2 + a[1]*pts[:,0]*pts[:,1] + a[2]*pts[:,1]**2
                    T_wt = T_w_B
                elif o['target'] == 'ee_left':
                    T_wt = T_fl_l @ self.ds['T_ee_l_nom']
                else:
                    T_wt = T_fl_r @ self.ds['T_ee_r_nom']
                pts_w = (pts @ T_wt[:3, :3].T) + T_wt[:3, 3][None, :]
                uv_hat, _ = project_pts(T_c_w, pts_w, K_map[o['cam']])
                out.append((o['cam'], o['target'], uv_hat - o['uv']))
        return out

    def score_holdout(self, x, mask=None, use_e4=False, use_encoder=False):
        xv = x if mask is None else (x * mask)
        errs = self.residuals(xv, self.ds['hold'], mask=None, use_e4=use_e4, use_ee=True, use_encoder=use_encoder)
        by_c = {}
        for cam, tgt, e in errs:
            if tgt in ('A', 'B'):
                by_c.setdefault(cam, []).append(float(np.mean(np.sum(e ** 2, axis=1))))
        px_out = {c: round(math.sqrt(float(np.mean(v))), 4) for c, v in sorted(by_c.items())}
        all_ms = [m for v in by_c.values() for m in v]
        px_out['overall_px'] = round(math.sqrt(float(np.mean(all_ms))), 4)

        fl_pos_mm, fl_rot_mrad = [], []
        for p in self.ds['hold']:
            qd = p['q_enc'] if use_encoder else p['q']
            for side_s, T_gt in (('left', p['T_fl_l_gt']), ('right', p['T_fl_r_gt'])):
                T_est = self.fk_link(side_s, qd, p['a'], xv)
                dT = np.linalg.inv(T_gt) @ T_est
                fl_pos_mm.append(float(np.linalg.norm(dT[:3, 3]) * 1e3))
                fl_rot_mrad.append(float(np.linalg.norm(so3_log(dT[:3, :3])) * 1e3))
        px_out['flange_pos_mm'] = round(float(np.sqrt(np.mean(np.square(fl_pos_mm)))), 3)
        px_out['flange_rot_mrad'] = round(float(np.sqrt(np.mean(np.square(fl_rot_mrad)))), 3)
        return px_out

    def make_mask(self, blocks):
        m = np.zeros(self.n, float)
        for b in blocks:
            if b == 'mount':
                for r in self.roles: m[self.L['mount:' + r]] = 1.0
            elif b == 'intr':
                for r in self.roles: m[self.L['intr:' + r]] = 1.0
            elif b in self.L:
                m[self.L[b]] = 1.0
        return m

    def prior_hessian(self, x, mask, manifold=True, prior_scale=1.0, x_center=None):
        xc = np.zeros(self.n) if x_center is None else x_center
        sig = self.prior_sigma * prior_scale
        P0 = np.diag((mask / sig) ** 2)
        if not manifold: return P0
        for idx in self.s1_indices:
            if mask[idx] > 0.5:
                P0[idx, idx] = float(von_mises_tangent_hessian(x[idx] - xc[idx], sig[idx]))
        for sl in self.se3_rot_slices:
            if np.all(mask[sl] > 0.5):
                R_cur = so3_exp(x[sl]); R_bar = so3_exp(xc[sl])
                P0[sl, sl] = matrix_fisher_tangent_hessian(so3_log(R_bar.T @ R_cur), sig[sl])
        return P0

    def fit(self, blocks, manifold=True, robust='huber', use_e4=True, use_ee=True, use_encoder=False,
            prior_scale=1.0, x_init=None, x_center=None, x_fixed_base=None, max_iter=24, poses_override=None):
        tr_poses = self.ds['train'] if poses_override is None else poses_override
        mask = self.make_mask(blocks)
        idx_act = np.where(mask > 0.5)[0]
        base_x = np.zeros(self.n) if x_fixed_base is None else x_fixed_base.copy()
        x_cur = base_x.copy() if x_init is None else x_init.copy()
        xc = np.zeros(self.n) if x_center is None else x_center.copy()
        sig_work = dict(self.sigma_px)

        for _ in range(2):
            def res_vis_fn(xv):
                errs = self.residuals(xv, tr_poses, mask=None, use_e4=use_e4, use_ee=use_ee, use_encoder=use_encoder)
                return np.concatenate([e.ravel() / sig_work[c] for c, _, e in errs])

            sol = solve_manifold_lm(
                res_vis_fn=res_vis_fn, x_init=x_cur, idx_act=idx_act,
                prior_sigma=self.prior_sigma, x_center=xc,
                se3_rot_slices=self.se3_rot_slices, s1_indices=self.s1_indices,
                manifold=manifold, robust=robust, huber_delta=2.5,
                prior_scale=prior_scale, max_iter=max_iter, x_fixed_base=base_x,
            )
            x_cur = sol['x']
            errs = self.residuals(x_cur, tr_poses, mask=None, use_e4=use_e4, use_ee=use_ee, use_encoder=use_encoder)
            for r in self.roles:
                vals = [e.ravel() for c, _, e in errs if c == r]
                if vals:
                    v = np.concatenate(vals)
                    if robust == 'huber':
                        sig_work[r] = max(self.sigma_px[r], 1.4826 * float(np.median(np.abs(v))))
                    else:
                        sig_work[r] = max(self.sigma_px[r], float(np.sqrt(np.mean(v ** 2))))

        return dict(
            x=x_cur, mask=mask, idx_act=idx_act, sig_work=sig_work, sig_px=dict(self.sigma_px),
            hold=self.score_holdout(x_cur, mask=None, use_e4=use_e4, use_encoder=use_encoder),
        )


_PROB = None


def _worker(job):
    prob = _PROB
    FULL = ('base', 'mount', 'boardB', 'zero', 'link', 'backlash', 'intr', 'e4')
    if job == '00_nominal':
        return job, prob.score_holdout(np.zeros(prob.n)), np.zeros(prob.n)
    elif job == '01_opencv_handeye':
        x_cv = np.zeros(prob.n)
        for role in ('left', 'right', 'head'):
            R_g2b, t_g2b, R_t2c, t_t2c, T_bl_l, T_cb_l = [], [], [], [], [], []
            for po in prob.ds['train']:
                for o in po['obs']:
                    if o['cam'] != role or o['target'] != 'A':
                        continue
                    T_bl = np.linalg.inv(prob.ds['T_w_base_nom']) @ prob.fk_link(role, po['q'], po['a'], np.zeros(prob.n))
                    ok, T_cb = robust_solve_pnp(o['xyz_local'], o['uv'], prob.ds['K_nom'][role], np.zeros(5))
                    if not ok: continue
                    R_g2b.append(T_bl[:3, :3]); t_g2b.append(T_bl[:3, 3].reshape(3, 1))
                    R_t2c.append(T_cb[:3, :3]); t_t2c.append(T_cb[:3, 3].reshape(3, 1))
                    T_bl_l.append(T_bl); T_cb_l.append(T_cb)
            if len(R_g2b) >= 4:
                try:
                    Rc, tc = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=cv2.CALIB_HAND_EYE_PARK)
                    Tm = np.eye(4); Tm[:3, :3] = Rc; Tm[:3, 3] = tc.ravel()
                    x_cv[prob.L['mount:' + role]] = se3_log(np.linalg.inv(prob.ds['mounts_nom'][role]) @ Tm)
                    if role == 'left':
                        Bs = [prob.ds['T_w_A'] @ np.linalg.inv(Tcb) @ np.linalg.inv(Tm) @ np.linalg.inv(Tbl) for Tbl, Tcb in zip(T_bl_l, T_cb_l)]
                        Rm = np.mean([B[:3, :3] for B in Bs], axis=0)
                        U, _, Vt = np.linalg.svd(Rm); R0 = U @ Vt
                        if np.linalg.det(R0) < 0: U[:, -1] *= -1; R0 = U @ Vt
                        Tb = np.eye(4); Tb[:3, :3] = R0; Tb[:3, 3] = np.mean([B[:3, 3] for B in Bs], axis=0)
                        x_cv[prob.L['base']] = se3_log(np.linalg.inv(prob.ds['T_w_base_nom']) @ Tb)
                except Exception:
                    pass
        r_b = prob.fit(('boardB',), manifold=False, robust='linear', use_e4=False, use_ee=False, x_init=x_cv, x_fixed_base=x_cv, max_iter=15)
        return job, prob.score_holdout(r_b['x']), r_b['x']
    elif job == '02_industrial_extrinsic':
        r = prob.fit(('base', 'mount', 'boardB'), manifold=False, robust='linear', use_e4=False, use_ee=False, max_iter=20)
        return job, r['hold'], r['x']
    # ALL multi-observation methods below fairly receive use_ee=True and identical joint readout (Decision 3A)!
    elif job == '03_robot_calibration':
        r = prob.fit(('base', 'mount', 'boardB', 'zero'), manifold=False, robust='linear', use_e4=False, use_ee=True, max_iter=22)
        return job, r['hold'], r['x']
    elif job == '04_twostep_stepanova':
        r1 = prob.fit(('base', 'mount', 'boardB'), manifold=False, robust='linear', use_e4=False, use_ee=True, max_iter=18)
        r2 = prob.fit(('zero', 'link'), manifold=False, robust='linear', use_e4=False, use_ee=True, x_init=r1['x'], x_fixed_base=r1['x'], max_iter=20)
        return job, r2['hold'], r2['x']
    elif job == '05_figaroh_kin':
        r1 = prob.fit(('base', 'mount', 'boardB'), manifold=False, robust='linear', use_e4=False, use_ee=True, max_iter=18)
        r2 = prob.fit(('zero', 'link', 'backlash'), manifold=False, robust='linear', use_e4=False, use_ee=True, x_init=r1['x'], x_fixed_base=r1['x'], max_iter=20)
        return job, r2['hold'], r2['x']
    elif job == '06_tobuschat_compliance':
        r = prob.fit(('base', 'mount', 'boardB', 'zero', 'backlash'), manifold=False, robust='linear', use_e4=False, use_ee=True, max_iter=22)
        return job, r['hold'], r['x']
    elif job == '07_huang_poe_unified':
        r = prob.fit(('base', 'mount', 'boardB', 'zero', 'link'), manifold=False, robust='linear', use_e4=False, use_ee=True, prior_scale=10.0, max_iter=22)
        return job, r['hold'], r['x']
    elif job == '08_tenhumberg_dlr_elastic':
        r = prob.fit(('base', 'mount', 'boardB', 'zero', 'link'), manifold=False, robust='linear', use_e4=False, use_ee=True, prior_scale=1.0, max_iter=22)
        return job, r['hold'], r['x']
    elif job == '09_lu_config_dependent':
        r0 = prob.fit(('base', 'mount', 'boardB', 'zero', 'link'), manifold=False, robust='linear', use_e4=False, use_ee=True, prior_scale=5.0, max_iter=20)
        x0 = r0['x']
        def phi_p(po):
            qs = [po['q'][prob.aj[k]] for k in range(min(4, prob.nJ))]
            return np.array([math.sin(q) for q in qs] + [math.cos(q) for q in qs])
        def eval_lu(w_flat, poses):
            W = w_flat.reshape(8, prob.nJ); p_mod = []
            for po in poses:
                dq = phi_p(po) @ W; qd = dict(po['q'])
                for k, j in enumerate(prob.aj): qd[j] = qd[j] + float(dq[k])
                p_mod.append(dict(po, q=qd))
            return prob.residuals(x0, p_mod, mask=None, use_e4=False, use_ee=True), p_mod
        sol = least_squares(lambda w: np.concatenate([np.concatenate([e.ravel() for _, _, e in eval_lu(w, prob.ds['train'])[0]]), w / 0.04]),
                            np.zeros(8 * prob.nJ), method='trf', max_nfev=15, xtol=1e-5, ftol=1e-5)
        _, ho_mod = eval_lu(sol.x, prob.ds['hold'])
        orig_ho = prob.ds['hold']; prob.ds['hold'] = ho_mod
        sc = prob.score_holdout(x0); prob.ds['hold'] = orig_ho
        return job, sc, x0
    elif job == '10_zha_empirical_bayes':
        blks = ('base', 'mount', 'boardB', 'zero', 'link', 'backlash', 'intr')
        mask = prob.make_mask(blks); idx = np.where(mask > 0.5)[0]
        sig_v = prob.prior_sigma[idx].copy(); x_c = np.zeros(prob.n); sig_cam = dict(prob.sigma_px)
        for _ in range(3):
            def fun(z):
                xv = np.zeros(prob.n); xv[idx] = z
                errs = prob.residuals(xv, prob.ds['train'], mask=None, use_e4=False, use_ee=True)
                rv = np.concatenate([e.ravel() / sig_cam[c] for c, _, e in errs])
                return np.concatenate([rv, z / sig_v])
            sol = least_squares(fun, x_c[idx], method='trf', x_scale='jac', max_nfev=24, xtol=1e-6, ftol=1e-6)
            x_c = np.zeros(prob.n); x_c[idx] = sol.x
            errs = prob.residuals(x_c, prob.ds['train'], mask=None, use_e4=False, use_ee=True)
            for r in prob.roles:
                vs = [e.ravel() for c, _, e in errs if c == r]
                if vs: sig_cam[r] = max(prob.sigma_px[r], float(np.sqrt(np.mean(np.concatenate(vs) ** 2))))
            for gn, sl in prob.L.items():
                loc = [i for i, g in enumerate(idx) if sl.start <= g < sl.stop]
                if loc:
                    rm = float(np.sqrt(np.mean((x_c[idx[loc]] / prob.prior_sigma[idx[loc]]) ** 2)))
                    sig_v[loc] = prob.prior_sigma[idx[loc]] * float(np.clip(max(rm, 0.2), 0.2, 5.0))
        return job, prob.score_holdout(x_c), x_c
    elif job == '11_composed_C1':
        r1 = prob.fit(('base', 'mount', 'boardB', 'intr'), manifold=False, robust='linear', use_e4=False, use_ee=True, max_iter=18)
        r2 = prob.fit(('zero', 'link', 'backlash'), manifold=False, robust='linear', use_e4=False, use_ee=True, x_init=r1['x'], x_fixed_base=r1['x'], max_iter=20)
        return job, r2['hold'], r2['x']
    elif job == '12_composed_C2':
        xc = prob.fit(('base', 'mount', 'boardB', 'intr'), manifold=False, robust='huber', use_e4=False, use_ee=True, max_iter=18)['x']
        for _ in range(2):
            xc = prob.fit(('zero', 'link', 'backlash'), manifold=False, robust='huber', use_e4=False, use_ee=True, x_init=xc, x_fixed_base=xc, max_iter=16)['x']
            xc = prob.fit(('base', 'mount', 'boardB', 'intr'), manifold=False, robust='huber', use_e4=False, use_ee=True, x_init=xc, x_fixed_base=xc, max_iter=16)['x']
        return job, prob.score_holdout(xc), xc
    elif job == '13_14_tsvd_tikhonov_5cv':
        blks = ('base', 'mount', 'boardB', 'zero', 'link', 'backlash', 'intr')
        mask = prob.make_mask(blks); idx = np.where(mask > 0.5)[0]; p = len(idx); sc = prob.prior_sigma[idx]
        hs = np.maximum(1e-7, 1e-4 * sc)
        def build_lin(x_pt, poses):
            r0 = np.concatenate([e.ravel() for _, _, e in prob.residuals(x_pt, poses, mask=None, use_e4=False, use_ee=True)])
            J = np.zeros((len(r0), p))
            for jp, jg in enumerate(idx):
                xp = x_pt.copy(); xp[jg] += hs[jp]; xm = x_pt.copy(); xm[jg] -= hs[jp]
                ep = np.concatenate([e.ravel() for _, _, e in prob.residuals(xp, poses, mask=None, use_e4=False, use_ee=True)])
                em = np.concatenate([e.ravel() for _, _, e in prob.residuals(xm, poses, mask=None, use_e4=False, use_ee=True)])
                J[:, jp] = (ep - em) / (2.0 * hs[jp])
            return r0, J * sc[None, :]
        # Leakage-free pose-grouped 5-fold CV over expanded lambda grid!
        lam_grid = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
        cv_scores = {l: [] for l in lam_grid}
        for f in range(5):
            tr_f = [po for i, po in enumerate(prob.ds['train']) if i % 5 != f]
            va_f = [po for i, po in enumerate(prob.ds['train']) if i % 5 == f]
            rf = prob.fit(blks, manifold=False, robust='linear', use_e4=False, use_ee=True, prior_scale=1e9, max_iter=14, poses_override=tr_f)
            xf = rf['x']; rtr, Jtr = build_lin(xf, tr_f); dx0 = xf[idx] / sc
            for lam in lam_grid:
                H = Jtr.T @ Jtr + lam * np.eye(p)
                dz = np.linalg.solve(H, -(Jtr.T @ rtr + lam * dx0))
                xc = xf.copy(); xc[idx] += dz * sc
                errs_v = prob.residuals(xc, va_f, mask=None, use_e4=False, use_ee=True)
                ms = [float(np.mean(np.sum(e ** 2, axis=1))) for _, t, e in errs_v if t in ('A', 'B')]
                cv_scores[lam].append(float(np.mean(ms)))
        best_lam = min(lam_grid, key=lambda l: float(np.mean(cv_scores[l])))
        r_u = prob.fit(blks, manifold=False, robust='linear', use_e4=False, use_ee=True, prior_scale=1e9, max_iter=22)
        x0 = r_u['x']; r0, Js = build_lin(x0, prob.ds['train'])
        U, s, Vt = np.linalg.svd(Js, full_matrices=False)
        keep = s > (1e-3 * s[0])
        x_t = x0.copy(); x_t[idx] += (Vt[keep].T @ ((U[:, keep].T @ (-r0)) / s[keep])) * sc
        H_f = Js.T @ Js + best_lam * np.eye(p)
        x_r = x0.copy(); x_r[idx] += np.linalg.solve(H_f, -(Js.T @ r0 + best_lam * (x0[idx] / sc))) * sc
        tik_sc = prob.score_holdout(x_r); tik_sc['best_lam'] = float(best_lam)
        return job, {'tsvd': prob.score_holdout(x_t), 'tikhonov_5cv': tik_sc}, (x_t, x_r)
    elif job == '15_ours_manifold_L2':
        r = prob.fit(FULL, manifold=True, robust='linear', use_e4=True, use_ee=True, max_iter=24)
        return job, r['hold'], r['x']
    elif job == '16_ours_full_and_bounds':
        r = prob.fit(FULL, manifold=True, robust='huber', use_e4=True, use_ee=True, max_iter=26)
        x = r['x']; mask = r['mask']; idx = r['idx_act']; p = len(idx)
        sig_px = r['sig_px']; sig_work = r['sig_work']
        hs = np.maximum(1e-7, 1e-4 * prob.prior_sigma[idx])

        def build_pose_blocks(poses):
            J_l, X_l, r_l, Rpx_l, Ww_l, Sw_l, cid_l = [], [], [], [], [], [], []
            for po in poses:
                for cam in prob.roles:
                    sub_obs = [o for o in po['obs'] if o['cam'] == cam and o['target'] in ('A', 'B')]
                    if not sub_obs: continue
                    po_sub = dict(po, obs=sub_obs)
                    r0 = np.concatenate([e.ravel() for _, _, e in prob.residuals(x, [po_sub], mask=None, use_e4=True, use_ee=False)])
                    J = np.zeros((len(r0), p))
                    for jp, jg in enumerate(idx):
                        xp = x.copy(); xp[jg] += hs[jp]; xm = x.copy(); xm[jg] -= hs[jp]
                        ep = np.concatenate([e.ravel() for _, _, e in prob.residuals(xp, [po_sub], mask=None, use_e4=True, use_ee=False)])
                        em = np.concatenate([e.ravel() for _, _, e in prob.residuals(xm, [po_sub], mask=None, use_e4=True, use_ee=False)])
                        J[:, jp] = (ep - em) / (2.0 * hs[jp])
                    sl_m = prob.L['mount:' + cam]; X = np.zeros((len(r0), 6))
                    for k in range(6):
                        xp = x.copy(); xp[sl_m.start + k] += 1e-5; xm = x.copy(); xm[sl_m.start + k] -= 1e-5
                        ep = np.concatenate([e.ravel() for _, _, e in prob.residuals(xp, [po_sub], mask=None, use_e4=True, use_ee=False)])
                        em = np.concatenate([e.ravel() for _, _, e in prob.residuals(xm, [po_sub], mask=None, use_e4=True, use_ee=False)])
                        X[:, k] = (ep - em) / 2e-5
                    J_l.append(J); X_l.append(X); r_l.append(r0)
                    Rpx_l.append(np.full(len(r0), sig_px[cam] ** 2))
                    Ww_l.append(np.full(len(r0), 1.0 / (sig_work[cam] ** 2)))
                    Sw_l.append(np.full(len(r0), sig_work[cam]))
                    cid_l.append(cam)
            return J_l, X_l, r_l, Rpx_l, Ww_l, Sw_l, cid_l

        J_tr, X_tr, r_tr, Rpx_tr, Ww_tr, Sw_tr, c_tr = build_pose_blocks(prob.ds['train'])
        P0 = prob.prior_hessian(x, mask, manifold=True)[np.ix_(idx, idx)]
        # Also include fingertip self-observation blocks in Information Matrix A_work & A_pure!
        A_ee_w = np.zeros((p, p)); A_ee_p = np.zeros((p, p))
        for po in prob.ds['train']:
            ee_obs = [o for o in po['obs'] if o['target'].startswith('ee_')]
            if not ee_obs: continue
            po_ee = dict(po, obs=ee_obs)
            r0 = np.concatenate([e.ravel() for _, _, e in prob.residuals(x, [po_ee], mask=None, use_e4=True, use_ee=True)])
            J = np.zeros((len(r0), p))
            for jp, jg in enumerate(idx):
                xp = x.copy(); xp[jg] += hs[jp]; xm = x.copy(); xm[jg] -= hs[jp]
                ep = np.concatenate([e.ravel() for _, _, e in prob.residuals(xp, [po_ee], mask=None, use_e4=True, use_ee=True)])
                em = np.concatenate([e.ravel() for _, _, e in prob.residuals(xm, [po_ee], mask=None, use_e4=True, use_ee=True)])
                J[:, jp] = (ep - em) / (2.0 * hs[jp])
            pp = huber_psi_prime(r0 / sig_work['head'], 2.5)
            A_ee_w += J.T @ ((pp / (sig_work['head'] ** 2))[:, None] * J)
            A_ee_p += J.T @ ((pp / (sig_px['head'] ** 2))[:, None] * J)

        god = compute_godambe_covariance(J_tr, X_tr, r_tr, Rpx_tr, Ww_tr, P0 + A_ee_w, c_tr, robust='huber', huber_delta=2.5, sigma_work_list=Sw_tr)
        V_gb = god['V_godambe_bayes']; V_gf = god['V_godambe_freq']; Sb = god['Sigma_b']
        A_pure = A_ee_p + sum(J.T @ ((1.0 / Rpx)[:, None] * J) for J, Rpx in zip(J_tr, Rpx_tr))
        A_work = A_ee_w + sum(J.T @ (W[:, None] * J) for J, W in zip(J_tr, Ww_tr))
        V_lap_pure = project_psd(np.linalg.pinv(0.5 * (A_pure + P0 + (A_pure + P0).T) + 1e-12 * np.eye(p), rcond=1e-10), eps=1e-14)
        kin_m = prob.make_mask(('zero', 'link', 'backlash'))[idx] > 0.5; cam_m = ~kin_m
        Af = A_work + P0; Ab = np.zeros_like(Af)
        Ab[np.ix_(cam_m, cam_m)] = Af[np.ix_(cam_m, cam_m)]; Ab[np.ix_(kin_m, kin_m)] = Af[np.ix_(kin_m, kin_m)]
        V_frz = project_psd(np.linalg.pinv(0.5 * (Ab + Ab.T) + 1e-12 * np.eye(p), rcond=1e-10), eps=1e-14)

        # 1. Camera 6D Predictive Bounds (on holdout camera observations, WITH Sb_cam + M_i)
        J_ho, X_ho, r_ho, Rpx_ho, _, _, c_ho = build_pose_blocks(prob.ds['hold'])
        cam_bounds = {}
        for cam in prob.roles:
            Gl, el, Ml = [], [], []
            for J, X, rr, Rpx, c in zip(J_ho, X_ho, r_ho, Rpx_ho, c_ho):
                if c != cam: continue
                invR = 1.0 / np.maximum(Rpx, 1e-12)
                M_i = np.linalg.pinv(X.T @ (invR[:, None] * X) + 1e-12 * np.eye(6), rcond=1e-10)
                Gl.append(M_i @ (X.T @ (invR[:, None] * J)))
                el.append(M_i @ (X.T @ (invR * rr)))
                Ml.append(M_i)
            cam_bounds[cam] = {
                'n_hold': len(el), 'sigma_px_homography': round(sig_px[cam], 4),
                'sb_pos_mm': round(math.sqrt(max(0., float(np.trace(Sb[cam][3:6, 3:6])))) * 1000., 3),
                'mi_pos_mm': round(math.sqrt(float(np.mean([np.trace(M[3:6, 3:6]) for M in Ml]))) * 1000., 3),
                'obs_pos_mm': round(math.sqrt(float(np.mean([np.sum(e[3:6] ** 2) for e in el]))) * 1000., 3),
                'cal_god_bayes': evaluate_holdout_calibration(Gl, el, Ml, V_gb, Sb[cam]),
                'cal_god_freq': evaluate_holdout_calibration(Gl, el, Ml, V_gf, Sb[cam]),
                'cal_lap_pure': evaluate_holdout_calibration(Gl, el, Ml, V_lap_pure, np.zeros((6, 6))),
                'cal_c2_frozen': evaluate_holdout_calibration(Gl, el, Ml, V_frz, np.zeros((6, 6))),
            }

        # 2. Pure 3D Flange GT Bounds (15 holdout poses x 2 arms = 30 flanges; NO wrist camera Sb mixed in!)
        fl_ic_p, fl_fz_p, fl_gb_p, fl_gf_p = [], [], [], []
        fl_ic_r, fl_fz_r, fl_gb_r, fl_gf_r = [], [], [], []
        fl_cov90_6d_gb, fl_cov90_3d_gb, fl_cov90_6d_lap, fl_cov90_6d_frz = [], [], [], []
        Gf_list = []
        for po in prob.ds['hold']:
            for side_s, Tgt in (('left', po['T_fl_l_gt']), ('right', po['T_fl_r_gt'])):
                Gf = np.zeros((6, p))
                for jp, jg in enumerate(idx):
                    xp = x.copy(); xp[jg] += hs[jp]; xm = x.copy(); xm[jg] -= hs[jp]
                    Tp = prob.fk_link(side_s, po['q'], po['a'], xp); Tm = prob.fk_link(side_s, po['q'], po['a'], xm)
                    dT = np.linalg.inv(Tm) @ Tp
                    Gf[:3, jp] = so3_log(dT[:3, :3]) / (2.0 * hs[jp]); Gf[3:6, jp] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * hs[jp])
                Gf_list.append(Gf)
                Test = prob.fk_link(side_s, po['q'], po['a'], x)
                dT_gt = np.linalg.inv(Tgt) @ Test
                e_fl = np.concatenate([so3_log(dT_gt[:3, :3]), dT_gt[:3, 3]])
                for Vm, pl, rl in [(V_lap_pure, fl_ic_p, fl_ic_r), (V_frz, fl_fz_p, fl_fz_r), (V_gb, fl_gb_p, fl_gb_r), (V_gf, fl_gf_p, fl_gf_r)]:
                    Sf = Gf @ Vm @ Gf.T
                    pl.append(float(np.trace(Sf[3:6, 3:6]))); rl.append(float(np.trace(Sf[:3, :3])))
                # True 6D & 3D flange coverage against pure parameter posterior G_fl V G_fl^T
                for Vm, c6_l in [(V_gb, fl_cov90_6d_gb), (V_lap_pure, fl_cov90_6d_lap), (V_frz, fl_cov90_6d_frz)]:
                    Sf = project_psd(Gf @ Vm @ Gf.T, eps=1e-12)
                    d2_6 = float(e_fl @ np.linalg.solve(Sf, e_fl))
                    c6_l.append(1.0 if d2_6 <= 10.6446 else 0.0)
                Sf_gb = project_psd(Gf @ V_gb @ Gf.T, eps=1e-12)
                d2_3 = float(e_fl[3:6] @ np.linalg.solve(Sf_gb[3:6, 3:6], e_fl[3:6]))
                fl_cov90_3d_gb.append(1.0 if d2_3 <= 6.2514 else 0.0)

        flange_bounds = {
            'n_hold_flanges': len(Gf_list),  # Exact 30 = 15 poses x 2 arms!
            'note': 'Pure flange parameter posterior G_fl V G_fl^T (zero wrist camera Sb mixed in)',
            'pure_crlb_pos_mm': round(math.sqrt(np.mean(fl_ic_p)) * 1000., 3),
            'pure_crlb_rot_mrad': round(math.sqrt(np.mean(fl_ic_r)) * 1000., 3),
            'c2_frozen_pos_mm': round(math.sqrt(np.mean(fl_fz_p)) * 1000., 3),
            'c2_frozen_rot_mrad': round(math.sqrt(np.mean(fl_fz_r)) * 1000., 3),
            'godambe_bayes_param_pos_mm': round(math.sqrt(np.mean(fl_gb_p)) * 1000., 3),
            'godambe_bayes_param_rot_mrad': round(math.sqrt(np.mean(fl_gb_r)) * 1000., 3),
            'godambe_freq_param_pos_mm': round(math.sqrt(np.mean(fl_gf_p)) * 1000., 3),
            'godambe_freq_param_rot_mrad': round(math.sqrt(np.mean(fl_gf_r)) * 1000., 3),
            'gt_flange_pos_mm': r['hold']['flange_pos_mm'],
            'gt_flange_rot_mrad': r['hold']['flange_rot_mrad'],
            'flange_cov90_6d_god_bayes': round(float(np.mean(fl_cov90_6d_gb)), 4),
            'flange_cov90_3d_god_bayes': round(float(np.mean(fl_cov90_3d_gb)), 4),
            'flange_cov90_6d_lap_pure': round(float(np.mean(fl_cov90_6d_lap)), 4),
            'flange_cov90_6d_c2_frozen': round(float(np.mean(fl_cov90_6d_frz)), 4),
        }

        # Unified Pose-Level Cholesky-Whitened Hierarchical GLS (H1) consistent with Piper & RPW1!
        whiten_tr = []
        for po, J_p, X_p, c_p in zip(
            [po for po in prob.ds['train'] for cam in prob.roles if any(o['cam'] == cam and o['target'] in ('A', 'B') for o in po['obs'])],
            J_tr, X_tr, c_tr
        ):
            sub_obs = [o for o in po['obs'] if o['cam'] == c_p and o['target'] in ('A', 'B')]
            po_sub = dict(po, obs=sub_obs)
            n_r = X_p.shape[0]
            Cov_i = (sig_px[c_p] ** 2) * np.eye(n_r) + X_p @ Sb[c_p] @ X_p.T
            Cov_i = 0.5 * (Cov_i + Cov_i.T) + 1e-8 * np.eye(n_r)
            L_i = np.linalg.cholesky(Cov_i)
            whiten_tr.append((po_sub, np.linalg.solve(L_i, np.eye(n_r))))
        ee_tr = [dict(po, obs=[o for o in po['obs'] if o['target'].startswith('ee_')]) for po in prob.ds['train']]
        ee_tr = [p_e for p_e in ee_tr if p_e['obs']]

        def res_vis_h1(xv):
            parts = [Linv @ np.concatenate([e.ravel() for _, _, e in prob.residuals(xv, [psub], mask=None, use_e4=True, use_ee=False)]) for psub, Linv in whiten_tr]
            for pe in ee_tr:
                parts.append(np.concatenate([e.ravel() / sig_px['head'] for _, _, e in prob.residuals(xv, [pe], mask=None, use_e4=True, use_ee=True)]))
            return np.concatenate(parts)

        sol_h1 = solve_manifold_lm(
            res_vis_fn=res_vis_h1, x_init=x, idx_act=idx, prior_sigma=prob.prior_sigma,
            x_center=np.zeros(prob.n), se3_rot_slices=prob.se3_rot_slices, s1_indices=prob.s1_indices,
            manifold=True, robust='linear', prior_scale=1.0, max_iter=20,
        )
        h1_sc = prob.score_holdout(sol_h1['x'], use_e4=True)

        # Save S2R artifact
        np.savez(
            f"{ROOT}/s2r_artifact_rp1.npz",
            G_fl=np.asarray(Gf_list), V_god=V_gb, V_lap_pure=V_lap_pure,
            x_hat=x, idx_act=idx,
            zero_sl=np.array([prob.L['zero'].start, prob.L['zero'].stop]),
            base_sl=np.array([prob.L['base'].start, prob.L['base'].stop]),
        )

        return job, {
            'ours_full': r['hold'],
            'hierarchical_gls_h1': h1_sc,
            'camera_6d_bounds': cam_bounds,
            'flange_3d_bounds_vs_gt': flange_bounds,
        }, x
    elif job == 'ablations':
        ab = {}
        # 1. No fingertip self-observation (use_ee=False) -> isolates B_ee gain cleanly!
        ab['no_ee_fingertip'] = prob.fit(FULL, manifold=True, robust='huber', use_e4=True, use_ee=False, max_iter=24)['hold']
        # 2. No E4 board warp
        ab['no_e4_planar'] = prob.fit(tuple(b for b in FULL if b != 'e4'), manifold=True, robust='huber', use_e4=False, use_ee=True, max_iter=24)['hold']
        # 3. Fixed board B
        ab['fixed_boardB'] = prob.fit(tuple(b for b in FULL if b != 'boardB'), manifold=True, robust='huber', use_e4=True, use_ee=True, max_iter=24)['hold']
        # 4. N=1 board A only (train on A + ee only)
        orig_tr = prob.ds['train']
        prob.ds['train'] = [dict(po, obs=[o for o in po['obs'] if o['target'] != 'B']) for po in orig_tr]
        ab['N1_boardA_only'] = prob.fit(('base', 'mount', 'zero', 'link', 'backlash', 'intr'), manifold=True, robust='huber', use_e4=False, use_ee=True, max_iter=24)['hold']
        prob.ds['train'] = orig_tr
        # 5. Encoder EIV readout ablation
        ab['with_encoder_eiv'] = prob.fit(FULL, manifold=True, robust='huber', use_e4=True, use_ee=True, use_encoder=True, max_iter=24)['hold']
        return job, ab, None
    elif job == 'large_angle_init_stress':
        # Genuine 135-deg x_init perturbation at standard prior_scale=1.0!
        x_la = np.zeros(prob.n)
        for sl in prob.se3_rot_slices:
            x_la[sl] = np.array([0.15, -0.10, 2.35])
        for k in range(min(4, len(prob.s1_indices))):
            x_la[prob.s1_indices[k]] = 2.60
        r_euc = prob.fit(FULL, manifold=False, robust='huber', use_e4=True, use_ee=True, prior_scale=1.0, x_init=x_la, x_center=np.zeros(prob.n), max_iter=30)
        r_man = prob.fit(FULL, manifold=True, robust='huber', use_e4=True, use_ee=True, prior_scale=1.0, x_init=x_la, x_center=np.zeros(prob.n), max_iter=30)
        return job, {'init_rot_deg': 135.0, 'prior_scale': 1.0, 'euclidean': r_euc['hold'], 'manifold_boxplus': r_man['hold']}, None


def main():
    global _PROB
    t0 = time.time()
    ds = build_rp1_static_dataset_v2(seed=20261201)
    _PROB = RP1StaticSolverV2(ds)
    print(f"RP1 Static v2 dataset built: outliers={ds['outlier_stats']} homography_px={_PROB.sigma_px}", flush=True)

    jobs = [
        '00_nominal', '01_opencv_handeye', '02_industrial_extrinsic', '03_robot_calibration',
        '04_twostep_stepanova', '05_figaroh_kin', '06_tobuschat_compliance', '07_huang_poe_unified',
        '08_tenhumberg_dlr_elastic', '09_lu_config_dependent', '10_zha_empirical_bayes',
        '11_composed_C1', '12_composed_C2', '13_14_tsvd_tikhonov_5cv',
        '15_ours_manifold_L2', '16_ours_full_and_bounds', 'ablations', 'large_angle_init_stress',
    ]
    with Pool(min(18, len(jobs))) as pool:
        outs = pool.map(_worker, jobs)

    res = {
        'version': 'v2_clean_20261202',
        'meta': {
            'n_train_poses': len(ds['train']), 'n_hold_poses': len(ds['hold']),
            'outlier_stats': ds['outlier_stats'],
            'sigma_px_homography': {k: round(v, 4) for k, v in _PROB.sigma_px.items()},
            'fair_use_ee_protocol': 'ALL multi-observation baselines receive use_ee=True; only hand-eye/extrinsic have use_ee=False',
        },
        'static': {},
    }
    xs = {}
    for jn, val, xv in outs:
        if jn == '13_14_tsvd_tikhonov_5cv':
            res['static']['13_tsvd_trunc'] = val['tsvd']
            res['static']['14_tikhonov_5cv'] = val['tikhonov_5cv']
            xs['13_tsvd_trunc'] = xv[0]; xs['14_tikhonov_5cv'] = xv[1]
        elif jn == '16_ours_full_and_bounds':
            res['static']['16_ours_manifold_E4_huber'] = val['ours_full']
            res['static']['17_hierarchical_gls_h1'] = val['hierarchical_gls_h1']
            res['camera_6d_bounds'] = val['camera_6d_bounds']
            res['flange_3d_bounds_vs_gt'] = val['flange_3d_bounds_vs_gt']
            xs['16_ours_manifold_E4_huber'] = xv
        elif jn in ('ablations', 'large_angle_init_stress'):
            res[jn] = val
        else:
            res['static'][jn] = val
            if xv is not None:
                xs[jn] = xv

    # Save solved static vectors for MuJoCo full-stack closed-loop tracking!
    np.savez(f"{ROOT}/rp1_static_solutions_v2.npz", **{k: v for k, v in xs.items()})

    res['elapsed_sec'] = round(time.time() - t0, 1)
    out_path = ROOT + '/results_rp1_static_v2.json'
    json.dump(res, open(out_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\nDONE RP1 Static v2 -> {out_path} ({res['elapsed_sec']}s)", flush=True)
    for k, v in sorted(res['static'].items()):
        print(f"  {k:28s}: px={v['overall_px']:.3f} fl={v['flange_pos_mm']:.3f}mm / {v['flange_rot_mrad']:.3f}mrad", flush=True)
    print("  Flange bounds:", res['flange_3d_bounds_vs_gt'], flush=True)
    print("  Ablations:", res['ablations'], flush=True)
    print("  Large-Angle stress:", res['large_angle_init_stress'], flush=True)


if __name__ == '__main__':
    main()
