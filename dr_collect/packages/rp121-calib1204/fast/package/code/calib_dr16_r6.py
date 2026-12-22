"""16 维几何标定域随机化（底座 6 + J2–J5 零位 4 + 腕部相机安装 6，每臂），接入 RAS-Scene r6 采集流程。

用法（compose_reach.py / run_r6_mujoco.py / render_isaac_r6_61.py 中已接好）：
    dr = CalibDR16.from_env()                       # 读环境变量 R6_CALIB_DR_GROUP / R6_CALIB_DR_CONFIG；未设置时返回 None（行为与原流程完全一致）
    rec = dr.sample(seed)                           # 每条轨迹抽一次，左右臂独立
    nominal_bases = dr.apply_model(runtime, rec)    # 改 PackageRuntime.model：底座、零位、相机安装（必须在 JointCoordinates.from_runtime 之前）
    dr.apply_usd(stage, runtime)                    # 只在 compose 时：把扰动后的底座写进 USD fixed_base，随 scene.usda 保存
    dr.verify(stage, runtime, rec)                  # 读回核对

扰动的施加方式（与 C2 主实验、理论文档一致）：
    底座   T_base_ep   = pose(d[0:6]) @ T_base_pkg        T_base_pkg = runtime.model['candidate_bases'][side]（求解坐标系），左乘
    零位   zero_ep     = zero_pkg + d[6:10]               写进 layer_frozen.arms[side].x[layout['zero']]，即 physical_angles / JointCoordinates 的 pre_offset
    相机   T_l6_cam_ep = T_l6_cam_pkg @ pose(d[10:16]) @ pose(b)   OpenCV 相机系，右乘；b 只作用于相机
    pose(v) = [rotvec(3) rad, trans(3) m]

抽样：d = shift + chol(cov_theta) @ z（高斯组），或 d = shift + half_width * (2 Phi(z) - 1)（均匀组）；b = chol(cov_b) @ z_b。
z、z_b 由 sha256('c2-dr16:{seed}:{side}') / sha256('c2-main5-b:{seed}:{side}') 生成，与 C2 主实验同一种子得到同一组标准正态数。
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

GROUPS = ('G1', 'G2', 'G3', 'G4', 'G5')
SIDES = ('left', 'right')
HOME_WIDTH_MM = dict(left=70., right=69.86)  # r6 home gripper widths (same as the scene build)


def pose(v):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(np.asarray(v[:3], float)).as_matrix()
    m[:3, 3] = v[3:6]
    return m


def _rng(seed, side, tag):
    h = hashlib.sha256(f'{tag}:{seed}:{side}'.encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(h, 'little'))


def _phi(z):
    from scipy.stats import norm
    return norm.cdf(z)


class CalibDR16:
    def __init__(self, config_path, group, gamma=1.0):
        if group not in GROUPS:
            raise ValueError(f'Unknown calibration DR group {group!r}; expected one of {GROUPS}')
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError(f'gamma must be finite and positive, got {gamma!r}')
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text())
        self.config_sha256 = hashlib.sha256(self.config_path.read_bytes()).hexdigest()
        self.group = group
        self.gamma = gamma
        self.spec = self.config['groups'][group]
        self._nominal = None

    @classmethod
    def from_env(cls):
        group = os.environ.get('R6_CALIB_DR_GROUP')
        if not group:
            return None
        path = os.environ.get('R6_CALIB_DR_CONFIG') or str(Path(__file__).resolve().parents[1] / 'config' / 'dr_main5_config.json')
        gamma = float(os.environ.get('R6_CALIB_DR_GAMMA', '1.0'))
        return cls(path, group, gamma=gamma)

    # ---------- sampling ----------
    def sample(self, seed):
        rec = dict(schema='r6-calib-dr16/1', group=self.group, gamma=float(self.gamma), seed=int(seed),
                   config=str(self.config_path), config_sha256=self.config_sha256,
                   order=self.config['order'], arms={})
        for side in SIDES:
            g = self.spec[side]
            z = _rng(seed, side, 'c2-dr16').standard_normal(16)
            zb = _rng(seed, side, 'c2-main5-b').standard_normal(6)
            shift = np.asarray(g['shift'], float)
            if g['kind'] == 'none':
                d = shift.copy()
            elif g['kind'] == 'gaussian':
                d = shift + self.gamma * (np.linalg.cholesky(np.asarray(g['cov_theta'], float)) @ z)
            elif g['kind'] == 'uniform':
                d = shift + self.gamma * np.asarray(g['half_width'], float) * (2 * _phi(z) - 1)
            else:
                raise ValueError(f"Unknown distribution kind {g['kind']!r}")
            # Per Eq. (s2r_domain), camera-side bias b_c uses kappa_max^2 * Sigma_b + Sigma_rem (unscaled by gamma).
            b = np.linalg.cholesky(np.asarray(g['cov_b'], float)) @ zb if g.get('cov_b') is not None else np.zeros(6)
            rec['arms'][side] = dict(z16=z.tolist(), z6=zb.tolist(), delta16=d.tolist(), b6=b.tolist())
        return rec

    # ---------- application ----------
    def apply_model(self, runtime, rec):
        """Perturb the in-memory calibration of a PackageRuntime. Returns the nominal (unperturbed) world base poses."""
        if rec['group'] != self.group:
            raise ValueError('Record was sampled for a different group')
        m = runtime.model
        if m.get('_calib_dr16_applied'):
            raise ValueError('Calibration DR already applied to this runtime')
        nominal = {}
        for side in SIDES:
            d = np.asarray(rec['arms'][side]['delta16'], float); b = np.asarray(rec['arms'][side]['b6'], float)
            B = np.asarray(m['candidate_bases'][side], float)
            nominal[side] = (runtime.N @ B).tolist()
            m['candidate_bases'][side] = (pose(d[:6]) @ B).tolist()
            arm = m['layer_frozen']['arms'][side]; lay = arm['layout']
            if 'zero' not in lay:
                raise ValueError(f'{side}: calibration model has no zero block; cannot apply J2..J5 offsets')
            if list(m['zero_indices'][side]) != [1, 2, 3, 4]:
                raise ValueError(f"{side}: expected zero_indices [1,2,3,4], got {m['zero_indices'][side]}")
            x = np.asarray(arm['x'], float); x[slice(*lay['zero'])] += d[6:10]; arm['x'] = x.tolist()
            arm['T_link_camera'] = (np.asarray(arm['T_link_camera'], float) @ pose(d[10:16]) @ pose(b)).tolist()
        m['_calib_dr16_applied'] = dict(group=self.group, seed=rec['seed'])
        self._nominal = nominal
        return nominal

    def apply_usd(self, stage, runtime):
        """Author the perturbed base into each arm's fixed_base joint (body0 = world), keeping localPos1/Rot1."""
        from pxr import Gf, UsdPhysics
        from package_runtime import joint_frame
        out = {}
        for side in SIDES:
            joint = UsdPhysics.Joint(stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/fixed_base'))
            if not joint or joint.GetBody0Rel().GetTargets():
                raise ValueError(f'{side}: fixed_base must anchor base_link to the world')
            target = runtime.predict_links(side, np.zeros(6))[0]          # N @ pose(d) @ B
            f0 = target @ joint_frame(joint, 1)
            pos_attr, rot_attr = joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()
            q = Rotation.from_matrix(f0[:3, :3]).as_quat()                  # x, y, z, w
            rot_type = type(rot_attr.Get()) if rot_attr.Get() is not None else Gf.Quatf
            pos_type = type(pos_attr.Get()) if pos_attr.Get() is not None else Gf.Vec3f
            rot_attr.Set(rot_type(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
            pos_attr.Set(pos_type(*map(float, f0[:3, 3])))
            out[side] = dict(rot_type=rot_type.__name__, pos_type=pos_type.__name__,
                             native_limits_deg=self.apply_limits(stage, runtime, side))
            # Move the articulation itself: PhysX places a fixed-base articulation from the authored link poses,
            # so the links must sit on the perturbed base (and perturbed zero) or the arm stays at nominal.
            runtime.apply_feedback(side, np.zeros(6), HOME_WIDTH_MM[side])
            for i in range(1, 7):
                prim = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}')
                prim.GetAttribute('state:angular:physics:position').Set(
                    float(prim.GetAttribute('drive:angular:physics:targetPosition').Get()))
        return out

    @staticmethod
    def native_limits(model, side, semantic):
        """RAS unified_chain.prepare_stage rule on the (perturbed) model: semantic + baseline offset + zero; j2/j3 widened by |posture|+|gravity|."""
        b = model['baseline']['arms'][side]
        row = model['layer_frozen']['arms'][side]
        x, layout = np.asarray(row['x'], float), row['layout']
        pre, gravity = np.zeros(6), np.zeros(2)
        if 'zero' in layout:
            pre[model['zero_indices'][side]] = x[slice(*layout['zero'])]
        if 'gravity' in layout:
            gravity = x[slice(*layout['gravity'])]
        offset, flex = np.asarray(b['offset'], float), np.asarray(b['posture'], float)
        semantic = np.asarray(semantic, float)
        lo, hi = semantic[:, 0] + offset + pre, semantic[:, 1] + offset + pre
        lo[1:3] -= abs(flex) + abs(gravity)
        hi[1:3] += abs(flex) + abs(gravity)
        return np.degrees(lo), np.degrees(hi)

    def apply_limits(self, stage, runtime, side):
        """The zero offsets moved, so the native joint limits move with them (hard limits are in encoder space)."""
        lo, hi = self.native_limits(runtime.model, side, np.asarray(runtime.assembly['unified'][side]['semantic_limits'])[:6])
        for i in range(6):
            prim = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i + 1}')
            prim.GetAttribute('physics:lowerLimit').Set(float(lo[i]))
            prim.GetAttribute('physics:upperLimit').Set(float(hi[i]))
        return [lo.tolist(), hi.tolist()]

    def verify(self, stage, runtime, rec, tol_pos=1e-6, tol_rot=3e-7):
        from pxr import UsdPhysics
        from package_runtime import joint_frame
        report = {}
        for side in SIDES:
            joint = UsdPhysics.Joint(stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/fixed_base'))
            base = joint_frame(joint, 0) @ np.linalg.inv(joint_frame(joint, 1))
            d = np.asarray(rec['arms'][side]['delta16'], float)
            want = np.asarray(self._nominal[side], float) if self._nominal else None
            exp = runtime.N @ pose(d[:6]) @ np.linalg.inv(runtime.N) @ want if want is not None else runtime.predict_links(side, np.zeros(6))[0]
            arm = runtime.model['layer_frozen']['arms'][side]
            report[side] = dict(base_pos_err_m=float(np.linalg.norm(base[:3, 3] - exp[:3, 3])), base_rot_err=float(np.abs(base[:3, :3] - exp[:3, :3]).max()),
                                zero_applied_rad=np.asarray(arm['x'], float)[slice(*arm['layout']['zero'])].tolist())
            if report[side]['base_pos_err_m'] > tol_pos or report[side]['base_rot_err'] > tol_rot:
                raise ValueError(f'{side}: USD base does not match perturbed calibration: {report[side]}')
            from package_runtime import world
            link = world(stage, f'/World/Robots/{side}/base_link')
            report[side].update(base_link_pos_err_m=float(np.linalg.norm(link[:3, 3] - exp[:3, 3])),
                                base_link_rot_err=float(np.abs(link[:3, :3] - exp[:3, :3]).max()))
            if report[side]['base_link_pos_err_m'] > tol_pos or report[side]['base_link_rot_err'] > tol_rot:
                raise ValueError(f'{side}: simulated base_link is not on the perturbed base: {report[side]}')
        return report

    def record(self, rec, readback=None):
        return dict(rec, applied=self.group != 'G1', readback=readback or {},
                    note='SAEP 16-D geometric calibration DR (base 6, J2..J5 zero 4, wrist-camera mount 6) + camera-only bias b_c')
