"""Pixel bundle fitting of base, mount, encoder zeros, posture and DH geometry.

Adapted from calib_core, step3_joint and the fit_resume2/fit_legacy hierarchy.
No robot geometry, offsets or fitted coefficients are implicitly loaded.
"""
from dataclasses import dataclass
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from ._numeric import Serializable, array, check_pose, pose, subspace_fit, transform_points
from .camera import correspondences, project_points


def _dh_parts(a, d, alpha, theta):
    n = len(a)
    origins = np.tile(np.eye(4), (n, 1, 1))
    tips = origins.copy()
    origins[:, :3, :3] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), theta])).as_matrix()
    origins[:, 2, 3] = d
    tips[:, :3, :3] = Rotation.from_rotvec(np.column_stack([alpha, np.zeros(n), np.zeros(n)])).as_matrix()
    tips[:, 0, 3] = a
    return origins, tips


@dataclass
class SerialChain(Serializable):
    """FK = product(origin_j @ Rot(axis_j * q_j) @ tip_j).

    origins are fixed parent-to-joint transforms; axes are unit vectors in the
    joint frame; tips default to identity. All transforms use metres/radians.
    """
    origins: object
    axes: object
    tips: object = None
    dh_parameters: object = None

    def __post_init__(self):
        self.origins, self.axes = array(self.origins), array(self.axes)
        n = len(self.origins)
        if n < 3 or self.origins.shape != (n, 4, 4) or self.axes.shape != (n, 3):
            raise ValueError("SerialChain needs N>=3 rigid origins and Nx3 unit axes")
        self.tips = np.tile(np.eye(4), (n, 1, 1)) if self.tips is None else array(self.tips, (n, 4, 4))
        for T in [*self.origins, *self.tips]:
            check_pose(T)
        if not np.allclose(np.linalg.norm(self.axes, axis=1), 1, atol=1e-8):
            raise ValueError("Joint axes must be unit vectors")
        if self.dh_parameters is not None:
            self.dh_parameters = array(self.dh_parameters, (n, 4))

    @classmethod
    def from_dh(cls, a_m, d_m, alpha_rad, theta_rad=None):
        """Standard DH: Rz(q+theta) Tz(d) Tx(a) Rx(alpha), not modified DH."""
        a, d, alpha = array(a_m), array(d_m), array(alpha_rad)
        if a.ndim != 1 or d.shape != a.shape or alpha.shape != a.shape:
            raise ValueError("DH arrays must be matching vectors")
        theta = np.zeros_like(a) if theta_rad is None else array(theta_rad, a.shape)
        origins, tips = _dh_parts(a, d, alpha, theta)
        return cls(origins, np.tile([0., 0., 1.], (len(a), 1)), tips,
                   np.column_stack([a, d, alpha, theta]))

    def forward(self, q_rad, zero_rad=None, posture_rad=None, dh_delta=None):
        """Return T_base_link. q is (..., N); posture is [J2 sine, J3 sine].

        a=q+zero; a2 += f2*sin(a2); a3 += f3*sin(updated_a2+a3).
        These are empirical posture terms, not measured mechanical compliance.
        """
        q = array(q_rad)
        n = len(self.axes)
        if q.ndim not in (1, 2) or q.shape[-1] != n:
            raise ValueError("Expected joint vector N or batch NxN_joints")
        single = q.ndim == 1
        a = np.atleast_2d(q).copy()
        if zero_rad is not None:
            a += array(zero_rad, (n,))
        f = np.zeros(2) if posture_rad is None else array(posture_rad, (2,))
        a[:, 1] += f[0] * np.sin(a[:, 1])
        a[:, 2] += f[1] * np.sin(a[:, 1] + a[:, 2])
        origins, tips = self.origins, self.tips
        if dh_delta is not None:
            if self.dh_parameters is None:
                raise ValueError("DH changes require SerialChain.from_dh")
            dh = self.dh_parameters + array(dh_delta, (n, 4))
            origins, tips = _dh_parts(*dh.T)
        T = np.tile(np.eye(4), (len(a), 1, 1))
        for j in range(n):
            R = np.tile(np.eye(4), (len(a), 1, 1))
            R[:, :3, :3] = Rotation.from_rotvec(a[:, j, None] * self.axes[j]).as_matrix()
            T = T @ origins[j] @ R @ tips[j]
        return T[0] if single else T


@dataclass
class KinematicView:
    q_rad: object
    points_world_m: object
    image_points_px: object
    K: object
    D: object = None
    group: str = ""


@dataclass
class KinematicResult(Serializable):
    T_world_base: np.ndarray
    T_link_camera: np.ndarray
    zero_rad: np.ndarray
    posture_rad: np.ndarray
    dh_delta: np.ndarray
    rms_px: float
    diagnostics: dict
    success: bool

    def camera_poses(self, chain, q_rad):
        return self.T_world_base @ chain.forward(q_rad, self.zero_rad, self.posture_rad,
                                                 self.dh_delta if chain.dh_parameters is not None else None) @ self.T_link_camera


def solve_kinematics(chain, views, initial_base=None, initial_mount=None, *,
                     fit_base=True, fit_mount=True, fit_zero=True,
                     fit_posture=True, fit_dh=False, initial_zero_rad=None,
                     initial_posture_rad=None):
    """Joint pixel solve conditioned on known metric world target coordinates.

    initial_base/mount are T_world_base/T_link_camera. Zeros and posture are
    additive corrections around the supplied nominal chain. Boundary zeros
    J1/JN are fixed to zero. Internal DH columns [a_m,d_m,alpha_rad,theta_rad]
    are enabled only for J2..J(N-1); remaining numerical null directions are
    frozen using a scaled training-data Jacobian, without rank from priors.
    """
    views = list(views)
    if len(views) < 3:
        raise ValueError("At least three distinct kinematic views required")
    if fit_dh and chain.dh_parameters is None:
        raise ValueError("fit_dh requires SerialChain.from_dh")
    n = len(chain.axes)
    initial_zero = np.zeros(n) if initial_zero_rad is None else array(initial_zero_rad, (n,))
    initial_posture = np.zeros(2) if initial_posture_rad is None else array(initial_posture_rad, (2,))
    base = np.eye(4) if initial_base is None else check_pose(initial_base)
    mount = np.eye(4) if initial_mount is None else check_pose(initial_mount)
    data = [(array(v.q_rad, (n,)), correspondences(v.points_world_m, v.image_points_px, v.K, v.D),
             v.group or str(i)) for i, v in enumerate(views)]
    q = np.array([row[0] for row in data])
    counts = Counter(g for _, _, g in data)
    layout, scales = {}, []

    def add(key, scale):
        layout[key] = slice(len(scales), len(scales) + len(scale)); scales.extend(scale)

    if fit_base:
        add("base", [.03]*3 + [.01]*3)
    if fit_mount:
        add("mount", [.03]*3 + [.01]*3)
    if fit_zero:
        add("zero", [.03]*(n-2))
    if fit_posture:
        add("posture", [.03]*2)
    if fit_dh:
        add("dh", [.005, .005, .02, .02]*(n-2))

    def unpack(x):
        B, M = base.copy(), mount.copy()
        z, f, dh = initial_zero.copy(), initial_posture.copy(), np.zeros((n, 4))
        if "base" in layout:
            B = pose(x[layout["base"]]) @ B
        if "mount" in layout:
            M = M @ pose(x[layout["mount"]])
        if "zero" in layout:
            z[1:-1] += x[layout["zero"]]
        if "posture" in layout:
            f += x[layout["posture"]]
        if "dh" in layout:
            dh[1:-1] = x[layout["dh"]].reshape(n-2, 4)
        return B, M, z, f, dh

    def predict(x):
        B, M, z, f, dh = unpack(x)
        return B @ chain.forward(q, z, f, dh if fit_dh else None) @ M

    def residual(x):
        cams = predict(x)
        return np.concatenate([(project_points(np.linalg.inv(cam), p, K, D) - uv).ravel()
                               / np.sqrt(counts[g] * len(p))
                               for cam, (_, (p, uv, K, D), g) in zip(cams, data)])

    x, diag = subspace_fit(residual, scales)
    B, M, z, f, dh = unpack(x)
    cams = predict(x)
    errors = np.concatenate([project_points(np.linalg.inv(cam), p, K, D) - uv
                             for cam, (_, (p, uv, K, D), _) in zip(cams, data)])
    cheiral = all(np.all(transform_points(np.linalg.inv(cam), p)[:, 2] > 0)
                 for cam, (_, (p, _, _, _), _) in zip(cams, data))
    diag.update(layout={k: [v.start, v.stop] for k, v in layout.items()},
                fixed_zero_indices=[0, n-1], fixed_dh_joint_indices=[0, n-1],
                gauges="J1 zero/base rotation and last zero/mount rotation fixed; residual nullspace frozen",
                physical_parameters_uniquely_identified=False,
                dh_order=["a_m", "d_m", "alpha_rad", "theta_rad"],
                positive_depth=bool(cheiral),
                posture_definition="a=q+zero; a[1]+=f[0]*sin(a[1]); a[2]+=f[1]*sin(updated_a[1]+a[2])",
                heldout_used=False)
    return KinematicResult(B, M, z, f, dh,
                            float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
                            diag, bool(diag["success"] and cheiral))
