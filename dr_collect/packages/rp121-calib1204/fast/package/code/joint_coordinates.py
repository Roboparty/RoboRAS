"""Raw encoder radians <-> native USD radians for the selected calibration.

This is a coordinate change, not a refit of the robot or camera calibration.
The sequential sine terms follow PackageRuntime.physical_angles exactly.
"""
import numpy as np

ENCODER_SPACE = 'raw_encoder_radians_v1'


def unwrap_native(principal, previous):
    """Select the continuous revolute branch nearest the last physical readback."""
    angle, reference = _angles(principal), _angles(previous)
    return angle + 2*np.pi*np.rint((reference-angle)/(2*np.pi))


def _angles(value):
    out = np.asarray(value, dtype=float)
    if out.ndim < 1 or out.shape[-1] != 6 or not np.isfinite(out).all():
        raise ValueError('Expected finite angles with trailing dimension 6')
    return out.copy()


def _invert_sine(target, coefficient, phase=0.0):
    """Invert x + c*sin(phase+x), with |c|<1 and checked convergence."""
    target = np.asarray(target, dtype=float)
    if coefficient == 0.0:
        return target.copy()
    lo = target - abs(coefficient) - 1e-14
    hi = target + abs(coefficient) + 1e-14
    value = target.copy()
    for _ in range(64):
        residual = value + coefficient * np.sin(phase + value) - target
        if np.all(abs(residual) <= 1e-13):
            return value
        lo = np.where(residual < 0, value, lo)
        hi = np.where(residual > 0, value, hi)
        trial = value - residual / (1.0 + coefficient * np.cos(phase + value))
        value = np.where((trial < lo) | (trial > hi), (lo + hi) * .5, trial)
    raise ValueError('Calibrated sine inverse did not converge')


class JointCoordinates:
    def __init__(self, model, side, semantic_limits, joint_bias=None):
        if side not in ('left', 'right'):
            raise ValueError('Expected left or right arm')
        self.side = side
        self.limits = np.asarray(semantic_limits, dtype=float).copy()
        if self.limits.shape != (6, 2) or not np.isfinite(self.limits).all() or np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise ValueError('Expected six finite encoder-space limit intervals')
        row = model['layer_frozen']['arms'][side]
        x, layout = np.asarray(row['x'], dtype=float), row['layout']
        self.gravity = x[slice(*layout['gravity'])].copy() if 'gravity' in layout else np.zeros(2)
        self.pre_offset = np.zeros(6)
        if 'zero' in layout:
            ids = model['zero_indices'][side]
            values = x[slice(*layout['zero'])]
            if len(ids) != len(values) or len(set(ids)) != len(ids) or any(i not in range(6) for i in ids):
                raise ValueError('Invalid calibrated zero indices')
            self.pre_offset[ids] = values
        base = model['baseline']['arms'][side]
        self.offset = np.asarray(base['offset'], dtype=float).copy()
        self.posture = np.asarray(base['posture'], dtype=float).copy()
        self.bias = np.zeros(6) if joint_bias is None else _angles(joint_bias)
        if self.bias.shape != (6,) or self.offset.shape != (6,) or self.gravity.shape != (2,) or self.posture.shape != (2,):
            raise ValueError('Invalid coordinate parameter shape')
        params = np.r_[self.gravity, self.pre_offset, self.offset, self.posture, self.bias]
        if not np.isfinite(params).all() or np.any(abs(np.r_[self.gravity, self.posture]) >= 1):
            raise ValueError('Nonfinite or noninvertible coordinate parameters')

    def forward(self, q):
        a = _angles(q)
        a[..., 1] += self.gravity[0] * np.sin(a[..., 1])
        a[..., 2] += self.gravity[1] * np.sin(a[..., 1] + a[..., 2])
        a += self.pre_offset + self.offset
        a[..., 1] += self.posture[0] * np.sin(a[..., 1])
        a[..., 2] += self.posture[1] * np.sin(a[..., 1] + a[..., 2])
        return a + self.bias

    def inverse(self, theta):
        a = _angles(theta) - self.bias
        a[..., 2] = _invert_sine(a[..., 2], self.posture[1], a[..., 1])
        a[..., 1] = _invert_sine(a[..., 1], self.posture[0])
        a -= self.offset + self.pre_offset
        a[..., 2] = _invert_sine(a[..., 2], self.gravity[1], a[..., 1])
        a[..., 1] = _invert_sine(a[..., 1], self.gravity[0])
        return a

    def jacobian(self, q):
        a = _angles(q)
        if a.shape != (6,):
            raise ValueError('Jacobian requires one finite 6-vector')
        J = np.eye(6)
        J[1] *= 1.0 + self.gravity[0] * np.cos(a[1])
        a[1] += self.gravity[0] * np.sin(a[1])
        c = self.gravity[1] * np.cos(a[1] + a[2])
        J[2] += c * (J[1] + J[2])
        a[2] += self.gravity[1] * np.sin(a[1] + a[2])
        a += self.pre_offset + self.offset
        J[1] *= 1.0 + self.posture[0] * np.cos(a[1])
        a[1] += self.posture[0] * np.sin(a[1])
        c = self.posture[1] * np.cos(a[1] + a[2])
        J[2] += c * (J[1] + J[2])
        return J

    def metadata(self):
        return {'command_observation_space': ENCODER_SPACE,
                'usd_space': 'native_joint_radians', 'side': self.side,
                'semantic_limits_rad': self.limits.tolist(),
                'joint_frame_bias_rad': self.bias.tolist(),
                'gravity': self.gravity.tolist(), 'zero': self.pre_offset.tolist(),
                'baseline_offset': self.offset.tolist(), 'posture': self.posture.tolist(),
                'velocity_mapping': 'theta_dot = jacobian(raw_q) @ raw_q_dot'}

    @classmethod
    def from_runtime(cls, stage, runtime, side):
        from pxr import UsdPhysics
        from package_runtime import joint_frame
        joints = [stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}') for i in range(1, 7)]
        root = f'/World/Robots/{side}'
        for i, prim in enumerate(joints):
            if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetAttribute('physics:axis').Get() != 'Z':
                raise ValueError('Selected calibration is incompatible with the revolute Z joint chain')
            joint = UsdPhysics.Joint(prim)
            parent = root+('/base_link' if i == 0 else f'/link{i}')
            if list(map(str, joint.GetBody0Rel().GetTargets())) != [parent] or list(map(str, joint.GetBody1Rel().GetTargets())) != [root+f'/link{i+1}']:
                raise ValueError('Selected calibration is incompatible with USD joint body relationships')
        frames = [(joint_frame(UsdPhysics.Joint(j), 0), joint_frame(UsdPhysics.Joint(j), 1)) for j in joints]

        fixed = UsdPhysics.Joint(stage.GetPrimAtPath(root+'/Joints/fixed_base'))
        if not fixed or fixed.GetBody0Rel().GetTargets() or list(map(str, fixed.GetBody1Rel().GetTargets())) != [root+'/base_link']:
            raise ValueError('Selected calibration is incompatible with the fixed base anchor')
        base = joint_frame(fixed, 0) @ np.linalg.inv(joint_frame(fixed, 1))
        expected_base = runtime.predict_links(side, np.zeros(6))[0]
        if np.linalg.norm(base[:3, 3]-expected_base[:3, 3]) > 1e-6 or np.max(abs(base[:3, :3]-expected_base[:3, :3])) > 3e-7:
            raise ValueError('Selected calibration is incompatible with the fixed base transform')

        def deltas_from_prediction(q):
            links = runtime.predict_links(side, q)
            return [np.linalg.inv(links[i] @ f0) @ links[i+1] @ f1 for i, (f0, f1) in enumerate(frames)]

        zero = np.zeros(6)
        bias = np.array([np.arctan2(d[1, 0], d[0, 0]) for d in deltas_from_prediction(zero)]) - runtime.physical_angles(side, zero)
        bias = np.arctan2(np.sin(bias), np.cos(bias))
        result = cls(runtime.model, side, runtime.assembly['unified'][side]['semantic_limits'][:6], bias)
        for q in (zero, np.array([.17, .45, -.55, .2, .1, -.3]),
                  result.limits[:, 0]+1e-4, result.limits[:, 1]-1e-4):
            for angle, delta in zip(result.forward(q), deltas_from_prediction(q)):
                expected = np.eye(4)
                c, s = np.cos(angle), np.sin(angle)
                expected[:2, :2] = [[c, -s], [s, c]]
                if np.linalg.norm(delta[:3, 3]) > 1e-6 or np.max(abs(delta[:3, :3]-expected[:3, :3])) > 3e-7:
                    raise ValueError('Selected calibration is incompatible with the USD joint frames')
        return result
