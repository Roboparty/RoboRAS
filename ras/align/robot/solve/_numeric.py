"""Small numerical primitives, with no file, network, or device access."""
from dataclasses import asdict, is_dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def array(value, shape=None, name="array"):
    out = np.asarray(value, dtype=float)
    if not np.isfinite(out).all() or (shape is not None and out.shape != shape):
        raise ValueError(f"Invalid {name}: expected finite values and shape {shape}")
    return out


def pose(value):
    """[rotation vector radians, Cartesian translation metres]; NOT SE(3) exp."""
    value = array(value, (6,), "pose coordinates")
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(value[:3]).as_matrix()
    out[:3, 3] = value[3:]
    return out


def check_pose(value):
    value = array(value, (4, 4), "rigid transform")
    if (not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=1e-7)):
        raise ValueError("Expected a proper homogeneous rigid transform")
    return value


def transform_points(T, points):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def json_value(value):
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


class Serializable:
    def to_dict(self):
        return json_value(self)


def jacobian(fun, x, step=1e-4):
    x = np.asarray(x, float)
    columns = []
    for j in range(len(x)):
        d = np.zeros(len(x)); d[j] = step
        columns.append((fun(x + d) - fun(x - d)) / (2 * step))
    return np.column_stack(columns)


def rank_info(J, rtol=1e-7):
    # Economy U avoids a residual_count squared allocation; complete right-null
    # space is obtained from the row projector, including wide Jacobians.
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    cutoff = max(float(s[0]) * rtol, 1e-8) if len(s) else 1e-8
    rank = int(np.sum(s > cutoff))
    basis = vt[:rank].T
    null_projection = np.eye(J.shape[1]) - basis @ basis.T
    return basis, {"data_rank": rank, "parameter_count": J.shape[1],
                   "nullity": J.shape[1] - rank, "singular_values": s,
                   "cutoff": cutoff, "null_projection_diagonal": np.maximum(0, np.diag(null_projection))}


def subspace_fit(fun, scales, *, loss="linear", max_nfev=250, rtol=1e-7):
    """Freeze initial data Jacobian row space; never infer rank from priors."""
    scales = array(scales)
    if not len(scales):
        return scales.copy(), {"success": True, "data_rank": 0, "parameter_count": 0,
                               "nullity": 0, "message": "No free parameters"}
    raw = lambda y: fun(y * scales)
    basis, initial = rank_info(jacobian(raw, np.zeros(len(scales))), rtol)
    if basis.shape[1] == 0:
        return np.zeros(len(scales)), dict(initial, success=False, message="No observed parameter directions")
    sol = least_squares(lambda z: raw(basis @ z), np.zeros(basis.shape[1]),
                        loss=loss, f_scale=1.5, max_nfev=max_nfev,
                        ftol=1e-11, xtol=1e-11, gtol=1e-10)
    y = basis @ sol.x
    _, final = rank_info(jacobian(raw, y), rtol)
    return y * scales, dict(initial, success=bool(sol.success), message=str(sol.message),
                            nfev=int(sol.nfev), final_data_rank=final["data_rank"],
                            final_singular_values=final["singular_values"],
                            scaled_identifiable_basis=basis, parameter_scales=scales,
                            nullspace_fixed_at_initial=True, priors_in_rank=False)
