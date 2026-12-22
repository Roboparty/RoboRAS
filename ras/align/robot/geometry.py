"""T_parent_child maps column vectors in child into parent; SI units."""
import numpy as np
from scipy.spatial.transform import Rotation

CV_TO_USD = np.diag([1., -1., -1., 1.])


def transform(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Transform must be a finite 4x4 matrix")
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("Invalid homogeneous bottom row")
    r = value[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1, atol=1e-6):
        raise ValueError("Rotation must belong to SO(3)")
    return value


def pose(rotvec=(0, 0, 0), translation=(0, 0, 0)):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    out[:3, 3] = translation
    return transform(out)


def apply(T, points):
    T = transform(T)
    points = np.asarray(points, dtype=float)
    return points @ T[:3, :3].T + T[:3, 3]


def pose_error(reference, candidate):
    delta = np.linalg.inv(transform(reference)) @ transform(candidate)
    return {"translation_m": float(np.linalg.norm(delta[:3, 3])),
            "rotation_rad": float(Rotation.from_matrix(delta[:3, :3]).magnitude())}


def rigid_sync(old_camera, new_camera, attachments):
    """Left-multiply ALL visual/collision attachments by the same link-local delta."""
    old_camera, new_camera = transform(old_camera), transform(new_camera)
    if np.array_equal(old_camera, new_camera):
        return {name: transform(T).copy() for name, T in attachments.items()}
    delta = new_camera @ np.linalg.inv(old_camera)
    return {name: delta @ transform(T) for name, T in attachments.items()}
