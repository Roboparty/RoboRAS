"""Deterministic OpenCV PnP, multiview wrist mount and intrinsic calibration.

All image coordinates and intrinsics are pixels. T_parent_child maps child to
parent, with OpenCV camera axes x right, y down, z forward. Lengths are metres.
"""
from dataclasses import dataclass
from collections import Counter
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ._numeric import (Serializable, array, check_pose, pose, transform_points,
                       subspace_fit)


def correspondences(points, image, K, D=None):
    points, image, K = array(points), array(image), array(K, (3, 3), "K")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or image.shape != (len(points), 2):
        raise ValueError("At least four matching Nx3 metric points and Nx2 pixels required")
    if np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-10) < 2:
        raise ValueError("Collinear points cannot determine a camera pose")
    if (K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1])
            or abs(K[0, 1]) > 1e-10 or abs(K[1, 0]) > 1e-10):
        raise ValueError("Expected positive focal lengths and zero-skew OpenCV K")
    D = np.zeros(5) if D is None else array(D).ravel()
    if D.size not in (4, 5, 8, 12, 14):
        raise ValueError("OpenCV distortion must have 4, 5, 8, 12, or 14 coefficients")
    return np.ascontiguousarray(points), np.ascontiguousarray(image), K, D


def project_points(T_camera_world, points_world_m, K, D=None):
    """Project metric world points; caller can inspect depth separately."""
    T = np.asarray(T_camera_world, float)
    return cv2.projectPoints(np.ascontiguousarray(points_world_m, dtype=float),
                             Rotation.from_matrix(T[:3, :3]).as_rotvec(),
                             T[:3, 3], np.asarray(K, float),
                             None if D is None else np.asarray(D, float))[0].reshape(-1, 2)


@dataclass
class HeadPnPResult(Serializable):
    T_world_camera: np.ndarray
    T_camera_world: np.ndarray
    rms_px: float
    success: bool
    diagnostics: dict


def solve_head_pnp(points_world_m, image_points_px, K, D=None):
    """Pure-image cheiral PnP, with both planar IPPE branches reported.

    World must already have metric scale (e.g. measured printed-board frame).
    A single planar view can remain ambiguous; no FK is used to pick its branch.
    """
    p, uv, K, D = correspondences(points_world_m, image_points_px, K, D)
    planar = np.linalg.matrix_rank(p - p.mean(axis=0), tol=1e-9) == 2
    flag = cv2.SOLVEPNP_IPPE if planar else cv2.SOLVEPNP_SQPNP
    out = cv2.solvePnPGeneric(p, uv, K, D, flags=flag)
    candidates = []
    if out[0]:
        for r, t in zip(out[1], out[2]):
            T = pose(np.r_[r.ravel(), t.ravel()])
            if np.all(transform_points(T, p)[:, 2] > 1e-8):
                error = project_points(T, p, K, D) - uv
                candidates.append((float(np.sqrt(np.mean(np.sum(error**2, axis=1)))), T))
    if not candidates:
        raise ValueError("PnP has no physical positive-depth solution")
    candidates.sort(key=lambda item: item[0])
    _, T = candidates[0]
    r, t = cv2.solvePnPRefineLM(p, uv, K, D,
                               Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy())
    refined = pose(np.r_[r.ravel(), t.ravel()])
    if np.all(transform_points(refined, p)[:, 2] > 1e-8):
        T = refined
    rms = float(np.sqrt(np.mean(np.sum((project_points(T, p, K, D) - uv)**2, axis=1))))
    return HeadPnPResult(np.linalg.inv(T), T, rms, True,
                         {"planar": planar, "cheiral_candidates": len(candidates),
                          "candidate_rms_px": [c[0] for c in candidates],
                          "branch_selection": "minimum image reprojection only",
                          "metric_scale_observed": "provided object point scale"})


@dataclass
class WristView:
    points_world_m: object
    image_points_px: object
    K: object
    T_world_link: object
    D: object = None
    group: str = ""


@dataclass
class WristResult(Serializable):
    T_link_camera: np.ndarray
    rms_px: float
    diagnostics: dict
    success: bool


def solve_wrist_handeye(views, initial_mount=None):
    """Fit one rigid T_link_camera from raw corners in multiple known poses.

    Board world registration and link poses are fixed inputs. This conditions
    the mount on that chain and does not independently calibrate a TCP/base.
    The recovered mount applies to camera, housing and collision geometry.
    """
    views = list(views)
    if len(views) < 3:
        raise ValueError("At least three wrist views required")
    data = [(correspondences(v.points_world_m, v.image_points_px, v.K, v.D),
             check_pose(v.T_world_link), v.group or str(i)) for i, v in enumerate(views)]
    if initial_mount is None:
        mounts = [np.linalg.inv(T) @ solve_head_pnp(p, uv, K, D).T_world_camera
                  for (p, uv, K, D), T, _ in data]
        initial_mount = np.eye(4)
        initial_mount[:3, :3] = Rotation.from_matrix(np.array(mounts)[:, :3, :3]).mean().as_matrix()
        initial_mount[:3, 3] = np.median(np.array(mounts)[:, :3, 3], axis=0)
    M = check_pose(initial_mount)
    counts = Counter(g for _, _, g in data)

    def residual(x):
        mount = M @ pose(x)
        return np.concatenate([(project_points(np.linalg.inv(T @ mount), p, K, D) - uv).ravel()
                               / np.sqrt(counts[g] * len(p))
                               for (p, uv, K, D), T, g in data])

    x, diag = subspace_fit(residual, [.03]*3 + [.01]*3)
    fitted = M @ pose(x)
    errors = np.concatenate([project_points(np.linalg.inv(T @ fitted), p, K, D) - uv
                             for (p, uv, K, D), T, _ in data])
    cheiral = all(np.all(transform_points(np.linalg.inv(T @ fitted), p)[:, 2] > 0)
                 for (p, _, _, _), T, _ in data)
    diag.update(positive_depth=bool(cheiral), conditioning="fixed registered world, fixed link poses")
    return WristResult(fitted, float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))), diag,
                       bool(diag["success"] and diag["data_rank"] == 6 and cheiral))


@dataclass
class IntrinsicsResult(Serializable):
    K: np.ndarray
    D: np.ndarray
    rms_px: float
    success: bool
    diagnostics: dict


def solve_intrinsics(views, image_size, initial_K, initial_D=None):
    """Training views only; fit fx/fy/cx/cy, k1/k2/p1/p2; keep k3 fixed.

    image_size is (width, height). Diverse tilted views are required. Success
    denotes a numerical fit, not adoption or independent intrinsic accuracy.
    """
    views = list(views)
    if len(views) < 5:
        raise ValueError("At least five independent intrinsic views required")
    if len(image_size) != 2 or any(int(v) != v or v <= 0 for v in image_size):
        raise ValueError("image_size must contain positive integer width and height")
    data = [correspondences(p, uv, initial_K, initial_D) for p, uv in views]
    if data[0][3].size not in (4, 5):
        raise ValueError("Intrinsic fitting supports four/five-coefficient distortion only")
    K, D = data[0][2].copy(), np.r_[data[0][3], np.zeros(5)][:5]
    rms, K, D, _, _, std, _, per_view = cv2.calibrateCameraExtended(
        [p.astype(np.float32) for p, _, _, _ in data],
        [uv.astype(np.float32) for _, uv, _, _ in data], tuple(map(int, image_size)), K, D,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-12))
    return IntrinsicsResult(K, D.ravel(), float(rms), bool(np.isfinite(rms)),
                            {"std_intrinsics": std.ravel(), "per_view_rms_px": per_view.ravel(),
                             "k3_fixed": True, "heldout_used": False})
