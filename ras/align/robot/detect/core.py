"""ArUco/ChArUco observations with explicit quality gates, no learned inference."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from ..targets.spec import get_dictionary, make_board, resolve_spec


@dataclass(frozen=True)
class DetectionGates:
    min_charuco_corners: int = 6
    min_fallback_markers: int = 2
    min_finger_side_px: float = 34.0
    max_finger_rms_px: float = 0.3
    # These optional thresholds are caller policy, not extracted source numbers.
    min_marker_side_px: float = 0.0
    image_margin_px: float = 0.0
    max_rms_px: float | None = None
    min_laplacian_variance: float | None = None
    ambiguity_rms_gap_px: float | None = None
    require_pose: bool = False
    allow_board_marker_fallback: bool = True

    def __post_init__(self):
        if self.min_charuco_corners < 6 or self.min_fallback_markers < 2:
            raise ValueError("at least 6 ChArUco corners or 2 fallback markers required")
        for key, value in asdict(self).items():
            if isinstance(value, bool) or value is None:
                continue
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"invalid detection gate {key}")


def _gray(image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("nonempty uint8 grayscale/BGR/BGRA image required")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    raise ValueError("unsupported image shape")


def camera_intrinsics(K, D=None):
    K = np.asarray(K, dtype=float)
    D = np.zeros(5) if D is None else np.asarray(D, dtype=float).reshape(-1)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("K must be a finite 3x3 pinhole camera matrix")
    if len(D) not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
        raise ValueError("D must contain 4, 5, 8, 12 or 14 finite OpenCV coefficients")
    return K, D


def _pose_candidates(obj, pixels, K, D, square):
    if K is None:
        return []
    obj, pixels = np.asarray(obj, float), np.asarray(pixels, float)
    if np.linalg.matrix_rank(obj - obj.mean(axis=0), tol=1e-9) < 2:
        return []
    try:
        if square:
            ok, rotations, translations, _ = cv2.solvePnPGeneric(obj, pixels, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        else:
            ok, r, t = cv2.solvePnP(obj, pixels, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            rotations, translations = [r], [t]
        if not ok:
            return []
    except cv2.error:
        return []
    solutions = []
    for r, t in zip(rotations, translations):
        if not np.isfinite(r).all() or not np.isfinite(t).all():
            continue
        R = cv2.Rodrigues(r)[0]
        depth = (obj @ R.T + t.reshape(3))[:, 2]
        if np.min(depth) <= 0:
            continue
        predicted = cv2.projectPoints(obj, r, t, K, D)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((predicted - pixels) ** 2, axis=1))))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t.reshape(3)
        if np.isfinite(rms):
            solutions.append(dict(T_camera_target=T.tolist(), rms_px=rms,
                                  minimum_depth_m=float(np.min(depth))))
    return sorted(solutions, key=lambda s: (s["rms_px"], tuple(np.asarray(s["T_camera_target"]).ravel())))


def _observation(obj, pixels, ids, feature_type, K, D, gates, image_size,
                 base_reasons, *, square=False, pose_key="T_camera_board"):
    obj, pixels = np.asarray(obj, float).reshape(-1, 3), np.asarray(pixels, float).reshape(-1, 2)
    reasons = list(base_reasons)
    width, height = image_size
    margin = gates.image_margin_px
    if not np.isfinite(pixels).all() or np.any(pixels[:, 0] < margin) or np.any(pixels[:, 0] > width - 1 - margin) or np.any(pixels[:, 1] < margin) or np.any(pixels[:, 1] > height - 1 - margin):
        reasons.append("image_boundary")
    poses = _pose_candidates(obj, pixels, K, D, square)
    if K is not None and not poses:
        reasons.append("pose_failed_or_nonpositive_depth")
    if K is None and gates.require_pose:
        reasons.append("intrinsics_required")
    rms = poses[0]["rms_px"] if poses else None
    if rms is not None and gates.max_rms_px is not None and rms > gates.max_rms_px:
        reasons.append("reprojection_rms")
    gap = poses[1]["rms_px"] - poses[0]["rms_px"] if len(poses) > 1 else None
    if gap is not None and gates.ambiguity_rms_gap_px is not None and gap <= gates.ambiguity_rms_gap_px:
        reasons.append("ambiguous_planar_pose")
    result = dict(object_points_m=obj.tolist(), image_points_px=pixels.tolist(),
                  ids=list(ids), feature_type=feature_type,
                  accepted=not reasons, reasons=list(dict.fromkeys(reasons)),
                  rms_px=rms, pose_status="solved" if poses else ("not_requested" if K is None else "failed"),
                  pose_candidates=poses, pose_rms_gap_px=gap,
                  planar_ambiguity_possible=bool(square))
    # Source-key aliases ease consumption by the extracted solve pipeline.
    result.update(object=result["object_points_m"], image=result["image_points_px"])
    result[pose_key] = poses[0]["T_camera_target"] if poses else None
    return result


def detect_targets(image, K=None, D=None, spec=None, gates=None, board=None):
    """Return JSON-compatible observations, retaining accepted AND rejected data.

    image uses OpenCV BGR order (or grayscale). Optional K/D use OpenCV pinhole
    distortion. With no K, acceptance refers to 2D features only. Board origins:
    upper-left pattern corner, x right, y down, metres. Single markers use IPPE
    square order (-h,+h), (+h,+h), (+h,-h), (-h,-h); +z faces the camera.
    Board IDs in result['ids'] are global marker IDs; each board's ChArUco IDs
    index that board's getChessboardCorners(). The fallback uses string keys.
    """
    spec = resolve_spec(spec)
    gates = gates if isinstance(gates, DetectionGates) else DetectionGates(**(gates or {}))
    gray = _gray(image)
    if K is None and D is not None:
        raise ValueError("D requires K")
    if K is not None:
        K, D = camera_intrinsics(K, D)
    if board is not None and board not in spec["boards"]:
        raise ValueError("unknown board")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, rejected = cv2.aruco.ArucoDetector(get_dictionary(spec), params).detectMarkers(gray)
    global_ids = [] if ids is None else [int(i) for i in ids.ravel()]
    duplicates = sorted({mid for mid in global_ids if global_ids.count(mid) > 1})
    marker_map = {mid: np.asarray(c, float).reshape(4, 2) for mid, c in zip(global_ids, corners) if mid not in duplicates}
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    shared_reasons = ["blur"] if gates.min_laplacian_variance is not None and blur < gates.min_laplacian_variance else []
    size = [int(gray.shape[1]), int(gray.shape[0])]
    result = dict(ids=global_ids, boards={}, markers={}, duplicate_ids=duplicates,
                  rejected=[dict(target=mid, reasons=["duplicate_global_id"]) for mid in duplicates],
                  image_size=size, laplacian_variance=blur, gates=asdict(gates),
                  undecoded_candidates=len(rejected), dictionary=spec["dictionary"])
    for name in ([board] if board is not None else spec["boards"]):
        cvboard = make_board(name, spec)
        matched = sorted(set(int(i) for i in cvboard.getIds()) & marker_map.keys())
        duplicate_board = bool(set(int(i) for i in cvboard.getIds()) & set(duplicates))
        charuco_corners = charuco_ids = None
        if matched:
            cp = cv2.aruco.CharucoParameters()
            if K is not None:
                cp.cameraMatrix, cp.distCoeffs = K, D
            # Supply unique known board markers explicitly, preserving global IDs.
            charuco_corners, charuco_ids, _, _ = cv2.aruco.CharucoDetector(cvboard, cp, params).detectBoard(
                gray, markerCorners=[marker_map[mid].astype(np.float32).reshape(1, 4, 2) for mid in matched],
                markerIds=np.array(matched, dtype=np.int32).reshape(-1, 1))
        count = 0 if charuco_ids is None else len(charuco_ids)
        reasons = shared_reasons + (["duplicate_global_id"] if duplicate_board else [])
        if count >= gates.min_charuco_corners:
            local_ids = [int(i) for i in charuco_ids.ravel()]
            obj = cvboard.getChessboardCorners()[local_ids]
            pixels = charuco_corners.reshape(-1, 2)
            feature = "charuco"
            keys = local_ids
        elif gates.allow_board_marker_fallback and len(matched) >= gates.min_fallback_markers:
            mapping = {int(i): p for i, p in zip(cvboard.getIds(), cvboard.getObjPoints())}
            obj = np.concatenate([mapping[mid] for mid in matched])
            pixels = np.concatenate([marker_map[mid] for mid in matched])
            keys = [f"aruco:{mid}:{j}" for mid in matched for j in range(4)]
            feature = "known_board_aruco_fallback"
        else:
            result["rejected"].append(dict(target=name, reasons=reasons + ["insufficient_board_features"],
                                           charuco_count=count, marker_ids=matched))
            continue
        obs = _observation(obj, pixels, keys, feature, K, D, gates, size, reasons)
        obs.update(marker_ids=matched, charuco_count=count, corner_ids=keys,
                   board=name, corner_id_scope="board_local" if feature == "charuco" else "global_marker_corner")
        result["boards"][name] = obs
    finger_ids = {m["id"] for m in spec["finger_markers"]}
    for m in spec["single_markers"] + spec["finger_markers"]:
        mid = m["id"]
        if mid not in marker_map:
            continue
        pixels = marker_map[mid]
        side = float(np.min(np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1)))
        threshold = gates.min_finger_side_px if mid in finger_ids else gates.min_marker_side_px
        reasons = shared_reasons + (["marker_too_small"] if side < threshold else [])
        h = m["size_mm"] / 2000
        obj = [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]
        obs = _observation(obj, pixels, list(range(4)), "aruco", K, D, gates, size,
                           reasons, square=True, pose_key="T_camera_marker")
        if mid in finger_ids and obs["rms_px"] is not None and obs["rms_px"] > gates.max_finger_rms_px:
            obs["reasons"].append("finger_reprojection_rms")
            obs["accepted"] = False
        obs.update(id=mid, size_m=m["size_mm"] / 1000, min_side_px=side,
                   finger=mid in finger_ids, physical_identity_confirmed=False,
                   detection_method="normal_unmirrored")
        result["markers"][str(mid)] = obs
    for kind in ("boards", "markers"):
        for key, obs in result[kind].items():
            if not obs["accepted"]:
                result["rejected"].append(dict(target=key, reasons=obs["reasons"]))
    result["accepted"] = any(obs["accepted"] for kind in ("boards", "markers") for obs in result[kind].values())
    return result
