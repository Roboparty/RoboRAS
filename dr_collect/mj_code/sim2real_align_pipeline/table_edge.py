"""Table-edge measurements in native 640x360 pixels, positive toward the tabletop."""
import cv2
import numpy as np


def top_back_edge(stage):
    from pxr import UsdGeom
    mesh = UsdGeom.Mesh.Get(stage, '/World/ReplayScene/RegisteredTable')
    transform = np.asarray(mesh.ComputeLocalToWorldTransform(0))
    pts = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3,:3] + transform[3,:3]
    top = pts[pts[:,2] >= pts[:,2].max() - .002]
    back = top[top[:,1] >= top[:,1].max() - .002]
    ends = back[[back[:,0].argmin(), back[:,0].argmax()]]
    if len(back) < 2 or np.ptp(ends[:,0]) < .5:
        raise ValueError('RegisteredTable: no full-width top back edge')
    return ends.tolist()


def line(ends):
    a, b = np.asarray(ends).reshape(2, 2)
    dx, dy = b - a
    n = np.array([-dy, dx]) / np.hypot(dx, dy)
    if n[1] < 0:
        n = -n
    return np.r_[n, -n @ a]


def project_points(pts_cam, K, dist_coeffs=None):
    """Project (N, 3) camera-frame points with optional 5-param OpenCV pinhole distortion."""
    pts = np.asarray(pts_cam, dtype=np.float64)
    x = pts[:, 0] / np.maximum(pts[:, 2], 1e-6)
    y = pts[:, 1] / np.maximum(pts[:, 2], 1e-6)
    if dist_coeffs is not None:
        d = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        if d.size >= 5 and np.any(d[:5] != 0.0):
            k1, k2, p1, p2, k3 = d[:5]
            r2 = x * x + y * y
            # Clamp extreme off-frustum angles only; visible 640x360 pixels stay well below 2.5.
            r2_c = np.minimum(r2, 2.5)
            radial = 1.0 + r2_c * (k1 + r2_c * (k2 + r2_c * k3))
            xd = x * radial + 2.0 * p1 * x * y + p2 * (r2_c + 2.0 * x * x)
            yd = y * radial + p1 * (r2_c + 2.0 * y * y) + 2.0 * p2 * x * y
            x, y = xd, yd
    return np.column_stack((K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]))


def project(table_yz, camera, K, dist_coeffs=None, ref_ends=None, image_size=(640, 360)):
    # Homogeneous projection also works when one endpoint is behind the wrist.
    xyz = np.asarray(table_yz, dtype=np.float64)
    if xyz.shape == (2,):
        xyz = np.array([[x, *xyz] for x in (-.25, .25)], dtype=np.float64)
    points = np.column_stack((xyz, np.ones(2)))
    cam_pts = (np.linalg.inv(camera) @ points.T)[:3].T
    rays = (K @ cam_pts.T).T
    eq0 = np.cross(*rays)
    eq0 /= np.linalg.norm(eq0[:2])
    if eq0[1] < 0:
        eq0 = -eq0
    if dist_coeffs is None:
        return eq0
    d = np.asarray(dist_coeffs, dtype=np.float64).ravel()
    if d.size < 5 or not np.any(d[:5] != 0.0):
        return eq0
    c0, c1 = cam_pts[0], cam_pts[1]
    z_min = 0.05
    if c0[2] < z_min and c1[2] < z_min:
        return eq0
    t0, t1 = 0.0, 1.0
    dz = c1[2] - c0[2]
    if c0[2] < z_min and abs(dz) > 1e-9:
        t0 = (z_min - c0[2]) / dz
    elif c1[2] < z_min and abs(dz) > 1e-9:
        t1 = (z_min - c0[2]) / dz
    ts = np.linspace(t0, t1, 256)[:, None]
    seg = (1.0 - ts) * c0 + ts * c1
    seg = seg[seg[:, 2] >= z_min]
    if len(seg) < 4:
        return eq0
    nx, ny = np.abs(seg[:, 0] / seg[:, 2]), np.abs(seg[:, 1] / seg[:, 2])
    seg = seg[(nx <= 1.2) & (ny <= 0.9)]
    if len(seg) < 4:
        return eq0
    uv = project_points(seg, K, d)
    W_img, H_img = image_size
    in_bounds = (uv[:, 0] >= -5.0) & (uv[:, 0] <= W_img + 5.0) & (uv[:, 1] >= -5.0) & (uv[:, 1] <= H_img + 5.0)
    uv_fit = uv[in_bounds]
    if len(uv_fit) < 4:
        return eq0
    if ref_ends is not None:
        ends = np.asarray(ref_ends, dtype=np.float64).reshape(2, 2)
        dir_v = ends[1] - ends[0]
        span = float(np.linalg.norm(dir_v))
        if span > 1e-6:
            u_dir = dir_v / span
            p0 = float(ends[0] @ u_dir)
            p1 = float(ends[1] @ u_dir)
            proj = uv_fit @ u_dir
            sub = uv_fit[(proj >= min(p0, p1) - 10.0) & (proj <= max(p0, p1) + 10.0)]
            if len(sub) >= 4:
                uv_fit = sub
    mean_uv = uv_fit.mean(axis=0)
    _, _, vt = np.linalg.svd(uv_fit - mean_uv, full_matrices=False)
    n = vt[-1]
    n = n / np.linalg.norm(n)
    if float(n @ eq0[:2]) < 0.0:
        n = -n
    return np.r_[n, -float(n @ mean_uv)]


def residual(obs, eq):
    ref = line(obs['ends'])
    pt = np.mean(obs['ends'], axis=0)
    cos = np.clip(ref[:2] @ eq[:2], -1., 1.)
    return -float(eq @ np.r_[pt, 1.]), float(np.rad2deg(np.arctan2(ref[0]*eq[1]-ref[1]*eq[0], cos)))


def detect(gray, nominal, roi):
    """Require a long straight, positive-contrast edge near the nominal line."""
    x0, y0, x1, y1 = roi
    crop = gray[y0:y1, x0:x1]
    segments = cv2.createLineSegmentDetector().detect(crop)[0]
    candidates = []
    for seg in ([] if segments is None else segments[:, 0]):
        ends = seg.reshape(2, 2) + [x0, y0]
        length = np.linalg.norm(ends[1] - ends[0])
        if length < 40:
            continue
        eq = line(ends)
        obs = {'ends': ends.tolist()}
        gap, angle = residual(obs, nominal)
        if abs(gap) > 55 or abs(angle) > 12:
            continue
        pts = np.linspace(*ends, 32)[2:-2]
        def sample(offset):
            xy = np.rint(pts + offset * eq[:2]).astype(int)
            return gray[xy[:,1].clip(0,gray.shape[0]-1), xy[:,0].clip(0,gray.shape[1]-1)].astype(float)
        contrast = sample(4) - sample(-4)
        valid = contrast >= 9
        if float(np.mean(valid)) < 0.70 or int(np.sum(valid)) < 12:
            continue
        # Refine line on individual normal profiles and reject curved boundaries.
        offsets = np.arange(-2., 2.25, .25)
        peaks = offsets[np.argmax([sample(k+1.5)-sample(k-1.5) for k in offsets], axis=0)]
        normal_rms = float(np.std(peaks[valid]))
        if normal_rms > 1.25:
            continue
        med_c = float(np.median(contrast[valid]))
        obs.update(length_px=float(length), contrast=med_c, rms_px=normal_rms)
        candidates.append((length * (med_c ** .5), obs))
    return max(candidates, key=lambda c:c[0])[1] if candidates else None
