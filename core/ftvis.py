"""Shared visibility / occlusion test for fingertip tags (PROTOCOL_fingertip_zh.md, 补充判据 v2)."""
import math, numpy as np, cv2
TAG = np.array([[-.013, -.013, 0], [.013, -.013, 0], [.013, .013, 0], [-.013, .013, 0]])
def seg_seg_dist(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2; a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12: return np.linalg.norm(r)
    if a < 1e-12: s, t = 0., np.clip(f/e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12: t, s = 0., np.clip(-c/a, 0, 1)
        else:
            b = d1 @ d2; den = a*e - b*b; s = np.clip((b*f - c*e)/den, 0, 1) if den > 1e-12 else 0.
            t = (b*s + f)/e
            if t < 0: t, s = 0., np.clip(-c/a, 0, 1)
            elif t > 1: t, s = 1., np.clip((b - c)/a, 0, 1)
    return np.linalg.norm(p1 + d1*s - (p2 + d2*t))
def seg_box(p, q, Tw_box, lo, hi):
    Ti = np.linalg.inv(Tw_box); a = Ti[:3, :3] @ p + Ti[:3, 3]; b = Ti[:3, :3] @ q + Ti[:3, 3]; d = b - a; t0, t1 = 0., 1.
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if a[k] < lo[k] or a[k] > hi[k]: return False
        else:
            u, v = (lo[k] - a[k])/d[k], (hi[k] - a[k])/d[k]; u, v = min(u, v), max(u, v); t0, t1 = max(t0, u), min(t1, v)
            if t0 > t1: return False
    return True
def segments(origins):
    o = [np.asarray(x) for x in origins]; out = []
    for i in range(len(o) - 1):
        if np.linalg.norm(o[i + 1] - o[i]) > 1e-3: out.append((o[i], o[i + 1]))
    return out
def check(Twt, Twh, K, W, H, segs, Tw_grip=None, grip_lo=None, grip_hi=None, spheres=(), R_cyl=0.04, min_side=20., max_ang=60., margin=15.):
    """Returns (ok, reason, uv). Twt: world pose of the tag (z = face normal). Twh: world pose of the head camera."""
    P = TAG @ Twt[:3, :3].T + Twt[:3, 3]; Ti = np.linalg.inv(Twh); Pc = P @ Ti[:3, :3].T + Ti[:3, 3]
    if np.any(Pc[:, 2] < 0.08): return False, 'behind', None
    uv = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, np.zeros(5))[0].reshape(-1, 2)
    if not np.all((uv[:, 0] >= margin) & (uv[:, 0] <= W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= H - margin)): return False, 'fov', None
    d = Twh[:3, 3] - Twt[:3, 3]
    if Twt[:3, 2] @ d/np.linalg.norm(d) < math.cos(math.radians(max_ang)): return False, 'angle', None
    if min(np.linalg.norm(uv[i] - uv[(i + 1) % 4]) for i in range(4)) < min_side: return False, 'small', None
    c = Twh[:3, 3]
    for pt in P:
        e = pt + (c - pt)/np.linalg.norm(c - pt)*0.002
        for a, b in segs:
            if seg_seg_dist(c, e, a, b) < R_cyl: return False, 'occ_arm', None
        if Tw_grip is not None and seg_box(c, e, Tw_grip, grip_lo, grip_hi): return False, 'occ_gripper', None
        for s, rad in spheres:
            if seg_seg_dist(c, e, s, s) < rad: return False, 'occ_cam', None
    return True, 'ok', uv
