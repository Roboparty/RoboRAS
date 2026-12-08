import numpy as np, cv2
def _rms(obj, img, r, t, K, D): return np.linalg.norm(cv2.projectPoints(obj, r, t, K, D)[0].reshape(-1, 2) - img, axis=1)
def pnp_planar(obj, img, K, D, thr=3.0):
    """Planar-target PnP robust to a few gross corner outliers: IPPE on all corners (both solutions, keep the lower error with positive depth),
    inliers = corners with reprojection error < max(thr, 3 x median), IPPE again on the inliers, iterative refine. (EPnP-RANSAC was unstable on planar boards.)"""
    obj = np.asarray(obj, float); img = np.asarray(img, float)
    def ippe(I):
        n, rvs, tvs, _ = cv2.solvePnPGeneric(obj[I], img[I], K, D, flags=cv2.SOLVEPNP_IPPE); best = None
        for r, t in zip(rvs, tvs):
            if t.ravel()[2] <= 0: continue
            e = float(np.sqrt(np.mean(_rms(obj[I], img[I], r, t, K, D)**2)))
            if best is None or e < best[0]: best = (e, r, t)
        return best
    b = ippe(np.arange(len(obj))); r, t = b[1], b[2]
    res = _rms(obj, img, r, t, K, D); I = np.where(res < max(thr, 3*np.median(res)))[0]
    if len(I) >= 6:
        b2 = ippe(I)
        if b2 is not None: r, t = b2[1], b2[2]
    else: I = np.arange(len(obj))
    ok2, r2, t2 = cv2.solvePnP(obj[I], img[I], K, D, r.copy(), t.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok2 and np.all(np.isfinite(r2)) and np.all(np.isfinite(t2)) and t2.ravel()[2] > 0: r, t = r2, t2
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r)[0]; T[:3, 3] = t.ravel(); return T
