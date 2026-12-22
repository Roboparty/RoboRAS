"""Bottle grip-band measurement and three-bottle basket slot optimization."""
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

_COLLISION_EDGE_CACHE = {}


def _extract_collision_edges(asset_path: Path):
    key = str(asset_path)
    cached = _COLLISION_EDGE_CACHE.get(key)
    if cached is not None:
        return cached
    st = Usd.Stage.Open(key)
    xc = UsdGeom.XformCache()
    e0_list, e1_list, all_pts = [], [], []
    for prim in st.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            mesh = UsdGeom.Mesh(prim)
            v = np.asarray(mesh.GetPointsAttr().Get(), float)
            w = (np.c_[v, np.ones(len(v))] @ np.asarray(xc.GetLocalToWorldTransform(prim)))[:, :3]
            all_pts.append(w)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
            off = 0
            for c in counts:
                f = idx[off:off + c]
                off += c
                for k in range(c):
                    e0_list.append(w[f[k]])
                    e1_list.append(w[f[(k + 1) % c]])
    pts = np.concatenate(all_pts)
    edges = (pts, np.asarray(e0_list), np.asarray(e1_list))
    _COLLISION_EDGE_CACHE[key] = edges
    return edges


def measure_grip_band_at_height(asset_path: Path, h_mm: int):
    pts, e0, e1 = _extract_collision_edges(asset_path)
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    H = y_max - y_min
    h_rel = float(h_mm) * 0.001
    h_act = y_min + h_rel
    y0, y1 = e0[:, 1], e1[:, 1]
    dy = y1 - y0
    mask = ((y0 <= h_act) & (y1 >= h_act)) | ((y1 <= h_act) & (y0 >= h_act))
    valid = np.abs(dy[mask]) > 1e-9
    p0, p1 = e0[mask][valid], e1[mask][valid]
    t = ((h_act - p0[:, 1]) / (p1[:, 1] - p0[:, 1]))[:, None]
    ipts = p0 + t * (p1 - p0)
    degs = np.arange(180)
    rads = np.radians(degs)
    proj = ipts[:, 0:1] * np.cos(rads)[None, :] + ipts[:, 2:3] * np.sin(rads)[None, :]
    ws = proj.max(axis=0) - proj.min(axis=0)
    bi = int(np.argmin(ws))
    return {
        "h_rel": h_rel,
        "height_actor_m": float(h_act),
        "height_mm": int(h_mm),
        "width_max_m": float(ws[bi]),
        "angle_actor_x_towards_z_deg": int(degs[bi]),
        "grasp_height_ratio": float(h_rel / H),
    }


# Basket-local slot zones for three bottles: back-centre, right-front, left-front.
TRIPLE_ZONES = {
    "back": (np.arange(-.010, .011, .004), np.arange(.028, .041, .004)),
    "right": (np.arange(.044, .057, .004), np.arange(-.032, -.019, .004)),
    "left": (np.arange(-.056, -.043, .004), np.arange(-.032, -.019, .004)),
}


def triple_centers(profile, radii, zone_names, yaw_deg):
    """Best three basket slots (world offsets from basket centre) honouring basket yaw."""
    from basket_geometry import minimum_clearance

    circle = np.linspace(0., 2 * np.pi, 72, endpoint=False)
    dirs = np.c_[np.cos(circle), np.sin(circle)]
    shelf = float(profile[0][0])
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    R = np.array([[c, -s], [s, c]])

    def zone(radius, name):
        xs, ys = TRIPLE_ZONES[name]
        out = []
        for x in xs:
            for y in ys:
                xy = R @ np.array([x, y])
                pts = xy + dirs * radius
                margin = minimum_clearance(np.c_[pts, np.full(len(pts), shelf)], [0., 0.], profile)
                if margin > .005:
                    out.append((xy, margin))
        return out

    zones = [zone(r, n) for r, n in zip(radii, zone_names)]
    best = None
    for a, ac in zones[0]:
        for b, bc in zones[1]:
            ab = np.linalg.norm(a - b) - radii[0] - radii[1]
            if ab <= .006:
                continue
            for cc_xy, cc in zones[2]:
                ac_gap = np.linalg.norm(a - cc_xy) - radii[0] - radii[2]
                bc_gap = np.linalg.norm(b - cc_xy) - radii[1] - radii[2]
                score = min(ac, bc, cc, ab - .006, ac_gap - .006, bc_gap - .006)
                if best is None or score > best[0]:
                    best = (score, (a, b, cc_xy))
    if best is None or best[0] <= 0.0:
        raise ValueError("No three-bottle basket slots with finger-clearance margin")
    return [g.tolist() for g in best[1]], float(best[0])
