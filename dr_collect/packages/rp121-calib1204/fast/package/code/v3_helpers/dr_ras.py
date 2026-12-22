"""Stratified bottle/basket placement and head-camera silhouette visibility."""
import hashlib
import json
import random

import numpy as np

HEAD_CAMERA = "/World/Visual/cam_high/cam_high"
HEAD_RES = (640, 360)

# RoboRAS sampling configuration
SAMPLING = {
    "primary_abs_x_edges_m": [0.15, 0.22, 0.28, 0.365],
    "primary_y_edges_m": [-0.195, -0.13, -0.06, 0.055],
    "free_x_m": [-0.365, 0.365],
    "free_y_m": [-0.195, 0.063],
    "basket_x_edges_m": [-0.055, -0.017, 0.017, 0.055],
    "basket_y_edges_m": [-0.225, -0.205, -0.183, -0.16],
    "basket_yaw_edges_deg": [-15.0, -5.0, 5.0, 15.0],
    "bottle_yaw_jitter_deg": 5.0,
    "head_visible_fraction": 0.77,
    "head_overlap_fraction": 0.085,
    "min_bottle_center_distance_m": 0.105,
    "max_pick_reach_xy_m": 0.595,
    "basket_and_table_clearance_m": 0.014,
}
# Gripper corridor along the horizontal entry (pregrasp 75 mm + wrist body).
CORRIDOR_LENGTH_M = 0.16
CORRIDOR_BOTTLE_MARGIN_M = 0.045
CORRIDOR_BASKET_MARGIN_M = 0.030
BOTTLE_BASKET_MARGIN_M = 0.010
MAX_LAYOUT_DRAWS = 6000


def canonical_hash(val):
    return hashlib.sha256(
        json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _rng(seed, slot, stream):
    return random.Random(int(canonical_hash(["ras-dr-v3", int(seed), str(slot), stream])[:16], 16))


def head_camera_model(stage, path=HEAD_CAMERA, res=HEAD_RES):
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid() or not prim.IsActive():
        raise RuntimeError(f"Head camera prim missing or inactive: {path}")
    cam = UsdGeom.Camera(prim)
    world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=float)
    return {
        "world": world,
        "focal": float(cam.GetFocalLengthAttr().Get()),
        "hap": float(cam.GetHorizontalApertureAttr().Get()),
        "vap": float(cam.GetVerticalApertureAttr().Get()),
        "hoff": float(cam.GetHorizontalApertureOffsetAttr().Get() or 0.0),
        "voff": float(cam.GetVerticalApertureOffsetAttr().Get() or 0.0),
        "res": tuple(res),
    }


def project(cam, pts):
    pts = np.asarray(pts, dtype=float)
    local = (np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(cam["world"]))[:, :3]
    depth = -local[:, 2]
    if np.any(depth <= 1e-4):
        raise ValueError("object behind head camera")
    w, h = cam["res"]
    u = w * (0.5 + cam["hoff"] / cam["hap"]) + (cam["focal"] / cam["hap"]) * w * local[:, 0] / depth
    v = h * (0.5 + cam["voff"] / cam["vap"]) - (cam["focal"] / cam["vap"]) * h * local[:, 1] / depth
    return np.c_[u, v], depth


def _hull_mask(uv, canvas, margin):
    import cv2
    from scipy.spatial import ConvexHull

    pts = uv + margin
    hull = pts[ConvexHull(pts).vertices]
    mask = np.zeros((canvas[1], canvas[0]), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
    return mask.astype(bool)


def head_visibility(cam, bottle_points, occluder_points=()):
    """Silhouette visibility from the first head-camera frame.

    visible_fraction = in-frame & not hidden by nearer bottles/basket / full silhouette.
    overlap_fraction = part hidden by nearer bottles / full silhouette.
    """
    w, h = cam["res"]
    margin = 400
    canvas = (w + 2 * margin, h + 2 * margin)
    frame = np.zeros((canvas[1], canvas[0]), dtype=bool)
    frame[margin:margin + h, margin:margin + w] = True
    items = []
    for pts in bottle_points:
        uv, d = project(cam, pts)
        items.append(dict(mask=_hull_mask(uv, canvas, margin), depth=float(np.median(d)),
                          u=float(np.mean(uv[:, 0])), kind="bottle"))
    occ = []
    for pts in occluder_points:
        uv, d = project(cam, pts)
        occ.append(dict(mask=_hull_mask(uv, canvas, margin), depth=float(np.median(d))))
    out = []
    for i, it in enumerate(items):
        area = int(it["mask"].sum())
        nearer_b = np.zeros_like(frame)
        for j, other in enumerate(items):
            if j != i and other["depth"] < it["depth"]:
                nearer_b |= other["mask"]
        nearer_o = np.zeros_like(frame)
        for o in occ:
            if o["depth"] < it["depth"]:
                nearer_o |= o["mask"]
        vis = it["mask"] & frame & ~nearer_b & ~nearer_o
        out.append(dict(u_px=round(it["u"], 2), depth_m=round(it["depth"], 4), area_px=area,
                        visible_fraction=round(float(vis.sum()) / max(area, 1), 4),
                        overlap_fraction=round(float((it["mask"] & nearer_b).sum()) / max(area, 1), 4),
                        basket_occlusion_fraction=round(float((it["mask"] & nearer_o & ~nearer_b).sum()) / max(area, 1), 4),
                        in_frame_fraction=round(float((it["mask"] & frame).sum()) / max(area, 1), 4)))
    return out


def cylinder_points(xy, z0, radius, height, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[np.cos(a) * radius + xy[0], np.sin(a) * radius + xy[1]]
    return np.vstack([np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z0 + height)]])


def box_points(xy, yaw_deg, half, z0, height):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    R = np.array([[c, -s], [s, c]])
    corners = np.array([[sx * half[0], sy * half[1]] for sx in (-1, 1) for sy in (-1, 1)]) @ R.T + xy
    return np.vstack([np.c_[corners, np.full(4, z0)], np.c_[corners, np.full(4, z0 + height)]])


def _seg_point_dist(a, b, p):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(a + t * ab - p))


def _rect_point_dist(center, yaw_deg, half, p):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    d = np.array([[c, s], [-s, c]]) @ (np.asarray(p) - center)
    q = np.maximum(np.abs(d) - np.asarray(half), 0.0)
    inside = np.all(np.abs(d) <= half)
    return -float(np.min(np.asarray(half) - np.abs(d))) if inside else float(np.linalg.norm(q))


def _stratum(rng, edges):
    k = rng.randrange(len(edges) - 1)
    return k, rng.uniform(edges[k], edges[k + 1])


def sample_layout(seed, slot, skus, *, bases, table_xy_bounds, table_z, basket_half_xy, basket_height,
                  bottle_dims, cam):
    """Stratified RoboRAS placement with all hard filters (cylinder model).

    bottle_dims[sku] = (radius_m, height_m). Returns basket pose, bottle xy, arm
    assignment, filter metrics and left-to-right order (head pixel u).
    """
    S = SAMPLING
    rng = _rng(seed, slot, "placement")
    n = len(skus)
    table_lo, table_hi = np.asarray(table_xy_bounds[0]), np.asarray(table_xy_bounds[1])
    rejects = {}

    def reject(reason):
        rejects[reason] = rejects.get(reason, 0) + 1

    for draw in range(1, MAX_LAYOUT_DRAWS + 1):
        bxk, bx = _stratum(rng, S["basket_x_edges_m"])
        byk, by = _stratum(rng, S["basket_y_edges_m"])
        yk, byaw = _stratum(rng, S["basket_yaw_edges_deg"])
        bxy = np.array([bx, by])
        corners = box_points(bxy, byaw, basket_half_xy, 0, 0)[:4, :2]
        clr = float(min((corners - table_lo).min(), (table_hi - corners).min()))
        if clr < S["basket_and_table_clearance_m"]:
            reject("basket_table_clearance"); continue

        bottles = []
        for side, sign in (("left", -1.0), ("right", 1.0)):
            xk, ax = _stratum(rng, S["primary_abs_x_edges_m"])
            yk2, y = _stratum(rng, S["primary_y_edges_m"])
            bottles.append(dict(role="primary", xy=np.array([sign * ax, y]), arm=side,
                                strata={"abs_x": xk, "y": yk2}))
        if n == 3:
            fx = rng.uniform(*S["free_x_m"]); fy = rng.uniform(*S["free_y_m"])
            fxy = np.array([fx, fy])
            dl = float(np.linalg.norm(fxy - bases["left"])); dr = float(np.linalg.norm(fxy - bases["right"]))
            bottles.append(dict(role="free", xy=fxy, arm="left" if dl <= dr else "right", strata=None))
        # assign skus in given recipe order to bottles (primary-left, primary-right, free)
        for b, sku in zip(bottles, skus):
            b["sku"] = int(sku)
            b["radius"], b["height"] = bottle_dims[int(sku)]
            b["reach_m"] = float(np.linalg.norm(b["xy"] - bases[b["arm"]]))
        if any(b["reach_m"] > S["max_pick_reach_xy_m"] for b in bottles):
            reject("reach"); continue
        dmin = min(float(np.linalg.norm(a["xy"] - b["xy"])) for i, a in enumerate(bottles) for b in bottles[i + 1:])
        if dmin < S["min_bottle_center_distance_m"]:
            reject("center_distance"); continue
        ok = True
        for b in bottles:
            if np.any(b["xy"] - b["radius"] < table_lo + 0.02) or np.any(b["xy"] + b["radius"] > table_hi - 0.02):
                ok = False; reject("table_edge"); break
            if _rect_point_dist(bxy, byaw, basket_half_xy, b["xy"]) < b["radius"] + BOTTLE_BASKET_MARGIN_M:
                ok = False; reject("bottle_basket_overlap"); break
            # horizontal entry corridor toward the arm base
            d = bases[b["arm"]] - b["xy"]; d = d / np.linalg.norm(d)
            a0, a1 = b["xy"], b["xy"] + d * CORRIDOR_LENGTH_M
            for o in bottles:
                if o is b:
                    continue
                if _seg_point_dist(a0, a1, o["xy"]) < o["radius"] + CORRIDOR_BOTTLE_MARGIN_M:
                    ok = False; break
            if not ok:
                reject("entry_corridor_bottle"); break
            samples = [a0 + (a1 - a0) * t for t in np.linspace(0.3, 1.0, 8)]
            if min(_rect_point_dist(bxy, byaw, basket_half_xy, p) for p in samples) < CORRIDOR_BASKET_MARGIN_M:
                ok = False; reject("entry_corridor_basket"); break
        if not ok:
            continue
        try:
            vis = head_visibility(cam, [cylinder_points(b["xy"], table_z, b["radius"], b["height"]) for b in bottles],
                                  [box_points(bxy, byaw, basket_half_xy, table_z, basket_height)])
        except ValueError:
            reject("behind_camera"); continue
        if min(v["visible_fraction"] for v in vis) < S["head_visible_fraction"]:
            reject("head_visible"); continue
        if max(v["overlap_fraction"] for v in vis) > S["head_overlap_fraction"]:
            reject("head_overlap"); continue
        for b, v in zip(bottles, vis):
            b["head_model"] = v
        order = sorted(range(n), key=lambda i: vis[i]["u_px"])
        return dict(
            draws=draw, rejects=rejects,
            basket_xy_m=[round(float(v), 5) for v in bxy], basket_yaw_deg=round(float(byaw), 3),
            basket_strata={"x": bxk, "y": byk, "yaw": yk}, basket_table_clearance_m=round(clr, 4),
            bottles=[dict(sku=b["sku"], role=b["role"], arm=b["arm"], xy_m=[float(b["xy"][0]), float(b["xy"][1])],
                          strata=b["strata"], reach_m=round(b["reach_m"], 4), head_model=b["head_model"])
                     for b in bottles],
            min_center_distance_m=round(dmin, 4),
            order=order,
        )
    raise ValueError(f"No layout passes the v3 hard filters in {MAX_LAYOUT_DRAWS} draws: {rejects}")
