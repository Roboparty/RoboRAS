"""Compose one v3 RAS-Scene + Domain Randomization horizontal-grasp episode.

Exceptions:
  ValueError -> this seed's layout/IK/visibility is rejected; caller retries next attempt.
  dr_ras.DRError -> a whitelisted DR item could not be applied; caller must STOP.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

import v3_config as V3
from basket_geometry import sections
from dr_ras import (RAS_SCENE_DIR, DRError, apply_dr_to_stage, apply_table_height_dr, head_camera_model,
                    head_visibility, sample_dr_plan, sample_layout, write_dr_applied, SAMPLING)
from sampled_plan import joint_frame, plan

ROOT = Path(__file__).resolve().parents[1]
WORKCELL = RAS_SCENE_DIR / "scene.usdc"
CATALOG_DIR = RAS_SCENE_DIR / "assets/bottles"
BASKET_DIR = RAS_SCENE_DIR / "assets/baskets"
BASKET = "/World/Objects/basket"
TABLE = "/World/Colliders/RealAlignedTable"
RECEIPT = ROOT / "evidence/r1-rt8-cpu-preflight.json"
APPROVED_SKUS = set(V3.SKU_WHITELIST)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf-8")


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


def compose_ras_dr(case: Path, slot: str, skus: list, seed: int, use_half_gross: bool = False,
                   table_native=None, background_native=None):
    if use_half_gross:
        raise DRError("half-gross mass profile is not part of v3; physics_dr mass_scale uses catalog mass")
    case = Path(case)
    if case.exists():
        import shutil
        shutil.rmtree(case)
    case.mkdir(parents=True, exist_ok=True)

    skus = [int(s) for s in skus]
    bin_kind = V3.basket_kind_for(len(skus))
    for s in skus:
        V3.check_sku(s, bin_kind)
    if len(set(skus)) != len(skus):
        raise ValueError(f"Duplicate SKU in recipe {skus}")

    receipt = read(RECEIPT)
    catalog = {row["model_id"]: row for row in read(CATALOG_DIR / "catalog.json")["models"]}
    bin_asset = BASKET_DIR / f"bin_{bin_kind}.usdc"

    dr_plan = sample_dr_plan(seed, slot, skus, table_native=table_native, background_native=background_native)
    rng = np.random.default_rng(int(seed))

    stage = Usd.Stage.CreateNew((case / "scene.usda").as_posix())
    stage.GetRootLayer().subLayerPaths = [WORKCELL.as_posix()]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    ps_prim = stage.GetPrimAtPath("/World/PhysicsScene")
    if ps_prim:
        ps_prim.GetAttribute("physxScene:timeStepsPerSecond").Set(120)

    objs_root = stage.GetPrimAtPath("/World/Objects")
    for child in list(objs_root.GetChildren()):
        child.GetReferences().ClearReferences()
        child.SetActive(False)

    def vertices(root_path):
        shapes = []
        xf = UsdGeom.XformCache()
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
                pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                world = np.c_[pts, np.ones(len(pts))] @ np.asarray(xf.GetLocalToWorldTransform(prim))
                shapes.append(world[:, :3])
        return np.concatenate(shapes)

    def place(path, asset, xy, z, yaw_deg, is_bottle=False):
        prim = stage.GetPrimAtPath(path)
        if prim:
            prim.SetActive(True)
            prim.GetReferences().ClearReferences()
        xform = UsdGeom.Xform.Define(stage, path)
        xform.GetPrim().GetReferences().AddReference(asset.as_posix())
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(True)
        tr = xform.AddTranslateOp()
        tr.Set(Gf.Vec3d(*xy, z))
        xform.AddRotateZOp().Set(float(yaw_deg))
        if is_bottle:
            xform.AddRotateXOp().Set(90.0)
        return tr

    # B. table height (translation row Z of both Z-flipped Matrix4d)
    table_before = float(vertices(TABLE)[:, 2].max())
    dz = dr_plan["placement_dr"]["table_height_delta_m"]
    dr_plan["placement_dr"]["table_height_readback"] = apply_table_height_dr(stage, dz)
    table = vertices(TABLE)
    table_z = float(table[:, 2].max())
    if abs((table_z - table_before) - dz) > 1e-6:
        raise DRError(f"Collider table top moved {table_z - table_before} instead of {dz}")
    vis_bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(
        stage.GetPrimAtPath("/World/ReplayScene/RegisteredTable")).ComputeAlignedRange()
    if abs(float(vis_bb.GetMax()[2]) - table_z) > 2e-3:
        raise DRError(f"Visual table top {vis_bb.GetMax()[2]} out of sync with collider {table_z}")
    dr_plan["placement_dr"]["table_top_z_m"] = {"native": table_before, "applied": table_z,
                                                "visual_applied": float(vis_bb.GetMax()[2])}

    # C. placement sampling (cylinder model + head camera), then exact checks
    bases = {}
    for arm in ("left", "right"):
        fixed = stage.GetPrimAtPath(f"/World/Robots/{arm}/Joints/fixed_base")
        bases[arm] = (joint_frame(fixed, 0) @ np.linalg.inv(joint_frame(fixed, 1)))[:2, 3]
    cam = head_camera_model(stage)
    bin_stage = Usd.Stage.Open(bin_asset.as_posix())
    bin_rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(
        bin_stage.GetDefaultPrim()).ComputeAlignedRange()
    basket_half = [float(bin_rng.GetMax()[0]), float(bin_rng.GetMax()[1])]
    basket_height = float(bin_rng.GetMax()[2])
    dims = {}
    for s in skus:
        b = np.asarray(catalog[s]["bounds_m"], float)
        dims[s] = (float(max(abs(b[:, 0]).max(), abs(b[:, 2]).max())), float(b[1, 1] - b[0, 1]))
    layout = sample_layout(seed, slot, skus, bases=bases,
                           table_xy_bounds=(table.min(0)[:2].tolist(), table.max(0)[:2].tolist()),
                           table_z=table_z, basket_half_xy=basket_half, basket_height=basket_height,
                           bottle_dims=dims, cam=cam)

    bin_xy = np.array(layout["basket_xy_m"], dtype=float)
    bin_yaw = float(layout["basket_yaw_deg"])
    place(BASKET, bin_asset, bin_xy, table_z, bin_yaw, is_bottle=False)
    floor = table_z + 0.0025
    profile = sections(stage, BASKET, bin_xy, floor, "Collision")
    heights, radii, rim = profile
    yi = int(round(bin_yaw)) % 360
    inner = [
        float(min(radii[3, yi], radii[3, (yi + 180) % 360]) - .0025),
        float(min(radii[3, (yi + 90) % 360], radii[3, (yi + 270) % 360]) - .0025),
    ]

    frame = Rotation.from_euler("x", -90, degrees=True)
    placed = []
    for lb in layout["bottles"]:
        sku = lb["sku"]
        if sku not in APPROVED_SKUS:
            raise ValueError(f"Excluded SKU {sku}")
        row = catalog[sku]
        asset = CATALOG_DIR / row["path"]
        arm = lb["arm"]
        path = f"/World/Objects/Bottle_{sku}"
        xy = np.asarray(lb["xy_m"], dtype=float)
        h_choices = V3.grasp_height_choices_mm(sku, bin_kind)
        h_mm = int(rng.choice(h_choices))
        V3.check_grasp_height(sku, bin_kind, h_mm)
        selected = measure_grip_band_at_height(asset, h_mm)
        if selected["width_max_m"] >= V3.NON_INTERACTION_MIN_WIDTH_M:
            raise ValueError(f"SKU {sku} @ {h_mm} mm jaw width {selected['width_max_m']:.4f} >= 69.5 mm")
        radial = xy - bases[arm]
        jaw_degrees = np.degrees(np.arctan2(radial[1], radial[0])) + 90.0
        yaw_jit = float(rng.uniform(-SAMPLING["bottle_yaw_jitter_deg"], SAMPLING["bottle_yaw_jitter_deg"]))
        yaw = float((jaw_degrees + yaw_jit + selected["angle_actor_x_towards_z_deg"] + 180) % 360 - 180)
        tr = place(path, asset, xy, table_z, yaw, is_bottle=True)
        z = 2 * table_z - float(vertices(path)[:, 2].min())
        tr.Set(Gf.Vec3d(*xy, z))
        shape = vertices(path)
        if np.any(shape.min(0)[:2] < table.min(0)[:2] + .02) or np.any(shape.max(0)[:2] > table.max(0)[:2] - .02):
            raise ValueError("Bottle spawn outside usable tabletop")
        mass_scale = dr_plan["physics_dr"]["mass_scales"][str(sku)]
        lo_ms, hi_ms = V3.mass_scale_range(sku)
        if not (lo_ms <= mass_scale <= hi_ms):
            raise DRError(f"mass_scale {mass_scale} outside {lo_ms, hi_ms} for SKU {sku}")
        props = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(path))
        base_mass = float(row["mass_kg"])
        measured_mass = base_mass * mass_scale
        props.CreateMassAttr().Set(float(measured_mass))
        phys_p = row["physics"]
        props.CreateCenterOfMassAttr().Set(Gf.Vec3f(*map(float, phys_p["center_of_mass_m"])))
        props.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(x * mass_scale) for x in phys_p["diagonal_inertia_kg_m2"])))
        if abs(float(props.GetMassAttr().Get()) - measured_mass) > 1e-6:
            raise DRError(f"Mass DR readback mismatch for {path}")
        low, high = [p[1] for p in row["bounds_m"]]
        body_lo = min(low + 0.22 * (high - low), selected["height_actor_m"] - 0.015)
        body_hi = max(low + 0.78 * (high - low), selected["height_actor_m"] + 0.015)
        setup = {
            "xy_m": xy.tolist(), "height_mm": h_mm, "approach_distance_m": 0.075, "placement_pitch_deg": 90.0,
            "release_gap_m": float(min(0.055, max(0.010, float(rim - floor) + 0.042 - selected["height_actor_m"]))),
            "retract_distance_m": 0.05, "placement_yaw_offset_deg": 0.0, "smooth_motion": True,
        }
        placed.append(dict(
            prim=path, sku=row["id"], model_id=sku, arm=arm, role=lb["role"],
            initial_xy=xy.tolist(), origin_z=z, collision_bottom_actor_m=low,
            body_bounds_actor_m=[float(body_lo), float(body_hi)],
            grasp_height=selected["height_actor_m"], grasp_height_mm=h_mm,
            grasp_height_range_mm=list(V3.grasp_height_range_mm(sku, bin_kind)), basket_kind=bin_kind,
            mass=float(measured_mass), mass_scale=mass_scale, asset_sha256=sha(asset), body_jaw_profile=selected,
            horizontal_layout=setup, asset_path=asset.as_posix(), yaw=yaw, yaw_jitter_deg=yaw_jit,
            footprint_radius_m=float(np.max(np.linalg.norm(shape[:, :2] - xy, axis=1))),
            initial_bounds=[shape.min(0).tolist(), shape.max(0).tolist()],
            reach_m=lb["reach_m"], strata=lb["strata"], _shape=shape,
        ))

    # Exact first-frame head-camera visibility with true collider vertices.
    exact = head_visibility(cam, [p["_shape"] for p in placed], [vertices(BASKET)])
    for p, v in zip(placed, exact):
        p["head_visibility"] = v
    if min(v["visible_fraction"] for v in exact) < SAMPLING["head_visible_fraction"]:
        raise ValueError(f"Head visibility below {SAMPLING['head_visible_fraction']}: {exact}")
    if max(v["overlap_fraction"] for v in exact) > SAMPLING["head_overlap_fraction"]:
        raise ValueError(f"Head mutual occlusion above {SAMPLING['head_overlap_fraction']}: {exact}")
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            if np.linalg.norm(np.subtract(a["initial_xy"], b["initial_xy"])) < SAMPLING["min_bottle_center_distance_m"]:
                raise ValueError("Bottle centre distance below 0.105 m")

    # Grasp order: left -> right by first-frame head pixel u.
    objs = sorted(placed, key=lambda p: p["head_visibility"]["u_px"])
    for p in objs:
        del p["_shape"]

    if len(objs) == 3:
        first, rest = objs[0], objs[1:]
        arms_rest = [o["arm"] for o in rest]
        if set(arms_rest) == {"left", "right"}:
            side = {id(o): ("left" if o["arm"] == "left" else "right") for o in rest}
        else:
            side = {id(rest[0]): "left", id(rest[1]): "right"}
        zone_names = ["back"] + [side[id(o)] for o in rest]
        goals, estimated_margin = triple_centers(profile, [o["footprint_radius_m"] for o in objs], zone_names, bin_yaw)
        for o, zn in zip(objs, zone_names):
            o["basket_slot"] = zn
    else:
        c, s = np.cos(np.radians(bin_yaw)), np.sin(np.radians(bin_yaw))
        R = np.array([[c, -s], [s, c]])
        goals = [(R @ np.array([-0.044, 0.0])).tolist(), (R @ np.array([0.044, 0.0])).tolist()]
        estimated_margin = None
        objs[0]["basket_slot"], objs[1]["basket_slot"] = "left", "right"

    dr_plan["placement_dr"].update(
        basket_xy_m=layout["basket_xy_m"], basket_delta_xy_m=[layout["basket_xy_m"][0], round(layout["basket_xy_m"][1] + 0.19, 5)],
        basket_yaw_deg=bin_yaw, basket_strata=layout["basket_strata"],
        basket_table_clearance_m=layout["basket_table_clearance_m"],
        min_bottle_center_distance_m=layout["min_center_distance_m"],
        layout_draws=layout["draws"], layout_rejects=layout["rejects"],
        grasp_order="head_camera_u_left_to_right",
        bottles=[{
            "sku": o["model_id"], "name": catalog[o["model_id"]]["name"], "arm": o["arm"], "role": o["role"],
            "xy_m": [round(v, 4) for v in o["initial_xy"]], "yaw_deg": round(o["yaw"], 2),
            "yaw_jitter_deg": round(o["yaw_jitter_deg"], 2), "strata": o["strata"], "reach_m": o["reach_m"],
            "grasp_height_mm": o["grasp_height_mm"], "grasp_height_range_mm": o["grasp_height_range_mm"],
            "bottle_height_mm": V3.SKU_HEIGHT_MM[o["model_id"]], "mass_kg": round(o["mass"], 4),
            "mass_scale": o["mass_scale"], "basket_slot": o["basket_slot"], "head_visibility": o["head_visibility"],
        } for o in objs],
    )

    # A. visual / lighting / friction DR (strict)
    apply_dr_to_stage(stage, case, dr_plan)

    stage.SetTimeCodesPerSecond(120)
    stage.GetRootLayer().Save()
    scene_path = case / "scene.usda"
    _, _, unresolved = UsdUtils.ComputeAllDependencies(scene_path.as_posix())
    if unresolved:
        raise DRError(f"Unresolved USD dependencies: {unresolved}")
    dr_sha, dr_file_sha = write_dr_applied(case, dr_plan)

    manifest = dict(
        workcell_sha256=sha(WORKCELL), workcell=WORKCELL.as_posix(), objects=objs,
        bin_prim=BASKET, bin_xy=bin_xy.tolist(), bin_yaw_deg=bin_yaw, seed=seed, slot=slot,
        basket_kind=bin_kind, cameras=receipt["camera_paths"], render_protocol="RT8",
        stage_sha256=sha(scene_path), count=len(objs), approach_mode="horizontal",
        table_z_m=table_z, estimated_basket_clearance_m=estimated_margin,
        dr_sha256=dr_sha, dr_applied_file_sha256=dr_file_sha, v3_config_sha256=sha(Path(V3.__file__)),
        grasp_order="head_camera_u_left_to_right",
        physical_bin=dict(
            mode=f"ras_{bin_kind}", usd_sha256=sha(bin_asset), floor_z_m=floor,
            rim_z_m=float(rim), collision_child="Collision", inner_half_xy_m=inner,
        ),
    )
    write(case / "scene.json", manifest)

    plans = []
    for i, obj in enumerate(objs):
        h = obj["grasp_height"]
        setup = obj["horizontal_layout"]
        segments = 5 if len(objs) == 3 else 1
        seat = floor - obj["collision_bottom_actor_m"] + h + setup.get("release_gap_m", .015)
        carry = min(max(float(rim) + h + .04, .25), .348)
        goal = (bin_xy + np.asarray(goals[i])).tolist()
        path = case / f"plan-{i}.json"
        plan(
            scene_path, path, obj["arm"], obj["prim"].split("/")[-1], goal,
            90.0, -0.004, 0.0, 0.0, "seat", h, seat, tuple(inner), carry,
            lower_segments=segments, approach_distance=setup["approach_distance_m"],
            horizontal=True, approach_yaw_offset=0.0, place_pitch=90.0,
            retract_distance=setup["retract_distance_m"], placement_yaw_offset=0.0,
            release_hold_steps=25, smooth_motion=True, placement_tcp_offset_m=0.0,
            sku=obj["model_id"], basket_kind=bin_kind, grasp_height_mm=obj["grasp_height_mm"],
        )
        item = read(path)
        item.update(prim=obj["prim"], sku=obj["sku"], bin_prim=BASKET, object_index=i)
        write(path, item)
        plans.append(item)

    write(case / "plan.json", dict(
        objects=plans, sequence=[o["arm"] for o in objs],
        seed=seed, scene_sha256=manifest["stage_sha256"],
    ))
    print("RAS_DR_CASE_PREPARED", slot, case, "order=", [(o["model_id"], o["arm"]) for o in objs],
          "table_native=", dr_plan["table_surface"]["native"], "bg_native=", dr_plan["background_surface"]["native"],
          flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--slot", default="R001")
    p.add_argument("--skus", nargs="+", type=int, default=[0, 1])
    p.add_argument("--seed", type=int, default=626030001)
    p.add_argument("--table-native", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--bg-native", choices=["auto", "yes", "no"], default="auto")
    a = p.parse_args()
    tri = {"auto": None, "yes": True, "no": False}
    compose_ras_dr(a.case.resolve(), a.slot, a.skus, a.seed,
                   table_native=tri[a.table_native], background_native=tri[a.bg_native])
