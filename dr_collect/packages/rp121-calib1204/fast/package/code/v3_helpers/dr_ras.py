"""v3 deterministic Domain Randomization + InSpatio-style placement for RAS-Scene.

Whitelist (TASK_SPEC_v3 section 2.2):
  A visual / lighting / physics (with native candidates), B table height via the
  translation row of the Z-flipped Matrix4d, C stratified placement + hard
  filters + head-camera visibility/occlusion + left-to-right order,
  D explicitly OFF: head_camera_dr, cluttered_table, gripper appearance
  (calib_dr == 'off').
Every whitelist item is applied strictly: missing prims/attributes raise; nothing
silently degrades.
"""
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import v3_config as V3

RAS_SCENE_DIR = Path(__file__).resolve().parents[2] / 'scene'

SCHEMA = "ras-scene-dr/v3"
DR_ROOT = "/World/DomainRandomization"
TABLE_MESH = "/World/ReplayScene/RegisteredTable"
TABLE_COLLIDER = "/World/Colliders/RealAlignedTable"
TABLE_PRIMS = (TABLE_MESH, TABLE_COLLIDER)
SCREENS = (
    "/World/Visual/Rear_gray_screen",
    "/World/Visual/Side_gray_screen",
    "/World/Visual/Side_gray_screen_001",
)
FLOOR_PRIM = "/World/Visual/Floor"
BASKET_PRIM = "/World/Objects/basket"
HEAD_CAMERA = "/World/Visual/cam_high/cam_high"
HEAD_RES = (640, 360)

LIGHTS = (
    ("/World/Visual/Front_fill/Front_fill", 31.830988),
    ("/World/Visual/Ceiling/Ceiling", 54.112682),
    ("/World/RealAlignedLight", 700.0),
    ("/World/LunaCaptureFill", 3000.0),
)

NATIVE_PROBABILITY = 0.25  # 20%-30% native target

TABLE_COLORS = {
    "natural_maple": ((210, 184, 144), (186, 158, 118)),
    "warm_oak": ((182, 146, 108), (146, 110, 76)),
    "soft_linen": ((205, 198, 186), (185, 178, 166)),
    "muted_sage": ((150, 166, 152), (128, 144, 130)),
    "pale_slate": ((148, 158, 170), (122, 134, 148)),
    "sand_stone": ((198, 186, 166), (172, 158, 138)),
}
TABLE_PATTERNS = ("wood", "fabric", "terrazzo")
TABLE_ROUGHNESS = (0.45, 0.85)

BG_COLORS = {
    "slate_blue_backdrop": ((118, 138, 162), (98, 118, 142)),
    "warm_cream_wall": ((214, 204, 188), (196, 184, 168)),
    "studio_cool_gray": ((166, 172, 180), (148, 156, 166)),
    "olive_studio": ((132, 144, 126), (114, 126, 108)),
    "sand_backdrop": ((188, 174, 152), (168, 154, 132)),
    "dark_graphite": ((72, 78, 86), (58, 64, 72)),
}
BG_PATTERNS = ("plaster", "fabric", "grid")
BG_ROUGHNESS = (0.65, 0.95)
FLOOR_RGB = (0.18, 0.45)

BASKET_COLORS = {
    "charcoal": (0.14, 0.15, 0.17),
    "forest_green": (0.14, 0.28, 0.19),
    "navy_blue": (0.12, 0.20, 0.38),
    "slate_teal": (0.15, 0.30, 0.33),
    "warm_taupe": (0.38, 0.33, 0.27),
}
BASKET_CHOICES = ("native",) + tuple(BASKET_COLORS)
BASKET_ROUGHNESS = (0.35, 0.75)

LIGHT_TINTS = {
    "crisp_daylight": (0.95, 0.98, 1.00),
    "neutral_5500k": (1.00, 0.99, 0.97),
    "soft_amber": (1.00, 0.94, 0.84),
}
LIGHT_GLOBAL = (0.66, 1.40)
LIGHT_JITTER = (0.85, 1.15)
LIGHT_RGB_JITTER = (0.95, 1.05)

# InSpatio sampling_config (placement-and-sample-index.json)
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


class DRError(RuntimeError):
    """A whitelisted DR item could not be applied exactly. Never swallow."""


def canonical_hash(val):
    return hashlib.sha256(json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _rng(seed, slot, stream):
    return random.Random(int(canonical_hash(["ras-dr-v3", int(seed), str(slot), stream])[:16], 16))


def _u(rng, lo_hi, nd=4):
    return round(rng.uniform(*lo_hi), nd)


# ---------------------------------------------------------------------------
# A/B: appearance, lighting, physics, table height sampling
# ---------------------------------------------------------------------------
def sample_dr_plan(seed, slot, skus, table_native=None, background_native=None):
    """Sample visual/lighting/physics/table-height DR. None -> Bernoulli(0.25) native."""
    skus = [int(s) for s in skus]
    kind = V3.basket_kind_for(len(skus))
    for s in skus:
        V3.check_sku(s, kind)
    rng = _rng(seed, slot, "appearance")
    if table_native is None:
        table_native = rng.random() < NATIVE_PROBABILITY
    else:
        rng.random()
    if background_native is None:
        background_native = rng.random() < NATIVE_PROBABILITY
    else:
        rng.random()

    if table_native:
        table = {"enabled": True, "native": True, "palette": "native", "pattern": "native",
                 "roughness": "native", "tex_seed": None, "target": TABLE_MESH}
        rng.choice(list(TABLE_COLORS)); rng.choice(TABLE_PATTERNS); rng.uniform(0, 1); rng.getrandbits(32)
    else:
        table = {"enabled": True, "native": False, "palette": rng.choice(list(TABLE_COLORS)),
                 "pattern": rng.choice(TABLE_PATTERNS), "roughness": _u(rng, TABLE_ROUGHNESS, 3),
                 "tex_seed": rng.getrandbits(32), "target": TABLE_MESH}

    if background_native:
        bg = {"enabled": True, "native": True, "palette": "native", "pattern": "native",
              "roughness": "native", "tex_seed": None, "targets": list(SCREENS)}
        floor = {"enabled": True, "native": True, "rgb": "native", "target": FLOOR_PRIM}
        rng.choice(list(BG_COLORS)); rng.choice(BG_PATTERNS); rng.uniform(0, 1); rng.getrandbits(32)
        [rng.uniform(0, 1) for _ in range(3)]
    else:
        bg = {"enabled": True, "native": False, "palette": rng.choice(list(BG_COLORS)),
              "pattern": rng.choice(BG_PATTERNS), "roughness": _u(rng, BG_ROUGHNESS, 3),
              "tex_seed": rng.getrandbits(32), "targets": list(SCREENS)}
        floor = {"enabled": True, "native": False, "rgb": [_u(rng, FLOOR_RGB, 3) for _ in range(3)],
                 "target": FLOOR_PRIM}

    basket_name = rng.choice(BASKET_CHOICES)
    basket_rough = _u(rng, BASKET_ROUGHNESS, 3)
    if basket_name == "native":
        basket = {"enabled": True, "native": True, "name": "native", "color": "native", "roughness": "native",
                  "target": BASKET_PRIM}
    else:
        basket = {"enabled": True, "native": False, "name": basket_name, "color": list(BASKET_COLORS[basket_name]),
                  "roughness": basket_rough, "target": BASKET_PRIM}

    tint_name = rng.choice(list(LIGHT_TINTS))
    tint = LIGHT_TINTS[tint_name]
    gscale = _u(rng, LIGHT_GLOBAL, 3)
    lights = {}
    for path, base_int in LIGHTS:
        jit = rng.uniform(*LIGHT_JITTER)
        lights[path] = {
            "base_intensity": base_int,
            "jitter": round(jit, 4),
            "intensity": round(base_int * gscale * jit, 3),
            "color": [round(max(0.05, min(1.0, c * rng.uniform(*LIGHT_RGB_JITTER))), 4) for c in tint],
        }

    prng = _rng(seed, slot, "physics")
    mass_scales = {str(s): round(prng.uniform(*V3.mass_scale_range(s)), 4) for s in skus}
    mu_s = round(prng.uniform(*V3.STATIC_FRICTION_RANGE), 3)
    mu_d = round(prng.uniform(V3.DYNAMIC_FRICTION_RANGE[0], min(V3.DYNAMIC_FRICTION_RANGE[1], mu_s)), 3)

    trng = _rng(seed, slot, "table_height")
    table_dz = round(trng.uniform(-0.010, 0.010), 5)

    plan = {
        "schema": SCHEMA,
        "slot": slot,
        "seed": int(seed),
        "skus": skus,
        "basket_kind": kind,
        "calib_dr": "off",
        "table_surface": table,
        "background_surface": bg,
        "floor_color": floor,
        "basket_appearance": basket,
        "lighting": {"enabled": True, "tint_name": tint_name, "global_scale": gscale, "lights": lights},
        "physics_dr": {
            "enabled": True,
            "mass_scales": mass_scales,
            "mass_scale_ranges": {str(s): list(V3.mass_scale_range(s)) for s in skus},
            "friction": {"static": mu_s, "dynamic": mu_d,
                         "static_range": list(V3.STATIC_FRICTION_RANGE),
                         "dynamic_range": list(V3.DYNAMIC_FRICTION_RANGE)},
        },
        "placement_dr": {"enabled": True, "table_height_delta_m": table_dz,
                         "table_height_prims": list(TABLE_PRIMS),
                         "sampling_config": SAMPLING},
        "head_camera_dr": {"enabled": False, "prim": HEAD_CAMERA,
                           "reason": "translating cam_high clips into the D435 housing"},
        "cluttered_table": {"enabled": False},
        "gripper_appearance_dr": {"enabled": False},
    }
    return plan


# ---------------------------------------------------------------------------
# Procedural textures
# ---------------------------------------------------------------------------
def make_procedural_texture(out_path: Path, base, accent, pattern, seed: int, size: int = 512):
    rng = np.random.default_rng(seed)
    base = np.array(base, dtype=np.float32)
    accent = np.array(accent, dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if pattern == "wood":
        freq = rng.uniform(0.05, 0.12)
        wave = 0.5 + 0.5 * np.sin(yy * freq + 4.0 * np.sin(xx * 0.02 + rng.uniform(0, 6.28)))
        fine = rng.normal(0, 0.08, (size, size)).astype(np.float32)
        t = np.clip(wave * 0.75 + fine, 0.0, 1.0)[..., None]
        img_arr = base * (1.0 - t) + accent * t
    elif pattern == "terrazzo":
        img_arr = np.broadcast_to(base, (size, size, 3)).copy()
        img_arr += rng.normal(0, 6.0, (size, size, 1)).astype(np.float32)
        for _ in range(180):
            cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
            r = int(rng.integers(3, 11))
            col = accent if rng.random() < 0.7 else np.clip(base * rng.uniform(0.7, 1.25), 20, 245)
            img_arr[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2] = col
    elif pattern == "grid":
        img_arr = np.broadcast_to(base, (size, size, 3)).copy()
        step = int(rng.choice([32, 48, 64]))
        img_arr[((xx % step) < 2) | ((yy % step) < 2)] = accent
        img_arr += rng.normal(0, 4.0, (size, size, 3)).astype(np.float32)
    elif pattern == "fabric":
        weave = 0.5 + 0.25 * np.sin(xx * 0.9) + 0.25 * np.sin(yy * 0.9)
        t = np.clip(weave * 0.5 + rng.normal(0, 0.12, (size, size)).astype(np.float32), 0.0, 1.0)[..., None]
        img_arr = base * (1.0 - t) + accent * t
    elif pattern == "plaster":
        low = rng.normal(0.5, 0.25, (size // 16, size // 16)).astype(np.float32)
        low_img = Image.fromarray(np.clip(low * 255, 0, 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
        t = (np.asarray(low_img, dtype=np.float32) / 255.0)[..., None]
        img_arr = base * (1.0 - t) + accent * t + rng.normal(0, 3.0, (size, size, 3)).astype(np.float32)
    else:
        raise DRError(f"Unknown texture pattern {pattern}")
    img = Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8), mode="RGB")
    if pattern in ("wood", "plaster"):
        img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise DRError(f"Texture not written: {out_path}")
    return str(out_path)


# ---------------------------------------------------------------------------
# USD application (strict)
# ---------------------------------------------------------------------------
def _require_prim(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid() or not prim.IsActive():
        raise DRError(f"DR target prim missing or inactive: {path}")
    return prim


def _bound_material(prim):
    from pxr import UsdShade
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return str(mat.GetPath()) if mat else ""


def _gprims(stage, root_path):
    from pxr import Usd, UsdGeom
    root = _require_prim(stage, root_path)
    out = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Gprim)]
    if not out:
        raise DRError(f"No renderable gprims under {root_path}")
    return out


def _project_planar_uv(stage, root_path):
    from pxr import Usd, UsdGeom, Sdf, Gf
    n = 0
    for prim in Usd.PrimRange(_require_prim(stage, root_path)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        if len(pts) < 3:
            continue
        axes = np.argsort(np.ptp(pts, axis=0))[-2:]
        extent = np.maximum(np.ptp(pts[:, axes], axis=0), 1e-8)
        uv = (pts[:, axes] - pts[:, axes].min(0)) / extent
        pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("dr_uv", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.GetAttr().Set([Gf.Vec2f(float(u), float(v)) for u, v in uv])
        n += 1
    if n == 0:
        raise DRError(f"No mesh to project UVs on under {root_path}")


def _define_textured(stage, label, tex_path, roughness):
    from pxr import UsdShade, Sdf
    mat = UsdShade.Material.Define(stage, f"{DR_ROOT}/Materials/{label}")
    shader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    uv = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("dr_uv")
    tex = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _define_solid(stage, label, rgb, roughness):
    from pxr import UsdShade, Sdf, Gf
    mat = UsdShade.Material.Define(stage, f"{DR_ROOT}/Materials/{label}")
    shader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind(stage, mat, roots, uv=False):
    from pxr import UsdShade
    for root in roots:
        prim = _require_prim(stage, root)
        if uv:
            _project_planar_uv(stage, root)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


def _snapshot_bindings(stage, roots):
    return {str(p.GetPath()): _bound_material(p) for r in roots for p in _gprims(stage, r)}


def apply_table_height_dr(stage, dz_m: float):
    """Shift both tables by dz along world Z via the translation row of their Matrix4d.

    The xformOp:transform matrices are Z-flipped, so only row 3 (translation) Z is
    edited. AddTranslateOp is forbidden; a missing transform op raises.
    """
    from pxr import Gf, UsdGeom
    if abs(float(dz_m)) > 0.0100001:
        raise DRError(f"table_height_delta_m {dz_m} outside [-0.010, 0.010]")
    record = {}
    for prim_path in TABLE_PRIMS:
        prim = _require_prim(stage, prim_path)
        xf = UsdGeom.Xformable(prim)
        ops = xf.GetOrderedXformOps()
        if [op.GetOpName() for op in ops] != ["xformOp:transform"]:
            raise DRError(f"{prim_path}: expected a single xformOp:transform, got {[op.GetOpName() for op in ops]}")
        op = ops[0]
        before = Gf.Matrix4d(op.Get())
        after = Gf.Matrix4d(before)
        after.SetRow(3, Gf.Vec4d(before[3][0], before[3][1], before[3][2] + float(dz_m), before[3][3]))
        op.Set(after)
        got = Gf.Matrix4d(op.Get())
        if abs(got[3][2] - before[3][2] - float(dz_m)) > 1e-9 or any(
                abs(got[r][c] - before[r][c]) > 1e-12 for r in range(4) for c in range(4) if (r, c) != (3, 2)):
            raise DRError(f"{prim_path}: table height readback mismatch")
        record[prim_path] = {"translation_z_before_m": float(before[3][2]), "translation_z_after_m": float(got[3][2]),
                             "matrix_row2_z": float(before[2][2])}
    return record


def apply_dr_to_stage(stage, case_dir: Path, dr_plan: dict):
    """Apply A (materials, lights, friction). Raises DRError on any mismatch."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    case_dir = Path(case_dir)
    UsdGeom.Xform.Define(stage, DR_ROOT)
    UsdGeom.Xform.Define(stage, f"{DR_ROOT}/Materials")
    tex_dir = case_dir / "dr_textures"
    verify = {}

    # Table
    ts = dr_plan["table_surface"]
    native_table = _snapshot_bindings(stage, [TABLE_MESH])
    if ts["native"]:
        ts["native_binding"] = native_table
    else:
        base, accent = TABLE_COLORS[ts["palette"]]
        ts["texture_path"] = make_procedural_texture(tex_dir / "table.png", base, accent, ts["pattern"], ts["tex_seed"])
        ts["texture_sha256"] = hashlib.sha256(Path(ts["texture_path"]).read_bytes()).hexdigest()
        mat = _define_textured(stage, "TableMat", ts["texture_path"], ts["roughness"])
        _bind(stage, mat, [TABLE_MESH], uv=True)
        ts["replaced_binding"] = native_table
    verify["table"] = _snapshot_bindings(stage, [TABLE_MESH])
    expect = native_table if ts["native"] else {k: f"{DR_ROOT}/Materials/TableMat" for k in native_table}
    if verify["table"] != expect:
        raise DRError(f"Table binding mismatch {verify['table']} != {expect}")

    # Background screens + floor
    bg = dr_plan["background_surface"]
    fl = dr_plan["floor_color"]
    native_bg = _snapshot_bindings(stage, SCREENS)
    native_floor = _snapshot_bindings(stage, [FLOOR_PRIM])
    if bg["native"]:
        bg["native_binding"] = native_bg
        fl["native_binding"] = native_floor
    else:
        base, accent = BG_COLORS[bg["palette"]]
        bg["texture_path"] = make_procedural_texture(tex_dir / "background.png", base, accent, bg["pattern"], bg["tex_seed"])
        bg["texture_sha256"] = hashlib.sha256(Path(bg["texture_path"]).read_bytes()).hexdigest()
        _bind(stage, _define_textured(stage, "BgMat", bg["texture_path"], bg["roughness"]), SCREENS, uv=True)
        _bind(stage, _define_solid(stage, "FloorMat", fl["rgb"], 0.85), [FLOOR_PRIM])
    verify["background"] = _snapshot_bindings(stage, SCREENS)
    verify["floor"] = _snapshot_bindings(stage, [FLOOR_PRIM])
    exp_bg = native_bg if bg["native"] else {k: f"{DR_ROOT}/Materials/BgMat" for k in native_bg}
    exp_fl = native_floor if fl["native"] else {k: f"{DR_ROOT}/Materials/FloorMat" for k in native_floor}
    if verify["background"] != exp_bg or verify["floor"] != exp_fl:
        raise DRError(f"Background/floor binding mismatch {verify['background']} {verify['floor']}")

    # Basket
    ba = dr_plan["basket_appearance"]
    native_basket = _snapshot_bindings(stage, [BASKET_PRIM])
    if not ba["native"]:
        _bind(stage, _define_solid(stage, "BasketMat", ba["color"], ba["roughness"]), [BASKET_PRIM])
    verify["basket"] = _snapshot_bindings(stage, [BASKET_PRIM])
    exp_ba = native_basket if ba["native"] else {k: f"{DR_ROOT}/Materials/BasketMat" for k in native_basket}
    if verify["basket"] != exp_ba:
        raise DRError(f"Basket binding mismatch {verify['basket']}")

    # Lights
    verify["lights"] = {}
    for path, cfg in dr_plan["lighting"]["lights"].items():
        prim = _require_prim(stage, path)
        ia, ca = prim.GetAttribute("inputs:intensity"), prim.GetAttribute("inputs:color")
        if not ia or not ca or ia.Get() is None or ca.Get() is None:
            raise DRError(f"Light {path} lacks inputs:intensity/inputs:color")
        ia.Set(float(cfg["intensity"]))
        ca.Set(Gf.Vec3f(*map(float, cfg["color"])))
        gi, gc = float(ia.Get()), list(ca.Get())
        if abs(gi - cfg["intensity"]) > 1e-3 or max(abs(a - b) for a, b in zip(gc, cfg["color"])) > 1e-5:
            raise DRError(f"Light {path} readback mismatch")
        verify["lights"][path] = {"intensity": gi, "color": [round(c, 5) for c in gc]}
    if set(verify["lights"]) != {p for p, _ in LIGHTS}:
        raise DRError("Not all 4 lights randomized")

    # Bottle friction (physics material bound with purpose 'physics' on every collider)
    fric = dr_plan["physics_dr"]["friction"]
    pmat_prim = stage.DefinePrim(f"{DR_ROOT}/BottlePhysicsMaterial", "Material")
    pm = UsdPhysics.MaterialAPI.Apply(pmat_prim)
    pm.CreateStaticFrictionAttr().Set(float(fric["static"]))
    pm.CreateDynamicFrictionAttr().Set(float(fric["dynamic"]))
    pm.CreateRestitutionAttr().Set(0.02)
    verify["friction_bindings"] = {}
    for sku in dr_plan["skus"]:
        root = _require_prim(stage, f"/World/Objects/Bottle_{sku}")
        cols = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not cols:
            raise DRError(f"Bottle_{sku} has no collision prims for friction DR")
        for c in cols:
            UsdShade.MaterialBindingAPI.Apply(c).Bind(UsdShade.Material(pmat_prim),
                                                      bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                                                      materialPurpose="physics")
            got, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
            if not got or str(got.GetPath()) != str(pmat_prim.GetPath()):
                raise DRError(f"Friction binding failed on {c.GetPath()}")
        verify["friction_bindings"][str(root.GetPath())] = {"material": str(pmat_prim.GetPath()), "colliders": len(cols)}
    if abs(pm.GetStaticFrictionAttr().Get() - fric["static"]) > 1e-6:
        raise DRError("Static friction readback mismatch")

    # Head camera must remain untouched (calib_dr == off)
    cam = _require_prim(stage, HEAD_CAMERA)
    if any(op.GetOpName().startswith("xformOp:translate:drCam") or "drCam" in op.GetOpName()
           for op in UsdGeom.Xformable(cam).GetOrderedXformOps()):
        raise DRError("head camera carries DR ops while head_camera_dr is disabled")
    dr_plan["verified"] = verify
    return dr_plan


def write_dr_applied(case_dir: Path, dr_plan: dict):
    body = {k: v for k, v in dr_plan.items() if k != "sha256"}
    if body.get("calib_dr") != "off" or body["head_camera_dr"]["enabled"] or body["cluttered_table"]["enabled"] \
            or body["gripper_appearance_dr"]["enabled"]:
        raise DRError("calib_dr red line violated")
    body["sha256"] = canonical_hash({k: v for k, v in body.items() if k != "sha256"})
    path = Path(case_dir) / "dr_applied.json"
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (Path(case_dir) / "dr_applied.json.sha256").write_text(f"{file_sha}  dr_applied.json\n", encoding="utf-8")
    return body["sha256"], file_sha


def verify_dr_applied(case_dir: Path):
    path = Path(case_dir) / "dr_applied.json"
    data = json.loads(path.read_bytes())
    want = (Path(case_dir) / "dr_applied.json.sha256").read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise DRError("dr_applied.json file sha256 mismatch")
    if canonical_hash({k: v for k, v in data.items() if k != "sha256"}) != data["sha256"]:
        raise DRError("dr_applied.json canonical sha256 mismatch")
    if data.get("calib_dr") != "off" or data["head_camera_dr"]["enabled"]:
        raise DRError("calib_dr must be off")
    return data


# ---------------------------------------------------------------------------
# C: head camera model, visibility, placement sampler
# ---------------------------------------------------------------------------
def head_camera_model(stage, path=HEAD_CAMERA, res=HEAD_RES):
    from pxr import UsdGeom
    prim = _require_prim(stage, path)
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
    from scipy.spatial import ConvexHull
    pts = uv + margin
    hull = pts[ConvexHull(pts).vertices]
    img = Image.new("1", canvas, 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in hull], fill=1)
    return np.asarray(img, dtype=bool)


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
    """Stratified InSpatio placement with all hard filters (cylinder model).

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
