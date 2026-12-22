"""Visual appearance Domain Randomization adapted for dual-arm Piper pick-and-place.

Implements the appearance randomization contract on scene.usdc:
- Catalog: domain_assets/catalog.json with strict seen/unseen split separation
  (no path or SHA-256 overlap) and exclusion of category '001_bottle' from clutter distractors.
- Table & Background textures: clean_background_rate=0.02, planar dr_uv.
- Clutter: clutter_count=10, clean_background_rate=0.02, max_trials=50,
  position_trials=100, clutter_clearance_m=0.005, task_clearance_m=0.07,
  excluding /World/Colliders/RealAlignedTable and protecting task bottles,
  basket, horizontal entry corridors, robot bases, and tabletop fixtures.
- Table height: [-0.03, 0.0] m applied via row-3 Z of the single Z-flipped
  xformOp:transform Matrix4d on RegisteredTable & RealAlignedTable.
- Lighting: DomeLight 700 + DistantLight 1500 + 2x SphereLight 3000,
  random initial_rgb, dynamic_light_rate=0.02 at 60 Hz simulation clock.
- Geometric/camera calibration DR is handled separately by saep_dr.py & calib_dr16_r6.py.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np

SCHEMA = 'piper-domain-randomization/1'
UPSTREAM = '13c3c47ff4312dd62484bcd51be034af55c062d1'
ROOT = '/World/DomainRandomization'
_BUNDLE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = Path(os.environ.get('RP_PKG_DIR', str(_BUNDLE_ROOT / 'packages/rp121-calib1204/fast/package'))) / 'domain_assets/catalog.json'

TABLE_MESH = '/World/ReplayScene/RegisteredTable'
TABLE_COLLIDER = '/World/Colliders/RealAlignedTable'
TABLE_PRIMS = (TABLE_MESH, TABLE_COLLIDER)
SCREENS = (
    '/World/Visual/Rear_gray_screen',
    '/World/Visual/Side_gray_screen',
    '/World/Visual/Side_gray_screen_001',
)
HEAD_CAMERA = '/World/Visual/cam_high/cam_high'
BASKET_PRIM = '/World/Objects/basket'

# Exact intact-v1 nuisance parameters adapted to bottle_in_basket on r6.
R6_INTACT_PROFILE = {
    'schema': SCHEMA,
    'profile': 'custom-v1',
    'base_profile': 'intact-v1',
    'background_texture': True,
    'table_texture': True,
    'clean_background_rate': 0.02,
    'clutter': True,
    'clutter_count': 10,
    'clutter_max_trials': 50,
    'clutter_position_trials': 100,
    'clutter_clearance_m': 0.005,
    'task_clearance_m': 0.07,
    'table_height_delta_m': [-0.03, 0.0],
    'light_color': True,
    'dynamic_light_rate': 0.02,
    'dynamic_light_hz': 60.0,
    'camera_translation_m': [0.0, 0.0],
    'camera_rotation_deg': [0.0, 0.0],
    'camera_focal_scale': [1.0, 1.0],
    'object_yaw_deg': [0.0, 0.0],
    'object_mass_scale': [1.0, 1.0],
    'object_friction': [0.95, 1.32],
    'object_dynamic_friction': [0.85, 1.20],
}


class DRError(RuntimeError):
    """Hard DR error: never swallow or silently degrade."""


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


LIGHTS_ON_CORNER_POSITIONS = (
    [-0.87598995, 0.08319721, 0.7542915],
    [0.78590861, 0.08319721, 0.7542915],
)
LIGHTS_OFF_TABLE_LINEAR = 0.5309439515062616


def _extract_slot_index(case_id: str, seed: int) -> int:
    parts = str(case_id).split('-')
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return int(seed)


def _sample_1204_appearance(slot_idx: int, seed: int, case_id: str, schedule: str = 'mixed_1204') -> dict:
    """Deterministic 50/50/400 (mixed_1204) or 125/125/250 (mixed_1204_50) appearance bucketing."""
    mod = {'clean_1204': 2, 'mixed_1204_50': 4}.get(schedule, 10)
    bucket = int(slot_idx) % mod
    r_jit = random.Random(seed_for(seed, case_id, 'appearance_1204_jitter'))
    if bucket == 0:
        # Lights-on 12-04: RaytracedLighting with ambient~1150 (+10%) & two rear-corner SphereLights 280k (+10%)
        temp = round(r_jit.uniform(-0.03, 0.03), 4)
        return {
            'enabled': False,
            'dynamic': False,
            'seed': seed_for(seed, case_id, 'lighting_frames'),
            'hz': 60.0,
            'initial_rgb': [],
            'appearance_mode': 'lights_on_1204',
            'slot_bucket': bucket,
            'ambient_intensity': round(1150.0 * r_jit.uniform(0.90, 1.10), 2),
            'corner_intensity': round(280000.0 * r_jit.uniform(0.90, 1.10), 1),
            'corner_radius': 0.06,
            'light_color_tint': [round(1.0 + temp, 4), 1.0, round(1.0 - temp, 4)],
            'table_linear_rgb': [round(c * r_jit.uniform(0.97, 1.03), 4) for c in (0.65, 0.60, 0.63)],
            'wall_linear_rgb': [0.20, 0.22, 0.20],
            'bottle_blue_excess': {'mix_r': 0.01, 'mix_g': 0.32, 'blue_scale': 0.70, 'specular': 0.02},
        }
    if bucket == 1:
        # Lights-off 12-04: neutral-candidate-04 (exposure~0 EV, LunaCaptureFill -3 EV, gray table~0.53094)
        temp = round(r_jit.uniform(-0.03, 0.03), 4)
        b_scale = round(r_jit.uniform(0.90, 1.10), 4)
        t_val = round(LIGHTS_OFF_TABLE_LINEAR * r_jit.uniform(0.97, 1.03), 5)
        return {
            'enabled': False,
            'dynamic': False,
            'seed': seed_for(seed, case_id, 'lighting_frames'),
            'hz': 60.0,
            'initial_rgb': [],
            'appearance_mode': 'lights_off_1204',
            'slot_bucket': bucket,
            'brightness_scale': b_scale,
            'light_exposure_ev': round(math.log2(b_scale), 5),
            'luna_fill_delta_ev': -3.0,
            'light_color_tint': [round(1.0 + temp, 4), 1.0, round(1.0 - temp, 4)],
            'table_linear_rgb': [t_val, t_val, t_val],
        }
    return None


def seed_for(seed, case_id, component):
    return int(canonical_hash([SCHEMA, int(seed), str(case_id), component])[:16], 16)


def asset_split(split):
    if split not in ('train', 'validation', 'evaluation'):
        raise ValueError(f'Unknown split: {split}')
    return 'unseen' if split == 'evaluation' else 'seen'


def asset_record(row):
    result = deepcopy(row)
    actual = digest(row['path'])
    if row.get('sha256') and row['sha256'] != actual:
        raise DRError('Domain asset hash mismatch: ' + row['path'])
    result['sha256'] = actual
    for dep in result.get('dependencies', []):
        dep_path = Path(dep['path'])
        dep['path'] = str((Path(row['path']).parent / dep_path).resolve() if not dep_path.is_absolute() else dep_path)
        if digest(dep['path']) != dep['sha256']:
            raise DRError('Domain asset dependency hash mismatch: ' + dep['path'])
    return result


def load_r6_catalog(path=DEFAULT_CATALOG, split='seen', *, require_assets=True):
    if split not in ('seen', 'unseen'):
        raise ValueError(f'Unknown domain asset split: {split}')
    path = Path(path).resolve()
    if not require_assets:
        return {
            'schema': 'piper-domain-assets/1',
            'textures': {'seen': [], 'unseen': []},
            'clutter': [],
            'excluded_clutter_ids': [],
            'catalog_path': str(path),
            'catalog_sha256': digest(path) if path.is_file() else None,
        }
    if not path.is_file():
        raise DRError(
            f'Optional domain asset catalog missing: {path}. '
            'Populate $RP_PKG_DIR/domain_assets/{textures,clutter} or run with --visual-dr off / --visual-dr clean_1204.'
        )
    cat = json.loads(path.read_text(encoding='utf-8'))
    if cat.get('schema') != 'piper-domain-assets/1':
        raise DRError('Unknown domain asset catalog schema')
    pools = cat.get('textures', {})
    paths = {}
    hashes = {}
    for label in ('seen', 'unseen'):
        rows = pools.get(label, [])
        paths[label] = set()
        hashes[label] = set()
        for row in rows:
            p = Path(row['path'])
            row['path'] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
            paths[label].add(row['path'])
            declared = row.get('sha256')
            if not declared:
                raise DRError('Domain texture missing SHA256: ' + row['path'])
            try:
                actual = digest(row['path'])
            except FileNotFoundError as exc:
                raise DRError(
                    f"Optional domain texture missing: {row['path']}. "
                    'Populate $RP_PKG_DIR/domain_assets/{textures,clutter} or run with --visual-dr off / --visual-dr clean_1204.'
                ) from exc
            if actual != declared:
                raise DRError('Domain texture hash mismatch: ' + row['path'])
            hashes[label].add(actual)
        if len(paths[label]) != len(rows):
            raise DRError('Duplicate texture paths in catalog')
    if paths['seen'] & paths['unseen']:
        raise DRError('Seen/unseen texture paths overlap')
    if hashes['seen'] & hashes['unseen']:
        raise DRError('Seen/unseen texture content overlaps')
    if not pools.get(split):
        raise DRError(f'Requested texture split {split} is empty')

    # Exclude 001_bottle distractors so clutter never aliases task bottles.
    filtered_clutter = []
    excluded_clutter = []
    ids = set()
    for row in cat.get('clutter', []):
        if row['id'] in ids:
            raise DRError('Duplicate clutter identity: ' + row['id'])
        ids.add(row['id'])
        if row.get('category') == '001_bottle' or 'bottle' in str(row.get('category', '')).lower():
            excluded_clutter.append(row['id'])
            continue
        p = Path(row['path'])
        row['path'] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
        if Path(row['path']).suffix.lower() not in ('.usd', '.usda', '.usdc'):
            raise DRError('Clutter must be prepared USD: ' + row['path'])
        bounds = row.get('bounds_m')
        if not isinstance(bounds, list) or len(bounds) != 2 or any(len(x) != 3 for x in bounds):
            raise DRError('Clutter bounds must be [min_xyz, max_xyz]')
        if any(not math.isfinite(x) for b in bounds for x in b) or any(a >= b for a, b in zip(*bounds)):
            raise DRError('Invalid clutter bounds')
        if row.get('physics') != 'dynamic-convex':
            raise DRError('Clutter must use dynamic-convex bodies')
        filtered_clutter.append(row)
    if not filtered_clutter:
        raise DRError('Filtered clutter catalog is empty')
    cat['clutter'] = filtered_clutter
    cat['excluded_clutter_ids'] = excluded_clutter
    cat['catalog_path'] = str(path)
    cat['catalog_sha256'] = digest(path)
    return cat


def sample_r6_domain(seed, case_id, split, catalog, config=None):
    cfg = deepcopy(R6_INTACT_PROFILE if config is None else config)
    if split not in ('seen', 'unseen'):
        raise ValueError(f'Unknown asset split: {split}')
    if cfg['camera_translation_m'] != [0.0, 0.0] or cfg['camera_rotation_deg'] != [0.0, 0.0] or cfg['camera_focal_scale'] != [1.0, 1.0]:
        raise DRError('Calibration DR must be strictly OFF')

    def rng(name):
        return random.Random(seed_for(seed, case_id, name))

    anchor_spec = None
    if cfg.get('appearance_schedule') in ('mixed_1204', 'mixed_1204_50', 'clean_1204'):
        slot = cfg['appearance_slot'] if 'appearance_slot' in cfg else _extract_slot_index(case_id, seed)
        anchor_spec = _sample_1204_appearance(slot, seed, case_id, schedule=cfg['appearance_schedule'])

    textures = {}
    if anchor_spec is not None:
        textures = {'background': None, 'table': None}
        count = 0
    else:
        for target in ('background', 'table'):
            r = rng(target + '_texture')
            textures[target] = (
                asset_record(r.choice(catalog['textures'][split]))
                if cfg[target + '_texture'] and r.random() >= cfg['clean_background_rate']
                else None
            )

        r = rng('clutter')
        count = cfg['clutter_count'] if cfg['clutter'] and r.random() >= cfg['clean_background_rate'] else 0
    candidates, checked_assets = [], {}
    if count:
        groups = {}
        for asset in catalog['clutter']:
            groups.setdefault(asset['category'], []).append(asset)
        if not groups:
            raise DRError(
                'Optional domain clutter assets are empty. '
                'Populate $RP_PKG_DIR/domain_assets/clutter or run with --visual-dr off / --visual-dr clean_1204.'
            )
        for _ in range(cfg['clutter_max_trials']):
            source = r.choice(groups[r.choice(sorted(groups))])
            if source['id'] not in checked_assets:
                try:
                    checked_assets[source['id']] = asset_record(source)
                except FileNotFoundError as exc:
                    raise DRError(
                        f"Optional domain clutter asset missing: {source['path']}. "
                        'Populate $RP_PKG_DIR/domain_assets/{textures,clutter} or run with --visual-dr off / --visual-dr clean_1204.'
                    ) from exc
            a = checked_assets[source['id']]
            candidates.append({
                **a,
                'unit_xy': [r.random(), r.random()],
                'position_seed': r.getrandbits(64),
                'yaw_deg': r.uniform(-180.0, 180.0),
            })

    r_light = rng('lighting')
    obj_friction = None
    if cfg.get('object_friction') is not None:
        r_fric = rng('object_friction')
        mu_s = round(r_fric.uniform(*cfg['object_friction']), 3)
        dyn_lo, dyn_hi = cfg.get('object_dynamic_friction', [0.85, 1.20])
        mu_d = round(r_fric.uniform(dyn_lo, min(dyn_hi, mu_s)), 3)
        obj_friction = {'static': mu_s, 'dynamic': mu_d, 'restitution': 0.02}

    plan = {
        'schema': cfg['schema'],
        'profile': cfg['profile'],
        'config': cfg,
        'config_sha256': canonical_hash(cfg),
        'case_id': case_id,
        'seed': int(seed),
        'split': split,
        'catalog_sha256': catalog.get('catalog_sha256'),
        'asset_pool': catalog.get('pool', 'declared catalog'),
        'excluded_clutter_ids': catalog.get('excluded_clutter_ids', []),
        'alignment': {
            'reference': 'RoboRAS appearance randomization adapted to bottle_in_basket',
            'robotwin_commit': UPSTREAM,
            'level': 'intact-v1 nuisance distributions + custom-v1 bottle friction + r6 Z-flipped table + bottle-corridor clutter protection',
            'exact_dataset_equivalence': False,
        },
        'textures': textures,
        'clutter_requested': count,
        'clutter_candidates': candidates,
        'objects': {},
        'object_friction': obj_friction,
        'camera': {'translation_m': [0.0, 0.0, 0.0], 'rotation_deg': [0.0, 0.0, 0.0], 'focal_scale': 1.0},
        'table_height_delta_m': rng('table').uniform(*cfg['table_height_delta_m']),
        'lighting': anchor_spec if anchor_spec is not None else {
            'enabled': cfg['light_color'],
            'dynamic': bool(cfg['light_color'] and r_light.random() < cfg['dynamic_light_rate']),
            'seed': seed_for(seed, case_id, 'lighting_frames'),
            'hz': cfg['dynamic_light_hz'],
            'initial_rgb': [[r_light.random() for _ in range(3)] for _ in range(3)],
            'appearance_mode': 'dr3d' if cfg['light_color'] else 'native',
        },
        'calib_dr': 'off',
    }
    plan['sha256'] = canonical_hash(plan)
    return plan


def verify_plan(plan):
    if plan.get('schema') != SCHEMA:
        raise DRError('Unknown sampled domain schema')
    if plan.get('calib_dr') != 'off':
        raise DRError('calib_dr must be off')
    expected = plan['sha256']
    if canonical_hash({k: v for k, v in plan.items() if k != 'sha256'}) != expected:
        raise DRError('Sampled domain plan hash mismatch')
    checked = set()
    for row in [*plan['textures'].values(), *plan['clutter_candidates']]:
        if row is not None:
            key = canonical_hash({k: row.get(k) for k in ('path', 'sha256', 'dependencies')})
            if key not in checked:
                asset_record(row)
                checked.add(key)
    return plan


def apply_table_height_dr(stage, dz_m: float):
    """Shift RegisteredTable and RealAlignedTable via row-3 Z of their single Z-flipped Matrix4d."""
    from pxr import Gf, UsdGeom
    if not (-0.0300001 <= float(dz_m) <= 0.0000001):
        raise DRError(f'table_height_delta_m {dz_m} outside intact-v1 [-0.03, 0.0]')
    record = {}
    for prim_path in TABLE_PRIMS:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid() or not prim.IsActive():
            raise DRError(f'Missing table prim: {prim_path}')
        xf = UsdGeom.Xformable(prim)
        ops = xf.GetOrderedXformOps()
        if [op.GetOpName() for op in ops] != ['xformOp:transform']:
            raise DRError(f'{prim_path}: expected single xformOp:transform, got {[op.GetOpName() for op in ops]}')
        op = ops[0]
        before = Gf.Matrix4d(op.Get())
        after = Gf.Matrix4d(before)
        after.SetRow(3, Gf.Vec4d(before[3][0], before[3][1], before[3][2] + float(dz_m), before[3][3]))
        op.Set(after)
        got = Gf.Matrix4d(op.Get())
        if abs(got[3][2] - before[3][2] - float(dz_m)) > 1e-9 or any(
                abs(got[r][c] - before[r][c]) > 1e-12 for r in range(4) for c in range(4) if (r, c) != (3, 2)):
            raise DRError(f'{prim_path}: table height readback mismatch')
        record[prim_path] = {
            'translation_z_before_m': float(before[3][2]),
            'translation_z_after_m': float(got[3][2]),
            'matrix_row2_z': float(before[2][2]),
        }
    return record


class LightSequence:
    """Pure 60 Hz simulation-clock lighting from piper_domain_usd.py."""
    def __init__(self, plan):
        self.plan = plan
        self.frames = []
        self.ambient = [0.5, 0.5, 0.5]

    def at(self, time_s):
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError('Invalid lighting time')
        index = int(math.floor(time_s * self.plan['hz'] + 1e-8)) if self.plan['dynamic'] else 0
        while len(self.frames) <= index:
            n = len(self.frames)
            rng = random.Random(int(canonical_hash([self.plan['seed'], n])[:16], 16))
            colors = (
                self.plan['initial_rgb']
                if n == 0 or not self.plan['dynamic']
                else [[rng.random() for _ in range(3)] for _ in range(3)]
            )
            if n and self.plan['dynamic']:
                self.ambient = [min(1.0, max(0.0, x + rng.uniform(-0.1, 0.1))) for x in self.ambient]
            self.frames.append({
                'tick': n,
                'time_s': n / self.plan['hz'],
                'rgb': colors,
                'ambient_rgb': list(self.ambient),
            })
        return self.frames[index]


def apply_light_values(stage, state):
    from pxr import UsdLux, Gf
    for i in range(3):
        prim = stage.GetPrimAtPath(ROOT + f'/Lights/light{i}')
        if not prim:
            raise DRError('Missing domain lighting prim: ' + ROOT + f'/Lights/light{i}')
        UsdLux.LightAPI(prim).GetColorAttr().Set(Gf.Vec3f(*state['rgb'][i]))
    dome_paths = stage.GetPrimAtPath(ROOT).GetAttribute('rparena:domePaths').Get()
    for path in dome_paths or []:
        UsdLux.LightAPI(stage.GetPrimAtPath(path)).GetColorAttr().Set(Gf.Vec3f(*state['ambient_rgb']))


def _bounds(stage, path):
    from pxr import Usd, UsdGeom
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(
        stage.GetPrimAtPath(path)
    ).ComputeAlignedBox()
    return [list(box.GetMin()), list(box.GetMax())]


def _project_uv(stage, path):
    from pxr import Usd, UsdGeom, Sdf, Gf
    n = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        if len(points) < 3:
            continue
        axes = np.argsort(np.ptp(points, axis=0))[-2:]
        extent = np.maximum(np.ptp(points[:, axes], axis=0), 1e-8)
        uv = (points[:, axes] - points[:, axes].min(0)) / extent
        attr = UsdGeom.PrimvarsAPI(prim).CreatePrimvar('dr_uv', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        attr.GetAttr().Set([Gf.Vec2f(*row) for row in uv])
        n += 1
    if n == 0:
        raise DRError(f'No mesh for UV projection under {path}')


def _textured_material(stage, label, asset):
    from pxr import UsdShade, Sdf
    mat = UsdShade.Material.Define(stage, ROOT + '/Materials/' + label)
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
    uv = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/UV')
    uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('dr_uv')
    tex = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/Texture')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.relpath(asset['path'], Path(stage.GetRootLayer().realPath).parent)))
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def _bind_material(stage, path, material):
    from pxr import UsdShade
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise DRError('Missing material target: ' + path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


def _clutter_collision_exclusions(stage, table_bounds, candidates, clearance):
    from pxr import UsdPhysics
    top = float(table_bounds[1][2])
    height = max((row['bounds_m'][1][2] - row['bounds_m'][0][2] for row in candidates), default=0.0)
    records = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(('/World/Colliders/', '/World/Robots/')):
            continue
        if path == TABLE_COLLIDER or path.startswith(TABLE_COLLIDER + '/'):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetAttribute('physics:collisionEnabled').Get() is False:
            continue
        b = _bounds(stage, path)
        if b[1][2] < top - clearance or b[0][2] > top + 0.001 + height + clearance:
            continue
        records.append({'path': path, 'bounds_m': b})
    return records


def _collision_bounds(stage, path):
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(0.0, ['default', 'render', 'proxy'])
    boxes, records = [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if prim.GetAttribute('physics:collisionEnabled').Get() is False:
            continue
        approx = None
        if prim.IsA(UsdGeom.Mesh):
            approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approx not in ('convexHull', 'convexDecomposition', 'none'):
                raise DRError('Unsupported clutter collider approximation: ' + str(approx))
        box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
        if not np.isfinite([lo, hi]).all():
            raise DRError('Nonfinite collider bounds')
        rest = prim.GetAttribute('physxCollision:restOffset').Get()
        contact = prim.GetAttribute('physxCollision:contactOffset').Get()
        records.append({
            'path': str(prim.GetPath()),
            'approximation': approx,
            'bounds_m': [lo.tolist(), hi.tolist()],
            'rest_offset_m': float(rest or 0.0),
            'contact_offset_m': float(contact if contact is not None else 0.02),
        })
        boxes.append((lo, hi))
    if not boxes:
        raise DRError('No enabled collision shapes: ' + path)
    return [np.min([b[0] for b in boxes], axis=0).tolist(), np.max([b[1] for b in boxes], axis=0).tolist()], records


def _collision_plan(stage, plan, root):
    from pxr import Ar, Sdf, Usd, UsdGeom
    with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
        probe = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(probe, UsdGeom.GetStageMetersPerUnit(stage))
    UsdGeom.SetStageUpAxis(probe, UsdGeom.GetStageUpAxis(stage))
    for path in Sdf.Path(root).GetPrefixes():
        target = UsdGeom.Xform.Define(probe, path)
        source = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        if source:
            target.AddTransformOp().Set(source.GetLocalTransformation(0.0))
            target.SetResetXformStack(source.GetResetXformStack())
    result = deepcopy(plan)
    measured = {}
    for row in result['clutter_candidates']:
        if row['path'] not in measured:
            obj = UsdGeom.Xform.Define(probe, root + '/Probe')
            obj.GetPrim().GetReferences().AddReference(row['path'])
            obj.ClearXformOpOrder()
            try:
                measured[row['path']] = _collision_bounds(probe, str(obj.GetPath()))
            finally:
                probe.RemovePrim(obj.GetPath())
        bounds, records = measured[row['path']]
        row['catalog_bounds_m'] = row['bounds_m']
        row['bounds_m'] = bounds
        row['collision_envelope'] = records
    return result


def place_clutter(plan, table_bounds, protected):
    low, high = table_bounds
    clearance = plan['config']['clutter_clearance_m']
    accepted, rejected = [], []
    for index, row in enumerate(plan['clutter_candidates']):
        if len(accepted) >= plan['clutter_requested']:
            break
        bounds = row['bounds_m']
        radius = max(math.hypot(x, y) for x in (bounds[0][0], bounds[1][0]) for y in (bounds[0][1], bounds[1][1]))
        if row.get('collision_envelope'):
            radius += max(r['contact_offset_m'] for r in row['collision_envelope'])
        rng = random.Random(row.get('position_seed', 0))
        trials = plan['config']['clutter_position_trials'] if 'position_seed' in row else 1
        for trial in range(trials):
            unit_xy = row['unit_xy'] if trial == 0 else [rng.random(), rng.random()]
            x, y = [low[i] + unit_xy[i] * (high[i] - low[i]) for i in range(2)]
            reason = None
            if any(p - radius - clearance < low[i] or p + radius + clearance > high[i] for i, p in enumerate((x, y))):
                reason = 'table-margin'
            for box in protected:
                dx = max(box[0][0] - x, 0.0, x - box[1][0])
                dy = max(box[0][1] - y, 0.0, y - box[1][1])
                if math.hypot(dx, dy) < radius + clearance:
                    reason = 'protected-object'
            if any(math.dist((x, y), a['position_m'][:2]) < radius + a['radius_m'] + 2 * clearance for a in accepted):
                reason = 'other-clutter'
            if reason:
                rejected.append({'candidate_index': index, 'position_trial': trial, 'asset_id': row['id'], 'reason': reason})
            else:
                accepted.append({
                    **row,
                    'candidate_index': index,
                    'position_trial': trial,
                    'radius_m': radius,
                    'position_m': [x, y, high[2] + 0.001 - bounds[0][2]],
                })
                break
    return {
        'requested': plan['clutter_requested'],
        'actual': len(accepted),
        'objects': accepted,
        'rejections': rejected,
        'shortfall': plan['clutter_requested'] - len(accepted),
    }


def apply_r6_domain(stage, plan, *, bottle_prims, entry_corridors, table_height_readback, output_dir=None):
    """Apply textures, friction, clutter, and lighting to an r6 stage after bottles/basket are placed."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Gf, Sdf
    plan = verify_plan(plan)
    UsdGeom.Xform.Define(stage, ROOT)
    changes = {
        'table_height_delta_m': plan['table_height_delta_m'],
        'table_height_readback': table_height_readback,
        'table_bounds_m': _bounds(stage, TABLE_COLLIDER),
    }

    # Ensure cam_high carries no calib DR ops
    cam = stage.GetPrimAtPath(HEAD_CAMERA)
    if not cam or not cam.IsValid():
        raise DRError('Missing head camera: ' + HEAD_CAMERA)
    if any('dr' in op.GetOpName().lower() for op in UsdGeom.Xformable(cam).GetOrderedXformOps()):
        raise DRError('Head camera carries unexpected DR xform ops')

    # Textures (table + background screens)
    for label, paths in (('table', (TABLE_MESH,)), ('background', SCREENS)):
        asset = plan['textures'][label]
        if asset is not None:
            mat = _textured_material(stage, label, asset)
            for p in paths:
                _project_uv(stage, p)
                _bind_material(stage, p, mat)
        changes[label + '_texture'] = asset
    changes['visual_material_targets'] = {
        p: [str(t) for t in stage.GetPrimAtPath(p).GetRelationship('material:binding').GetTargets()]
        for p in (TABLE_MESH, *SCREENS)
    }

    # Record task bottles + basket physics metadata
    changes['objects'] = {}
    for bp in bottle_prims:
        prim = stage.GetPrimAtPath(bp)
        mass = UsdPhysics.MassAPI(prim)
        inertia = mass.GetDiagonalInertiaAttr().Get()
        changes['objects'][bp] = {
            'bounds_m': _bounds(stage, bp),
            'mass_kg': float(mass.GetMassAttr().Get()),
            'diagonal_inertia': list(inertia) if inertia is not None else None,
            'initial_world_row_matrix': [list(r) for r in UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)],
        }

    # Bottle friction DR (custom-v1, materialPurpose='physics', strongerThanDescendants)
    fric = plan.get('object_friction')
    if fric is not None:
        pmat_prim = stage.DefinePrim(ROOT + '/BottlePhysicsMaterial', 'Material')
        pm = UsdPhysics.MaterialAPI.Apply(pmat_prim)
        pm.CreateStaticFrictionAttr().Set(float(fric['static']))
        pm.CreateDynamicFrictionAttr().Set(float(fric['dynamic']))
        pm.CreateRestitutionAttr().Set(float(fric.get('restitution', 0.02)))
        fric_bindings = {}
        for bp in bottle_prims:
            bprim = stage.GetPrimAtPath(bp)
            cols = [p for p in Usd.PrimRange(bprim) if p.HasAPI(UsdPhysics.CollisionAPI)]
            if not cols:
                raise DRError(f'Bottle {bp} has no collision prims for friction DR')
            for c in cols:
                UsdShade.MaterialBindingAPI.Apply(c).Bind(
                    UsdShade.Material(pmat_prim),
                    bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                    materialPurpose='physics',
                )
                got, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial('physics')
                if not got or str(got.GetPath()) != str(pmat_prim.GetPath()):
                    raise DRError(f'Friction binding failed on {c.GetPath()}')
            fric_bindings[bp] = {'material': str(pmat_prim.GetPath()), 'colliders': len(cols)}
        if abs(float(pm.GetStaticFrictionAttr().Get()) - float(fric['static'])) > 1e-6:
            raise DRError('Bottle static friction readback mismatch')
        changes['object_friction'] = dict(fric)
        changes['friction_bindings'] = fric_bindings
    else:
        changes['object_friction'] = None
        changes['friction_bindings'] = {}

    # Protected keep-out boxes for clutter:
    # 1. Task bottles + task_clearance_m (0.07m)
    # 2. Basket + task_clearance_m (0.07m)
    # 3. Horizontal approach corridors (pregrasp + wrist clearance)
    # 4. Robot bases + tabletop fixtures
    pad = plan['config']['task_clearance_m']
    protected = []
    for bp in bottle_prims:
        lo, hi = _collision_bounds(stage, bp)[0]
        protected.append([[lo[i] - pad for i in range(3)], [hi[i] + pad for i in range(3)]])
    blo, bhi = _collision_bounds(stage, BASKET_PRIM)[0]
    protected.append([[blo[i] - pad for i in range(3)], [bhi[i] + pad for i in range(3)]])
    for corr_lo, corr_hi in entry_corridors:
        protected.append([list(corr_lo), list(corr_hi)])
    for side in ('left', 'right'):
        protected.append(_bounds(stage, f'/World/Robots/{side}/base_link'))
    fixtures = _clutter_collision_exclusions(stage, changes['table_bounds_m'], plan['clutter_candidates'],
                                             plan['config']['clutter_clearance_m'])
    protected.extend(row['bounds_m'] for row in fixtures)
    changes['clutter_protected_colliders'] = fixtures
    changes['entry_corridor_boxes'] = [[list(a), list(b)] for a, b in entry_corridors]

    placement_plan = _collision_plan(stage, plan, ROOT) if plan['clutter_candidates'] else plan
    layout = place_clutter(placement_plan, changes['table_bounds_m'], protected)
    for index, row in enumerate(layout['objects']):
        path = ROOT + f'/Clutter/item_{index:02d}'
        obj = UsdGeom.Xform.Define(stage, path)
        obj.GetPrim().GetReferences().AddReference(os.path.relpath(row['path'], Path(stage.GetRootLayer().realPath).parent))
        obj.ClearXformOpOrder()
        obj.AddTranslateOp().Set(Gf.Vec3d(*row['position_m']))
        obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), row['yaw_deg']).GetQuat()
        )
        UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
        row['prim_path'] = path
    changes['clutter'] = layout

    # Lighting (piper_domain_usd exact protocol)
    if plan['lighting']['enabled']:
        domes = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) and not str(prim.GetPath()).startswith(ROOT + '/'):
                light = UsdLux.LightAPI(prim)
                if prim.IsA(UsdLux.DomeLight):
                    domes.append(str(prim.GetPath()))
                    light.GetIntensityAttr().Set(700.0)
                    light.GetColorAttr().Set(Gf.Vec3f(0.5, 0.5, 0.5))
                else:
                    light.GetIntensityAttr().Set(0.0)
        if not domes:
            raise DRError('No DomeLight found in r6 stage for ambient DR')
        stage.GetPrimAtPath(ROOT).CreateAttribute('rparena:domePaths', Sdf.ValueTypeNames.StringArray).Set(domes)
        key = UsdLux.DistantLight.Define(stage, ROOT + '/Lights/light0')
        key.CreateIntensityAttr(1500.0)
        key.CreateAngleAttr(0.53)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(26.565, 0.0, 0.0))
        for i, x in ((1, -1.0), (2, 1.0)):
            light = UsdLux.SphereLight.Define(stage, ROOT + f'/Lights/light{i}')
            light.CreateRadiusAttr(0.1)
            light.CreateIntensityAttr(3000.0)
            light.CreateNormalizeAttr(True)
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 1.06))
        seq = LightSequence(plan['lighting'])
        apply_light_values(stage, seq.at(0.0))
        changes['lighting'] = {
            'mapping': 'RTX intensity calibration adapter (piper_domain_usd)',
            'distant_intensity': 1500.0,
            'point_intensity': 3000.0,
            'dome_intensity': 700.0,
            'dome_paths': domes,
            'point_normalize': True,
            'distant_rotation_x_deg': 26.565,
            'dynamic_hz': plan['lighting']['hz'],
            'dynamic': plan['lighting']['dynamic'],
        }
    elif plan['lighting'].get('appearance_mode') == 'lights_on_1204':
        lp = plan['lighting']
        tint = tuple(float(v) for v in lp['light_color_tint'])
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) and not str(prim.GetPath()).startswith('/World/Lights101Corner'):
                api = UsdLux.LightAPI(prim)
                api.CreateExposureAttr().Set(0.0)
                api.CreateColorAttr().Set(Gf.Vec3f(*tint))
                api.CreateIntensityAttr().Set(float(lp['ambient_intensity']) if str(prim.GetPath()) == '/World/RealAlignedLight' else 0.0)
                UsdLux.ShadowAPI.Apply(prim).CreateShadowEnableAttr().Set(True)
        for index, pos in enumerate(LIGHTS_ON_CORNER_POSITIONS):
            light = UsdLux.SphereLight.Define(stage, f'/World/Lights101Corner{index}')
            light.CreateIntensityAttr().Set(float(lp['corner_intensity']))
            light.CreateExposureAttr().Set(0.0)
            light.CreateNormalizeAttr().Set(False)
            light.CreateRadiusAttr().Set(float(lp.get('corner_radius', 0.06)))
            light.CreateColorAttr().Set(Gf.Vec3f(*tint))
            UsdLux.ShadowAPI.Apply(light.GetPrim()).CreateShadowEnableAttr().Set(True)
            xf = UsdGeom.Xformable(light.GetPrim())
            xf.ClearXformOpOrder()
            op = xf.AddTransformOp(opSuffix='cornerPosition')
            op.Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*pos)))
            xf.SetXformOpOrder([op])
        # Clean tabletop & wall diffuse surfaces (strongerThanDescendants, persisted on stage root)
        t_mat = UsdShade.Material.Define(stage, ROOT + '/AnchorTable/Material')
        t_sh = UsdShade.Shader.Define(stage, ROOT + '/AnchorTable/Material/Surface')
        t_sh.CreateIdAttr('UsdPreviewSurface')
        t_sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, lp['table_linear_rgb'])))
        t_sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
        t_sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
        t_mat.CreateSurfaceOutput().ConnectToSource(t_sh.ConnectableAPI(), 'surface')
        _bind_material(stage, TABLE_MESH, t_mat)
        w_mat = UsdShade.Material.Define(stage, ROOT + '/AnchorWall/Material')
        w_sh = UsdShade.Shader.Define(stage, ROOT + '/AnchorWall/Material/Surface')
        w_sh.CreateIdAttr('UsdPreviewSurface')
        w_sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, lp['wall_linear_rgb'])))
        w_sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
        w_mat.CreateSurfaceOutput().ConnectToSource(w_sh.ConnectableAPI(), 'surface')
        for sp in SCREENS:
            _bind_material(stage, sp, w_mat)
        # Apply specular=0.02 (and blue-excess filter if a bottle texture actually has blue excess > 1e-3)
        b_cfg = lp.get('bottle_blue_excess', {})
        spec = float(b_cfg.get('specular', 0.02))
        mix_r = float(b_cfg.get('mix_r', 0.01))
        mix_g = float(b_cfg.get('mix_g', 0.32))
        blue_scale = float(b_cfg.get('blue_scale', 0.70))
        tex_idx = 0
        for prim in stage.Traverse():
            pstr = str(prim.GetPath())
            if not pstr.startswith('/World/Objects/Bottle_'):
                continue
            if prim.GetTypeName() == 'Shader' and prim.GetAttribute('info:id').Get() == 'UsdPreviewSurface':
                sh = UsdShade.Shader(prim)
                sh.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
                sh.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(spec, spec, spec))
            attr = prim.GetAttribute('inputs:file')
            if attr and attr.Get() and output_dir is not None:
                val = attr.Get()
                tpath = Path(str(val.resolvedPath or val.path))
                if tpath.is_file():
                    import cv2
                    sbgr = cv2.imread(str(tpath))
                    if sbgr is not None:
                        src = sbgr[:, :, ::-1].astype(np.float32) / 255.0
                        excess = np.maximum(src[:, :, 2] - np.maximum(src[:, :, 0], src[:, :, 1]), 0.0)
                        if float(excess.mean()) > 1e-3:
                            new = src.copy()
                            new[:, :, 0] += mix_r * excess
                            new[:, :, 1] += mix_g * excess
                            new[:, :, 2] += (blue_scale - 1.0) * excess
                            tex_dir = Path(output_dir) / 'appearance_textures'
                            tex_dir.mkdir(parents=True, exist_ok=True)
                            new_fp = tex_dir / f'bottle_blue_{tex_idx}.png'
                            cv2.imwrite(str(new_fp), np.uint8(np.clip(new, 0.0, 1.0) * 255.0 + 0.5)[:, :, ::-1])
                            rel_tex = os.path.relpath(new_fp, Path(stage.GetRootLayer().realPath).parent)
                            attr.Set(Sdf.AssetPath(rel_tex))
                            tex_idx += 1
        changes['appearance_1204'] = dict(lp, blue_textures_modified=tex_idx)
    elif plan['lighting'].get('appearance_mode') == 'lights_off_1204':
        lp = plan['lighting']
        tint = tuple(float(v) for v in lp['light_color_tint'])
        base_ev = float(lp['light_exposure_ev'])
        luna_ev = base_ev + float(lp.get('luna_fill_delta_ev', -3.0))
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) and not str(prim.GetPath()).startswith(ROOT + '/'):
                api = UsdLux.LightAPI(prim)
                api.CreateColorAttr().Set(Gf.Vec3f(*tint))
                ev = luna_ev if str(prim.GetPath()) == '/World/LunaCaptureFill' else base_ev
                api.CreateExposureAttr().Set(float(ev))
                UsdLux.ShadowAPI.Apply(prim).CreateShadowEnableAttr().Set(True)
        t_mat = UsdShade.Material.Define(stage, ROOT + '/AnchorTable/Material')
        t_sh = UsdShade.Shader.Define(stage, ROOT + '/AnchorTable/Material/Surface')
        t_sh.CreateIdAttr('UsdPreviewSurface')
        t_sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, lp['table_linear_rgb'])))
        t_sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
        t_sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
        t_mat.CreateSurfaceOutput().ConnectToSource(t_sh.ConnectableAPI(), 'surface')
        _bind_material(stage, TABLE_MESH, t_mat)
        changes['appearance_1204'] = dict(lp)

    applied = {
        'schema': 'piper-domain-applied/1',
        'plan': plan,
        'status': 'applied',
        'application_phase': 'pre-physics USD initialization',
        'physics_resimulated': False,
        'physical_execution_verified': False,
        'changes': changes,
        'applied_sha256': canonical_hash(changes),
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'domain_randomization.json').write_text(
            json.dumps(applied, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8'
        )
        (out / 'calibration_dr.json').write_text(
            json.dumps({'schema': 'shake-calibration-dr/1', 'group': 'standard', 'applied': False}, indent=2) + '\n',
            encoding='utf-8',
        )
    return applied


def enable_domain_contacts(stage):
    from pxr import Usd, UsdPhysics, PhysxSchema
    root = stage.GetPrimAtPath(ROOT)
    if not root:
        return
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.0)
