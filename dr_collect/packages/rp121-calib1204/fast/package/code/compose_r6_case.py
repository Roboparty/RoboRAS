"""Compose one 0001-hayfung-aligned bottle-in-basket case on RAS-Scene r6 (250 Hz).

Combines:
- r6/scene/scene.usdc (250 Hz override + B-layer 1000/200/100/0.01/0.05/link6 +0.15kg)
- hayfung_r6_dr.py (intact-v1 textures, clutter, lighting, table height [-30, 0] mm, calib_dr='off')
- V3 stratified InSpatio placement + SKU whitelist + grasp height bands + horizontal smooth spline plan
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

CODE_DIR = Path(__file__).resolve().parent
V3_HELPERS = CODE_DIR / 'v3_helpers'
if str(V3_HELPERS) not in sys.path:
    sys.path.insert(0, str(V3_HELPERS))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import v3_config as V3
from basket_geometry import sections
from dr_ras import SAMPLING, head_camera_model, head_visibility, sample_layout
from pilot_ras_dr import measure_grip_band_at_height, triple_centers
from sampled_plan import joint_frame, plan
import hayfung_r6_dr as HDR
from head_camera_visibility import hide_head_camera_visuals
from gripper_geometry import restore_finger_assembly
from joint_coordinates import JointCoordinates, ENCODER_SPACE
import calib_dr16_r6 as CDR  # C2: 16 维几何标定 DR（R6_CALIB_DR_GROUP 未设置时不生效）

R6_SCENE_DIR = Path(__file__).resolve().parents[1] / 'scene'
WORKCELL = R6_SCENE_DIR / 'scene.usdc'
CATALOG_DIR = R6_SCENE_DIR / 'assets/bottles'
BASKET_DIR = R6_SCENE_DIR / 'assets/baskets'
BASKET = '/World/Objects/basket'
TABLE = '/World/Colliders/RealAlignedTable'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path):
    return json.loads(Path(path).read_bytes())


def write(path: Path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def _order_bottles(placed: list, bin_xy: np.ndarray):
    """Order 3-bottle grasps as major(inner) -> minor -> major(outer); 2-bottle left-to-right."""
    if len(placed) != 3:
        return sorted(placed, key=lambda p: p['head_visibility']['u_px']), 'head_camera_u_left_to_right'

    left_objs = [p for p in placed if p['arm'] == 'left']
    right_objs = [p for p in placed if p['arm'] == 'right']
    major = left_objs if len(left_objs) >= len(right_objs) else right_objs
    minor = right_objs if len(left_objs) >= len(right_objs) else left_objs

    def inner_key(p):
        return (
            float(np.linalg.norm(np.subtract(p['initial_xy'], bin_xy))),
            abs(float(p['initial_xy'][0])),
            p['head_visibility']['u_px'],
        )

    major_sorted = sorted(major, key=inner_key)
    if len(major_sorted) == 2 and len(minor) == 1:
        ordered = [major_sorted[0], minor[0], major_sorted[1]]
    else:
        ordered = major_sorted + sorted(minor, key=inner_key)
    return ordered, 'majority_inner_minority_majority_outer'


def compose_r6_case(case: Path, slot: str, skus: list, seed: int, split: str = 'train',
                    catalog_path: Path = HDR.DEFAULT_CATALOG):
    case = Path(case)
    if case.exists():
        shutil.rmtree(case)
    case.mkdir(parents=True, exist_ok=True)

    skus = [int(s) for s in skus]
    bin_kind = V3.basket_kind_for(len(skus))
    for s in skus:
        V3.check_sku(s, bin_kind)
    if len(set(skus)) != len(skus):
        raise ValueError(f'Duplicate SKU in recipe {skus}')

    asplit = HDR.asset_split(split)
    dr_catalog = HDR.load_r6_catalog(catalog_path, asplit)
    case_id = f'{slot}-{seed}'
    dr_plan = HDR.sample_r6_domain(seed, case_id, asplit, dr_catalog)

    bottle_catalog = {row['model_id']: row for row in read(CATALOG_DIR / 'catalog.json')['models']}
    bin_asset = BASKET_DIR / f'bin_{bin_kind}.usdc'
    cameras_meta = read(R6_SCENE_DIR / 'cameras.json')
    rng = np.random.default_rng(int(seed))

    stage = Usd.Stage.CreateNew((case / 'scene.usda').as_posix())
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(WORKCELL, case)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    head_camera_visibility = hide_head_camera_visuals(stage)
    sys.path.insert(0, str(R6_SCENE_DIR))
    from package_runtime import PackageRuntime
    runtime = PackageRuntime(stage, R6_SCENE_DIR, allow_unaccepted=True)
    # C2 calibration DR: perturb base / J2..J5 zero / wrist-camera mount before the joint coordinates are built
    calib_dr = CDR.CalibDR16.from_env(); calib_rec = None; calib_nominal_bases = None; calib_usd = None
    if calib_dr is not None:
        calib_rec = calib_dr.sample(seed)
        calib_nominal_bases = calib_dr.apply_model(runtime, calib_rec)
        calib_usd = calib_dr.apply_usd(stage, runtime)
    coordinates = {side: JointCoordinates.from_runtime(stage, runtime, side) for side in ('left', 'right')}
    gripper_geometry_repair = restore_finger_assembly(stage, R6_SCENE_DIR)
    write(case / 'gripper_geometry_repair.json', gripper_geometry_repair)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    ps_prim = stage.GetPrimAtPath('/World/PhysicsScene')
    if ps_prim:
        ps_prim.GetAttribute('physxScene:timeStepsPerSecond').Set(250)

    # Filter adjacent wrist self-collision pair (link5 <-> gripper_base, 2-hop across joint6 + joint6_to_gripper_base)
    filtered_wrist_pairs = []
    for arm_side in ('left', 'right'):
        l5 = stage.GetPrimAtPath(f'/World/Robots/{arm_side}/link5')
        gb = stage.GetPrimAtPath(f'/World/Robots/{arm_side}/gripper_base')
        if l5 and l5.IsValid() and gb and gb.IsValid():
            UsdPhysics.FilteredPairsAPI.Apply(l5).CreateFilteredPairsRel().AddTarget(Sdf.Path(gb.GetPath()))
            UsdPhysics.FilteredPairsAPI.Apply(gb).CreateFilteredPairsRel().AddTarget(Sdf.Path(l5.GetPath()))
            filtered_wrist_pairs.append([str(l5.GetPath()), str(gb.GetPath())])

    objs_root = stage.GetPrimAtPath('/World/Objects')
    for child in list(objs_root.GetChildren()):
        child.GetReferences().ClearReferences()
        child.SetActive(False)

    def vertices(root_path: str) -> np.ndarray:
        shapes = []
        xf = UsdGeom.XformCache()
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
                pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                world = np.c_[pts, np.ones(len(pts))] @ np.asarray(xf.GetLocalToWorldTransform(prim))
                shapes.append(world[:, :3])
        return np.concatenate(shapes)

    def place(path: str, asset: Path, xy, z: float, yaw_deg: float, is_bottle: bool = False):
        prim = stage.GetPrimAtPath(path)
        if prim:
            prim.SetActive(True)
            prim.GetReferences().ClearReferences()
        xform = UsdGeom.Xform.Define(stage, path)
        xform.GetPrim().GetReferences().AddReference(os.path.relpath(asset, case))
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(True)
        tr = xform.AddTranslateOp()
        tr.Set(Gf.Vec3d(*xy, z))
        xform.AddRotateZOp().Set(float(yaw_deg))
        if is_bottle:
            xform.AddRotateXOp().Set(90.0)
        return tr

    # 1. Table height DR (intact-v1 [-0.03, 0.0] m) on Z-flipped Matrix4d
    table_before = float(vertices(TABLE)[:, 2].max())
    dz = float(dr_plan['table_height_delta_m'])
    table_height_readback = HDR.apply_table_height_dr(stage, dz)
    table = vertices(TABLE)
    table_z = float(table[:, 2].max())
    if abs((table_z - table_before) - dz) > 1e-6:
        raise HDR.DRError(f'Collider table top moved {table_z - table_before} instead of {dz}')
    vis_bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(
        stage.GetPrimAtPath(HDR.TABLE_MESH)
    ).ComputeAlignedRange()
    if abs(float(vis_bb.GetMax()[2]) - table_z) > 2e-3:
        raise HDR.DRError(f'Visual table top {vis_bb.GetMax()[2]} out of sync with collider {table_z}')

    # 2. Sample bottle + basket layout on shifted table_z
    bases = {}
    for arm in ('left', 'right'):
        fixed = stage.GetPrimAtPath(f'/World/Robots/{arm}/Joints/fixed_base')
        bases[arm] = (joint_frame(fixed, 0) @ np.linalg.inv(joint_frame(fixed, 1)))[:2, 3]
        if calib_nominal_bases is not None:   # keep the object layout identical across DR groups: lay out against the nominal base
            bases[arm] = np.asarray(calib_nominal_bases[arm], float)[:2, 3]
    cam = head_camera_model(stage)
    bin_stage = Usd.Stage.Open(bin_asset.as_posix())
    bin_rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(
        bin_stage.GetDefaultPrim()
    ).ComputeAlignedRange()
    basket_half = [float(bin_rng.GetMax()[0]), float(bin_rng.GetMax()[1])]
    basket_height = float(bin_rng.GetMax()[2])
    dims = {}
    for s in skus:
        b = np.asarray(bottle_catalog[s]['bounds_m'], float)
        dims[s] = (float(max(abs(b[:, 0]).max(), abs(b[:, 2]).max())), float(b[1, 1] - b[0, 1]))
    layout = sample_layout(
        seed, slot, skus, bases=bases,
        table_xy_bounds=(table.min(0)[:2].tolist(), table.max(0)[:2].tolist()),
        table_z=table_z, basket_half_xy=basket_half, basket_height=basket_height,
        bottle_dims=dims, cam=cam,
    )

    bin_xy = np.array(layout['basket_xy_m'], dtype=float)
    bin_yaw = float(layout['basket_yaw_deg'])
    place(BASKET, bin_asset, bin_xy, table_z, bin_yaw, is_bottle=False)
    floor = table_z + 0.0025
    profile = sections(stage, BASKET, bin_xy, floor, 'Collision')
    heights, radii, rim = profile
    yi = int(round(bin_yaw)) % 360
    inner = [
        float(min(radii[3, yi], radii[3, (yi + 180) % 360]) - 0.0025),
        float(min(radii[3, (yi + 90) % 360], radii[3, (yi + 270) % 360]) - 0.0025),
    ]

    placed = []
    entry_corridors = []
    for lb in layout['bottles']:
        sku = lb['sku']
        row = bottle_catalog[sku]
        asset = CATALOG_DIR / row['path']
        arm = lb['arm']
        path = f'/World/Objects/Bottle_{sku}'
        xy = np.asarray(lb['xy_m'], dtype=float)
        h_choices = V3.grasp_height_choices_mm(sku, bin_kind)
        if sku == 8 and bin_kind == 'shallow':
            h_mm = int(max(h_choices))
        else:
            h_mm = int(rng.choice(h_choices))
        V3.check_grasp_height(sku, bin_kind, h_mm)
        selected = measure_grip_band_at_height(asset, h_mm)
        if selected['width_max_m'] >= V3.NON_INTERACTION_MIN_WIDTH_M:
            raise ValueError(f'SKU {sku} @ {h_mm} mm jaw width {selected["width_max_m"]:.4f} >= 69.5 mm')
        radial = xy - bases[arm]
        jaw_degrees = np.degrees(np.arctan2(radial[1], radial[0])) + 90.0
        yaw_jit = float(rng.uniform(-SAMPLING['bottle_yaw_jitter_deg'], SAMPLING['bottle_yaw_jitter_deg']))
        yaw = float((jaw_degrees + yaw_jit + selected['angle_actor_x_towards_z_deg'] + 180) % 360 - 180)
        tr = place(path, asset, xy, table_z, yaw, is_bottle=True)
        z = 2 * table_z - float(vertices(path)[:, 2].min())
        tr.Set(Gf.Vec3d(*xy, z))
        shape = vertices(path)
        if np.any(shape.min(0)[:2] < table.min(0)[:2] + 0.02) or np.any(shape.max(0)[:2] > table.max(0)[:2] - 0.02):
            raise ValueError('Bottle spawn outside usable tabletop')

        # Horizontal entry corridor protection for clutter
        entry_dir = radial / np.linalg.norm(radial)  # robot -> bottle
        p0 = xy - entry_dir * 0.18
        p1 = xy + entry_dir * 0.04
        corr_lo = [float(min(p0[0], p1[0]) - 0.065), float(min(p0[1], p1[1]) - 0.065), float(table_z - 0.01)]
        corr_hi = [float(max(p0[0], p1[0]) + 0.065), float(max(p0[1], p1[1]) + 0.065), float(table_z + 0.30)]
        entry_corridors.append((corr_lo, corr_hi))

        # Native catalog mass (intact-v1 object_mass_scale=[1,1])
        props = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(path))
        base_mass = float(row['mass_kg'])
        props.CreateMassAttr().Set(base_mass)
        phys_p = row['physics']
        props.CreateCenterOfMassAttr().Set(Gf.Vec3f(*map(float, phys_p['center_of_mass_m'])))
        props.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(x) for x in phys_p['diagonal_inertia_kg_m2'])))

        low, high = [p[1] for p in row['bounds_m']]
        body_lo = min(low + 0.22 * (high - low), selected['height_actor_m'] - 0.015)
        body_hi = max(low + 0.78 * (high - low), selected['height_actor_m'] + 0.015)
        depth_m = 0.0
        rel_cap_m = 0.030
        rim_clear_m = 0.035
        # Keep the original hover while removing the final 16 mm insertion.
        app_dist_m = 0.085 - 0.016
        ret_dist_m = 0.070
        setup = {
            'xy_m': xy.tolist(),
            'height_mm': h_mm,
            'approach_distance_m': app_dist_m,
            'placement_pitch_deg': 90.0,
            'release_gap_m': float(min(rel_cap_m, max(0.0025, float(rim - floor) + rim_clear_m - selected['height_actor_m']))),
            'retract_distance_m': ret_dist_m,
            'placement_yaw_offset_deg': 0.0,
            'grasp_depth_m': depth_m,
            'placement_tcp_offset_m': depth_m,
            'smooth_motion': True,
        }
        placed.append(dict(
            prim=path, sku=row['id'], model_id=sku, arm=arm, role=lb['role'],
            initial_xy=xy.tolist(), origin_z=z, collision_bottom_actor_m=low,
            body_bounds_actor_m=[float(body_lo), float(body_hi)],
            grasp_height=selected['height_actor_m'], grasp_height_mm=h_mm,
            grasp_height_range_mm=list(V3.grasp_height_range_mm(sku, bin_kind)), basket_kind=bin_kind,
            mass=base_mass, mass_scale=1.0, asset_sha256=sha(asset), body_jaw_profile=selected,
            horizontal_layout=setup, asset_path=asset.as_posix(), yaw=yaw, yaw_jitter_deg=yaw_jit,
            footprint_radius_m=float(np.max(np.linalg.norm(shape[:, :2] - xy, axis=1))),
            initial_bounds=[shape.min(0).tolist(), shape.max(0).tolist()],
            reach_m=lb['reach_m'], strata=lb['strata'], _shape=shape,
        ))

    exact = head_visibility(cam, [p['_shape'] for p in placed], [vertices(BASKET)])
    for p, v in zip(placed, exact):
        p['head_visibility'] = v
    if min(v['visible_fraction'] for v in exact) < SAMPLING['head_visible_fraction']:
        raise ValueError(f'Head visibility below {SAMPLING["head_visible_fraction"]}: {exact}')
    if max(v['overlap_fraction'] for v in exact) > SAMPLING['head_overlap_fraction']:
        raise ValueError(f'Head mutual occlusion above {SAMPLING["head_overlap_fraction"]}: {exact}')
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            if np.linalg.norm(np.subtract(a['initial_xy'], b['initial_xy'])) < SAMPLING['min_bottle_center_distance_m']:
                raise ValueError('Bottle centre distance below 0.105 m')

    objs, grasp_order = _order_bottles(placed, bin_xy)
    for p in objs:
        del p['_shape']

    if len(objs) == 3:
        first, rest = objs[0], objs[1:]
        arms_rest = [o['arm'] for o in rest]
        if set(arms_rest) == {'left', 'right'}:
            side = {id(o): ('left' if o['arm'] == 'left' else 'right') for o in rest}
        else:
            side = {id(rest[0]): 'left', id(rest[1]): 'right'}
        zone_names = ['back'] + [side[id(o)] for o in rest]
        goals, estimated_margin = triple_centers(profile, [o['footprint_radius_m'] for o in objs], zone_names, bin_yaw)
        for o, zn in zip(objs, zone_names):
            o['basket_slot'] = zn
    else:
        c, s = np.cos(np.radians(bin_yaw)), np.sin(np.radians(bin_yaw))
        R = np.array([[c, -s], [s, c]])
        goals = [(R @ np.array([-0.044, 0.0])).tolist(), (R @ np.array([0.044, 0.0])).tolist()]
        estimated_margin = None
        objs[0]['basket_slot'], objs[1]['basket_slot'] = 'left', 'right'

    # 3. Apply 0001-hayfung intact-v1 DR (textures, clutter, lighting, calib_dr=off)
    dr_plan['objects'] = {
        f'Bottle_{o["model_id"]}': {
            'sku': o['model_id'],
            'arm': o['arm'],
            'xy_m': [round(v, 4) for v in o['initial_xy']],
            'yaw_deg': round(o['yaw'], 2),
            'mass_scale': 1.0,
            'friction': dr_plan.get('object_friction'),
        }
        for o in objs
    }
    dr_plan['sha256'] = HDR.canonical_hash({k: v for k, v in dr_plan.items() if k != 'sha256'})
    applied_dr = HDR.apply_r6_domain(
        stage, dr_plan,
        bottle_prims=[o['prim'] for o in objs],
        entry_corridors=entry_corridors,
        table_height_readback=table_height_readback,
        output_dir=case,
    )
    if calib_dr is not None:   # replaces the 'applied=False' calibration_dr.json written by apply_r6_domain
        calib_readback = calib_dr.verify(stage, runtime, calib_rec)
        calib_record = calib_dr.record(calib_rec, dict(base_and_zero=calib_readback, usd=calib_usd))
        write(case / 'calibration_dr16.json', calib_record)
        write(case / 'calibration_dr.json', calib_record)

    stage.SetTimeCodesPerSecond(250)
    stage.GetRootLayer().Save()
    scene_path = case / 'scene.usda'
    _, _, unresolved = UsdUtils.ComputeAllDependencies(scene_path.as_posix())
    if unresolved:
        raise HDR.DRError(f'Unresolved USD dependencies: {unresolved}')
    stage_sha = sha(scene_path)

    # 4. Plan horizontal grasps for each bottle in configured grasp_order
    plans = []
    for i, obj in enumerate(objs):
        h = obj['grasp_height']
        setup = obj['horizontal_layout']
        segments = 5 if len(objs) == 3 else 1
        seat = floor - obj['collision_bottom_actor_m'] + h + setup.get('release_gap_m', 0.015)
        carry = min(max(float(rim) + h + 0.04, 0.25), 0.348)
        goal = (bin_xy + np.asarray(goals[i])).tolist()
        path = case / f'plan-{i}.json'
        plan(
            scene_path, path, obj['arm'], obj['prim'].split('/')[-1], goal,
            90.0, setup['grasp_depth_m'], 0.0, 0.0, 'seat', h, seat, tuple(inner), carry,
            lower_segments=segments, approach_distance=setup['approach_distance_m'],
            horizontal=True, approach_yaw_offset=0.0, place_pitch=90.0,
            retract_distance=setup['retract_distance_m'], placement_yaw_offset=0.0,
            release_hold_steps=25, smooth_motion=True, placement_tcp_offset_m=setup['placement_tcp_offset_m'],
            sku=obj['model_id'], basket_kind=bin_kind, grasp_height_mm=obj['grasp_height_mm'],
            coordinates=coordinates[obj['arm']],
        )
        item = read(path)
        item.update(prim=obj['prim'], sku=obj['sku'], bin_prim=BASKET, object_index=i)
        write(path, item)
        plans.append(item)

    names = [bottle_catalog[o['model_id']]['name'] for o in objs]
    instruction = f'Pick the {len(objs)} bottles ({", ".join(names)}) horizontally and place them upright into the {bin_kind} basket.'

    cam_paths = {
        'head_camera': cameras_meta['high']['path'],
        'left_camera': cameras_meta['left_wrist']['path'],
        'right_camera': cameras_meta['right_wrist']['path'],
    }
    manifest = {
        'workcell_sha256': sha(WORKCELL),
        'workcell': WORKCELL.as_posix(),
        'objects': objs,
        'bin_prim': BASKET,
        'bin_xy': bin_xy.tolist(),
        'bin_yaw_deg': bin_yaw,
        'seed': int(seed),
        'slot': slot,
        'split': split,
        'asset_split': asplit,
        'basket_kind': bin_kind,
        'cameras': cam_paths,
        'head_camera_visibility': head_camera_visibility,
        'gripper_geometry_repair': gripper_geometry_repair,
        'joint_coordinate_space': ENCODER_SPACE,
        'joint_coordinates': {s: c.metadata() for s, c in coordinates.items()},
        'stage_sha256': stage_sha,
        'count': len(objs),
        'approach_mode': 'horizontal',
        'table_z_m': table_z,
        'estimated_basket_clearance_m': estimated_margin,
        'filtered_wrist_self_collision_pairs': filtered_wrist_pairs,
        'paired_domain_sha256': dr_plan['sha256'],
        'applied_domain_sha256': applied_dr['applied_sha256'],
        'grasp_order': grasp_order,
        'grasp_depth_m': 0.0,
        'placement_tcp_offset_m': 0.0,
        'retract_distance_m': 0.070,
        'physical_bin': {
            'mode': f'ras_{bin_kind}',
            'usd_sha256': sha(bin_asset),
            'floor_z_m': floor,
            'rim_z_m': float(rim),
            'collision_child': 'Collision',
            'inner_half_xy_m': inner,
        },
    }
    write(case / 'scene.json', manifest)
    write(case / 'plan.json', {
        'coordinate_space': ENCODER_SPACE,
        'objects': plans,
        'sequence': [o['arm'] for o in objs],
        'seed': int(seed),
        'scene_sha256': stage_sha,
    })

    initial_state_payload = {
        'case_id': case_id,
        'seed': int(seed),
        'basket_xy_m': bin_xy.tolist(),
        'basket_yaw_deg': bin_yaw,
        'bottles': [
            {'sku': o['model_id'], 'arm': o['arm'], 'xy': o['initial_xy'], 'yaw': o['yaw'], 'h_mm': o['grasp_height_mm']}
            for o in objs
        ],
    }
    init_sha = HDR.canonical_hash(initial_state_payload)
    scene_id_sha = HDR.canonical_hash({'initial_state_sha256': init_sha, 'paired_domain_sha256': dr_plan['sha256']})
    case_meta = {
        'schema': 'ras-r6-hayfung-case/1',
        'case_id': case_id,
        'slot': slot,
        'seed': int(seed),
        'split': split,
        'asset_split': asplit,
        'task': 'bottle_in_basket',
        'basket_kind': bin_kind,
        'skus': skus,
        'instruction': instruction,
        'grasp_depth_m': 0.0,
        'placement_tcp_offset_m': 0.0,
        'retract_distance_m': 0.070,
        'domain_randomization': dr_plan,
        'paired_domain_sha256': dr_plan['sha256'],
        'initial_state_sha256': init_sha,
        'scene_identity_sha256': scene_id_sha,
        'calibration_dr': (calib_record if calib_dr is not None else {'schema': 'shake-calibration-dr/1', 'group': 'standard', 'applied': False}),
        'package_configuration': {'calib_dr': ('c2-dr16:' + calib_dr.group) if calib_dr is not None else 'off', 'allow_unaccepted': True},
    }
    write(case / 'case.json', case_meta)
    print(
        'R6_HAYFUNG_CASE_PREPARED', slot, split, asplit,
        'skus=', [o['model_id'] for o in objs],
        'clutter=', f"{applied_dr['changes']['clutter']['actual']}/{applied_dr['changes']['clutter']['requested']}",
        'dz=', round(dz, 5),
        'table_tex=', dr_plan['textures']['table'] is not None,
        'bg_tex=', dr_plan['textures']['background'] is not None,
        'dyn_light=', dr_plan['lighting']['dynamic'],
        flush=True,
    )
    return case_meta


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--case', required=True, type=Path)
    p.add_argument('--slot', default='H001')
    p.add_argument('--skus', nargs='+', type=int, default=[0, 1])
    p.add_argument('--seed', type=int, default=627401001)
    p.add_argument('--split', choices=['train', 'validation', 'evaluation'], default='train')
    a = p.parse_args()
    compose_r6_case(a.case.resolve(), a.slot, a.skus, a.seed, split=a.split)
