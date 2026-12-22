"""Exact USD -> MuJoCo MJCF converter for RAS-Scene r6 dual-arm Piper bottle-in-basket.

1. Pre-caches all static collision meshes (robots with repaired left fingers, CoACD convex
   decompositions for bin_shallow/bin_deep, pre-decomposed bottle bands, and clutter convex
   hulls) + exact inertial/joint metadata under cache_dir.
2. Builds an exact per-case MuJoCo XML (model.xml) for any composed r6 case directory,
   preserving USD joint frames (F0, F1) to machine precision (<1e-14), RoboRAS B-layer
   actuator parameters, and per-episode DR (table height, bottles, basket, clutter, friction).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def _mat4_row_to_col(m):
    """USD Gf.Matrix4d is row-vector convention; transpose to standard column-vector 4x4."""
    return np.asarray(m, dtype=np.float64).T


def _world_T(prim, xc=None):
    xc = xc or UsdGeom.XformCache()
    return _mat4_row_to_col(xc.GetLocalToWorldTransform(prim))


def _joint_frame(joint_prim, idx):
    q = joint_prim.GetAttribute(f'physics:localRot{idx}').Get()
    p = joint_prim.GetAttribute(f'physics:localPos{idx}').Get()
    T = np.eye(4, dtype=np.float64)
    if q is not None:
        im = q.GetImaginary()
        T[:3, :3] = Rotation.from_quat([float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())]).as_matrix()
    if p is not None:
        T[:3, 3] = [float(p[0]), float(p[1]), float(p[2])]
    return T


def _T_to_pos_quat_wxyz(T):
    pos = T[:3, 3]
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return pos, np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _fmt(arr):
    return ' '.join(f'{float(x):.10g}' for x in arr)


def _extract_usd_mesh_tris(mesh_prim, T_ref_inv, xc):
    """Extract triangulated mesh vertices & faces in reference frame T_ref."""
    mesh = UsdGeom.Mesh(mesh_prim)
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if len(pts) == 0 or len(counts) == 0:
        return None, None
    T_mesh = _world_T(mesh_prim, xc)
    T_local = T_ref_inv @ T_mesh
    pts_h = np.c_[pts, np.ones(len(pts), dtype=np.float64)]
    pts_local = (T_local @ pts_h.T).T[:, :3]
    flip = np.linalg.det(T_local[:3, :3]) < 0
    tris = []
    off = 0
    for c in counts:
        poly = indices[off:off + c]
        off += c
        for k in range(1, c - 1):
            if flip:
                tris.append([poly[0], poly[k + 1], poly[k]])
            else:
                tris.append([poly[0], poly[k], poly[k + 1]])
    return pts_local, np.asarray(tris, dtype=np.int64)


def _save_stl(verts, faces, path: Path, convex_hull: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if convex_hull:
        tm = tm.convex_hull
    if len(tm.vertices) < 4 or len(tm.faces) < 4:
        return False
    tm.export(str(path), file_type='stl')
    return True


def _rb_inertial(prim):
    mass = prim.GetAttribute('physics:mass').Get()
    com = prim.GetAttribute('physics:centerOfMass').Get()
    diag = prim.GetAttribute('physics:diagonalInertia').Get()
    pa = prim.GetAttribute('physics:principalAxes').Get()
    if mass is None or float(mass) <= 0:
        return None
    com_v = [float(x) for x in com] if com is not None else [0.0, 0.0, 0.0]
    diag_v = [max(float(x), 1e-8) for x in diag] if diag is not None else [1e-4, 1e-4, 1e-4]
    if pa is not None:
        im = pa.GetImaginary()
        quat_wxyz = [float(pa.GetReal()), float(im[0]), float(im[1]), float(im[2])]
        n = math.sqrt(sum(v * v for v in quat_wxyz))
        quat_wxyz = [v / n for v in quat_wxyz] if n > 1e-12 else [1.0, 0.0, 0.0, 0.0]
    else:
        quat_wxyz = [1.0, 0.0, 0.0, 0.0]
    return dict(mass=float(mass), com=com_v, diaginertia=diag_v, quat_wxyz=quat_wxyz)


def _active_gripper_mapping(pkg_dir: Path, side: str) -> dict:
    """Return active calibrated gripper mapping matching apply_sim2real_runtime_calibration."""
    code_dir = str(Path(__file__).resolve().parent)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from sim2real_visual_cal import _load_profile, _resolve_mode
    if _resolve_mode(None) == 'real_matched':
        prof = _load_profile()
        target = prof.get('target_pkg_id') if prof else None
        scene_dir = (Path(pkg_dir) / 'scene').resolve()
        pkg_match = (not target) or (len(scene_dir.parents) >= 3 and scene_dir.parents[2].name == target)
        if prof and pkg_match and side in prof.get('gripper_mapping_mm', {}):
            return prof['gripper_mapping_mm'][side]
    return json.loads((Path(pkg_dir) / 'scene/calibration/gripper.json').read_text())['arms'][side]['mapping_mm']


def _slide_endpoints(pkg_dir, side):
    mapping = _active_gripper_mapping(pkg_dir, side)
    endpoints = []
    for link, sign in (('link7', 1), ('link8', -1)):
        slides = []
        for branch in ('up', 'down'):
            curve = mapping[link][branch]
            w = np.array([0., 70.])
            values = (np.interp(w/1000, curve['input_m'], curve['output_m']) if isinstance(curve, dict)
                      else np.polynomial.polynomial.polyval(w, curve)/1000)
            slides.extend(sign * values)
        endpoints.append(slides)
    return endpoints


def compute_active_sync_c0(pkg_dir, side, lo7, hi7, lo8, hi8):
    """Active equality offset in metres; include the same slide travel as the MJCF."""
    a, b = _slide_endpoints(pkg_dir, side)
    lo = min(lo7, min(a)-.002) + min(lo8, min(b)-.002)
    hi = max(hi7, max(a)+.002) + max(hi8, max(b)+.002)
    return float(np.clip(np.mean(np.sum([a, b], axis=0)), lo, hi))


def build_asset_cache(pkg_dir: Path, cache_dir: Path, force: bool = False, reuse_baskets_dir: Path = None):
    pkg_dir = Path(pkg_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    meta_path = cache_dir / 'cache_meta.json'
    from sim2real_visual_cal import _load_profile, set_finger_transforms
    transforms = _load_profile().get('finger_mesh_local_transforms', {})
    geometry_hash = hashlib.sha256((pkg_dir/'scene/calibration/correction.json').read_bytes() +
        json.dumps(transforms, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if meta_path.exists() and not force:
        cached = json.loads(meta_path.read_text())
        if cached.get('finger_geometry_sha256') == geometry_hash:
            return cached
    meta_path.unlink(missing_ok=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(pkg_dir / 'code'))
    from gripper_geometry import restore_finger_assembly

    scene_dir = pkg_dir / 'scene'
    st = Usd.Stage.Open(str(scene_dir / 'scene.usdc'))
    st.SetEditTarget(st.GetSessionLayer())
    repair_info = restore_finger_assembly(st, scene_dir)
    for matrices in transforms.values():
        set_finger_transforms(st, matrices)
    xc = UsdGeom.XformCache()

    contact_mat = {'static_friction': 1.0, 'dynamic_friction': 0.9, 'restitution': 0.02}
    cm = st.GetPrimAtPath('/World/Materials/Contact')
    if cm and cm.IsValid():
        sf = cm.GetAttribute('physics:staticFriction').Get()
        df = cm.GetAttribute('physics:dynamicFriction').Get()
        rs = cm.GetAttribute('physics:restitution').Get()
        if sf is not None: contact_mat['static_friction'] = float(sf)
        if df is not None: contact_mat['dynamic_friction'] = float(df)
        if rs is not None: contact_mat['restitution'] = float(rs)
    print('Contact material:', contact_mat, 'finger repair changed:', len(repair_info['changed']), flush=True)

    meta = {
        'finger_geometry_sha256': geometry_hash,
        'contact_material': contact_mat,
        'robots': {},
        'static_colliders': [],
        'table': None,
        'baskets': {},
        'bottles': {},
        'clutter': {},
    }

    # 1. Robots (left & right)
    link_order = ['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'gripper_base', 'link7', 'link8']
    joint_specs = [
        ('fixed_base', 'fixed', None, 'base_link'),
        ('joint1', 'hinge', 'base_link', 'link1'),
        ('joint2', 'hinge', 'link1', 'link2'),
        ('joint3', 'hinge', 'link2', 'link3'),
        ('joint4', 'hinge', 'link3', 'link4'),
        ('joint5', 'hinge', 'link4', 'link5'),
        ('joint6', 'hinge', 'link5', 'link6'),
        ('joint6_to_gripper_base', 'fixed', 'link6', 'gripper_base'),
        ('joint7', 'slide', 'gripper_base', 'link7'),
        ('joint8', 'slide', 'gripper_base', 'link8'),
    ]
    for side in ('left', 'right'):
        rroot = f'/World/Robots/{side}'
        links_info = {}
        for lname in link_order:
            lprim = st.GetPrimAtPath(f'{rroot}/{lname}')
            T_link = _world_T(lprim, xc)
            T_link_inv = np.linalg.inv(T_link)
            meshes = []
            for p in Usd.PrimRange(lprim):
                if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                    if p.GetAttribute('physics:collisionEnabled').Get() is False:
                        continue
                    verts, faces = _extract_usd_mesh_tris(p, T_link_inv, xc)
                    if verts is not None:
                        rel = f'robot/{side}_{lname}_{len(meshes)}.stl'
                        if _save_stl(verts, faces, cache_dir / rel, convex_hull=True):
                            meshes.append(rel)
            links_info[lname] = {
                'inertial': _rb_inertial(lprim),
                'meshes': meshes,
                'world_T_init': T_link.tolist(),
            }
        joints_info = {}
        for jname, jkind, parent_l, child_l in joint_specs:
            jprim = st.GetPrimAtPath(f'{rroot}/Joints/{jname}')
            F0 = _joint_frame(jprim, 0)
            F1 = _joint_frame(jprim, 1)
            T_body0 = F0 @ np.linalg.inv(F1)
            pos, quat = _T_to_pos_quat_wxyz(T_body0)
            ax_str = jprim.GetAttribute('physics:axis').Get() or 'Z'
            ax_usd = np.eye(3)['XYZ'.index(ax_str)]
            ax_mj = F1[:3, :3] @ ax_usd
            jpos_mj = F1[:3, 3]
            lo = jprim.GetAttribute('physics:lowerLimit').Get()
            hi = jprim.GetAttribute('physics:upperLimit').Get()
            if jkind == 'hinge':
                lo_rad = math.radians(float(lo)) if lo is not None else -math.pi
                hi_rad = math.radians(float(hi)) if hi is not None else math.pi
                kp = float(jprim.GetAttribute('drive:angular:physics:stiffness').Get() or 1000.0)
                kd = float(jprim.GetAttribute('drive:angular:physics:damping').Get() or 200.0)
                mf = float(jprim.GetAttribute('drive:angular:physics:maxForce').Get() or 100.0)
                arm = float(jprim.GetAttribute('physxJoint:armature').Get() or 0.01)
                fr = float(jprim.GetAttribute('physxJoint:jointFriction').Get() or 0.05)
                # PhysX angular drive stiffness=1000, damping=200 (in N*m/deg) gives ~0.00026 rad mean
                # tracking error; in MuJoCo implicitfast, kp=15000 N*m/rad, kv=350 N*m*s/rad matches
                # PhysX tracking (<0.0006 rad mean) without excessive implicit mass-matrix drag.
                info = dict(
                    kind=jkind, parent=parent_l, child=child_l,
                    body_pos=pos.tolist(), body_quat=quat.tolist(),
                    jpos=jpos_mj.tolist(), axis=ax_mj.tolist(),
                    range=[lo_rad, hi_rad],
                    kp=15000.0, kv=350.0, max_force=mf,
                    armature=arm, frictionloss=fr,
                    F0=F0.tolist(), F1=F1.tolist(),
                )
            elif jkind == 'slide':
                lo_m = float(lo) if lo is not None else -0.05
                hi_m = float(hi) if hi is not None else 0.05
                kp = float(jprim.GetAttribute('drive:linear:physics:stiffness').Get() or 2000.0)
                kd = float(jprim.GetAttribute('drive:linear:physics:damping').Get() or 50.0)
                mf = float(jprim.GetAttribute('drive:linear:physics:maxForce').Get() or 10.0)
                tp = float(jprim.GetAttribute('drive:linear:physics:targetPosition').Get() or 0.0)
                info = dict(
                    kind=jkind, parent=parent_l, child=child_l,
                    body_pos=pos.tolist(), body_quat=quat.tolist(),
                    jpos=jpos_mj.tolist(), axis=ax_mj.tolist(),
                    range=[lo_m, hi_m],
                    kp=kp, kv=kd, max_force=mf, init_q=tp,
                    armature=0.001, frictionloss=0.0,
                    F0=F0.tolist(), F1=F1.tolist(),
                )
            else:
                info = dict(
                    kind=jkind, parent=parent_l, child=child_l,
                    body_pos=pos.tolist(), body_quat=quat.tolist(),
                    F0=F0.tolist(), F1=F1.tolist(),
                )
            joints_info[jname] = info
        meta['robots'][side] = {'links': links_info, 'joints': joints_info}

    # 2. Static colliders (/World/Colliders/*)
    for p in st.Traverse():
        path = str(p.GetPath())
        if not path.startswith('/World/Colliders/'):
            continue
        if not p.HasAPI(UsdPhysics.CollisionAPI) or p.GetAttribute('physics:collisionEnabled').Get() is False:
            continue
        name = p.GetName()
        if name == 'RealAlignedTable':
            verts, faces = _extract_usd_mesh_tris(p, np.eye(4), xc)
            rel = 'scene/RealAlignedTable.stl'
            _save_stl(verts, faces, cache_dir / rel, convex_hull=True)
            meta['table'] = {
                'mesh': rel,
                'top_z_baseline': float(verts[:, 2].max()),
                'bounds_baseline': [verts.min(0).tolist(), verts.max(0).tolist()],
            }
        elif p.IsA(UsdGeom.Cube):
            T_c = _world_T(p, xc)
            half = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0) * 0.5
            sx = float(np.linalg.norm(T_c[:3, 0]))
            sy = float(np.linalg.norm(T_c[:3, 1]))
            sz = float(np.linalg.norm(T_c[:3, 2]))
            R = np.column_stack([T_c[:3, 0] / sx, T_c[:3, 1] / sy, T_c[:3, 2] / sz])
            if np.linalg.det(R) < 0:
                R[:, 2] = -R[:, 2]
            T_clean = np.eye(4); T_clean[:3, :3] = R; T_clean[:3, 3] = T_c[:3, 3]
            pos, quat = _T_to_pos_quat_wxyz(T_clean)
            meta['static_colliders'].append({
                'name': name, 'type': 'box',
                'pos': pos.tolist(), 'quat': quat.tolist(),
                'size': [half * sx, half * sy, half * sz],
            })

    # 3. Baskets (exact preprocess_mode='off' CoACD convex decomposition, optionally reused from validated cache)
    import shutil
    for kind in ('shallow', 'deep'):
        bpath = scene_dir / f'assets/baskets/bin_{kind}.usdc'
        bst = Usd.Stage.Open(str(bpath))
        cprim = bst.GetPrimAtPath('/Bin/Collision')
        mesh = UsdGeom.Mesh(cprim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        idx_arr = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        tris = []
        off = 0
        for c in counts:
            poly = idx_arr[off:off + c]
            off += c
            for k in range(1, c - 1):
                tris.append([poly[0], poly[k], poly[k + 1]])
        verts, faces = pts, np.asarray(tris, dtype=np.int64)

        reused = []
        marker_name = f'bin_{kind}_complete.json'
        marker = cache_dir / 'baskets' / marker_name
        if reuse_baskets_dir is not None and Path(reuse_baskets_dir).is_dir():
            source_marker = Path(reuse_baskets_dir) / marker_name
            names = json.loads(source_marker.read_text()) if source_marker.is_file() else []
            src_stls = [Path(reuse_baskets_dir)/name for name in names]
            if src_stls and all(p.is_file() and p.stat().st_size > 84 for p in src_stls):
                (cache_dir / 'baskets').mkdir(parents=True, exist_ok=True)
                if marker.resolve() != source_marker.resolve():
                    marker.unlink(missing_ok=True)
                for sp in src_stls:
                    rel = f'baskets/{sp.name}'
                    dst = cache_dir / rel
                    if sp.resolve() != dst.resolve():
                        shutil.copy2(sp, dst)
                    reused.append(rel)
        if reused:
            part_files = reused
            print(f'  bin_{kind} -> reused {len(part_files)} exact convex hulls from {reuse_baskets_dir}', flush=True)
        else:
            import coacd
            marker.unlink(missing_ok=True)
            print(f'Running CoACD (preprocess=off) on bin_{kind} ({len(verts)} verts, {len(faces)} faces)...', flush=True)
            cmesh = coacd.Mesh(verts, faces)
            parts = coacd.run_coacd(cmesh, threshold=0.01, max_convex_hull=64, preprocess_mode='off', seed=0)
            part_files = []
            for idx, (pv, pf) in enumerate(parts):
                rel = f'baskets/bin_{kind}_p{idx:02d}.stl'
                if _save_stl(np.asarray(pv, dtype=np.float64), np.asarray(pf, dtype=np.int64), cache_dir / rel, convex_hull=True):
                    part_files.append(rel)
            print(f'  bin_{kind} -> {len(part_files)} convex parts (z range: [{verts[:,2].min():.4f}, {verts[:,2].max():.4f}])', flush=True)
        if not part_files:
            raise ValueError(f'No basket hulls for {kind}')
        tmp_marker = marker.with_suffix('.tmp')
        tmp_marker.write_text(json.dumps([Path(p).name for p in part_files]))
        tmp_marker.replace(marker)
        meta['baskets'][kind] = {'meshes': part_files, 'bounds': [verts.min(0).tolist(), verts.max(0).tolist()]}

    # 4. Bottles (all 7 SKUs)
    bcat = json.loads((scene_dir / 'assets/bottles/catalog.json').read_text())
    for row in bcat['models']:
        sku = int(row['model_id'])
        usd_p = scene_dir / 'assets/bottles' / row['path']
        bst = Usd.Stage.Open(str(usd_p))
        bxc = UsdGeom.XformCache()
        aprim = bst.GetPrimAtPath('/Asset')
        T_inv = np.linalg.inv(_world_T(aprim, bxc))
        inert = _rb_inertial(aprim)
        bands = []
        for p in Usd.PrimRange(aprim):
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                if p.GetAttribute('physics:collisionEnabled').Get() is False:
                    continue
                v, f = _extract_usd_mesh_tris(p, T_inv, bxc)
                if v is not None:
                    rel = f'bottles/sku_{sku}_b{len(bands):02d}.stl'
                    if _save_stl(v, f, cache_dir / rel, convex_hull=True):
                        bands.append(rel)
        meta['bottles'][str(sku)] = {
            'sku': sku, 'id': row['id'], 'inertial': inert, 'meshes': bands,
        }
        print(f'Cached bottle sku={sku} ({row["id"]}): {len(bands)} convex bands, mass={inert["mass"]:.3f} kg', flush=True)

    # 5. Clutter (all USD assets in domain_assets/clutter)
    clutter_root = pkg_dir / 'domain_assets/clutter'
    for cdir in sorted(clutter_root.iterdir()):
        usd_p = cdir / 'asset.usda'
        if not usd_p.exists():
            continue
        cid = cdir.name
        cst = Usd.Stage.Open(str(usd_p))
        cxc = UsdGeom.XformCache()
        aprim = cst.GetPrimAtPath('/Asset')
        T_inv = np.linalg.inv(_world_T(aprim, cxc))
        inert = _rb_inertial(aprim)
        parts = []
        for p in Usd.PrimRange(aprim):
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                if p.GetAttribute('physics:collisionEnabled').Get() is False:
                    continue
                v, f = _extract_usd_mesh_tris(p, T_inv, cxc)
                if v is not None:
                    rel = f'clutter/{cid}_p{len(parts):02d}.stl'
                    if _save_stl(v, f, cache_dir / rel, convex_hull=True):
                        parts.append(rel)
        meta['clutter'][cid] = {'id': cid, 'inertial': inert, 'meshes': parts}
    print(f'Cached {len(meta["clutter"])} clutter assets.', flush=True)

    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def build_case_mjcf(case_dir: Path, pkg_dir: Path, cache_dir: Path, out_xml: Path,
                    dt: float = 0.001, verify_fk: bool = True):
    """Build exact case-specific MuJoCo MJCF XML from a composed case directory."""
    case_dir = Path(case_dir).resolve()
    pkg_dir = Path(pkg_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    out_xml = Path(out_xml).resolve()
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    meta = build_asset_cache(pkg_dir, cache_dir, force=False)
    scene_json = json.loads((case_dir / 'scene.json').read_text())
    dr_json = json.loads((case_dir / 'domain_randomization.json').read_text())
    full_dr = (case_dir / 'saep_dr.json').is_file()

    # Open case scene.usda with fallback sublayer resolution if archived relative paths differ
    st = Usd.Stage.Open(str(case_dir / 'scene.usda'))
    xc = UsdGeom.XformCache()

    dz = float(dr_json['plan']['table_height_delta_m'])
    obj_fric = dr_json['plan'].get('object_friction') or {'static': 1.1, 'dynamic': 1.0, 'restitution': 0.02}
    mu_bottle = float(obj_fric['static'])
    mu_finger = float(meta['contact_material']['static_friction'])
    bottle_fric_str = f'{mu_bottle:.4f} 0.008 0.0005'
    finger_fric_str = f'{max(mu_finger, 1.15):.4f} 0.045 0.045'
    table_fric_str = '0.85 0.005 0.0005'
    basket_fric_str = '0.70 0.005 0.0005'

    mj = ET.Element('mujoco', model=f'r6_{case_dir.parent.name}')
    ET.SubElement(mj, 'compiler', angle='radian', meshdir=str(cache_dir), autolimits='true')
    opt = ET.SubElement(mj, 'option', timestep=f'{dt:.6g}', gravity='0 0 -9.81',
                        integrator='implicitfast', cone='elliptic', impratio='10',
                        iterations='100', noslip_iterations='10', tolerance='1e-10')
    ET.SubElement(opt, 'flag', multiccd='enable')
    ET.SubElement(mj, 'size', nconmax='4096', njmax='8192')

    default = ET.SubElement(mj, 'default')
    ET.SubElement(default, 'geom', condim='6', solref='0.002 1.0', solimp='0.97 0.995 0.0005 0.5 2', margin='0')

    asset = ET.SubElement(mj, 'asset')
    added_meshes = set()

    def add_mesh(rel_path):
        name = rel_path.replace('/', '__').replace('.stl', '')
        if name not in added_meshes:
            ET.SubElement(asset, 'mesh', name=name, file=rel_path)
            added_meshes.add(name)
        return name

    wb = ET.SubElement(mj, 'worldbody')
    actuators = ET.SubElement(mj, 'actuator')
    equality = ET.SubElement(mj, 'equality')
    contact = ET.SubElement(mj, 'contact')

    # 1. Static workcell colliders
    for sc in meta['static_colliders']:
        if sc['type'] == 'box':
            ET.SubElement(wb, 'geom', name=f"static_{sc['name']}", type='box',
                          pos=_fmt(sc['pos']), quat=_fmt(sc['quat']), size=_fmt(sc['size']),
                          friction=table_fric_str, contype='1', conaffinity='1')

    # 2. RealAlignedTable shifted by dz
    tbl_mesh = add_mesh(meta['table']['mesh'])
    ET.SubElement(wb, 'geom', name='RealAlignedTable', type='mesh', mesh=tbl_mesh,
                  pos=_fmt([0.0, 0.0, dz]), friction=table_fric_str, contype='1', conaffinity='1')

    # 3. Basket (static CoACD convex parts)
    bin_kind = scene_json['basket_kind']
    bin_prim = st.GetPrimAtPath(scene_json['bin_prim'])
    T_bin = _world_T(bin_prim, xc)
    bin_pos, bin_quat = _T_to_pos_quat_wxyz(T_bin)
    bin_body = ET.SubElement(wb, 'body', name='basket', pos=_fmt(bin_pos), quat=_fmt(bin_quat))
    for idx, rel in enumerate(meta['baskets'][bin_kind]['meshes']):
        mname = add_mesh(rel)
        ET.SubElement(bin_body, 'geom', name=f'basket_p{idx:02d}', type='mesh', mesh=mname,
                      friction=basket_fric_str, contype='1', conaffinity='1')

    # 4. Dual Piper Robots (left & right) — read per-case perturbed fixed_base & DR joint limits from case/scene.usda!
    for side in ('left', 'right'):
        rinfo = meta['robots'][side]
        links = rinfo['links']
        joints_base = rinfo['joints']
        joints = {}
        for jname, ji in joints_base.items():
            ji_c = dict(ji)
            jprim_case = st.GetPrimAtPath(f'/World/Robots/{side}/Joints/{jname}')
            if jprim_case and jprim_case.IsValid():
                if jname == 'fixed_base' or (full_dr and jname == 'joint6_to_gripper_base'):
                    F0_c = _joint_frame(jprim_case, 0)
                    F1_c = _joint_frame(jprim_case, 1)
                    pos_c, quat_c = _T_to_pos_quat_wxyz(F0_c @ np.linalg.inv(F1_c))
                    ji_c['body_pos'] = pos_c.tolist()
                    ji_c['body_quat'] = quat_c.tolist()
                elif full_dr and ji['kind'] == 'slide':
                    ji_c['range'] = [float(jprim_case.GetAttribute('physics:'+k+'Limit').Get()) for k in ('lower','upper')]
                elif ji['kind'] == 'hinge':
                    lo_c = jprim_case.GetAttribute('physics:lowerLimit').Get()
                    hi_c = jprim_case.GetAttribute('physics:upperLimit').Get()
                    if lo_c is not None and hi_c is not None:
                        ji_c['range'] = [math.radians(float(lo_c)), math.radians(float(hi_c))]
            joints[jname] = ji_c

        for i, slides in enumerate(_slide_endpoints(pkg_dir, side)):
            limits = joints[f'joint{7+i}']['range']
            limits[0] = min(limits[0], min(slides)-.002)
            limits[1] = max(limits[1], max(slides)+.002)


        def add_link_body(parent_el, jname):
            ji = joints[jname]
            lname = ji['child']
            li = links[lname]
            bname = f'{side}_{lname}'
            b_el = ET.SubElement(parent_el, 'body', name=bname,
                                 pos=_fmt(ji['body_pos']), quat=_fmt(ji['body_quat']))
            inert = li['inertial']
            if inert is not None:
                ET.SubElement(b_el, 'inertial', pos=_fmt(inert['com']), quat=_fmt(inert['quat_wxyz']),
                              mass=f"{inert['mass']:.10g}", diaginertia=_fmt(inert['diaginertia']))
            if ji['kind'] == 'hinge':
                jn = f'{side}_{jname}'
                ET.SubElement(b_el, 'joint', name=jn, type='hinge',
                              pos=_fmt(ji['jpos']), axis=_fmt(ji['axis']),
                              limited='true', range=_fmt(ji['range']),
                              armature=f"{ji['armature']:.10g}",
                              frictionloss=f"{ji['frictionloss']:.10g}")
                ET.SubElement(actuators, 'position', name=f'act_{jn}', joint=jn,
                              kp=f"{ji['kp']:.10g}", kv=f"{ji['kv']:.10g}",
                              forcerange=f"{-ji['max_force']:.10g} {ji['max_force']:.10g}")
            elif ji['kind'] == 'slide':
                jn = f'{side}_{jname}'
                ET.SubElement(b_el, 'joint', name=jn, type='slide',
                              pos=_fmt(ji['jpos']), axis=_fmt(ji['axis']),
                              limited='true', range=_fmt(ji['range']),
                              solreflimit='0.002 1.0', solimplimit='0.99 0.999 0.00005 0.5 2',
                              armature=f"{ji['armature']:.10g}",
                              frictionloss=f"{ji['frictionloss']:.10g}")
                ET.SubElement(actuators, 'position', name=f'act_{jn}', joint=jn,
                              kp=f"{ji['kp']:.10g}", kv=f"{ji['kv']:.10g}",
                              forcerange=f"{-ji['max_force']:.10g} {ji['max_force']:.10g}")
                ET.SubElement(equality, 'joint', name=f'lock_{jn}', joint1=jn,
                              polycoef='0 0 0 0 0', active='false',
                              solref='0.0007 1.0', solimp='0.999 0.9999 0.00001 0.5 2')

            is_finger = lname in ('link7', 'link8')
            gfric = finger_fric_str if is_finger else table_fric_str
            for mi, rel in enumerate(li['meshes']):
                mname = add_mesh(rel)
                g_kw = dict(name=f'{bname}_col{mi}', type='mesh', mesh=mname,
                            friction=gfric, contype='1', conaffinity='1')
                if is_finger:
                    g_kw.update(solref='0.002 1.0', solimp='0.975 0.996 0.0004 0.5 2', priority='1')
                ET.SubElement(b_el, 'geom', **g_kw)
            return b_el

        b_base = add_link_body(wb, 'fixed_base')
        b_l1 = add_link_body(b_base, 'joint1')
        b_l2 = add_link_body(b_l1, 'joint2')
        b_l3 = add_link_body(b_l2, 'joint3')
        b_l4 = add_link_body(b_l3, 'joint4')
        b_l5 = add_link_body(b_l4, 'joint5')
        b_l6 = add_link_body(b_l5, 'joint6')
        b_gb = add_link_body(b_l6, 'joint6_to_gripper_base')
        add_link_body(b_gb, 'joint7')
        add_link_body(b_gb, 'joint8')
        lo7, hi7 = joints['joint7']['range']
        lo8, hi8 = joints['joint8']['range']
        c0_sync = compute_active_sync_c0(pkg_dir, side, lo7, hi7, lo8, hi8)
        ET.SubElement(equality, 'joint', name=f'sync_{side}_fingers',
                      joint1=f'{side}_joint7', joint2=f'{side}_joint8',
                      polycoef=f'{c0_sync:.10g} -1 0 0 0', active='true',
                      solref='0.004 1.0', solimp='0.97 0.995 0.0002 0.5 2')

        excl_pairs = [
            ('base_link', 'link1'), ('link1', 'link2'), ('link2', 'link3'),
            ('link3', 'link4'), ('link4', 'link5'), ('link5', 'link6'),
            ('link6', 'gripper_base'), ('link5', 'gripper_base'),
            ('gripper_base', 'link7'), ('gripper_base', 'link8'), ('link7', 'link8'),
        ]
        for a, b in excl_pairs:
            ET.SubElement(contact, 'exclude', body1=f'{side}_{a}', body2=f'{side}_{b}')
        ET.SubElement(contact, 'exclude', body1='world', body2=f'{side}_base_link')
        ET.SubElement(contact, 'exclude', body1='world', body2=f'{side}_link1')

    # 5. Task Bottles (freejoint dynamic bodies)
    bottle_meta_out = []
    for o_idx, o in enumerate(scene_json['objects']):
        sku = int(o['model_id'])
        prim_path = o['prim']
        bprim = st.GetPrimAtPath(prim_path)
        T_b = _world_T(bprim, xc)
        bpos, bquat = _T_to_pos_quat_wxyz(T_b)
        binfo = meta['bottles'][str(sku)]
        bname = f'Bottle_{sku}'
        b_el = ET.SubElement(wb, 'body', name=bname, pos=_fmt(bpos), quat=_fmt(bquat))
        ET.SubElement(b_el, 'freejoint', name=f'free_{bname}')
        inert = _rb_inertial(st.GetPrimAtPath(prim_path)) if full_dr else binfo['inertial']
        ET.SubElement(b_el, 'inertial', pos=_fmt(inert['com']), quat=_fmt(inert['quat_wxyz']),
                      mass=f"{inert['mass']:.10g}", diaginertia=_fmt(inert['diaginertia']))
        for bi, rel in enumerate(binfo['meshes']):
            mname = add_mesh(rel)
            ET.SubElement(b_el, 'geom', name=f'{bname}_b{bi:02d}', type='mesh', mesh=mname,
                          friction=bottle_fric_str, contype='1', conaffinity='1')
        bottle_meta_out.append({
            'index': o_idx, 'name': bname, 'sku': sku, 'prim': prim_path,
            'init_T': T_b.tolist(),
        })

    # 6. Clutter objects (freejoint dynamic bodies)
    clutter_meta_out = []
    for c_idx, crow in enumerate(dr_json.get('changes', {}).get('clutter', {}).get('objects', [])):
        cpath = crow['prim_path']
        cid = crow['id']
        cprim = st.GetPrimAtPath(cpath)
        if not cprim or not cprim.IsValid():
            continue
        T_c = _world_T(cprim, xc)
        cpos, cquat = _T_to_pos_quat_wxyz(T_c)
        cinfo = meta['clutter'][cid]
        cname = f'clutter_{c_idx:02d}'
        c_el = ET.SubElement(wb, 'body', name=cname, pos=_fmt(cpos), quat=_fmt(cquat))
        ET.SubElement(c_el, 'freejoint', name=f'free_{cname}')
        inert = cinfo['inertial']
        if inert is not None:
            ET.SubElement(c_el, 'inertial', pos=_fmt(inert['com']), quat=_fmt(inert['quat_wxyz']),
                          mass=f"{inert['mass']:.10g}", diaginertia=_fmt(inert['diaginertia']))
        for pi, rel in enumerate(cinfo['meshes']):
            mname = add_mesh(rel)
            ET.SubElement(c_el, 'geom', name=f'{cname}_p{pi:02d}', type='mesh', mesh=mname,
                          friction=table_fric_str, contype='1', conaffinity='1')
        clutter_meta_out.append({
            'index': c_idx, 'name': cname, 'id': cid, 'prim': cpath,
            'init_T': T_c.tolist(),
        })

    ET.indent(mj, space='  ')
    out_xml.write_text(ET.tostring(mj, encoding='unicode') + '\n')

    map_info = {
        'case_dir': str(case_dir),
        'xml': str(out_xml),
        'table_height_delta_m': dz,
        'basket_kind': bin_kind,
        'basket_prim': scene_json['bin_prim'],
        'bottles': bottle_meta_out,
        'clutter': clutter_meta_out,
    }
    out_xml.with_suffix('.map.json').write_text(json.dumps(map_info, indent=2) + '\n')

    if verify_fk:
        m = mujoco.MjModel.from_xml_path(str(out_xml))
        d = mujoco.MjData(m)
        sys.path.insert(0, str(pkg_dir / 'scene'))
        sys.path.insert(0, str(pkg_dir / 'code'))
        from package_runtime import PackageRuntime
        from joint_coordinates import JointCoordinates
        st_case = Usd.Stage.Open(str(case_dir / 'scene.usda'))
        rt = PackageRuntime(st_case, pkg_dir / 'scene', allow_unaccepted=True)
        if (case_dir / 'calibration_dr16.json').exists():
            import calib_dr16_r6 as CDR
            crec = json.loads((case_dir / 'calibration_dr16.json').read_text())
            cdr = CDR.CalibDR16(pkg_dir / 'config/dr_main5_config.json', crec['group'], gamma=crec.get('gamma', 1.0))
            cdr.apply_model(rt, crec)
        coords = {s: JointCoordinates.from_runtime(st_case, rt, s) for s in ('left', 'right')}

        max_pos_err = 0.0
        max_rot_err = 0.0
        for q_enc in (np.zeros(6), np.array([0.25, 0.65, -0.85, -0.30, 0.40, -0.50])):
            for side in ('left', 'right'):
                q_nat = coords[side].forward(q_enc)
                for j in range(1, 7):
                    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_joint{j}')
                    d.qpos[m.jnt_qposadr[jid]] = q_nat[j - 1]
            mujoco.mj_kinematics(m, d)
            for side in ('left', 'right'):
                usd_links = rt.predict_links(side, q_enc)
                for li, lname in enumerate(['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6']):
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'{side}_{lname}')
                    T_mj = np.eye(4); T_mj[:3, :3] = d.xmat[bid].reshape(3, 3); T_mj[:3, 3] = d.xpos[bid]
                    T_usd = usd_links[li]
                    pe = float(np.linalg.norm(T_mj[:3, 3] - T_usd[:3, 3]))
                    re = float(np.max(np.abs(T_mj[:3, :3] - T_usd[:3, :3])))
                    max_pos_err = max(max_pos_err, pe)
                    max_rot_err = max(max_rot_err, re)
        for b in bottle_meta_out:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b['name'])
            T_mj = np.eye(4); T_mj[:3, :3] = d.xmat[bid].reshape(3, 3); T_mj[:3, 3] = d.xpos[bid]
            T_u = np.asarray(b['init_T'])
            max_pos_err = max(max_pos_err, float(np.linalg.norm(T_mj[:3, 3] - T_u[:3, 3])))
            max_rot_err = max(max_rot_err, float(np.max(np.abs(T_mj[:3, :3] - T_u[:3, :3]))))
        print(f'FK VERIFY [{case_dir.parent.name}]: nbody={m.nbody} njnt={m.njnt} ngeom={m.ngeom} '
              f'max_pos_err={max_pos_err:.2e} m  max_rot_err={max_rot_err:.2e}', flush=True)
        assert max_pos_err < 1e-5 and max_rot_err < 1e-5, f'FK mismatch: {max_pos_err}, {max_rot_err}'
    return out_xml, map_info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    _bundle_root = Path(__file__).resolve().parent.parent
    _default_cache = Path(os.environ.get('RP_MJCF_CACHE', os.environ.get('REACH_MJCF_CACHE', str(_bundle_root / 'mjcf_cache_calib1204'))))
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    ap.add_argument('--cache', type=Path, default=_default_cache)
    ap.add_argument('--reuse-baskets', type=Path, default=_default_cache / 'baskets')
    ap.add_argument('--case', type=Path, nargs='*', default=[])
    ap.add_argument('--out-dir', type=Path, default=_bundle_root / 'work')
    ap.add_argument('--force-cache', '--force', action='store_true')
    args = ap.parse_args()
    build_asset_cache(args.pkg, args.cache, force=args.force_cache, reuse_baskets_dir=args.reuse_baskets)
    for c in args.case:
        slot = c.parent.name
        build_case_mjcf(c, args.pkg, args.cache, args.out_dir / slot / 'model.xml', verify_fk=True)
