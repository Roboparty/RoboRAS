"""Session-layer visual replacement for the shipped 20-deg Piper wrist D435 bracket.

Replaces the legacy 27-deg printed mount mesh in `/World/Robots/{side}/link6/`
with the tessellated shipped 20-deg STEP bracket (`wrist_mount_20deg_shipped.npz`),
keeping the existing `White_printed_mount` material binding intact, and aligns
the D435 visual body/glass/lens meshes flush onto the 20-deg bracket's 45 mm
mounting face without touching the calibrated `UsdGeom.Camera` extrinsics.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

DEFAULT_ASSET_NPZ = Path(__file__).resolve().parent / 'assets' / 'wrist_mount_20deg_shipped.npz'
_ASSET_CACHE: dict[Path, dict[str, np.ndarray]] = {}


def _load_asset(npz_path: Path) -> dict[str, np.ndarray]:
    resolved = Path(npz_path).resolve()
    cached = _ASSET_CACHE.get(resolved)
    if cached is not None:
        return cached
    with np.load(resolved, allow_pickle=False) as data:
        loaded = {k: np.array(data[k]) for k in data.files}
    _ASSET_CACHE[resolved] = loaded
    return loaded


def _local_mat4(prim: Usd.Prim) -> np.ndarray:
    """Return column-vector 4x4 local transform M (`v_parent = M @ v_local`)."""
    xf = UsdGeom.Xformable(prim)
    mat = xf.GetLocalTransformation()
    return np.asarray(mat, dtype=np.float64).T


def _set_local_mat4(prim: Usd.Prim, mat: np.ndarray, *, preferred_suffix: Optional[str] = None) -> None:
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    gf_mat = Gf.Matrix4d(np.asarray(mat, dtype=np.float64).T.tolist())
    for op in ops:
        if op.GetOpType() == UsdGeom.XformOp.TypeTransform and (
            preferred_suffix is None or op.GetOpName().endswith(preferred_suffix)
        ):
            if len(ops) == 1:
                op.Set(gf_mat)
                return
    xf.ClearXformOpOrder()
    if preferred_suffix:
        new_op = xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, opSuffix=preferred_suffix)
    else:
        new_op = xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
    new_op.Set(gf_mat)


def apply_shipped_wrist_mount_visuals(
    stage: Usd.Stage,
    asset_npz: Optional[Path] = None,
    mode: Optional[str] = None,
) -> dict:
    """Apply the shipped 20-deg wrist bracket & D435 visual alignment in SessionLayer."""
    active_mode = (mode if mode is not None else os.environ.get('RP_WRIST_MOUNT_VISUAL', 'shipped')).strip().lower()
    if active_mode in ('legacy', 'off', '0', 'false', 'none'):
        return {'applied': False, 'mode': active_mode}

    npz_path = Path(asset_npz) if asset_npz is not None else DEFAULT_ASSET_NPZ
    if not npz_path.is_file():
        raise FileNotFoundError(f'Missing baked shipped wrist mount asset: {npz_path}')

    asset = _load_asset(npz_path)
    pts_np = np.asarray(asset['points'], dtype=np.float32)
    counts_vt = Vt.IntArray(asset['face_vertex_counts'].astype(np.int32).tolist())
    indices_vt = Vt.IntArray(asset['face_vertex_indices'].astype(np.int32).tolist())
    pts_vt = Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in pts_np])
    normals_np = np.asarray(asset['normals'], dtype=np.float32)
    normals_vt = Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in normals_np])
    bmin = pts_np.min(axis=0)
    bmax = pts_np.max(axis=0)
    extent_vt = Vt.Vec3fArray([
        Gf.Vec3f(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        Gf.Vec3f(float(bmax[0]), float(bmax[1]), float(bmax[2])),
    ])
    T_l6_d435_new = np.asarray(asset['T_l6_d435_visual'], dtype=np.float64)

    updated = {}
    for side in ('left', 'right'):
        l6_path = f'/World/Robots/{side}/link6'
        mount_xform = stage.GetPrimAtPath(f'{l6_path}/{side}_nominal_CAD_wrist_mount')
        if not mount_xform.IsValid():
            raise RuntimeError(f'Missing wrist mount prim: {l6_path}/{side}_nominal_CAD_wrist_mount')

        mesh_prim = next((c for c in mount_xform.GetChildren() if c.IsA(UsdGeom.Mesh)), None)
        if mesh_prim is None:
            raise RuntimeError(f'Missing child UsdGeom.Mesh under {mount_xform.GetPath()}')

        # Set parent Xform to identity (baked points are in link6 meters) and preserve material binding.
        _set_local_mat4(mount_xform, np.eye(4, dtype=np.float64), preferred_suffix='alignedRender')
        mesh = UsdGeom.Mesh(mesh_prim)
        mesh.GetPointsAttr().Set(pts_vt)
        mesh.GetFaceVertexCountsAttr().Set(counts_vt)
        mesh.GetFaceVertexIndicesAttr().Set(indices_vt)
        mesh.GetNormalsAttr().Set(normals_vt)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.GetExtentAttr().Set(extent_vt)
        mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

        # Align ONLY the visual D435 body/glass/lenses onto the 20-deg bracket face;
        # never touch `cam_{side}_wrist` or `cam_{side}_wrist/cam_{side}_wrist`.
        body_prim = stage.GetPrimAtPath(f'{l6_path}/cam_{side}_wrist_D435_official_body')
        if not body_prim.IsValid():
            raise RuntimeError(f'Missing D435 body prim: {l6_path}/cam_{side}_wrist_D435_official_body')
        T_l6_d435_old = _local_mat4(body_prim)
        delta_l6 = T_l6_d435_new @ np.linalg.inv(T_l6_d435_old)

        visual_names = [
            f'cam_{side}_wrist_D435_official_body',
            f'cam_{side}_wrist_optical_glass_nominal',
            f'cam_{side}_wrist_lens_0',
            f'cam_{side}_wrist_lens_1',
            f'cam_{side}_wrist_lens_2',
            f'cam_{side}_wrist_lens_3',
        ]
        for vname in visual_names:
            vp = stage.GetPrimAtPath(f'{l6_path}/{vname}')
            if vp.IsValid():
                _set_local_mat4(vp, delta_l6 @ _local_mat4(vp))
        marker = mount_xform.GetAttribute('ras:sim2realBracket6DofApplied')
        if marker:
            marker.Set(False)
        updated[side] = {
            'mount_mesh': str(mesh_prim.GetPath()),
            'vertex_count': int(len(pts_np)),
        }

    return {'applied': True, 'mode': active_mode, 'sides': updated}
