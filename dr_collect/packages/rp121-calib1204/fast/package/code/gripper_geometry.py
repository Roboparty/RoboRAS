"""Undo the R5 independent finger mesh offsets, preserving the joint assembly."""
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

MARKER = 'ras:r5FingerOffsetRemoved'


def _world(prim):
    return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T


def restore_finger_assembly(stage, scene_root):
    """Author inverse offsets on visual+collision meshes exactly once per stage.

    The pinned source USD/calibration is read-only. Call before physics starts;
    composed cases persist the override and marker in their own USD layer.
    """
    scene_root = Path(scene_root)
    source = scene_root / 'calibration/correction.json'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = json.loads((scene_root / 'manifest.json').read_text())
    if manifest['calibration_files']['calibration/correction.json'] != digest:
        raise ValueError('Finger correction checksum mismatch')
    config = json.loads(source.read_text())['finger_geometry_r5']
    if set(config['left']) != {'link7', 'link8'}:
        raise ValueError('Unexpected left-finger correction set')
    if any(row.get('applied') for row in config.get('right', {}).values()):
        raise ValueError('Unexpected applied independent right-finger correction')
    marker_value = 'inverse-r5-finger-offset-v1:' + digest
    changes, already, pending = [], [], []
    for name in ('link7', 'link8'):
        row = config['left'][name]
        if not row.get('applied') or not row.get('check_gate_pass'):
            raise ValueError('Expected applied R5 left-finger offset')
        delta = np.asarray(row['T_body_delta'], dtype=float)
        if delta.shape != (4, 4) or not np.isfinite(delta).all() or not np.allclose(delta[3], [0, 0, 0, 1]):
            raise ValueError('Invalid finger offset transform')
        body = stage.GetPrimAtPath('/World/Robots/left/' + name)
        meshes = [p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Mesh)]
        if len(meshes) != 2:
            raise ValueError('Expected one visual and one collision mesh for ' + name)
        B = _world(body)
        for mesh in meshes:
            path = str(mesh.GetPath())
            marker = mesh.GetAttribute(MARKER)
            if marker and marker.Get():
                if marker.Get() != marker_value:
                    raise ValueError('Incompatible finger-repair marker: ' + path)
                already.append(path)
                continue
            old = _world(mesh)
            desired = B @ np.linalg.inv(delta) @ np.linalg.inv(B) @ old
            pending.append((mesh, desired))
            changes.append({'path': path, 'T_world_before': old.tolist(),
                            'T_world_after': desired.tolist(), 'removed_T_body_delta': delta.tolist()})
    for mesh, desired in pending:
        local = np.linalg.inv(_world(mesh.GetParent())) @ desired
        xf = UsdGeom.Xformable(mesh)
        attr = mesh.GetAttribute('xformOp:transform:gripperAssembly')
        op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp(opSuffix='gripperAssembly')
        op.Set(Gf.Matrix4d(local.T.tolist()))
        xf.SetXformOpOrder([op], resetXformStack=False)
        mesh.CreateAttribute(MARKER, Sdf.ValueTypeNames.String, custom=True).Set(marker_value)
    return {'schema': 'r6-finger-assembly-repair/1', 'source_correction_sha256': digest,
            'scope': 'remove independent left visual/collision finger offsets; preserve bodies, joints, cameras and shared mounts',
            'changed': changes, 'already_repaired': already}
