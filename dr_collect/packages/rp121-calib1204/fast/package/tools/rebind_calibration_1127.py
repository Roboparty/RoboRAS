"""Rebind a frozen RAS-Scene r6 collection package to the 2026-11-27 Piper calibration.

Source: haoyang's frozen r6 package (scene bound to fullcal-papermap-20261125, manifest 1fb90d53...,
plus the r5 camera/chain candidate in calibration/correction.json).
Target: fullcal-papermap-20261127 (manifest ac1625a5...), solved from real-robot captures taken on
2026-11-27 after the head camera moved (0.74 deg / 8 mm) and the wrist cameras were remounted.

What changes (everything else, including code, assets, controller A/B, gripper and DR, is byte-identical):
  * scene/calibration/runtime_model.json  <- exact field subset of the 11-27 MODEL.json
  * scene/calibration/source-manifest.upstream.json <- 11-27 manifest bytes
  * scene/calibration/source-manifest.json <- 11-27 manifest + the same control-parameter edits haoyang
    applied to the 11-25 manifest (250 Hz, 4 ms, 3/15/500 limits); verified, not retyped
  * scene/package_runtime.py: PIN / source-manifest digest; the r5 'arms' camera/chain candidate
    (solved against the 11-25 package) is no longer applied; wrist Brown K/D = package K plus the
    fitted k1,k2,k3 of the selected solve (same rule that produced the r5 K/D, verified on 11-25)
  * USD robot layers: fixed_base and joint1..6 local frames re-authored from 11-27 candidate bases /
    origins (r6 hard-codes link geometry in joint frames; JointCoordinates only absorbs axis angles);
    joint1..6 native limits re-derived with the RAS prepare_stage rule (verified on the 11-25 scene);
    initial articulation state set to the authored home drive targets
  * head camera pose N @ head_T(11-27) @ CV_TO_GL; wrist camera mounts follow link6 via the runtime;
    wrist OpenCV pinhole + square-pixel aperture attributes from the 11-27 intrinsics
  * calibration/correction.json is kept byte-identical: code/gripper_geometry.restore_finger_assembly
    reads its r5 finger records and checks its digest. Gripper/finger geometry is unchanged.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

OLD_PIN = '1fb90d53e2efaffeaf63c6b6dd8803b42dfc31f8ab422a2581954338d0101bca'
NEW_PIN = 'ac1625a5fd80f78677b8d27ca173e0e3701314f0169980c4628aec70a87dde6a'
OLD_SOURCE = '968676c7482aeed0391909fb7fe0ab5b7bbd7d5673452eca8502a88907181c3d'
OLD_RUNTIME_MODEL = '888ba8181a83a6a5459fe2a6df3a180da58a8396e6df0213dec3b3f0eec79ab9'
SOURCE_RELEASES = {  # frozen release-manifest digests (match the 2301 / 2223 git handoffs)
    '999628dc601a47aeccc8d2d6f29527effe88cf8141ee433e310c436bbbd2d780': '2301-haoyang-ras-p95-248',
    '8c230347b8f759ae306d43a3b6f1b287ce444ab8b8129fc667387dd1827289dc': '2223-haoyang-ras-cruise190',
    # junhan 0002-junhan-rp121-collection: haoyang's two speeds + zengxiang 16-dim calibration DR (the required "domain")
    '4b51676c32e1945fa93d64c88ae1f8e6ac78fbd7277d1da8fd2b1684c7fd7e7a': '0002-junhan-rp121-collection/RP121场景最新修复采集代码/快',
    'd051087e8570a85ab30b6ec71b5943b12d679263b8e5801aedb7f6fc240e568b': '0002-junhan-rp121-collection/RP121场景最新修复采集代码/中',
}
EXPECTED_CHANGED = {'assembly.json', 'calibration/runtime_model.json', 'calibration/source-manifest.json',
                    'calibration/source-manifest.upstream.json', 'cameras.json', 'layers/robot_left.usdc',
                    'layers/robot_right.usdc', 'manifest.json', 'package_runtime.py', 'provenance.json', 'scene.usdc'}
FIELDS = ['schema', 'units', 'baseline', 'candidate_origins', 'candidate_bases', 'layer_frozen', 'zero_indices']
CV_TO_GL = np.diag([1., -1., -1., 1.])
HOME_WIDTH_MM = dict(left=70., right=69.86)
SCENE_REVISION = 'r6-task-assets-calib1127-rebind-candidate'
DROP_ROOT_FILES = ('acceptance.json', 'release-manifest.without-archive-metadata.json')
LENS = ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6', 's1', 's2', 's3', 's4')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence of: {old[:80]!r}')
    return text.replace(old, new)


def wrist_distortion(model, side):
    m = model['layer_frozen']['arms'][side]['measurement']['intrinsic_delta']
    if len(m) != 7:
        raise ValueError('Unexpected wrist intrinsic layout')
    return [float(m[4]), float(m[5]), 0., 0., float(m[6])]


def pinhole(native, focal):
    K = np.asarray(native['K'], float)
    w, h = native['width'], native['height']
    f = (K[0, 0] + K[1, 1]) / 2
    return dict(focal_length=focal, horizontal_aperture=focal * w / f, vertical_aperture=focal * h / f,
                horizontal_aperture_offset=(w / 2 - K[0, 2]) * focal / f,
                vertical_aperture_offset=(K[1, 2] - h / 2) * focal / f,
                pinhole_K=[[f, 0., K[0, 2]], [0., f, K[1, 2]], [0., 0., 1.]],
                square_pixel_residual_px=float(max(abs(K[0, 0] - f), abs(K[1, 1] - f))))


def strongest_layer(attr):
    stack = attr.GetPropertyStack(Usd.TimeCode.Default())
    if not stack:
        raise ValueError('No authored opinion: ' + str(attr.GetPath()))
    return stack[0].layer


def edit(stage, attr):
    stage.SetEditTarget(Usd.EditTarget(strongest_layer(attr)))
    return attr


def frame(stage, joint_path, T):
    joint = UsdPhysics.Joint(stage.GetPrimAtPath(joint_path))
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    edit(stage, joint.GetLocalPos0Attr()).Set(Gf.Vec3f(*map(float, T[:3, 3])))
    edit(stage, joint.GetLocalRot0Attr()).Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))


def native_limits(model, side, semantic):
    """RAS unified_chain.prepare_stage rule: semantic + baseline offset + solved zero; joints 2/3 widened by |flex|+|gravity|.
    Verified to reproduce the frozen r6 USD limits from the raw 11-25 model to float32 precision."""
    b = model['baseline']['arms'][side]
    row = model['layer_frozen']['arms'][side]
    x, layout = np.asarray(row['x'], float), row['layout']
    pre, gravity = np.zeros(6), np.zeros(2)
    if 'zero' in layout:
        pre[model['zero_indices'][side]] = x[slice(*layout['zero'])]
    if 'gravity' in layout:
        gravity = x[slice(*layout['gravity'])]
    offset, flex = np.asarray(b['offset'], float), np.asarray(b['posture'], float)
    semantic = np.asarray(semantic, float)
    lo, hi = semantic[:, 0] + offset + pre, semantic[:, 1] + offset + pre
    lo[1:3] -= abs(flex) + abs(gravity)
    hi[1:3] += abs(flex) + abs(gravity)
    return np.degrees(lo), np.degrees(hi)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_subset(inputs, tag, manifest_sha, manifest_files):
    """The MODEL subset must be the one extract_model_subset.py produced from the manifest-listed MODEL.json."""
    prov = read(inputs / f'model_subset_{tag}.provenance.json')
    if prov['package_manifest_sha256'] != manifest_sha or prov['model_sha256'] != manifest_files['model/MODEL.json']:
        raise ValueError(f'{tag} MODEL subset is not bound to the calibration manifest')
    if prov['fields'] != FIELDS or sha(inputs / f'model_subset_{tag}.json') != prov['subset_sha256']:
        raise ValueError(f'{tag} MODEL subset differs from its extraction record')
    subset = read(inputs / f'model_subset_{tag}.json')
    if list(subset) != FIELDS:
        raise ValueError('Model subset fields differ')
    return subset, prov


def check_inputs(inputs, source_scene):
    manifest_raw = (inputs / 'manifest_1127.json').read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != NEW_PIN:
        raise ValueError('11-27 manifest digest differs')
    old_raw = (source_scene / 'calibration/source-manifest.upstream.json').read_bytes()
    if hashlib.sha256(old_raw).hexdigest() != OLD_PIN:
        raise ValueError('Frozen upstream manifest is not the 11-25 package')
    files = {row['path']: row['sha256'] for row in json.loads(manifest_raw)['files']}
    old_files = {row['path']: row['sha256'] for row in json.loads(old_raw)['files']}
    for tag, listing in (('1127', files), ('1125', old_files)):
        for name, key in [(f'calibration_v2_{tag}.json', 'intact_profile/calibration_v2.json'),
                          (f'authored_cameras_{tag}.json', 'intact_profile/authored_cameras.json')]:
            if sha(inputs / name) != listing[key]:
                raise ValueError('Input differs from its calibration manifest: ' + name)
    for key in ('intact_profile/left_100.json', 'intact_profile/right_100.json'):
        if files[key] != sha(source_scene / 'calibration' / Path(key).name):
            raise ValueError('11-27 controller model differs from the frozen r6 controller: ' + key)
    subset, prov = check_subset(inputs, '1127', NEW_PIN, files)
    old_subset, old_prov = check_subset(inputs, '1125', OLD_PIN, old_files)
    if old_subset != read(source_scene / 'calibration/runtime_model.json'):
        raise ValueError('Frozen runtime_model.json is not the 11-25 MODEL subset; extraction rule unverified')
    return manifest_raw, subset, old_subset, prov


def check_rules_on_1125(inputs, source_scene, old_model, model):
    """Re-derive what the frozen 11-25 scene contains with the rules applied below; fail if any rule is off."""
    N = np.array(read(source_scene / 'assembly.json')['profile']['to_nominal'])
    corr = read(source_scene / 'calibration/correction.json')['arms']
    out = {}
    for side in ('left', 'right'):
        if old_model['layer_frozen']['intrinsics'][side]['K'] != corr[side]['K'] or wrist_distortion(old_model, side) != corr[side]['D']:
            raise ValueError('Package-K + intrinsic_delta[4:7] rule does not reproduce the r5 K/D: ' + side)
        nominal = []
        for m in (old_model, model):
            K = np.array(m['layer_frozen']['intrinsics'][side]['K'])
            d = m['layer_frozen']['arms'][side]['measurement']['intrinsic_delta']
            nominal.append([K[0, 0] / (1 + d[0]), K[1, 1] / (1 + d[1]), K[0, 2] - d[2], K[1, 2] - d[3]])
        if max(abs(a - b) for a, b in zip(*nominal)) > 1e-6:
            raise ValueError('Package K does not already contain intrinsic_delta[0:4] consistently: ' + side)
        out[side + '_nominal_fx_fy_cx_cy'] = nominal[1]
    cams = read(source_scene / 'cameras.json')
    head = {t: N @ np.array(read(inputs / f'calibration_v2_{t}.json')['head_T']) @ CV_TO_GL for t in ('1125', '1127')}
    residual = float(np.max(abs(head['1125'] - np.array(cams['high']['T_world_camera_gl']))))
    if residual > 1e-9:
        raise ValueError(f'Head formula does not reproduce the frozen head camera: {residual}')
    auth = {t: np.array(read(inputs / f'authored_cameras_{t}.json')['head']['T_world_camera_gl']) for t in ('1125', '1127')}
    cross = float(np.max(abs(head['1125'] @ np.linalg.inv(auth['1125']) - head['1127'] @ np.linalg.inv(auth['1127']))))
    if cross > 1e-6:
        raise ValueError(f'Head pose disagrees with authored_cameras across the two packages: {cross}')
    out.update(head_formula_residual_1125=residual, head_vs_authored_cameras_cross_check=cross,
               r5_wrist_KD_reproduced=True, package_K_contains_intrinsic_delta_0_4=True)
    return out, head['1127']


def rebind(source, out, inputs, label):
    source, out, inputs = Path(source).resolve(), Path(out).resolve(), Path(inputs).resolve()
    if out.exists():
        raise FileExistsError(out)
    src_scene = source / 'scene'
    source_release = sha(source / 'release-manifest.json')
    if source_release not in SOURCE_RELEASES:
        raise ValueError('Source is not one of the frozen 2301/2223 releases')
    for rel, digest in read(source / 'release-manifest.json')['files'].items():
        if sha(source / rel) != digest:
            raise ValueError('Frozen source file differs from its release manifest: ' + rel)
    for line in (src_scene / 'SHA256SUMS').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        if sha(src_scene / rel) != digest:
            raise ValueError('Frozen scene file differs from SHA256SUMS: ' + rel)
    manifest_raw, model, old_model, model_prov = check_inputs(inputs, src_scene)
    if sha(src_scene / 'calibration/source-manifest.json') != OLD_SOURCE or sha(src_scene / 'calibration/runtime_model.json') != OLD_RUNTIME_MODEL:
        raise ValueError('Source package is not the expected 11-25 r6 scene')
    rule_checks, head_world = check_rules_on_1125(inputs, src_scene, old_model, model)

    shutil.copytree(source, out, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in DROP_ROOT_FILES:
        if (out / name).exists():
            (out / name).unlink()
    for path in out.glob('config-*.json'):
        path.unlink()
    scene = out / 'scene'
    cal = scene / 'calibration'
    before = {rel: sha(scene / rel) for rel in [l.split('  ', 1)[1] for l in (src_scene / 'SHA256SUMS').read_text().splitlines()]}

    # 1. calibration files
    dump(cal / 'runtime_model.json', model)
    (cal / 'source-manifest.upstream.json').write_bytes(manifest_raw)
    old_src, old_up, new_up = read(src_scene / 'calibration/source-manifest.json'), read(src_scene / 'calibration/source-manifest.upstream.json'), json.loads(manifest_raw)
    expected = copy.deepcopy(old_up)
    expected['parameters']['control'] = old_src['parameters']['control']
    expected['upstream_calibration_manifest_sha256'] = OLD_PIN
    if expected != old_src:
        raise ValueError('Haoyang source-manifest edits are not limited to parameters.control')
    if new_up['parameters']['control'] != old_up['parameters']['control']:
        raise ValueError('11-27 upstream control parameters differ from 11-25; edit transfer is not mechanical')
    new_src = copy.deepcopy(new_up)
    new_src['parameters']['control'] = old_src['parameters']['control']
    new_src['upstream_calibration_manifest_sha256'] = NEW_PIN
    dump(cal / 'source-manifest.json', new_src)
    new_source_sha = sha(cal / 'source-manifest.json')

    # 2. runtime: new pins, no 11-25 r5 camera/chain candidate, fitted wrist Brown K/D
    runtime_path = scene / 'package_runtime.py'
    text = runtime_path.read_text()
    text = replace_once(text, f"PIN = '{OLD_PIN}'", f"PIN = '{NEW_PIN}'")
    text = replace_once(text, f"!='{OLD_SOURCE}'", f"!='{new_source_sha}'")
    start = text.index("        correction_path=self.root/'calibration/correction.json'\n")
    end_marker = "                self.model['layer_frozen']['intrinsics'][side].update(K=a['K'],D=a['D'])\n"
    end = text.index(end_marker) + len(end_marker)
    text = text[:start] + (
        "        correction_path=self.root/'calibration/correction.json'\n"
        "        # 2026-11-27 rebind: correction.json is the r5 record solved against the 11-25 package (1fb90d53...).\n"
        "        # Its 'arms' camera/chain candidate is NOT applied to this package. The file is kept byte-identical\n"
        "        # only for the r5 finger records read by code/gripper_geometry.restore_finger_assembly.\n"
        "        self.r5_camera_chain_candidate_applied=False\n"
        "        # Wrist Brown model = package K plus the fitted k1,k2,k3 of the selected solve (measurement.intrinsic_delta[4:7]),\n"
        "        # the same rule that produced the r5 K/D on 11-25. Real-robot inference does not undistort.\n"
        "        for side in ('left','right'):\n"
        "            m=self.model['layer_frozen']['arms'][side]['measurement']['intrinsic_delta']\n"
        "            self.model['layer_frozen']['intrinsics'][side]['D']=[float(m[4]),float(m[5]),0.,0.,float(m[6])]\n"
    ) + text[end:]
    text = replace_once(text, "source='Pinned package plus explicit correction.json candidate' if correction_path.exists() else 'Pinned package MODEL'",
                        "source=('Pinned 2026-11-27 package MODEL K plus fitted k1,k2,k3' if row['source'] in ('left','right') else 'Pinned 2026-11-27 package MODEL')")
    runtime_path.write_text(text)

    # 3. scene manifest (checked by PackageRuntime before any USD work)
    sm = read(scene / 'manifest.json')
    sm['calibration_files'].update({
        'calibration/runtime_model.json': sha(cal / 'runtime_model.json'),
        'calibration/source-manifest.json': new_source_sha,
        'calibration/source-manifest.upstream.json': NEW_PIN})
    sm.update(id='ras-rp-bottles-20261129-calib1127', source_manifest_sha256=new_source_sha,
              calibration_rebind=dict(from_upstream_manifest_sha256=OLD_PIN, to_upstream_manifest_sha256=NEW_PIN,
                                      r5_camera_chain_candidate_applied=False,
                                      correction_json_role='r5 finger records for restore_finger_assembly only'))
    dump(scene / 'manifest.json', sm)

    # 4. USD
    sys.path[:0] = [str(scene), str(out / 'code')]
    pr = load_module('package_runtime', scene / 'package_runtime.py')
    stage = Usd.Stage.Open(str(scene / 'scene.usdc'))
    root_layer = stage.GetRootLayer()
    robot_layers = {side: next(l for l in stage.GetLayerStack() if l.identifier.endswith(f'robot_{side}.usdc')) for side in ('left', 'right')}
    old_world = {}
    paths = {side: [f'/World/Robots/{side}/{n}' for n in ['base_link'] + [f'link{i}' for i in range(1, 9)] + ['gripper_base']] for side in ('left', 'right')}
    old_finger_targets = {}
    old_stage = Usd.Stage.Open(str(src_scene / 'scene.usdc'))
    for side in ('left', 'right'):
        for p in paths[side]:
            if old_stage.GetPrimAtPath(p):
                old_world[p] = pr.world(old_stage, p)
        for j in ('joint7', 'joint8'):
            old_finger_targets[(side, j)] = old_stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/{j}').GetAttribute('drive:linear:physics:targetPosition').Get()
    rt = pr.PackageRuntime(stage, scene, allow_unaccepted=True)
    cam_paths = {role: row['path'] for role, row in rt.cameras.items()}
    limit_record = {}
    for side in ('left', 'right'):
        semantic = np.asarray(rt.assembly['unified'][side]['semantic_limits'])[:6]
        frozen = np.array([[old_stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}').GetAttribute(f'physics:{k}Limit').Get() for i in range(1, 7)] for k in ('lower', 'upper')])
        lo25, hi25 = native_limits(old_model, side, semantic)
        if max(np.abs(lo25 - frozen[0]).max(), np.abs(hi25 - frozen[1]).max()) > 1e-4:
            raise ValueError('Joint-limit rule does not reproduce the frozen 11-25 USD limits')
        lo27, hi27 = native_limits(model, side, semantic)
        limit_record[side] = dict(old_deg=frozen.tolist(), new_deg=[lo27.tolist(), hi27.tolist()])
    old_cam = {role: pr.world(old_stage, p) for role, p in cam_paths.items()}
    for side in ('left', 'right'):
        layer = robot_layers[side]
        other = 'right' if side == 'left' else 'left'
        if layer.GetPrimAtPath(f'/World/Robots/{other}'):
            raise ValueError(f'robot_{side} layer unexpectedly holds specs for the {other} arm')
        root = f'/World/Robots/{side}'
        frame(stage, root + '/Joints/fixed_base', rt.N @ np.array(rt.model['candidate_bases'][side]))
        for i, O in enumerate(rt.model['candidate_origins'][side], 1):
            frame(stage, root + f'/Joints/joint{i}', np.array(O))
            prim = stage.GetPrimAtPath(root + f'/Joints/joint{i}')
            lo27, hi27 = limit_record[side]['new_deg'][0][i - 1], limit_record[side]['new_deg'][1][i - 1]
            edit(stage, prim.GetAttribute('physics:lowerLimit')).Set(float(lo27))
            edit(stage, prim.GetAttribute('physics:upperLimit')).Set(float(hi27))
        stage.SetEditTarget(Usd.EditTarget(layer))
        rt.apply_feedback(side, np.zeros(6), HOME_WIDTH_MM[side])  # also rewrites both wrist cameras
        for i in range(1, 7):  # initial articulation state = the authored home drive target
            prim = stage.GetPrimAtPath(root + f'/Joints/joint{i}')
            target = prim.GetAttribute('drive:angular:physics:targetPosition').Get()
            edit(stage, prim.GetAttribute('state:angular:physics:position')).Set(float(target))
        stray = layer.GetPrimAtPath(f'/World/Robots/{other}')
        if stray:  # update_cameras() also touched the other arm's camera; that arm is authored in its own layer
            batch = Sdf.BatchNamespaceEdit()
            batch.Add(Sdf.NamespaceEdit.Remove(stray.path))
            if not layer.Apply(batch):
                raise RuntimeError('Could not remove stray cross-arm spec ' + str(stray.path))
        rt.assembly['unified'][side]['base'] = (rt.N @ np.array(rt.model['candidate_bases'][side])).tolist()
    for side in ('left', 'right'):  # wrist cameras: author each in its own robot layer
        stage.SetEditTarget(Usd.EditTarget(robot_layers[side]))
        link = pr.world(stage, f'/World/Robots/{side}/link6')
        pr.set_world(stage, cam_paths[side + '_wrist'], rt.camera_from_link(side, link) @ CV_TO_GL)
    if np.max(abs(rt.N - np.array(read(src_scene / 'assembly.json')['profile']['to_nominal']))) != 0:
        raise ValueError('Runtime N differs from the frozen assembly')
    stage.SetEditTarget(Usd.EditTarget(strongest_layer(stage.GetPrimAtPath(cam_paths['high']).GetAttribute('xformOp:transform:packageRuntime'))))
    pr.set_world(stage, cam_paths['high'], head_world)
    # optics: native K/D from the runtime (head unchanged), square-pixel aperture with the original convention
    for role, row in rt.cameras.items():
        prim = stage.GetPrimAtPath(row['path'])
        K = np.asarray(row['native']['K'], float)
        D = list(row['native']['D']) + [0.] * 12
        values = dict(zip(LENS, D[:12]))
        values.update(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        if prim.GetAttribute('omni:lensdistortion:model').Get() != 'opencvPinhole':
            raise ValueError('Camera is not an OpenCV pinhole: ' + row['path'])
        for key, value in values.items():
            edit(stage, prim.GetAttribute('omni:lensdistortion:opencvPinhole:' + key)).Set(float(value))
        cam = UsdGeom.Camera(prim)
        ap = pinhole(row['native'], float(cam.GetFocalLengthAttr().Get()))
        edit(stage, cam.GetHorizontalApertureAttr()).Set(ap['horizontal_aperture'])
        edit(stage, cam.GetVerticalApertureAttr()).Set(ap['vertical_aperture'])
        edit(stage, cam.GetHorizontalApertureOffsetAttr()).Set(ap['horizontal_aperture_offset'])
        edit(stage, cam.GetVerticalApertureOffsetAttr()).Set(ap['vertical_aperture_offset'])
        row['authored_pinhole'] = ap
    stage.SetEditTarget(Usd.EditTarget(root_layer))
    edit(stage, stage.GetPrimAtPath('/World').GetAttribute('ras:sceneRevision')).Set(SCENE_REVISION)
    for side in ('left', 'right'):
        for j in ('joint7', 'joint8'):
            now = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/{j}').GetAttribute('drive:linear:physics:targetPosition').Get()
            if abs(now - old_finger_targets[(side, j)]) > 1e-9:
                raise ValueError('Home finger targets changed; gripper geometry must stay identical')
    targets = {root_layer.identifier, *(l.identifier for l in robot_layers.values())}
    stray_dirty = [l.identifier for l in Sdf.Layer.GetLoadedLayers() if l.dirty and l.identifier not in targets
                   and l.identifier != stage.GetSessionLayer().identifier and str(out) in l.identifier]
    if stray_dirty or stage.GetSessionLayer().rootPrims:
        raise ValueError(f'Edits landed outside root/robot layers: {stray_dirty}')
    for layer in [root_layer, *robot_layers.values()]:
        if layer.dirty and not layer.Save():
            raise RuntimeError('Failed to save ' + layer.identifier)
    for role, row in rt.cameras.items():
        row['T_world_camera_gl'] = pr.world(stage, row['path']).tolist()
        row['T_parent_camera_gl'] = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(row['path'])).GetLocalTransformation()).T.tolist()
    dump(scene / 'cameras.json', rt.cameras)
    rt.assembly['revision'] = 'r6-calib1127'
    dump(scene / 'assembly.json', rt.assembly)

    # 5. provenance, checksums, release manifest
    prov = read(scene / 'provenance.json')
    prov.update(robot_camera_source='fullcal-20261127 (r5 camera/chain candidate not applied)',
                source_manifest_sha256=NEW_PIN, source_model_sha256=model_prov['model_sha256'],
                runtime_model_note='Exact subset of the 11-27 MODEL.json fields (tools/extract_model_subset.py, MODEL digest bound to the manifest); solver observations omitted. Same rule on the 11-25 MODEL.json reproduces the frozen r6 runtime_model.json byte for byte.',
                calibration_rebind=dict(label=label, source_release_manifest_sha256=source_release, source_handoff=SOURCE_RELEASES[source_release],
                                        from_manifest_sha256=OLD_PIN, to_manifest_sha256=NEW_PIN, rule_checks_on_1125=rule_checks,
                                        head_camera='N @ calibration_v2.head_T(11-27) @ CV_TO_GL',
                                        wrist_brown_model='package K + layer_frozen.arms[side].measurement.intrinsic_delta[4:7] as k1,k2,k3',
                                        gripper_finger_geometry='unchanged (r4/r5 gripper mount and finger records kept)',
                                        hardware_commands_sent=0))
    dump(scene / 'provenance.json', prov)
    sums_rel = sorted(before)
    (scene / 'SHA256SUMS').write_text(''.join(f'{sha(scene / rel)}  {rel}\n' for rel in sums_rel))
    changed = sorted(rel for rel in sums_rel if sha(scene / rel) != before[rel])
    if set(changed) != EXPECTED_CHANGED:
        raise ValueError(f'Changed scene files differ from the planned set: {sorted(set(changed) ^ EXPECTED_CHANGED)}')

    release_path = out / 'release-manifest.json'
    release = read(release_path)
    release['release_id'] = release['release_id'] + '-calib1127-20261202'
    tool_rel = 'tools/rebind_calibration_1127.py'
    shutil.copy2(Path(__file__).resolve(), out / tool_rel)
    allowed = {'scene/' + rel for rel in changed} | {'scene/SHA256SUMS'}
    for rel in list(release['files']):
        if not (out / rel).is_file():
            raise ValueError('Release file missing after rebind: ' + rel)
        digest = sha(out / rel)
        if digest != release['files'][rel]:
            if rel not in allowed:
                raise ValueError('Unexpected changed release file: ' + rel)
            release['files'][rel] = digest
    release['files'][tool_rel] = sha(out / tool_rel)
    release['calibration_rebind'] = dict(from_release_manifest_sha256=sha(source / 'release-manifest.json'),
                                         to_calibration_manifest_sha256=NEW_PIN)
    dump(release_path, release)
    return dict(out=str(out), changed_scene_files=changed, release_id=release['release_id'],
                release_manifest_sha256=sha(release_path), source_manifest_sha256=new_source_sha,
                joint_limits_deg=limit_record, rule_checks_on_1125=rule_checks)


def verify(out, source, inputs):
    """Fresh-process checks of the SAVED package, then a separate feedback-replay check in the session layer."""
    out, source, inputs = Path(out).resolve(), Path(source).resolve(), Path(inputs).resolve()
    scene = out / 'scene'
    sys.path[:0] = [str(scene), str(out / 'code'), str(out / 'tools')]
    pr = load_module('package_runtime', scene / 'package_runtime.py')
    jc = load_module('joint_coordinates', out / 'code/joint_coordinates.py')
    gg = load_module('gripper_geometry', out / 'code/gripper_geometry.py')
    rc = load_module('release_contract', out / 'tools/release_contract.py')
    release = rc.load_release(out)
    stage = Usd.Stage.Open(str(scene / 'scene.usdc'))
    old_stage = Usd.Stage.Open(str(source / 'scene/scene.usdc'))
    rt = pr.PackageRuntime(stage, scene, allow_unaccepted=True)
    cams_json = read(scene / 'cameras.json')
    names = ['base_link'] + [f'link{i}' for i in range(1, 9)] + ['gripper_base']
    report = dict(release_id=release['release_id'], release_manifest_sha256=release['source_manifest_sha256'], arms={}, persisted={})
    per = report['persisted']

    # (a) persisted state, read before any runtime write
    worst = dict(link=0., wrist_camera=0., drive_state_deg=0., lens=0., aperture=0., cameras_json=0.)
    for side in ('left', 'right'):
        coords = jc.JointCoordinates.from_runtime(stage, rt, side)
        native_home = np.degrees(coords.forward(np.zeros(6)))
        links = rt.predict_links(side, np.zeros(6))
        for n, T in zip(['base_link'] + [f'link{i}' for i in range(1, 7)], links):
            worst['link'] = max(worst['link'], float(np.max(abs(pr.world(stage, f'/World/Robots/{side}/{n}') - T))))
        cam = pr.world(stage, rt.cameras[side + '_wrist']['path'])
        worst['wrist_camera'] = max(worst['wrist_camera'], float(np.max(abs(cam - rt.camera_from_link(side, links[-1]) @ CV_TO_GL))))
        for i in range(1, 7):
            prim = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}')
            for attr in ('drive:angular:physics:targetPosition', 'state:angular:physics:position'):
                worst['drive_state_deg'] = max(worst['drive_state_deg'], abs(prim.GetAttribute(attr).Get() - native_home[i - 1]))
        semantic = np.asarray(rt.assembly['unified'][side]['semantic_limits'])[:6]
        lo, hi = native_limits(rt.model, side, semantic)
        usd = np.array([[stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}').GetAttribute(f'physics:{k}Limit').Get() for i in range(1, 7)] for k in ('lower', 'upper')])
        if max(np.abs(lo - usd[0]).max(), np.abs(hi - usd[1]).max()) > 1e-4:
            raise ValueError('USD joint limits differ from the 11-27 rule')
        if np.max(abs(np.array(rt.assembly['unified'][side]['base']) - links[0])) > 1e-9:
            raise ValueError('assembly base differs from the 11-27 base')
        # gripper / finger geometry must be byte-for-byte the frozen one (relative to link6)
        for j in ('joint6_to_gripper_base', 'joint7', 'joint8'):
            for attr in ('physics:localPos0', 'physics:localPos1', 'physics:localRot0', 'physics:localRot1'):
                a = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/{j}').GetAttribute(attr).Get()
                b = old_stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/{j}').GetAttribute(attr).Get()
                if a != b:
                    raise ValueError(f'Gripper joint frame changed: {side} {j} {attr}')
        for body in ('gripper_base', 'link7', 'link8'):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(f'/World/Robots/{side}/{body}')):
                if prim.IsA(UsdGeom.Xformable) and prim.GetPath() != stage.GetPrimAtPath(f'/World/Robots/{side}/{body}').GetPath():
                    a = UsdGeom.Xformable(prim).GetLocalTransformation()
                    b = UsdGeom.Xformable(old_stage.GetPrimAtPath(prim.GetPath())).GetLocalTransformation()
                    if a != b:
                        raise ValueError('Finger/gripper mesh transform changed: ' + str(prim.GetPath()))
    head = pr.world(stage, rt.cameras['high']['path'])
    expected_head = rt.N @ np.array(read(inputs / 'calibration_v2_1127.json')['head_T']) @ CV_TO_GL
    per['head_camera_max_abs'] = float(np.max(abs(head - expected_head)))
    for role, row in rt.cameras.items():
        prim = stage.GetPrimAtPath(row['path'])
        K = np.asarray(row['native']['K'], float)
        D = list(row['native']['D']) + [0.] * 12
        want = dict(zip(LENS, D[:12]))
        want.update(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        for key, value in want.items():
            worst['lens'] = max(worst['lens'], abs(prim.GetAttribute('omni:lensdistortion:opencvPinhole:' + key).Get() - value))
        cam = UsdGeom.Camera(prim)
        ap = pinhole(row['native'], float(cam.GetFocalLengthAttr().Get()))
        for attr, key in ((cam.GetHorizontalApertureAttr(), 'horizontal_aperture'), (cam.GetVerticalApertureAttr(), 'vertical_aperture'),
                          (cam.GetHorizontalApertureOffsetAttr(), 'horizontal_aperture_offset'), (cam.GetVerticalApertureOffsetAttr(), 'vertical_aperture_offset')):
            worst['aperture'] = max(worst['aperture'], abs(attr.Get() - ap[key]))
        worst['cameras_json'] = max(worst['cameras_json'], float(np.max(abs(np.array(cams_json[role]['T_world_camera_gl']) - pr.world(stage, row['path'])))))
        if cams_json[role]['native']['K'] != row['native']['K'] or cams_json[role]['native']['D'] != row['native']['D']:
            raise ValueError('cameras.json native intrinsics differ from the runtime: ' + role)
    per.update({k + '_max_abs': v for k, v in worst.items()})
    limits = dict(link=1e-6, wrist_camera=1e-6, drive_state_deg=1e-3, lens=1e-3, aperture=1e-5, cameras_json=1e-9)
    bad = {k: v for k, v in worst.items() if v > limits[k]}
    if bad or per['head_camera_max_abs'] > 1e-9:
        raise ValueError(f'Saved USD differs from the 11-27 model: {bad} head={per["head_camera_max_abs"]}')

    # (b) change vs the frozen 11-25+r5 scene at home
    old_cam = {role: pr.world(old_stage, row['path']) for role, row in rt.cameras.items()}
    for side in ('left', 'right'):
        home = {}
        for n in names:
            p = f'/World/Robots/{side}/{n}'
            T, O = pr.world(stage, p), pr.world(old_stage, p)
            d = np.linalg.inv(O) @ T
            home[n] = dict(mm=float(np.linalg.norm(T[:3, 3] - O[:3, 3]) * 1000),
                           deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(d[:3, :3]).as_rotvec()))))
        report['arms'][side] = dict(home_change_vs_1125_r5=home)
    cams = {}
    for role, row in rt.cameras.items():
        T, O = pr.world(stage, row['path']), old_cam[role]
        d = np.linalg.inv(O) @ T
        cams[role] = dict(mm=float(np.linalg.norm(T[:3, 3] - O[:3, 3]) * 1000), deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(d[:3, :3]).as_rotvec()))),
                          native_K=row['native']['K'], native_D=row['native']['D'])
    report['camera_home_change_vs_1125_r5'] = cams

    # (c) feedback replay (writes only to the session layer; never saved)
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    poses = [np.array([.17, .45, -.55, .2, .1, -.3]), np.array([-.4, .9, -1.1, .3, .6, .5])]
    replay = 0.
    for side in ('left', 'right'):
        for q in poses:
            rt.apply_feedback(side, q, HOME_WIDTH_MM[side])
            links = rt.predict_links(side, q)
            replay = max(replay, max(float(np.max(abs(pr.world(stage, f'/World/Robots/{side}/{n}') - T))) for n, T in zip(['base_link'] + [f'link{i}' for i in range(1, 7)], links)))
            jc.JointCoordinates.from_runtime(stage, rt, side)
    report['feedback_replay_link_max_abs'] = replay
    report['finger_repair'] = gg.restore_finger_assembly(stage, scene) is not None
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, help='frozen r6 package (read only)')
    p.add_argument('--out', required=True, help='new package directory (must not exist for build)')
    p.add_argument('--inputs', required=True, help='11-25/11-27 manifests inputs, MODEL subsets + extraction records, calibration_v2, authored_cameras')
    p.add_argument('--label', help='build label')
    p.add_argument('--verify', action='store_true', help='fresh-process readback of an already built package')
    a = p.parse_args()
    if a.verify:
        report = verify(a.out, a.source, a.inputs)
        report['changed_scene_files'] = read(Path(a.out) / 'rebind-1127-build.json')['changed_scene_files']
        dump(Path(a.out) / 'rebind-1127-report.json', report)
        print('VERIFY_OK', json.dumps(dict(release_id=report['release_id'], persisted=report['persisted'],
                                           feedback_replay_link_max_abs=report['feedback_replay_link_max_abs'])), flush=True)
    else:
        info = rebind(a.source, a.out, a.inputs, a.label)
        dump(Path(a.out) / 'rebind-1127-build.json', info)
        print('REBIND_OK', json.dumps(info), flush=True)
