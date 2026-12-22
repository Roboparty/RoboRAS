"""Rebind frozen rp121-calib1127-v2/fast/package (read-only) to the 2026-12-04 RoboRAS 0.2.0 calibration."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])
HOME_WIDTH_MM = dict(left=70.0, right=69.86)
SCENE_REVISION = 'r6-task-assets-calib1204-rebind-candidate'
LENS = ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6', 's1', 's2', 's3', 's4')
FIELDS = ['schema', 'units', 'baseline', 'candidate_origins', 'candidate_bases', 'layer_frozen', 'zero_indices']

EXPECTED_1204_SHA = {
    'calibration.json': '121323e790737cf4c8b1f5f2d63228c5e4614a7106ef9b1298b9f60bc76d495f',
    'task.json': 'fc975a92cddc245c2b340703da889967c5e3fd596790877c971048a598d6897f',
    'head.json': 'bdacdec6a43c8ed4c1508bdc8b43359d23a8b1fada2261d5fcd20b020d68eb4c',
    'acceptance.json': '1e784040f50f2aa96bdba524c8d74f71b18cbd49a229914689ddca19894e22c8',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence of: {old[:80]!r} (found {text.count(old)})')
    return text.replace(old, new)


def rot(v):
    ang = math.sqrt(sum(float(a) * float(a) for a in v))
    if ang == 0.0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    a = [float(x) / ang for x in v]
    cross = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]]
    c, s = math.cos(ang), math.sin(ang)
    return [[c * (i == j) + (1.0 - c) * a[i] * a[j] + s * cross[i][j] for j in range(3)] for i in range(3)]


def pose_mat(v):
    r = rot(v[:3])
    return [r[i] + [float(v[i + 3])] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def matmul(a, b):
    return [[sum(float(a[i][k]) * float(b[k][j]) for k in range(4)) for j in range(4)] for i in range(4)]


def compute_candidate_origins(joints, row, side):
    if not isinstance(joints, list) or len(joints) != 6:
        raise ValueError(f'baseline.joints.{side} needs 6 joints')
    delta = row['x'][slice(*row['layout']['link'])] if 'link' in row['layout'] else [0.0] * 18
    result = []
    for i, joint in enumerate(joints):
        origin = copy.deepcopy(joint['origin'])
        z = [origin[k][2] for k in range(3)]
        x = [-z[1], z[0], 0.0]
        norm = math.sqrt(sum(a * a for a in x))
        if norm < 1e-4:
            x = [origin[0][3], origin[1][3], 0.0]
            norm = math.sqrt(sum(a * a for a in x))
            if norm < 1e-8:
                x, norm = [1.0, 0.0, 0.0], 1.0
        x = [a / norm for a in x]
        da, dd, alpha = delta[3 * i:3 * i + 3]
        R = rot([alpha * a for a in x])
        out = copy.deepcopy(origin)
        for a in range(3):
            out[a][3] += da * x[a] + dd * z[a]
            for b in range(3):
                out[a][b] = sum(R[a][k] * origin[k][b] for k in range(3))
        result.append(out)
    return result


def pinhole(native, focal):
    K = np.asarray(native['K'], float)
    w, h = native['width'], native['height']
    f = (K[0, 0] + K[1, 1]) / 2.0
    return dict(
        focal_length=focal,
        horizontal_aperture=focal * w / f,
        vertical_aperture=focal * h / f,
        horizontal_aperture_offset=(w / 2.0 - K[0, 2]) * focal / f,
        vertical_aperture_offset=(K[1, 2] - h / 2.0) * focal / f,
        pinhole_K=[[f, 0.0, K[0, 2]], [0.0, f, K[1, 2]], [0.0, 0.0, 1.0]],
        square_pixel_residual_px=float(max(abs(K[0, 0] - f), abs(K[1, 1] - f))),
    )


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


def check_geometry_inputs(geom_dir):
    geom_dir = Path(geom_dir).resolve()
    files = {
        'calibration.json': geom_dir / 'solve1/calibration.json',
        'task.json': geom_dir / 'solve1/task.json',
        'head.json': geom_dir / 'solve1/head.json',
        'acceptance.json': geom_dir / 'validation-stable01/acceptance.json',
    }
    for key, p in files.items():
        if not p.is_file():
            raise FileNotFoundError(p)
        got = sha(p)
        if got != EXPECTED_1204_SHA[key]:
            raise ValueError(f'12-04 frozen {key} SHA mismatch: {got} != {EXPECTED_1204_SHA[key]}')
    cal = read(files['calibration.json'])
    task = read(files['task.json'])
    head = read(files['head.json'])
    acc = read(files['acceptance.json'])
    if not acc.get('accepted', False):
        raise ValueError('validation-stable01/acceptance.json did not report accepted=true')
    return cal, task, head, acc


def build_runtime_model_1204(cal, task, head):
    baseline = copy.deepcopy(task['baseline'])
    model = {
        'schema': 'ras/piper-layered-model/1',
        'units': {'length': 'm', 'angle': 'rad'},
        'baseline': baseline,
        'candidate_origins': {},
        'candidate_bases': {},
        'layer_frozen': {'arms': {}, 'intrinsics': {}},
        'zero_indices': {},
    }
    for side in ('left', 'right'):
        arm = cal['solver_result']['arms'][side]
        p = copy.deepcopy(arm['parameters'])
        model_id = p['model']
        indices = [0, 1, 2, 3, 4] if model_id == 'M2' else [1, 2, 3, 4]
        model['zero_indices'][side] = indices
        model['layer_frozen']['arms'][side] = p
        model['candidate_origins'][side] = compute_candidate_origins(baseline['joints'][side], p, side)
        values = p['x']
        layout = p['layout']
        expected_delta = [0.0] * 6
        for idx, val in zip(indices, values[slice(*layout['zero'])] if 'zero' in layout else []):
            expected_delta[idx] = val
        if max(abs(a - b) for a, b in zip(expected_delta, p['joint_zero_delta_rad'])) > 1e-12:
            raise ValueError(f'{side} joint_zero_delta_rad disagrees with x/layout')
        b_base = baseline['arms'][side]['base']
        cand_base = matmul(pose_mat(values[slice(*layout['base'])]), b_base) if 'base' in layout else copy.deepcopy(b_base)
        diff_base = float(np.max(abs(np.array(cand_base) - np.array(p['T_world_base']))))
        if diff_base > 1e-11:
            raise ValueError(f'{side} candidate_base differs from T_world_base by {diff_base}')
        model['candidate_bases'][side] = cand_base

    # Head intrinsics from head.json
    hc = copy.deepcopy(head['cameras']['head'])
    model['layer_frozen']['intrinsics']['head'] = {
        'K': hc['K'],
        'D': [float(x) for x in hc['D']],
        'width': 1280,
        'height': 720,
    }
    # Wrist nominal K from task.json['wrist'], adjusted by intrinsic_delta[0:4] & D=[d4, d5, 0, 0, d6]
    wrist_nom = {}
    for row in task['wrist']:
        role = row['role']
        if role not in wrist_nom:
            wrist_nom[role] = row['K']
        elif wrist_nom[role] != row['K']:
            raise ValueError(f'Inconsistent nominal K in task.wrist for {role}')
    for side in ('left', 'right'):
        K_nom = wrist_nom[side]
        d = model['layer_frozen']['arms'][side]['measurement']['intrinsic_delta']
        if len(d) != 7:
            raise ValueError(f'Unexpected wrist intrinsic_delta len for {side}')
        K_eff = [
            [float(K_nom[0][0] * (1.0 + d[0])), 0.0, float(K_nom[0][2] + d[2])],
            [0.0, float(K_nom[1][1] * (1.0 + d[1])), float(K_nom[1][2] + d[3])],
            [0.0, 0.0, 1.0],
        ]
        D_eff = [float(d[4]), float(d[5]), 0.0, 0.0, float(d[6])]
        model['layer_frozen']['intrinsics'][side] = {
            'K': K_eff,
            'D': D_eff,
            'width': 1280,
            'height': 720,
        }
    return model


def compute_to_nominal_option_c1(cal, head, src_scene):
    """Option C1: Tabletop-preserving planar N_1204 = Rz(yaw) @ Rx(pi) + [tx, ty, z0_board]."""
    asm27 = read(src_scene / 'assembly.json')
    cams27 = read(src_scene / 'cameras.json')
    rm27 = read(src_scene / 'calibration/runtime_model.json')
    N27 = np.array(asm27['profile']['to_nominal'], float)
    z0_board = float(N27[2, 3])

    T_h24_cv = np.array(head['solver_result']['T_world_camera'], float)
    T_l24_s = np.array(cal['solver_result']['arms']['left']['parameters']['T_world_base'], float)
    T_r24_s = np.array(cal['solver_result']['arms']['right']['parameters']['T_world_base'], float)

    T_h27_gl = np.array(cams27['high']['T_world_camera_gl'], float)
    T_l27_w = N27 @ np.array(rm27['candidate_bases']['left'], float)
    T_r27_w = N27 @ np.array(rm27['candidate_bases']['right'], float)

    Rx_pi = np.diag([1.0, -1.0, -1.0])
    p24 = np.array([Rx_pi @ T_h24_cv[:3, 3], Rx_pi @ T_l24_s[:3, 3], Rx_pi @ T_r24_s[:3, 3]])
    p27 = np.array([(T_h27_gl @ CV_TO_GL)[:3, 3], T_l27_w[:3, 3], T_r27_w[:3, 3]])

    c24_xy, c27_xy = p24[:, :2].mean(0), p27[:, :2].mean(0)
    a = p24[:, :2] - c24_xy
    b = p27[:, :2] - c27_xy
    C = float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    S = float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    yaw = math.atan2(S, C)
    Rz = np.array([
        [math.cos(yaw), -math.sin(yaw), 0.0],
        [math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    N_1204 = np.eye(4)
    N_1204[:3, :3] = Rz @ Rx_pi
    N_1204[:2, 3] = c27_xy - (Rz[:2, :2] @ c24_xy)
    N_1204[2, 3] = z0_board
    return N_1204, {
        'method': 'option_c1_tabletop_planar_2d_kabsch',
        'yaw_deg': math.degrees(yaw),
        'z0_board_m': z0_board,
        'N_1204': N_1204.tolist(),
    }


def se3_diff(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)
    mm = float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000.0)
    dR = np.linalg.inv(B[:3, :3]) @ A[:3, :3]
    deg = float(math.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))
    return mm, deg


def rebind(source, out, geom_dir, label):
    source, out, geom_dir = Path(source).resolve(), Path(out).resolve(), Path(geom_dir).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    src_scene = source / 'scene'

    # Check read-only source integrity via release_contract
    sys.path[:0] = [str(source / 'tools')]
    rc = load_module('release_contract_src', source / 'tools/release_contract.py')
    src_release = rc.load_release(source)
    for line in (src_scene / 'SHA256SUMS').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        if sha(src_scene / rel) != digest:
            raise ValueError('Frozen scene file differs from SHA256SUMS: ' + rel)

    cal, task, head, acc = check_geometry_inputs(geom_dir)
    model = build_runtime_model_1204(cal, task, head)
    N_1204, n_info = compute_to_nominal_option_c1(cal, head, src_scene)
    head_world = N_1204 @ np.array(head['solver_result']['T_world_camera'], float) @ CV_TO_GL

    shutil.copytree(source, out, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for old_meta in ('rebind-1127-build.json', 'rebind-1127-report.json'):
        if (out / old_meta).exists():
            (out / old_meta).unlink()

    scene = out / 'scene'
    cal_dir = scene / 'calibration'
    before = {rel: sha(scene / rel) for rel in [l.split('  ', 1)[1] for l in (src_scene / 'SHA256SUMS').read_text().splitlines()]}

    # 1. Calibration metadata & runtime_model.json
    dump(cal_dir / 'runtime_model.json', model)

    calib_prov = {
        'schema': 'ras/calib1204-provenance/1',
        'source_dir_piper': '/opt/intact_piper/artifacts/calibration/intact_zero_dual_20261204/full-calibration-01',
        'frozen_sha256': EXPECTED_1204_SHA,
        'selected_models': {
            'left': cal['solver_result']['arms']['left']['selected'],
            'right': cal['solver_result']['arms']['right']['selected'],
        },
        'to_nominal_option_c1': n_info,
    }
    dump(cal_dir / 'calib1204-provenance.json', calib_prov)

    old_src = read(src_scene / 'calibration/source-manifest.json')
    new_src = copy.deepcopy(old_src)
    new_src['id'] = 'fullcal_20261204_cc300_roboras020_runtime1280_inherited_speed100_gripper'
    new_src['created_at'] = '2026-12-04T20:34:00+00:00'
    new_src['robot']['unit_id'] = 'fullcal-piper-dual-20261204'
    new_src['status'] = {'accepted': True, 'deployed': False, 'release_status': 'candidate',
                         'acceptance_scope': 'validation-stable01 static optical verification (hash-bound)'}
    new_src['upstream_calibration_manifest_sha256'] = EXPECTED_1204_SHA['calibration.json']
    new_src['notes'] = 'Rebound from rp121-calib1127-v2 to 2026-12-04 RoboRAS 0.2.0 frozen solve1 + validation-stable01; parameters.control preserved.'
    dump(cal_dir / 'source-manifest.json', new_src)
    new_source_sha = sha(cal_dir / 'source-manifest.json')

    old_upstream = read(src_scene / 'calibration/source-manifest.upstream.json')
    new_upstream = copy.deepcopy(new_src)
    new_upstream['parameters']['control'] = old_upstream['parameters']['control']
    dump(cal_dir / 'source-manifest.upstream.json', new_upstream)

    # 2. scene/package_runtime.py
    runtime_path = scene / 'package_runtime.py'
    text = runtime_path.read_text(encoding='utf-8')
    old_pin = "PIN = 'ac1625a5fd80f78677b8d27ca173e0e3701314f0169980c4628aec70a87dde6a'"
    new_pin = f"PIN = '{EXPECTED_1204_SHA['calibration.json']}'"
    text = replace_once(text, old_pin, new_pin)
    old_sm_check = "sha256((self.root/'calibration/source-manifest.json').read_bytes()).hexdigest()!='8db916b3283762191727379687de5011432f85a0bbbce334d81bcb6f3eafe239'"
    new_sm_check = f"sha256((self.root/'calibration/source-manifest.json').read_bytes()).hexdigest()!='{new_source_sha}'"
    text = replace_once(text, old_sm_check, new_sm_check)
    text = text.replace('Pinned 2026-11-27 package MODEL', 'Pinned 2026-12-04 package MODEL')
    runtime_path.write_text(text, encoding='utf-8')

    # 3. scene/manifest.json and scene/assembly.json (update to_nominal N_1204 BEFORE opening PackageRuntime!)
    sm = read(scene / 'manifest.json')
    sm['calibration_files'].update({
        'calibration/runtime_model.json': sha(cal_dir / 'runtime_model.json'),
        'calibration/source-manifest.json': new_source_sha,
        'calibration/source-manifest.upstream.json': sha(cal_dir / 'source-manifest.upstream.json'),
        'calibration/calib1204-provenance.json': sha(cal_dir / 'calib1204-provenance.json'),
    })
    sm.update(
        id='ras-rp-bottles-20261204-calib1204',
        source_manifest_sha256=new_source_sha,
        calibration_rebind=dict(
            from_package='rp121-calib1127-v2',
            to_calibration_sha256=EXPECTED_1204_SHA['calibration.json'],
            to_acceptance_sha256=EXPECTED_1204_SHA['acceptance.json'],
            r5_camera_chain_candidate_applied=False,
            correction_json_role='r5 finger records for restore_finger_assembly only',
        ),
    )
    dump(scene / 'manifest.json', sm)

    asm = read(scene / 'assembly.json')
    asm['profile']['to_nominal'] = N_1204.tolist()
    for side in ('left', 'right'):
        asm['unified'][side]['base'] = (N_1204 @ np.array(model['candidate_bases'][side], float)).tolist()
    asm['revision'] = 'r6-calib1204'
    dump(scene / 'assembly.json', asm)

    # 4. Re-author USD layers + cameras.json
    sys.path[:0] = [str(scene), str(out / 'code')]
    pr = load_module('package_runtime_1204', scene / 'package_runtime.py')
    stage = Usd.Stage.Open(str(scene / 'scene.usdc'))
    root_layer = stage.GetRootLayer()
    robot_layers = {side: next(l for l in stage.GetLayerStack() if l.identifier.endswith(f'robot_{side}.usdc')) for side in ('left', 'right')}

    old_stage = Usd.Stage.Open(str(src_scene / 'scene.usdc'))
    old_finger_targets = {}
    for side in ('left', 'right'):
        for j in ('joint7', 'joint8'):
            old_finger_targets[(side, j)] = old_stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/{j}').GetAttribute('drive:linear:physics:targetPosition').Get()

    rt = pr.PackageRuntime(stage, scene, allow_unaccepted=True)
    cam_paths = {role: row['path'] for role, row in rt.cameras.items()}
    limit_record = {}
    for side in ('left', 'right'):
        semantic = np.asarray(rt.assembly['unified'][side]['semantic_limits'])[:6]
        frozen = np.array([[old_stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}').GetAttribute(f'physics:{k}Limit').Get() for i in range(1, 7)] for k in ('lower', 'upper')])
        lo24, hi24 = native_limits(model, side, semantic)
        limit_record[side] = dict(old_deg=frozen.tolist(), new_deg=[lo24.tolist(), hi24.tolist()])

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
            lo24, hi24 = limit_record[side]['new_deg'][0][i - 1], limit_record[side]['new_deg'][1][i - 1]
            edit(stage, prim.GetAttribute('physics:lowerLimit')).Set(float(lo24))
            edit(stage, prim.GetAttribute('physics:upperLimit')).Set(float(hi24))
        stage.SetEditTarget(Usd.EditTarget(layer))
        rt.apply_feedback(side, np.zeros(6), HOME_WIDTH_MM[side])
        for i in range(1, 7):
            prim = stage.GetPrimAtPath(root + f'/Joints/joint{i}')
            target = prim.GetAttribute('drive:angular:physics:targetPosition').Get()
            edit(stage, prim.GetAttribute('state:angular:physics:position')).Set(float(target))
        stray = layer.GetPrimAtPath(f'/World/Robots/{other}')
        if stray:
            batch = Sdf.BatchNamespaceEdit()
            batch.Add(Sdf.NamespaceEdit.Remove(stray.path))
            if not layer.Apply(batch):
                raise RuntimeError('Could not remove stray cross-arm spec ' + str(stray.path))

    for side in ('left', 'right'):
        stage.SetEditTarget(Usd.EditTarget(robot_layers[side]))
        link = pr.world(stage, f'/World/Robots/{side}/link6')
        pr.set_world(stage, cam_paths[side + '_wrist'], rt.camera_from_link(side, link) @ CV_TO_GL)

    stage.SetEditTarget(Usd.EditTarget(strongest_layer(stage.GetPrimAtPath(cam_paths['high']).GetAttribute('xformOp:transform:packageRuntime'))))
    pr.set_world(stage, cam_paths['high'], head_world)

    for role, row in rt.cameras.items():
        prim = stage.GetPrimAtPath(row['path'])
        K = np.asarray(row['native']['K'], float)
        D = list(row['native']['D']) + [0.0] * 12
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

    # 5. Provenance, SHA256SUMS, release-manifest.json
    prov = read(scene / 'provenance.json')
    prov.update(
        robot_camera_source='fullcal-20261204 (RoboRAS 0.2.0, M4 left / M5B right, validation-stable01 accepted)',
        source_manifest_sha256=EXPECTED_1204_SHA['calibration.json'],
        source_task_sha256=EXPECTED_1204_SHA['task.json'],
        source_head_sha256=EXPECTED_1204_SHA['head.json'],
        source_acceptance_sha256=EXPECTED_1204_SHA['acceptance.json'],
        runtime_model_note='Generated from frozen 12-04 solve1/{calibration,task,head}.json via layered_template rules.',
        calibration_rebind=dict(
            label=label,
            from_package='rp121-calib1127-v2',
            to_calibration_sha256=EXPECTED_1204_SHA['calibration.json'],
            to_acceptance_sha256=EXPECTED_1204_SHA['acceptance.json'],
            to_nominal_option_c1=n_info,
            head_camera='N_1204 @ head.json.solver_result.T_world_camera @ CV_TO_GL',
            wrist_brown_model='nominal K from solve1/task.json adjusted by intrinsic_delta[0:4] + k1,k2,k3 from intrinsic_delta[4:7]',
            gripper_finger_geometry='unchanged (r4/r5 gripper mount and finger records kept)',
            hardware_commands_sent=0,
        ),
    )
    dump(scene / 'provenance.json', prov)

    sums_rel = sorted(set(before) | {'calibration/calib1204-provenance.json'})
    (scene / 'SHA256SUMS').write_text(''.join(f'{sha(scene / rel)}  {rel}\n' for rel in sums_rel), encoding='utf-8')
    changed = sorted(rel for rel in sums_rel if (rel not in before) or sha(scene / rel) != before[rel])

    release_path = out / 'release-manifest.json'
    release = read(release_path)
    release['release_id'] = 'ras-bottle-cruise248-finger-lock-p95-calibrated-20261130-rp121-calib-dr16-calib1204-20261205'
    tool_rel = 'tools/rebind_calibration_1204.py'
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
    release['calibration_rebind'] = dict(
        from_release_manifest_sha256=sha(source / 'release-manifest.json'),
        to_calibration_sha256=EXPECTED_1204_SHA['calibration.json'],
        to_acceptance_sha256=EXPECTED_1204_SHA['acceptance.json'],
        to_nominal_option_c1=n_info,
    )
    dump(release_path, release)
    return dict(
        out=str(out),
        changed_scene_files=changed,
        release_id=release['release_id'],
        release_manifest_sha256=sha(release_path),
        source_manifest_sha256=new_source_sha,
        joint_limits_deg=limit_record,
        to_nominal_option_c1=n_info,
    )


def verify(out, source, geom_dir):
    out, source, geom_dir = Path(out).resolve(), Path(source).resolve(), Path(geom_dir).resolve()
    scene = out / 'scene'
    sys.path[:0] = [str(scene), str(out / 'code'), str(out / 'tools')]
    pr = load_module('package_runtime_v1204', scene / 'package_runtime.py')
    jc = load_module('joint_coordinates_v1204', out / 'code/joint_coordinates.py')
    gg = load_module('gripper_geometry_v1204', out / 'code/gripper_geometry.py')
    rc = load_module('release_contract_v1204', out / 'tools/release_contract.py')

    release = rc.load_release(out)
    for line in (scene / 'SHA256SUMS').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        if sha(scene / rel) != digest:
            raise ValueError('SHA256SUMS mismatch in new package: ' + rel)

    cal, task, head, acc = check_geometry_inputs(geom_dir)
    stage = Usd.Stage.Open(str(scene / 'scene.usdc'))
    old_stage = Usd.Stage.Open(str(source / 'scene/scene.usdc'))
    rt = pr.PackageRuntime(stage, scene, allow_unaccepted=True)
    cams_json = read(scene / 'cameras.json')
    names = ['base_link'] + [f'link{i}' for i in range(1, 9)] + ['gripper_base']
    report = dict(release_id=release['release_id'], arms={}, persisted={})
    per = report['persisted']

    worst = dict(link=0.0, wrist_camera=0.0, drive_state_deg=0.0, lens=0.0, aperture=0.0, cameras_json=0.0)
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
            raise ValueError('USD joint limits differ from native_limits rule: ' + side)
        if np.max(abs(np.array(rt.assembly['unified'][side]['base']) - links[0])) > 1e-9:
            raise ValueError('assembly base differs from links[0]: ' + side)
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

    head_world = pr.world(stage, rt.cameras['high']['path'])
    expected_head = rt.N @ np.array(head['solver_result']['T_world_camera'], float) @ CV_TO_GL
    per['head_camera_max_abs'] = float(np.max(abs(head_world - expected_head)))

    for role, row in rt.cameras.items():
        prim = stage.GetPrimAtPath(row['path'])
        K = np.asarray(row['native']['K'], float)
        D = list(row['native']['D']) + [0.0] * 12
        want = dict(zip(LENS, D[:12]))
        want.update(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        for key, value in want.items():
            worst['lens'] = max(worst['lens'], abs(prim.GetAttribute('omni:lensdistortion:opencvPinhole:' + key).Get() - value))
        cam = UsdGeom.Camera(prim)
        ap = pinhole(row['native'], float(cam.GetFocalLengthAttr().Get()))
        for attr, key in (
            (cam.GetHorizontalApertureAttr(), 'horizontal_aperture'),
            (cam.GetVerticalApertureAttr(), 'vertical_aperture'),
            (cam.GetHorizontalApertureOffsetAttr(), 'horizontal_aperture_offset'),
            (cam.GetVerticalApertureOffsetAttr(), 'vertical_aperture_offset'),
        ):
            worst['aperture'] = max(worst['aperture'], abs(attr.Get() - ap[key]))
        worst['cameras_json'] = max(worst['cameras_json'], float(np.max(abs(np.array(cams_json[role]['T_world_camera_gl']) - pr.world(stage, row['path'])))))
        if cams_json[role]['native']['K'] != row['native']['K'] or cams_json[role]['native']['D'] != row['native']['D']:
            raise ValueError('cameras.json native intrinsics differ from runtime: ' + role)

    per.update({k + '_max_abs': v for k, v in worst.items()})
    limits = dict(link=1e-6, wrist_camera=1e-6, drive_state_deg=1e-3, lens=1e-3, aperture=1e-5, cameras_json=1e-9)
    bad = {k: v for k, v in worst.items() if v > limits[k]}
    if bad or per['head_camera_max_abs'] > 1e-9:
        raise ValueError(f'Saved USD differs from 12-04 model: {bad} head={per["head_camera_max_abs"]}')

    old_cam = {role: pr.world(old_stage, row['path']) for role, row in rt.cameras.items()}
    for side in ('left', 'right'):
        home = {}
        for n in names:
            p = f'/World/Robots/{side}/{n}'
            T, O = pr.world(stage, p), pr.world(old_stage, p)
            mm, deg = se3_diff(T, O)
            home[n] = dict(mm=mm, deg=deg)
        report['arms'][side] = dict(home_change_vs_1127=home)
    cams = {}
    for role, row in rt.cameras.items():
        T, O = pr.world(stage, row['path']), old_cam[role]
        mm, deg = se3_diff(T, O)
        cams[role] = dict(mm=mm, deg=deg, native_K=row['native']['K'], native_D=row['native']['D'])
    report['camera_home_change_vs_1127'] = cams

    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    poses = [np.array([0.17, 0.45, -0.55, 0.2, 0.1, -0.3]), np.array([-0.4, 0.9, -1.1, 0.3, 0.6, 0.5])]
    replay = 0.0
    for side in ('left', 'right'):
        for q in poses:
            rt.apply_feedback(side, q, HOME_WIDTH_MM[side])
            links = rt.predict_links(side, q)
            replay = max(replay, max(float(np.max(abs(pr.world(stage, f'/World/Robots/{side}/{n}') - T))) for n, T in zip(['base_link'] + [f'link{i}' for i in range(1, 7)], links)))
            jc.JointCoordinates.from_runtime(stage, rt, side)
    report['feedback_replay_link_max_abs'] = replay
    report['finger_repair'] = gg.restore_finger_assembly(stage, scene) is not None
    if not report['finger_repair']:
        raise ValueError('restore_finger_assembly failed')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--geom', required=True)
    p.add_argument('--label', default='rp121-calib1204')
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    if a.verify:
        report = verify(a.out, a.source, a.geom)
        report['changed_scene_files'] = read(Path(a.out) / 'rebind-1204-build.json')['changed_scene_files']
        dump(Path(a.out) / 'rebind-1204-report.json', report)
        print('VERIFY_OK', json.dumps(dict(release_id=report['release_id'], persisted=report['persisted'],
                                           feedback_replay_link_max_abs=report['feedback_replay_link_max_abs'],
                                           finger_repair=report['finger_repair'])), flush=True)
    else:
        info = rebind(a.source, a.out, a.geom, a.label)
        dump(Path(a.out) / 'rebind-1204-build.json', info)
        print('REBIND_OK', json.dumps(dict(out=info['out'], changed=info['changed_scene_files'], to_nominal=info['to_nominal_option_c1'])), flush=True)
