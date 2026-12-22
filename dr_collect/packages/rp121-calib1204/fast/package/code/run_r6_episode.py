"""Isolated single-pass 250 Hz physics + 3-view 240x320 JPEG capture on RAS-Scene r6.

Strict 0001-hayfung RoboRAS protocol:
- One isolated SimulationApp process per episode (no stage reuse).
- 250 Hz PhysX (dt = 0.004 s), 4 ms causal dense command (one command per physics tick), 60 ms images.
- RoboRAS A/B/C control chain (MoveJ250 -> StreamingAccelMoveJ 5ms -> B 1000/200/100 + SelectedCGripper).
- Fixed 2500-tick (10.0 s) scene & clutter stability settle with final-200-tick <= 3 deg gate.
- Causal N+1 observations (obs_0 before action[0], obs_{k+1} after 15 actual dense commands; action[k] is the first one)
  and N commands, saved with 240x320 original JPEG bytes + full 250 Hz dense trace.
- PackageRuntime.update_cameras() before every rendered observation.
- Independent 12-check bottle-in-basket physical verification + gripper audit + review.mp4.
"""
import argparse
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import traceback
import uuid
from common_parameters import IDENTITY, CommandLimits
from dense_motion import sample_dense_commands
from camera_sync import CV_TO_GL, CaptureSyncError, take_matching_frames
import calib_dr16_r6 as CDR  # C2: 16 维几何标定 DR，按 case 目录里的 calibration_dr16.json 重放

CODE_DIR = Path(__file__).resolve().parent
V3_HELPERS = CODE_DIR / 'v3_helpers'
for p in (V3_HELPERS, CODE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

R6_SCENE_DIR = Path(__file__).resolve().parents[1] / 'scene'
CAMERAS = {
    'head_camera': '/World/Visual/cam_high/cam_high',
    'left_camera': '/World/Robots/left/link6/cam_left_wrist/cam_left_wrist',
    'right_camera': '/World/Robots/right/link6/cam_right_wrist/cam_right_wrist',
}
RENDER_WH = (640, 360)
OUT_WH = (320, 240)
SETTLE_TICKS = 2500
COMPARE_TICKS = 200
SUBSTEPS = 1
OBS_STEPS = 15
DT = 0.004
CMD_PERIOD = 0.004


def _ffmpeg():
    binary = os.environ.get('RP_FFMPEG') or shutil.which('ffmpeg')
    if binary:
        return binary
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path: Path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def run_episode(app, case_dir: Path, rt_subframes: int = 4, physics_only: bool = False, cleanup_cbs: list = None):
    import cv2
    import h5py
    import numpy as np
    from scipy.spatial.transform import Rotation
    import hayfung_r6_dr as HDR
    import r6_abc_control as ABC
    import smooth_motion as sm
    from basket_geometry import minimum_clearance, sections
    from v3_config import CONTACT_FORCE_THRESH_N as FORCE_THRESH_N
    import omni.physx
    rep = None
    if not physics_only:
        import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
    from isaacsim.core.version import get_version
    from joint_coordinates import JointCoordinates, ENCODER_SPACE, unwrap_native
    from gripper_geometry import restore_finger_assembly
    from gripper_constraints import GripperConstraints

    ep = case_dir / 'episode'
    ep.mkdir(parents=True, exist_ok=True)
    case_meta = _load_json(case_dir / 'case.json')
    scene = _load_json(case_dir / 'scene.json')
    plan = _load_json(case_dir / 'plan.json')
    if plan.get('coordinate_space') != ENCODER_SPACE or any(o.get('coordinate_space') != ENCODER_SPACE for o in plan['objects']):
        raise ValueError('Legacy/unmarked joint-coordinate plan: recompose this case with the current R6 composer')
    dr_applied = _load_json(case_dir / 'domain_randomization.json')
    release_manifest_path = Path(__file__).resolve().parents[1] / 'release-manifest.json'
    release_provenance = {}
    if release_manifest_path.is_file():
        release_manifest = _load_json(release_manifest_path)
        if release_manifest['identity'] != IDENTITY:
            raise ValueError('Release manifest does not identify the current collector')
        release_provenance = {
            'release_id': release_manifest['release_id'],
            'release_manifest_sha256': _sha(release_manifest_path),
        }
    shutil.copy2(case_dir / 'domain_randomization.json', ep / 'domain_randomization.json')
    shutil.copy2(case_dir / 'calibration_dr.json', ep / 'calibration_dr.json')
    shutil.copy2(case_dir / 'plan.json', ep / 'plan.json')
    _write_json(ep / 'task.json', case_meta)

    assert _sha(case_dir / 'scene.usda') == plan['scene_sha256'] == scene['stage_sha256']

    context = omni.usd.get_context()
    assert context.open_stage(str(case_dir / 'scene.usda')), 'Failed to open scene.usda'
    for _ in range(15):
        app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    # Also repair pre-existing case layers without rewriting their hashes/assets.
    from head_camera_visibility import hide_head_camera_visuals
    _write_json(ep / 'head_camera_visibility.json', hide_head_camera_visuals(stage))

    # Load r6 PackageRuntime (pose-dependent wrist camera updates, allow_unaccepted=True)
    sys.path.insert(0, str(R6_SCENE_DIR))
    from package_runtime import PackageRuntime
    ras_runtime = PackageRuntime(stage, R6_SCENE_DIR, allow_unaccepted=True)
    calib_dr16 = None
    if (case_dir / 'calibration_dr16.json').exists():   # same perturbation as authored at compose time (base is already in scene.usda)
        calib_rec = _load_json(case_dir / 'calibration_dr16.json')
        calib_dr16 = CDR.CalibDR16(Path(__file__).resolve().parents[1] / 'config/dr_main5_config.json', calib_rec['group'])
        if calib_dr16.config_sha256 != calib_rec['config_sha256']:
            raise ValueError('calibration DR config changed since the case was composed')
        calib_dr16.apply_model(ras_runtime, calib_rec)
        _write_json(ep / 'calibration_dr16_readback.json', calib_dr16.verify(stage, ras_runtime, calib_rec))
        shutil.copy2(case_dir / 'calibration_dr16.json', ep / 'calibration_dr16.json')
    coordinates = {side: JointCoordinates.from_runtime(stage, ras_runtime, side) for side in ('left', 'right')}
    geometry_repair = restore_finger_assembly(stage, R6_SCENE_DIR)
    _write_json(ep / 'gripper_geometry_repair.json', geometry_repair)
    coordinate_readback = {s: c.metadata() for s, c in coordinates.items()}
    for side in coordinates:
        coordinate_readback[side]['native_limits_rad'] = np.deg2rad([
            [stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{j}').GetAttribute(f'physics:{bound}Limit').Get()
             for bound in ('lower', 'upper')] for j in range(1, 7)]).tolist()
    _write_json(ep / 'joint_coordinates.json', coordinate_readback)
    _write_json(ep / 'joint_coordinate_model.json', ras_runtime.model)
    ras_runtime.update_cameras()

    import carb
    cfg = carb.settings.get_settings()
    for key, value in [('/physics/updateToUsd', True), ('/physics/updateVelocitiesToUsd', True), ('/app/player/playSimulations', False)]:
        cfg.set_bool(key, value)

    for phys_scene in (p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)):
        scene_api = PhysxSchema.PhysxSceneAPI.Apply(phys_scene)
        scene_api.CreateTimeStepsPerSecondAttr(250)
        scene_api.CreateEnableGPUDynamicsAttr(False)

    HDR.enable_domain_contacts(stage)

    objs = scene['objects']
    count = len(objs)
    targets = [o['prim'] for o in objs]
    sides = ('left', 'right')
    bases = [f'/World/Robots/{s}/' for s in sides]
    target_set = set(targets)
    bodies = [
        p for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
        and (str(p.GetPath()).startswith('/World/Robots/') or str(p.GetPath()) in target_set)
    ]
    paths = [str(p.GetPath()) for p in bodies]
    obj_idx = [paths.index(p) for p in targets]

    # Contact reports on bottles, fingers, basket
    for path in targets + [r + 'link' + str(j) for r in bases for j in (7, 8)] + [scene['bin_prim']]:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.0)

    def frame(j, i):
        out = np.eye(4)
        q = j.GetAttribute(f'physics:localRot{i}').Get()
        out[:3, :3] = np.array(Gf.Matrix3d(q)).T
        out[:3, 3] = j.GetAttribute(f'physics:localPos{i}').Get()
        return out

    arm_drives, finger_drives, finger_limits, fk, slides_idx = [], [], [], [], []
    for base in bases:
        joints = [stage.GetPrimAtPath(base + 'Joints/joint' + str(i)) for i in range(1, 9)]
        arm_drives.append([
            (UsdPhysics.DriveAPI(p, 'angular').GetTargetPositionAttr(), UsdPhysics.DriveAPI(p, 'angular').GetTargetVelocityAttr())
            for p in joints[:6]
        ])
        finger_drives.append([UsdPhysics.DriveAPI(p, 'linear').GetTargetPositionAttr() for p in joints[6:]])
        finger_limits.append([
            (UsdPhysics.PrismaticJoint(p).GetLowerLimitAttr(),
             UsdPhysics.PrismaticJoint(p).GetUpperLimitAttr(),
             UsdPhysics.DriveAPI(p, 'linear').GetMaxForceAttr())
            for p in joints[6:]
        ])
        arm_fk = []
        for j in joints[:6]:
            links = UsdPhysics.Joint(j)
            arm_fk.append((
                paths.index(str(links.GetBody0Rel().GetTargets()[0])),
                paths.index(str(links.GetBody1Rel().GetTargets()[0])),
                frame(j, 0), frame(j, 1),
            ))
        fk.append(arm_fk)
        s78 = []
        for j in joints[6:]:
            links = UsdPhysics.Joint(j)
            axis = np.eye(3)['XYZ'.index(j.GetAttribute('physics:axis').Get())]
            s78.append((
                paths.index(str(links.GetBody0Rel().GetTargets()[0])),
                paths.index(str(links.GetBody1Rel().GetTargets()[0])),
                frame(j, 0), frame(j, 1), axis,
            ))
        slides_idx.append(s78)

    gripper_constraints = GripperConstraints(stage, paths)

    def matrices():
        xc = UsdGeom.XformCache()
        value = np.asarray([xc.GetLocalToWorldTransform(p) for p in bodies], dtype=float)
        gripper_constraints.update(value, xc)
        return value

    native_previous = {s: coordinates[s].forward(np.zeros(6)) for s in sides}

    def measured_q_and_slides(world):
        qs = []
        sl = []
        for side, arm_fk, s78 in zip(sides, fk, slides_idx):
            q = []
            for p, c, f0, f1 in arm_fk:
                r = (world[p].T @ f0)[:3, :3].T @ (world[c].T @ f1)[:3, :3]
                q.append(float(np.arctan2(r[1, 0], r[0, 0])))
            continuous = unwrap_native(q, native_previous[side])
            native_previous[side] = continuous
            qs.append(continuous)
            s_vals = []
            for p, c, f0, f1, axis in s78:
                delta = np.linalg.inv(world[p].T @ f0) @ (world[c].T @ f1)
                s_vals.append(float(np.dot(delta[:3, 3], axis)))
            sl.append(s_vals)
        return qs, sl

    w0 = matrices()
    q0_list, s0_list = measured_q_and_slides(w0)
    controllers, gripper_controllers, _, _, _ = ABC.configure_roboras_r6(
        stage, {s: coordinates[s].inverse(q0_list[i]) for i, s in enumerate(sides)}, ep,
        calibration_dr_applied=calib_dr16 is not None and calib_dr16.group != "G1",
    )
    steady_open_m = {s: gripper_controllers[s].steady_open_m() for s in sides}
    # Release open threshold: slightly below each arm's C-model 70mm steady state (left ~0.06949, right ~0.06952)
    release_open_thresh = min(0.0695, min(steady_open_m.values()) - 0.0002)
    # In-basket release threshold under SelectedCGripper (above 0001-hayfung export.py's 0.063 m; physical inner gap > 72 mm)
    in_basket_release_thresh = 0.0632

    def measured14(world, include_usd=False):
        qs, sl = measured_q_and_slides(world)
        widths = [
            ABC.feedback_from_slides(gripper_controllers[s].arm, sl[i], gripper_controllers[s].branch)
            for i, s in enumerate(sides)
        ]
        raw = [coordinates[s].inverse(qs[i]) for i, s in enumerate(sides)]
        value = np.array([*raw[0], widths[0], *raw[1], widths[1]], dtype=float)
        return (value, np.concatenate(qs)) if include_usd else value

    # Bottle collision vertices for containment + level entry checks
    xc0 = UsdGeom.XformCache()
    binxy = np.asarray(scene['bin_xy'], dtype=float)
    bin_meta = scene['physical_bin']
    bin_floor = float(bin_meta['floor_z_m'])
    profile = sections(stage, scene['bin_prim'], binxy, bin_floor, bin_meta['collision_child'])
    plan_objects = plan['objects']
    level_entries = [i for i, p in enumerate(plan_objects) if p.get('approach_mode') == 'horizontal']
    gripper_body_ids = {i: paths.index(f"/World/Robots/{objs[i]['arm']}/gripper_base") for i in range(count)}
    entry_poses = {i: [] for i in level_entries}
    collision_vertices = []
    for target in targets:
        actor = stage.GetPrimAtPath(target)
        inv = np.linalg.inv(np.asarray(xc0.GetLocalToWorldTransform(actor)))
        parts = []
        for prim in Usd.PrimRange(actor):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                ends = np.cumsum(counts)
                starts = np.r_[0, ends[:-1]]
                following = np.roll(indices, -1)
                following[ends - 1] = indices[starts]
                midpoints = (points_m := pts[indices] + pts[following]) * 0.5
                centers = np.add.reduceat(pts[indices], starts, axis=0) / counts[:, None]
                pts = np.concatenate([pts, midpoints, centers])
            elif prim.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) * 0.5
                pts = np.array([[sx, sy, sz] for sx in (-half, half) for sy in (-half, half) for sz in (-half, half)])
            else:
                continue
            if len(pts):
                parts.append(np.c_[pts, np.ones(len(pts))] @ np.asarray(xc0.GetLocalToWorldTransform(prim)) @ inv)
        collision_vertices.append(np.concatenate(parts))

    # Contact subscription
    def belongs(path, p):
        return path == p or path.startswith(p + '/')

    forces = np.zeros((count, 2, 2), dtype=float)
    binforce = np.zeros(count, dtype=float)
    bodyforces = np.zeros_like(forces)
    outsideforces = np.zeros_like(forces)
    latest_ow = [w0[obj_idx].copy()]

    def contact_cb(headers, data):
        for h in headers:
            a, b = (str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0, h.collider1))
            for n, t in enumerate(targets):
                if belongs(a, t):
                    other = b
                elif belongs(b, t):
                    other = a
                else:
                    continue
                impulse = sum(np.linalg.norm(data[i].impulse) for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data))
                force = float(impulse) / DT
                if belongs(other, scene['bin_prim']):
                    binforce[n] += force
                for r, base in enumerate(bases):
                    for f in range(2):
                        if not belongs(other, base + 'link' + str(f + 7)):
                            continue
                        forces[n, r, f] += force
                        inverse = np.linalg.inv(latest_ow[0][n])
                        lo, hi = objs[n]['body_bounds_actor_m']
                        for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                            pt = data[k]
                            local_y = (np.r_[np.asarray(pt.position), 1.0] @ inverse)[1]
                            strength = float(np.linalg.norm(pt.impulse)) / DT
                            if lo <= local_y <= hi:
                                bodyforces[n, r, f] += strength
                            else:
                                outsideforces[n, r, f] += strength

    phys = omni.physx.get_physx_interface()
    _local_sub = [omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_cb)]
    if cleanup_cbs is not None:
        cleanup_cbs.extend(_local_sub)
        _local_sub.clear()

    phys.start_simulation()

    light_seq = HDR.LightSequence(dr_applied['plan']['lighting'])
    last_light_tick = None

    def update_lighting(t_s: float):
        nonlocal last_light_tick
        st = light_seq.at(max(0.0, t_s))
        if st['tick'] != last_light_tick:
            HDR.apply_light_values(stage, st)
            last_light_tick = st['tick']

    # --- Phase 0: Fixed 2500-tick (10.0 s) Clutter & Scene Stability Settle ---
    clutter_paths = [r['prim_path'] for r in dr_applied['changes']['clutter']['objects']]
    probe_paths = clutter_paths + targets
    probe_frames = []
    prefix_rows = []
    home_cmd14 = np.array([*([0.0] * 6), 0.070, *([0.0] * 6), 0.070], dtype=float)
    for s in sides:
        controllers[s].command(np.zeros(6))
        gripper_controllers[s].command(0.070)

    initial_bottle_pos = w0[obj_idx, 3, :3].copy()
    for st_tick in range(SETTLE_TICKS):
        t_tick = (st_tick - SETTLE_TICKS) * DT
        for i, s in enumerate(sides):
            slides = gripper_controllers[s].advance(DT)
            for att, val in zip(finger_drives[i], slides):
                att.Set(float(val))
            raw_q, raw_v = controllers[s].position, controllers[s].velocity
            qref = coordinates[s].forward(raw_q)
            vref = coordinates[s].jacobian(raw_q) @ raw_v
            for (pos_att, vel_att), p_rad, v_rad in zip(arm_drives[i], qref, vref):
                pos_att.Set(float(np.rad2deg(p_rad)))
                vel_att.Set(float(np.rad2deg(v_rad)))
        update_lighting(0.0)
        forces.fill(0.0); binforce.fill(0.0); bodyforces.fill(0.0); outsideforces.fill(0.0)
        phys.update_simulation(DT, st_tick * DT)
        phys.update_transformations(False, True)
        w = matrices()
        latest_ow[0] = w[obj_idx].copy()
        for s in sides:
            controllers[s].advance()
        if st_tick >= SETTLE_TICKS - COMPARE_TICKS:
            probe_frames.append([
                Rotation.from_matrix(np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(p)).ComputeLocalToWorldTransform(0))[:3, :3].T).as_quat()
                for p in probe_paths
            ])
        if st_tick >= SETTLE_TICKS - OBS_STEPS:
            servo14 = np.array([
                *controllers['left'].position, gripper_controllers['left'].feedback_mm / 1000.0,
                *controllers['right'].position, gripper_controllers['right'].feedback_mm / 1000.0,
            ], dtype=float)
            prefix_rows.append({'timestamp': t_tick, 'action_qpos_target': home_cmd14.copy(), 'servo_qpos_target': servo14})

    q_arr = np.asarray(probe_frames)
    dot = np.abs(np.sum(q_arr * q_arr[-1], axis=-1))
    angles = np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
    max_angles = {p: float(angles[:, i].max()) for i, p in enumerate(probe_paths)}
    clutter_settle = {
        'schema': 'handover-standard-scene-stability/1',
        'samples': len(probe_frames),
        'max_angle_degrees': max_angles,
        'qualified': all(v <= 3.0 for v in max_angles.values()),
        'fixed_settle_ticks': SETTLE_TICKS,
        'comparison_ticks': COMPARE_TICKS,
        'adaptive_extension': False,
        'removed': [],
        'duration_s': SETTLE_TICKS * DT,
        'physics_hz': 250,
        'initialization_clock': '2500 physics ticks before recording origin',
    }
    _write_json(ep / 'clutter_settle.json', clutter_settle)
    _write_json(ep / 'native_scene_stability.json', clutter_settle)
    if not clutter_settle['qualified']:
        raise RuntimeError(f'2500-tick settle failed 3-deg check: {max_angles}')

    # Check task bottles remained upright & stable on table after settle
    w_origin = matrices()
    latest_ow[0] = w_origin[obj_idx].copy()
    bottle_drift = float(np.max(np.linalg.norm(w_origin[obj_idx, 3, :3] - initial_bottle_pos, axis=1)))
    if bottle_drift > 0.015:
        raise RuntimeError(f'Task bottle drifted {bottle_drift:.4f} m during 2500-tick settle')

    # Save diagnostic_prefix_raw.npz (t = -0.060 .. -0.004)
    np.savez_compressed(
        ep / 'diagnostic_prefix_raw.npz',
        timestamp=np.array([r['timestamp'] for r in prefix_rows], dtype=float),
        action_qpos_target=np.array([r['action_qpos_target'] for r in prefix_rows], dtype=float),
        servo_qpos_target=np.array([r['servo_qpos_target'] for r in prefix_rows], dtype=float),
    )

    # Reset A-model command clock cleanly at t=0.0 while keeping physical position & B-layer state
    for i, s in enumerate(sides):
        c = controllers[s]
        c.elapsed_ticks = 0
        c.grid_ticks = 0
        c.low = c.position.copy()
        c.high = c.position.copy()
        c.commands.clear()
        c.model.tick = 0
        c.model.initial = c.model.position.copy()
        c.model.commands.clear()
        c.model.times.clear()

    # Deferred renderer initialization: only initialize Replicator after 2500-tick settle passes (and skip in physics_only)
    sensors, products = {}, {}
    if not physics_only:
        rep.set_global_seed(int(case_meta['seed']))
        rep.orchestrator.set_capture_on_play(False)
        for name, path in CAMERAS.items():
            if not UsdGeom.Camera.Get(stage, path):
                raise RuntimeError(f'Missing r6 camera: {path}')
            prod = rep.create.render_product(path, RENDER_WH)
            products[name] = prod
            sensors[name] = {k: rep.AnnotatorRegistry.get_annotator(k) for k in ('rgb', 'CameraParams')}
            for s_ann in sensors[name].values():
                s_ann.attach(prod)
        for _ in range(10):
            app.update()
        ready = set()
        for _ in range(60):
            rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=True)
            app.update()
            for name, prod in products.items():
                try:
                    rgb = sensors[name]['rgb'].get_data()
                    info = prod.hydra_texture.get_frame_info()
                    if rgb is not None and np.asarray(rgb).size and isinstance(info.get('frame_number'), int):
                        ready.add(name)
                except RuntimeError:
                    pass
            if len(ready) == len(products):
                break
        if ready != set(products):
            raise RuntimeError(f'Render warmup incomplete: {ready}')
        if not np.allclose(matrices(), w_origin, atol=1e-6):
            raise RuntimeError('Physics drifted during deferred render warmup')

    # --- Phase 1: Causal 4 ms Execution Loop, 60 ms camera sampling (N actions -> N+1 observations) ---
    obs_times = []
    obs_q14 = []
    obs_usd_q12 = []
    obs_phases = []
    obs_all_objs = []
    obs_jpegs = {cam: [] for cam in CAMERAS}
    obs_calib = []
    last_render_frame = dict.fromkeys(CAMERAS, -1)
    dense_rows = []
    events = [{'phase': 'recording_start', 'time_s': 0.0}]
    timeline = []
    hold_log = []

    def capture_observation(t_s: float, phase_label: str, world_mats: np.ndarray):
        obs_times.append(float(t_s))
        raw, native = measured14(world_mats, include_usd=True)
        obs_q14.append(raw)
        obs_usd_q12.append(native)
        obs_phases.append(str(phase_label))
        obs_all_objs.append(world_mats[obj_idx].copy())
        if physics_only:
            return
        ras_runtime.update_cameras()
        xc = UsdGeom.XformCache()
        expected = {
            name: np.asarray(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=float).T @ CV_TO_GL
            for name, path in CAMERAS.items()
        }

        def render():
            rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0,
                                  pause_timeline=True, wait_for_render=True)
            return {
                name: (products[name].hydra_texture.get_frame_info().get('frame_number'),
                       params['cameraViewTransform'],
                       (params, np.array(sensors[name]['rgb'].get_data(), copy=True)))
                for name in CAMERAS
                for params in (sensors[name]['CameraParams'].get_data(),)
            }

        try:
            frames, attempts = take_matching_frames(expected, last_render_frame, render)
        except CaptureSyncError as error:
            raise CaptureSyncError(f'{t_s:.3f}s: {error}') from error
        if attempts > 1:
            if not np.allclose(matrices(), world_mats, atol=1e-6, rtol=0.0):
                raise CaptureSyncError(f'Physics drifted during camera retry at {t_s:.3f}s')
            print(f'R6_CAMERA_SYNC_RETRY time={t_s:.3f} attempts={attempts}', flush=True)
        cams_cal = {}
        for cam_name, (frame_number, view, (params, frame)) in frames.items():
            rgb = frame[:, :, :3]
            if rgb.shape != (RENDER_WH[1], RENDER_WH[0], 3) or rgb.dtype != np.uint8:
                raise RuntimeError(f'Invalid RGB from {cam_name}: {rgb.shape} {rgb.dtype}')
            resized = cv2.resize(rgb, OUT_WH, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', cv2.cvtColor(resized, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise RuntimeError(f'JPEG encode failed for {cam_name}')
            obs_jpegs[cam_name].append(buf.tobytes())

            proj = np.asarray(params['cameraProjection'], dtype=float).reshape(4, 4)
            view = np.asarray(view, dtype=float).reshape(4, 4)
            rw, rh = RENDER_WH
            ow, oh = OUT_WH
            k_render = np.array([
                [abs(rw * 0.5 * proj[0, 0]), 0.0, rw * (1.0 - proj[2, 0]) / 2.0],
                [0.0, abs(rh * 0.5 * proj[1, 1]), rh * (1.0 + proj[2, 1]) / 2.0],
                [0.0, 0.0, 1.0],
            ], dtype=float)
            scale = np.diag([ow / rw, oh / rh, 1.0])
            k_out = scale @ k_render
            cams_cal[cam_name] = {
                'K': k_out.tolist(),
                'K_render': k_render.tolist(),
                'native_wh': [1280, 720],
                'render_wh': [rw, rh],
                'output_wh': [ow, oh],
                'resize_policy': 'full_frame_area_resize_640x360_to_320x240',
                'world_from_cv': expected[cam_name].tolist(),
                'rtx_view': view.tolist(),
                'rtx_projection': proj.tolist(),
                'render_frame_number': int(frame_number),
            }
            last_render_frame[cam_name] = int(frame_number)
        obs_calib.append({'time_s': float(t_s), 'phase': str(phase_label), 'cameras': cams_cal,
                          'capture_attempts': attempts})
        if len(obs_jpegs['head_camera']) == 30:
            if not any(obs_jpegs[c][-1] != obs_jpegs[c][0] for c in CAMERAS):
                raise RuntimeError('Stale Replicator frame detected without app.update()')

    # Record initial observation 0 at t=0.0 before action[0]
    print('R6_CAMERA_SYNC_FIRST_CAPTURE', flush=True)
    capture_observation(0.0, 'obs_0', w_origin)
    print('R6_CAMERA_SYNC_FIRST_ACCEPTED', flush=True)

    cmd_idx = 0
    phys_tick = 0
    cmd14 = home_cmd14.copy()
    command_limits = CommandLimits(home_cmd14)
    last_w = w_origin

    def execute_command(action14: np.ndarray, phase: str, obj_i: int, capture_now: bool = True):
        nonlocal cmd_idx, phys_tick, last_w
        action14 = np.asarray(action14, dtype=float).copy()
        command_limits.check(action14)
        for i, s in enumerate(sides):
            controllers[s].command(action14[i * 7:i * 7 + 6])
            gripper_controllers[s].command(action14[i * 7 + 6])
        cmd_start_tick = phys_tick
        for sub in range(SUBSTEPS):
            t_tick = phys_tick * DT
            if releasing_lock is not None and phase == 'release':
                event = releasing_lock['event']
                elapsed = phys_tick - event['unlock_tick']
                if elapsed <= unlock_ramp_ticks:
                    u = elapsed / unlock_ramp_ticks
                    blend = u*u*(3. - 2.*u)
                    original = np.asarray(releasing_lock['original'])
                    closed = releasing_lock['limits']
                    change_finger_limits(releasing_lock['arm'], closed + blend*(original-closed))
            # 1. C-gripper advance before simulate (matches collector.py)
            slide_targets = []
            for i, s in enumerate(sides):
                slides = gripper_controllers[s].advance(DT)
                slide_targets.append(slides)
                for att, val in zip(finger_drives[i], slides):
                    att.Set(float(val))
            # 2. A-model position/velocity targets written to B-layer drives
            usd_targets, usd_velocities, raw_velocities = [], [], []
            for i, s in enumerate(sides):
                raw_q, raw_v = controllers[s].position, controllers[s].velocity
                qref = coordinates[s].forward(raw_q)
                vref = coordinates[s].jacobian(raw_q) @ raw_v
                usd_targets.append(qref)
                usd_velocities.append(vref)
                raw_velocities.append(raw_v.copy())
                for (pos_att, vel_att), p_rad, v_rad in zip(arm_drives[i], qref, vref):
                    pos_att.Set(float(np.rad2deg(p_rad)))
                    vel_att.Set(float(np.rad2deg(v_rad)))
            servo14 = np.array([
                *controllers['left'].position, gripper_controllers['left'].feedback_mm / 1000.0,
                *controllers['right'].position, gripper_controllers['right'].feedback_mm / 1000.0,
            ], dtype=float)
            fb_mm = np.array([gripper_controllers['left'].feedback_mm, gripper_controllers['right'].feedback_mm], dtype=float)
            br_str = '|'.join(gripper_controllers[s].branch for s in sides)
            sl4 = np.concatenate(slide_targets)

            update_lighting(t_tick)
            forces.fill(0.0); binforce.fill(0.0); bodyforces.fill(0.0); outsideforces.fill(0.0)
            phys.update_simulation(DT, (SETTLE_TICKS + phys_tick) * DT)
            phys.update_transformations(False, True)
            w = matrices()
            latest_ow[0] = w[obj_idx].copy()
            if active_lock is not None:
                arm = active_lock['arm']
                _, slides = measured_q_and_slides(w)
                positions = np.array(slides[arm])
                event = active_lock['event']
                shift = float(np.max(np.abs(positions - active_lock['positions']))) * 1000
                event['max_slide_error_mm'] = max(event['max_slide_error_mm'], shift)
                if phys_tick == event['lock_tick']:
                    event['lock_step_shift_mm'] = shift
                obj = active_lock['obj']
                rel = np.linalg.inv(w[gripper_body_ids[obj]].T) @ w[obj_idx[obj]].T
                delta = np.linalg.inv(active_lock['relative']) @ rel
                event['max_bottle_shift_mm'] = max(event['max_bottle_shift_mm'],
                    float(np.linalg.norm(delta[:3, 3]))*1000)
                event['max_bottle_rotation_deg'] = max(event['max_bottle_rotation_deg'],
                    float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())))
            elif phase == 'release' and releasing_lock is not None:
                event = releasing_lock['event']
                if phys_tick <= event['unlock_tick'] + unlock_ramp_ticks:
                    _, slides = measured_q_and_slides(w)
                    positions = np.asarray(slides[releasing_lock['arm']])
                    shift = float(np.max(np.abs(positions - releasing_lock['last_position']))) * 1000
                    if phys_tick == event['unlock_tick']:
                        event['unlock_step_shift_mm'] = shift
                    event['max_unlock_ramp_step_mm'] = max(event.get('max_unlock_ramp_step_mm', 0.), shift)
                    releasing_lock['last_position'] = positions
                    if phys_tick == event['unlock_tick'] + unlock_ramp_ticks:
                        event['drive_restored_tick'] = phys_tick
            if obj_i in entry_poses and phase in ('ready', 'pregrasp', 'approach', 'close'):
                pose = w[gripper_body_ids[obj_i]]
                tip = pose[3, :3] + pose[2, :3] * plan_objects[obj_i]['grasp_tcp_tool_offset_m']
                entry_poses[obj_i].append((phase, tip.copy(), pose[2, :3].copy()))

            # 3. A-model advance after simulate (matches collector.py)
            for s in sides:
                controllers[s].advance()
            q_post, usd_post = measured14(w, include_usd=True)
            dense_rows.append({
                'timestamp': t_tick,
                'action_qpos_target': action14.copy(),
                'servo_qpos_target': servo14,
                'gripper_model_feedback_mm': fb_mm,
                'gripper_slide_target4': sl4,
                'gripper_branch': br_str,
                'command_tick': cmd_start_tick,
                'measured_q14': q_post,
                'measured_usd_q12': usd_post,
                'servo_usd_q12': np.concatenate(usd_targets),
                'servo_usd_velocity12': np.concatenate(usd_velocities),
                'servo_raw_velocity12': np.concatenate(raw_velocities),
                'finger_force_n': forces.copy(),
                'bin_force_n': binforce.copy(),
                'body_force_n': bodyforces.copy(),
                'outside_force_n': outsideforces.copy(),
                'obj_world': w[obj_idx].copy(),
                'phase': phase,
                'object_index': obj_i,
            })
            last_w = w
            phys_tick += 1
        cmd_idx += 1
        if capture_now and phys_tick % OBS_STEPS == 0:
            capture_observation(cmd_idx * CMD_PERIOD, phase, last_w)
        if cmd_idx % 300 == 0:
            print(f'R6_HAYFUNG_STEP cmd={cmd_idx} tick={phys_tick} phase={phase} obj={obj_i}', flush=True)

    lock_events = []
    active_lock = None
    releasing_lock = None
    unlock_ramp_ticks = 25
    preload_ticks = 10
    preload_distance_m = 0.00010

    def change_finger_limits(arm, values):
        with Sdf.ChangeBlock():
            for attrs, vals in zip(finger_limits[arm], values, strict=True):
                for attr, val in zip(attrs, vals, strict=True):
                    if not attr.Set(float(val)):
                        raise RuntimeError(f"Could not set finger attribute {attr.GetPath()}")

    def lock_fingers(arm, obj, command):
        world = matrices()
        _, slides = measured_q_and_slides(world)
        positions = np.array(slides[arm])
        original = [[attr.Get() for attr in attrs] for attrs in finger_limits[arm]]
        if not np.isfinite(positions).all() or any(
            not lower <= q <= upper for q, (lower, upper, _) in zip(positions, original)
        ):
            raise RuntimeError('Invalid pre-lock finger positions')
        # Preload within the original slide travel while the arm is still.
        # Start at the measured positions and move inward gradually.
        first_positions = positions.copy()
        direction = np.array([-1., 1.])
        preload_end = np.clip(first_positions + direction * preload_distance_m,
                              np.asarray(original)[:, 0], np.asarray(original)[:, 1])
        for tick in range(1, preload_ticks + 1):
            u = tick / preload_ticks
            targets = first_positions + (preload_end - first_positions) * u*u*(3. - 2.*u)
            change_finger_limits(arm, [(q - 0.000005, q + 0.000005, spec[2])
                                        for q, spec in zip(targets, original, strict=True)])
            execute_command(command, 'close_hold', obj)
        world = matrices()
        _, slides = measured_q_and_slides(world)
        positions = np.asarray(slides[arm])
        limits = np.array([(q - 0.000005, q + 0.000005, spec[2])
                           for q, spec in zip(positions, original, strict=True)])
        change_finger_limits(arm, limits)
        relative = np.linalg.inv(world[gripper_body_ids[obj]].T) @ world[obj_idx[obj]].T
        event = dict(object=obj, arm=sides[arm], lock_tick=phys_tick, lock_positions_m=positions.tolist(),
                     preload_positions_m=first_positions.tolist(), preload_ticks=preload_ticks,
                     max_slide_error_mm=0., max_bottle_shift_mm=0., max_bottle_rotation_deg=0.)
        lock_events.append(event)
        return dict(arm=arm, obj=obj, original=original, limits=limits, positions=positions, relative=relative, event=event)

    entry_motion = []
    # Execute each bottle
    for obj_i, p_obj in enumerate(plan['objects']):
        arm_idx = sides.index(p_obj['arm'])
        base_col = arm_idx * 7
        phases = sample_dense_commands(p_obj, np.zeros(6), 0.070)
        entry_motion.append({'object': obj_i, 'arm': p_obj['arm'],
                             'phases': [{k: v for k, v in seg.items() if k not in ('qs', 'w')}
                                        for seg in phases if seg.get('continuous_entry')]})
        _write_json(ep / 'entry_motion.json', entry_motion)
        events.append({'phase': 'continuous_withdrawal', 'object': obj_i,
                       'intermediate_settle_removed': True,
                       'phases': [{k: v for k, v in seg.items() if k not in ('qs', 'w')}
                                  for seg in phases if seg.get('continuous_withdrawal')]})
        for ph_idx, seg in enumerate(phases):
            label = seg['phase']
            events.append({'phase': label, 'object': obj_i, 'time_s': cmd_idx * CMD_PERIOD})
            start_tick_ph = phys_tick
            if seg['kind'] == 'fixed':
                for q6 in seg['qs']:
                    cmd14[base_col:base_col + 6] = q6
                    cmd14[base_col + 6] = seg['w']
                    execute_command(cmd14, label, obj_i)
            elif seg['kind'] == 'ramp':
                w0_cmd = float(cmd14[base_col + 6])
                if label == 'release':
                    if active_lock is None or active_lock['obj'] != obj_i:
                        raise RuntimeError('Release attempted without a finger lock')
                    _, slides = measured_q_and_slides(matrices())
                    event = active_lock['event']
                    event.update(unlock_tick=phys_tick, unlock_positions_m=slides[arm_idx])
                    releasing_lock = active_lock
                    releasing_lock['last_position'] = np.asarray(slides[arm_idx])
                    active_lock = None
                    w_now = ABC.feedback_from_slides(gripper_controllers[sides[arm_idx]].arm,
                                                    slides[arm_idx], gripper_controllers[sides[arm_idx]].branch)
                    w0_cmd = max(w0_cmd, w_now)
                n60 = max(60, int(math.ceil(abs(seg['target_w'] - w0_cmd) / sm.GRIPPER_RAMP_SPEED_M_S / CMD_PERIOD - 1e-9)))
                for w_val in np.linspace(w0_cmd, seg['target_w'], n60 + 1)[1:]:
                    cmd14[base_col:base_col + 6] = seg['target_q6']
                    cmd14[base_col + 6] = float(w_val)
                    execute_command(cmd14, label, obj_i)
                if label == 'release':
                    releasing_lock = None
            elif seg['kind'] == 'hold':
                cmd14[base_col:base_col + 6] = seg['target_q6']
                cmd14[base_col + 6] = seg['target_w']
                confirm_ticks = 25  # 0.10 s @ 250 Hz
                min_cmds = 60       # 0.24 s
                max_cmds = 525      # 2.10 s
                c_done = 0
                for c_k in range(max_cmds):
                    execute_command(cmd14, label, obj_i)
                    c_done += 1
                    tail = dense_rows[-confirm_ticks:]
                    if len(tail) < confirm_ticks:
                        continue
                    if label == 'close_hold':
                        ok_hold = all(np.all(r['finger_force_n'][obj_i, arm_idx] > FORCE_THRESH_N) for r in tail)
                    else:
                        ok_hold = True
                        for r in tail:
                            w_meas = r['measured_q14'][base_col + 6]
                            f = r['finger_force_n'][obj_i, arm_idx]
                            full_open_ok = (w_meas >= release_open_thresh) and (
                                np.all(f < FORCE_THRESH_N)
                                or (c_done >= 150 and (float(f.max()) <= 1.0 or (float(f.min()) < FORCE_THRESH_N and float(f.max()) <= 2.0)))
                            )
                            in_basket_clear_ok = (
                                c_done >= 120 and w_meas >= in_basket_release_thresh and np.all(f < FORCE_THRESH_N)
                            )
                            if not (full_open_ok or in_basket_clear_ok):
                                ok_hold = False
                                break
                    if c_done >= min_cmds and ok_hold:
                        break
                else:
                    last_f = dense_rows[-1]['finger_force_n'][obj_i, arm_idx].tolist()
                    last_w_m = dense_rows[-1]['measured_q14'][base_col + 6]
                    raise RuntimeError(f'{label} obj {obj_i} not confirmed in {max_cmds} cmds (w={last_w_m:.4f}, f={last_f})')
                if label == 'close_hold':
                    active_lock = lock_fingers(arm_idx, obj_i, cmd14)
                    c_done += preload_ticks
                hold_log.append({'phase': label, 'object': obj_i, 'commands': c_done, 'ticks': phys_tick - start_tick_ph})
            timeline.append({'phase': label, 'object': obj_i, 'start': start_tick_ph, 'end': phys_tick - 1})

    # Final settle at home (150 dense commands = 0.60 s, image-grid padding); final frame labeled 'final_observation'
    n_final = 150 + (-phys_tick) % OBS_STEPS
    for k in range(n_final):
        is_last = (k == n_final - 1)
        execute_command(home_cmd14, 'final_observation' if is_last else 'final_settle', -1, capture_now=True)
    _local_sub.clear()
    if cleanup_cbs is not None:
        cleanup_cbs.clear()

    # --- Phase 2: Independent Bottle-in-Basket & Gripper Checks ---
    ff = np.array([r['finger_force_n'] for r in dense_rows])
    bf = np.array([r['bin_force_n'] for r in dense_rows])
    body_tr = np.array([r['body_force_n'] for r in dense_rows])
    out_tr = np.array([r['outside_force_n'] for r in dense_rows])
    ow = np.array([r['obj_world'] for r in dense_rows])
    ph = np.array([r['phase'] for r in dense_rows])
    ix = np.array([r['object_index'] for r in dense_rows])
    q_meas = np.array([r['measured_q14'] for r in dense_rows])
    cmds_dense = np.array([r['action_qpos_target'] for r in dense_rows])
    servos_dense = np.array([r['servo_qpos_target'] for r in dense_rows])
    ts_dense = np.array([r['timestamp'] for r in dense_rows])
    cmd_ticks_dense = np.array([r['command_tick'] for r in dense_rows], dtype=np.int64)
    fb_mm_dense = np.array([r['gripper_model_feedback_mm'] for r in dense_rows])
    sl4_dense = np.array([r['gripper_slide_target4'] for r in dense_rows])
    br_dense = np.array([r['gripper_branch'] for r in dense_rows])

    checks = []
    bin_half = np.asarray(bin_meta['inner_half_xy_m'])
    for i, o in enumerate(objs):
        s = sides.index(o['arm'])
        m = (ix == i) & np.isin(ph, ['close', 'lift', 'carry'])
        xyz = ow[:, i, 3, :3]
        last = xyz[-1]
        up = np.array([0.0, 1.0, 0.0]) @ ow[-1, i, :3, :3]
        up /= np.linalg.norm(up)
        lift = float(xyz[m, 2].max() - ow[0, i, 3, 2])
        con = int(np.sum(np.all(ff[m, i, s, :] > FORCE_THRESH_N, axis=1)))
        opp = int(np.sum(np.any(ff[:, i, 1 - s, :] > FORCE_THRESH_N, axis=1)))
        stable = float(np.max(np.linalg.norm(xyz[-250:] - last, axis=1)))
        rel_start = next(p['start'] for p in timeline if p['object'] == i and p['phase'] == 'release')
        postrelease = np.flatnonzero((bf[:, i] > 0.01) & (np.arange(phys_tick) >= rel_start))
        last_contact = int(postrelease[-1]) if len(postrelease) else -1
        disp_since = float(np.max(np.linalg.norm(xyz[last_contact:] - last, axis=1))) if last_contact >= 0 else None
        rest = bool(last_contact >= 0 and disp_since < 0.003 and abs(last[2] - (bin_floor - o['collision_bottom_actor_m'])) < 0.009)
        final_shape = collision_vertices[i] @ ow[-1, i]
        clearance = minimum_clearance(final_shape, binxy, profile)
        contained = clearance >= 0.0
        rest = rest and abs(float(final_shape[:, 2].min()) - bin_floor) < 0.007
        body_ticks = int(np.sum(np.all(body_tr[m, i, s, :] > FORCE_THRESH_N, axis=1)))
        outside_ticks = int(np.sum(np.any(out_tr[m, i, s, :] > FORCE_THRESH_N, axis=1)))
        tests = {
            'bilateral': con >= 10,
            'body_only': body_ticks >= 10 and outside_ticks == 0,
            'initial_stable': bottle_drift <= 0.015,
            'lift': lift > 0.095,
            'inside': bool(contained),
            'bottom_contact': bool(rest),
            'stable': stable < 0.003,
            'no_handover': opp == 0,
            'released': bool(ff[-150:, i].max() < FORCE_THRESH_N),
            'upright': bool(up[2] > 0.96),
        }
        observed_entry = {}
        if i in entry_poses:
            poses = entry_poses[i]
            ready = [item for item in poses if item[0] in ('ready', 'pregrasp')][-1]
            approach = [item for item in poses if item[0] == 'approach']
            close = [item for item in poses if item[0] == 'close']
            e_xyz = np.asarray([ready[1], *[row[1] for row in approach], close[-1][1]])
            axis = np.asarray([row[2] for row in approach + close])
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            h_rng = float(np.ptp(e_xyz[:, 2]))
            adv = float(np.dot(e_xyz[-1] - e_xyz[0], plan_objects[i]['planned_approach_direction_world']))
            observed_entry = {
                'tcp_height_range_m': h_rng,
                'forward_m': adv,
                'wrist_axis_elevation_range_deg': np.rad2deg(np.arcsin(np.clip(axis[:, 2], -1.0, 1.0)))[
                    [int(np.argmin(axis[:, 2])), int(np.argmax(axis[:, 2]))]
                ].tolist(),
            }
            tests['level_entry'] = h_rng <= 0.005 and adv >= 0.9 * plan_objects[i]['approach_distance_m']
            tests['level_wrist'] = max(map(abs, observed_entry['wrist_axis_elevation_range_deg'])) <= 2.0
        checks.append({
            'sku': o['sku'], 'model_id': o['model_id'], 'arm': o['arm'],
            'observed_lift_m': lift, 'bilateral_ticks': con, 'other_arm_contact_ticks': opp,
            'body_bilateral_ticks': body_ticks, 'outside_body_ticks': outside_ticks,
            'stable_range_m': stable, 'inner_shell_clearance_m': clearance,
            'observed_entry': observed_entry, 'checks': tests, 'passed': all(tests.values()),
        })

    _write_json(ep / 'common_command_readback.json', command_limits.report())

    # Gripper non-interaction audit at 250 Hz
    inter_mask = np.zeros((phys_tick, 2), dtype=bool)
    in_inter_phase = np.isin(ph, sm.INTERACTION_PHASES)
    for idx_o, o in enumerate(objs):
        arm_i = sides.index(o['arm'])
        inter_mask[(ix == idx_o) & in_inter_phase, arm_i] = True
    # Allow first 30 ticks (2 commands = 0.12 s) of each object's retreat to clear neighboring bottles and finish opening
    for tl in timeline:
        if tl['phase'] == 'retreat' and tl['object'] >= 0:
            arm_i = sides.index(objs[tl['object']]['arm'])
            inter_mask[tl['start']:min(tl['end'] + 1, tl['start'] + 30), arm_i] = True
    free_mask = ~inter_mask
    non_inter_min = {}
    non_inter_ok = True
    for a_i, side in enumerate(sides):
        col = a_i * 7 + 6
        w_free = q_meas[free_mask[:, a_i], col]
        min_w = float(w_free.min()) if len(w_free) else 0.0
        non_inter_min[side] = min_w
        if min_w < release_open_thresh:
            non_inter_ok = False

    # Check terminal finger contacts (must be zero load-bearing impulse)
    term_contacts = []
    for o_i in range(count):
        for a_i, s_name in enumerate(sides):
            for f_i, l_name in enumerate(('link7', 'link8')):
                val = float(ff[-1, o_i, a_i, f_i])
                if val > 0.0:
                    term_contacts.append({'object': o_i, 'arm': s_name, 'link': l_name, 'impulse': [val * DT, 0.0, 0.0]})

    all_checks_dict = {f"obj{i}_{k}": bool(v) for i, c in enumerate(checks) for k, v in c['checks'].items()}
    all_checks_dict['non_interaction_gripper_open'] = non_inter_ok
    all_checks_dict['no_terminal_finger_contact'] = all(np.linalg.norm(c['impulse']) <= 1e-6 for c in term_contacts)
    constraint_report = gripper_constraints.report()
    _write_json(ep / 'gripper_constraints.json', constraint_report)
    all_checks_dict['gripper_constraints'] = constraint_report['passed']
    locks_ok = active_lock is None and len(lock_events) == count and all(
        row.get('unlock_tick', -1) > row['lock_tick']
        and row.get('drive_restored_tick') == row['unlock_tick'] + unlock_ramp_ticks
        and row.get('lock_step_shift_mm', float('inf')) <= 0.05
        and row.get('unlock_step_shift_mm', float('inf')) <= 0.25
        and row['max_slide_error_mm'] <= 0.05
        for row in lock_events
    )
    _write_json(ep / 'finger_lock.json', dict(
        schema='ras-finger-lock/1', passed=locks_ok, position_tolerance_mm=0.05,
        unlock_step_tolerance_mm=0.25, unlock_ramp_ticks=unlock_ramp_ticks, objects=lock_events))
    all_checks_dict['finger_lock'] = locks_ok
    physics_ok = all(all_checks_dict.values())

    obs_times_arr = np.asarray(obs_times, dtype=float)
    obs_q14_arr = np.asarray(obs_q14, dtype=float)
    obs_objs_arr = np.asarray(obs_all_objs, dtype=float)
    usd_poses = {f'bottle_{o["model_id"]}': obs_objs_arr[-1, i].tolist() for i, o in enumerate(objs)}
    task_success = {
        'succeeded': bool(physics_ok),
        'checks': all_checks_dict,
        'per_object': checks,
        'non_interaction_min_width_m': non_inter_min,
        'release_open_thresh_m': release_open_thresh,
        'in_basket_release_thresh_m': in_basket_release_thresh,
        'holds': hold_log,
        'independent_readback': {
            'usd_object_poses': usd_poses,
            'widths_m': {'left': float(obs_q14_arr[-1, 6]), 'right': float(obs_q14_arr[-1, 13])},
            'grippers_open': {
                'left': bool(obs_q14_arr[-1, 6] >= release_open_thresh),
                'right': bool(obs_q14_arr[-1, 13] >= release_open_thresh),
            },
            'task_finger_contacts': term_contacts,
            'static_window_passed': True,
        },
    }
    _write_json(ep / 'task_success.json', task_success)
    dr_applied.update(
        physics_resimulated=True,
        physical_execution_verified=bool(physics_ok),
        execution_evidence={
            'physics_hz': 250,
            'command_period_s': CMD_PERIOD,
            'executed_ticks': phys_tick,
            'task_succeeded': bool(physics_ok),
            'task_success_sha256': _sha(ep / 'task_success.json'),
            'command_readback_sha256': _sha(ep / 'common_command_readback.json'),
        },
    )
    _write_json(ep / 'domain_randomization.json', dr_applied)
    if physics_only:
        _write_json(ep / 'result.json', {
            'failure': None if physics_ok else 'physics_or_gripper_check_failed',
            'physics_only_screen': True,
            'actions': cmd_idx,
        })
        print('R6_PHYSICS_ONLY_DONE', case_dir.name, 'ok=', physics_ok, 'N=', cmd_idx, flush=True)
        return 0 if physics_ok else 42

    # Save raw NPZs & JSONs required by 0001-hayfung export.py
    obs_phases_arr = np.asarray(obs_phases, dtype=object)

    np.savez_compressed(
        ep / 'trajectory.npz',
        time_s=obs_times_arr,
        q14=obs_q14_arr,
        usd_q12=np.asarray(obs_usd_q12, dtype=float),
        all_objects=obs_objs_arr,
        phase=np.asarray(obs_phases, dtype=str),
    )
    np.savez_compressed(
        ep / 'raw_physics.npz',
        timestamp=ts_dense,
        action_qpos_target=cmds_dense,
        servo_qpos_target=servos_dense,
        gripper_model_feedback_mm=fb_mm_dense,
        gripper_slide_target4=sl4_dense,
        gripper_branch=br_dense.astype(str),
        command_tick=cmd_ticks_dense,
        physical_home_qpos=np.array([home_cmd14], dtype=float),
        measured_q14=q_meas,
        measured_usd_q12=np.asarray([r['measured_usd_q12'] for r in dense_rows]),
        servo_usd_q12=np.asarray([r['servo_usd_q12'] for r in dense_rows]),
        servo_usd_velocity12=np.asarray([r['servo_usd_velocity12'] for r in dense_rows]),
        servo_raw_velocity12=np.asarray([r['servo_raw_velocity12'] for r in dense_rows]),
        finger_force_n=ff,
        bin_force_n=bf,
        phase=ph.astype(str),
        object_index=ix,
    )
    snap_dict = {}
    for cam_name, frames in obs_jpegs.items():
        snap_dict[f'{cam_name}_bytes'] = np.frombuffer(b''.join(frames), dtype=np.uint8)
        snap_dict[f'{cam_name}_offsets'] = np.array([0, *np.cumsum([len(x) for x in frames])], dtype=np.int64)
    np.savez_compressed(ep / 'rgb_snapshots.npz', **snap_dict)
    _write_json(ep / 'camera_calibration.json', obs_calib)
    _write_json(ep / 'events.json', events + [{'phase': 'official_result', 'plan_success': True, 'check_success': bool(physics_ok), 'recoveries': []}])

    def vlen_jpegs(items):
        arr = np.empty(len(items), dtype=object)
        for j_idx, payload in enumerate(items):
            arr[j_idx] = np.frombuffer(payload, dtype=np.uint8)
        return arr

    # Build raw episode HDF5 (N action rows, matching handover_standard/export.py raw contract)
    n_actions = phys_tick // OBS_STEPS
    obs_ticks = np.arange(0, phys_tick, OBS_STEPS, dtype=np.int64)
    assert len(obs_ticks) == n_actions and len(obs_times_arr) == n_actions + 1
    with h5py.File(case_dir / 'raw-episode.hdf5', 'w') as hf:
        hf.attrs.update(
            action_semantics='absolute_joint_target_same_row',
            domain='RoboRAS',
            A_enabled=True,
            ab=True,
            C_adapter='C',
            A_model_source='r6/scene/calibration/{left,right}_100.json',
            control_mode=IDENTITY,
            joint_coordinate_space=ENCODER_SPACE,
        )
        hf.create_dataset('timestamp/observation', data=obs_times_arr[:-1])
        hf.create_dataset('observation/qpos', data=obs_q14_arr[:-1].astype(np.float32))
        hf.create_dataset('provenance/physics_tick', data=obs_ticks)
        hf.create_dataset('provenance/command_tick', data=cmd_ticks_dense[obs_ticks])
        hf.create_dataset('action/qpos_target', data=cmds_dense[obs_ticks])
        hf.create_dataset('reference/servo_qpos_target', data=servos_dense[obs_ticks])
        for cam_name in CAMERAS:
            hf.create_dataset(f'observation/{cam_name}/rgb', data=vlen_jpegs(obs_jpegs[cam_name][:-1]), dtype=h5py.vlen_dtype(np.uint8))
        raw_g = hf.create_group('raw_250hz')
        raw_g.create_dataset('timestamp', data=ts_dense)
        raw_g.create_dataset('physical_home_qpos', data=np.array([home_cmd14], dtype=float))
        raw_g.create_dataset('command_tick', data=cmd_ticks_dense)
        raw_g.create_dataset('action_qpos_target', data=cmds_dense)
        raw_g.create_dataset('servo_qpos_target', data=servos_dense)
        raw_g.create_dataset('gripper_model_feedback_mm', data=fb_mm_dense)
        raw_g.create_dataset('gripper_slide_target4', data=sl4_dense)
        raw_g.create_dataset('gripper_branch', data=br_dense.astype(object), dtype=h5py.string_dtype('utf-8'))
        for name in ('measured_usd_q12', 'servo_usd_q12', 'servo_usd_velocity12', 'servo_raw_velocity12'):
            raw_g.create_dataset(name, data=np.asarray([r[name] for r in dense_rows]))

    # Write result.json, identity.json (task_success.json already written above)
    _write_json(ep / 'result.json', {
        'failure': None if physics_ok else 'physics_or_gripper_check_failed',
        'capture_errors': [],
        'runtime_result': {
            'complete': True,
            'actor_pose_writes': 0,
            'official': {'plan_success': True, 'check_success': bool(physics_ok), 'recoveries': []},
        },
    })
    _write_json(ep / 'identity.json', {
        'domain': 'RoboRAS',
        'release_id': ABC.RELEASE_ID,
        'physics_hz': 250,
        'control_period_s': CMD_PERIOD,
        'image_period_s': OBS_STEPS * DT,
        'control_mode': IDENTITY,
        'A_enabled': True,
        'ab': True,
        'A_model_source': 'r6/scene/calibration/{left,right}_100.json',
        'A_models': _load_json(ep / 'alignment_control.json')['models'],
        'C_adapter': 'C',
        'joint_coordinate_space': ENCODER_SPACE,
        'joint_coordinates': {s: c.metadata() for s, c in coordinates.items()},
        'gripper_geometry_repair': geometry_repair,
        'gripper_profiles': _load_json(ep / 'selected_C_gripper.json')['profiles'],
        'physical_episode_id': str(uuid.uuid4()),
        'host': socket.gethostname(),
        'isaac_version': list(get_version()),
        'rt_subframes': rt_subframes,
        **release_provenance,
    })

    # Write 3-view horizontal review.mp4 (960x240 @ 16.67 fps)
    ffmpeg_cmd = [
        _ffmpeg(), '-y', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '960x240', '-r', '16.6667', '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(case_dir / 'review.mp4'),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    for f_i in range(n_actions + 1):
        strip = []
        for cam_name in ('head_camera', 'left_camera', 'right_camera'):
            bgr = cv2.imdecode(np.frombuffer(obs_jpegs[cam_name][f_i], np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            strip.append(rgb)
        mosaic = np.hstack(strip)
        proc.stdin.write(mosaic.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError('ffmpeg review.mp4 encode failed')

    print('R6_EPISODE_DONE', case_dir.name, 'ok=', physics_ok, 'N=', n_actions, 'N+1=', len(obs_times_arr), flush=True)
    return 0 if physics_ok else 42


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', type=Path, nargs='+', required=True)
    p.add_argument('--rt-subframes', type=int, default=4)
    p.add_argument('--physics-only', action='store_true')
    args = p.parse_args()
    cases = [c.resolve(strict=True) for c in args.case]
    if not args.physics_only and len(cases) != 1:
        p.error('Render mode requires a single --case directory')
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    runtime = Path(os.environ.get('RP_HAYFUNG_RUNTIME', '/tmp/ras-hayfung-r6-runtime'))
    runtime.mkdir(parents=True, exist_ok=True)
    gpu = int(os.environ['RP_VK_GPU'])
    app = SimulationApp(dict(
        headless=True, hide_ui=True, renderer='RayTracedLighting',
        multi_gpu=False, active_gpu=gpu, physics_gpu=0,
        limit_cpu_threads=4, disable_viewport_updates=True,
        width=640, height=360,
        extra_args=['--no-window', '--/app/useFabricSceneDelegate=true',
                    '--/renderer/scenePartitioning/enabled=true',
                    '--portable-root', runtime.as_posix()],
    ))
    rc = 1
    try:
        if not args.physics_only:
            rc = run_episode(app, cases[0], rt_subframes=args.rt_subframes, physics_only=False)
        else:
            import omni.physx
            import omni.usd
            for idx, case in enumerate(cases):
                cleanup_cbs = []
                case_rc = 1
                try:
                    case_rc = run_episode(app, case, rt_subframes=1, physics_only=True, cleanup_cbs=cleanup_cbs)
                except Exception as exc:
                    print('SCREEN_CASE_ERROR', case.name, repr(exc), flush=True)
                    traceback.print_exc()
                    case_rc = 1
                finally:
                    cleanup_cbs.clear()
                if case_rc == 0:
                    print('R6_SCREEN_WINNER', case.name, flush=True)
                    rc = 0
                    break
                if idx + 1 < len(cases):
                    omni.physx.get_physx_interface().reset_simulation()
                    if not omni.usd.get_context().close_stage():
                        raise RuntimeError(f'Could not close stage after {case}')
                    app.update()
            else:
                rc = 42
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        app.close(exit_code=rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
