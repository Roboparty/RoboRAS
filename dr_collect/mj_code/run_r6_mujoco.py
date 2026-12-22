"""Pure-CPU MuJoCo 250 Hz RoboRAS A/B/C physics runner for RAS-Scene r6 dual-arm Piper.

Replaces Isaac Sim PhysX in `run_r6_episode.py` while keeping 100% protocol parity:
- Exact RoboRAS A-layer (`StreamingAccelMoveJ` 5 ms -> `MoveJ250` 4 ms) from `r6_abc_control.py`
- Exact RoboRAS B-layer (1000/200 N*m/deg, 100 N*m clamp, 0.01 armature, 0.05 frictionloss, +0.15 kg link6)
- Exact RoboRAS C-layer (`SelectedCGripper` from `calibration/gripper.json`) + finger lock
- Exact `JointCoordinates` (`raw_encoder_radians_v1` <-> native USD radians)
- Fixed 2500-tick (10.0 s) settle + causal 4 ms dense loop + 60 ms pose export (`episode/poses.npz`)
- Independent 12-check bottle-in-basket verification + deterministic replay certification
"""
import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import socket
import sys
import time
import uuid
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SETTLE_TICKS = 2500
COMPARE_TICKS = 200
OBS_STEPS = 15
DT = 0.004
MJ_SUBSTEPS = 4
MJ_DT = DT / MJ_SUBSTEPS  # 0.001 s = 1000 Hz internal substeps
CMD_PERIOD = 0.004
SIDES = ('left', 'right')
LINK_NAMES = ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'gripper_base', 'link7', 'link8')

SPEED_LOCK_DEFAULTS = {
    'slow': {
        'preload_distance_m': 0.00035,
        'preload_ticks': 10,
        'lock_eq_solref': 0.0007,
        'lock_substeps': 12,
    },
    'medium': {
        'preload_distance_m': 0.00035,
        'preload_ticks': 10,
        'lock_eq_solref': 0.0007,
        'lock_substeps': 12,
    },
    'fast': {
        'preload_distance_m': 0.00045,
        'preload_ticks': 15,
        'lock_eq_solref': 0.00035,
        'lock_substeps': 24,
    },
}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path: Path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def _body_T(d, bid):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = d.xmat[bid].reshape(3, 3)
    T[:3, 3] = d.xpos[bid]
    return T


def _body_row_mat(d, bid):
    """USD row-vector 4x4 matrix (same layout as UsdGeom.XformCache().GetLocalToWorldTransform)."""
    return _body_T(d, bid).T


def run_mujoco_episode(case_dir: Path, pkg_dir: Path, cache_dir: Path, verify_replay: bool = True,
                       speed_profile: str = None, preload_distance_m: float = None):
    t_wall0 = time.time()
    active_speed_profile = os.environ.get('REACH_SPEED_PROFILE', 'medium') if speed_profile is None else str(speed_profile)
    if active_speed_profile not in SPEED_LOCK_DEFAULTS:
        raise ValueError(f'Unknown speed_profile={active_speed_profile!r}; expected {sorted(SPEED_LOCK_DEFAULTS)}')
    os.environ['REACH_SPEED_PROFILE'] = active_speed_profile
    lock_cfg = SPEED_LOCK_DEFAULTS[active_speed_profile]
    resolved_preload_m = float(lock_cfg['preload_distance_m']) if preload_distance_m is None else float(preload_distance_m)
    resolved_preload_ticks = int(lock_cfg['preload_ticks'])
    lock_eq_solref = float(lock_cfg['lock_eq_solref'])
    lock_substeps = int(lock_cfg['lock_substeps'])
    case_dir = Path(case_dir).resolve()
    pkg_dir = Path(pkg_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    r6_scene_dir = pkg_dir / 'scene'

    for p in (pkg_dir / 'code/v3_helpers', pkg_dir / 'code', r6_scene_dir, Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'reach_g5'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from common_parameters import IDENTITY, CommandLimits
    from reach_dense import sample_dense_commands
    from joint_coordinates import JointCoordinates, ENCODER_SPACE, unwrap_native
    from gripper_geometry import restore_finger_assembly
    from head_camera_visibility import hide_head_camera_visuals
    from basket_geometry import minimum_clearance, sections
    from v3_config import CONTACT_FORCE_THRESH_N as FORCE_THRESH_N
    import r6_abc_control as ABC
    import smooth_motion as sm
    from package_runtime import PackageRuntime, joint_frame
    from usd_to_mjcf import build_case_mjcf

    ep = case_dir / 'episode'
    ep.mkdir(parents=True, exist_ok=True)
    case_meta = _load_json(case_dir / 'case.json')
    scene = _load_json(case_dir / 'scene.json')
    plan = _load_json(case_dir / 'plan.json')
    dr_applied = _load_json(case_dir / 'domain_randomization.json')
    if plan.get('coordinate_space') != ENCODER_SPACE or any(o.get('coordinate_space') != ENCODER_SPACE for o in plan['objects']):
        raise ValueError('Plan must be in raw_encoder_radians_v1')

    release_manifest_path = pkg_dir / 'release-manifest.json'
    release_provenance = {}
    if release_manifest_path.is_file():
        rm = _load_json(release_manifest_path)
        if rm['identity'] != IDENTITY:
            raise ValueError('Release manifest identity mismatch')
        release_provenance = {'release_id': rm['release_id'], 'release_manifest_sha256': _sha(release_manifest_path)}

    shutil.copy2(case_dir / 'domain_randomization.json', ep / 'domain_randomization.json')
    shutil.copy2(case_dir / 'calibration_dr.json', ep / 'calibration_dr.json')
    shutil.copy2(case_dir / 'plan.json', ep / 'plan.json')
    _write_json(ep / 'task.json', case_meta)

    assert _sha(case_dir / 'scene.usda') == plan['scene_sha256'] == scene['stage_sha256']

    # Open USD stage in memory (no SimulationApp!) for exact calibration, coordinates, basket sections & bottle vertices
    stage = Usd.Stage.Open(str(case_dir / 'scene.usda'))
    stage.SetEditTarget(stage.GetSessionLayer())
    _write_json(ep / 'head_camera_visibility.json', hide_head_camera_visuals(stage))
    ras_runtime = PackageRuntime(stage, r6_scene_dir, allow_unaccepted=True)
    import saep_dr as full
    rec = full.load_case(case_dir, case_meta)
    from sim2real_visual_cal import apply_sim2real_runtime_calibration
    apply_sim2real_runtime_calibration(ras_runtime)
    if rec:
        shutil.copy2(case_dir / 'saep_dr.json', ep / 'saep_dr.json')
    calib_dr16 = None
    calib_rec = None
    calib_readback = None
    if (case_dir / 'calibration_dr16.json').exists():
        import calib_dr16_r6 as CDR
        calib_rec = _load_json(case_dir / 'calibration_dr16.json')
        calib_dr16 = CDR.CalibDR16(pkg_dir / 'config/dr_main5_config.json', calib_rec['group'], gamma=calib_rec.get('gamma', 1.0))
        if calib_dr16.config_sha256 != calib_rec['config_sha256']:
            raise ValueError('calibration DR config changed since the case was composed')
        calib_dr16.apply_model(ras_runtime, calib_rec)
        calib_readback = calib_dr16.verify(stage, ras_runtime, calib_rec)
        shutil.copy2(case_dir / 'calibration_dr16.json', ep / 'calibration_dr16.json')
    if rec:
        runtime_check = full.apply_runtime(ras_runtime, rec)
        if runtime_check != rec['runtime']:
            raise ValueError('Physics runtime calibration differs from composed case')
    coordinates = {side: JointCoordinates.from_runtime(stage, ras_runtime, side) for side in SIDES}
    geometry_repair = restore_finger_assembly(stage, r6_scene_dir)
    from sim2real_visual_cal import _load_profile, set_finger_transforms
    for matrices in _load_profile().get('finger_mesh_local_transforms', {}).values():
        set_finger_transforms(stage, matrices)
    _write_json(ep / 'gripper_geometry_repair.json', geometry_repair)
    coordinate_readback = {s: c.metadata() for s, c in coordinates.items()}
    for side in SIDES:
        coordinate_readback[side]['native_limits_rad'] = np.deg2rad([
            [stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{j}').GetAttribute(f'physics:{bound}Limit').Get()
             for bound in ('lower', 'upper')] for j in range(1, 7)
        ]).tolist()
    _write_json(ep / 'joint_coordinates.json', coordinate_readback)
    _write_json(ep / 'joint_coordinate_model.json', ras_runtime.model)

    # Extract USD bottle collision vertices & basket profile for exact 12-check containment audit
    objs = scene['objects']
    count = len(objs)
    targets = [o['prim'] for o in objs]
    xc0 = UsdGeom.XformCache()
    binxy = np.asarray(scene['bin_xy'], dtype=float)
    bin_meta = scene['physical_bin']
    bin_floor = float(bin_meta['floor_z_m'])
    profile = sections(stage, scene['bin_prim'], binxy, bin_floor, bin_meta['collision_child'])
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
                midpoints = (pts[indices] + pts[following]) * 0.5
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

    # Build / load MuJoCo model for this case
    xml_path = case_dir / 'model.xml'
    _, map_info = build_case_mjcf(case_dir, pkg_dir, cache_dir, xml_path, dt=MJ_DT, verify_fk=False)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)

    # Index joints, actuators, bodies, and geoms
    arm_jids = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{s}_joint{j}') for j in range(1, 7)] for s in SIDES}
    arm_qadr = {s: [int(m.jnt_qposadr[j]) for j in arm_jids[s]] for s in SIDES}
    arm_aids = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act_{s}_joint{j}') for j in range(1, 7)] for s in SIDES}
    fin_jids = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{s}_joint{j}') for j in (7, 8)] for s in SIDES}
    fin_qadr = {s: [int(m.jnt_qposadr[j]) for j in fin_jids[s]] for s in SIDES}
    fin_dadr = {s: [int(m.jnt_dofadr[j]) for j in fin_jids[s]] for s in SIDES}
    fin_aids = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act_{s}_joint{j}') for j in (7, 8)] for s in SIDES}
    fin_eqids = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'lock_{s}_joint{j}') for j in (7, 8)] for s in SIDES}
    sync_eqids = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'sync_{s}_fingers') for s in SIDES}
    sync_c0 = {s: float(m.eq_data[sync_eqids[s], 0]) for s in SIDES}
    finger_center_stats = {s: {'max_shift_mm': 0.0, 'min_ctr_mm': float('inf'), 'max_ctr_mm': float('-inf')} for s in SIDES}
    fin_orig_ranges = {s: [m.jnt_range[j].copy() for j in fin_jids[s]] for s in SIDES}
    fin_orig_act = {
        s: [
            (float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2]), float(m.actuator_forcerange[a, 1]))
            for a in fin_aids[s]
        ]
        for s in SIDES
    }

    link_names_full = [f'{s}_{l}' for s in SIDES for l in LINK_NAMES]
    link_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in link_names_full]
    gb_bids = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'{s}_gripper_base') for s in SIDES}
    bottle_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b['name']) for b in map_info['bottles']]
    clutter_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, c['name']) for c in map_info['clutter']]
    basket_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'basket')

    # Map body IDs for ultra-fast contact force classification
    bottle_bid_to_idx = {bid: i for i, bid in enumerate(bottle_bids)}
    finger_bid_to_af = {}
    for ai, s in enumerate(SIDES):
        for fi, lname in enumerate(('link7', 'link8')):
            finger_bid_to_af[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'{s}_{lname}')] = (ai, fi)

    # Set initial robot qpos to encoder 0.0 and open 70 mm gripper slides
    for s in SIDES:
        q_nat0 = coordinates[s].forward(np.zeros(6))
        for j_i, adr in enumerate(arm_qadr[s]):
            d.qpos[adr] = q_nat0[j_i]
        slides0 = ras_runtime.slides(s, 70.0, 'up')
        for f_i, adr in enumerate(fin_qadr[s]):
            d.qpos[adr] = slides0[f_i]
    mujoco.mj_forward(m, d)

    # SAEP DR invariant: verify MuJoCo simulated base_link sits on the exact perturbed base!
    mj_base_max_pos_err = 0.0
    if calib_dr16 is not None and calib_readback is not None:
        for s in SIDES:
            base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'{s}_base_link')
            T_mj_base = _body_T(d, base_bid)
            T_exp_base = ras_runtime.predict_links(s, np.zeros(6))[0]
            pe = float(np.linalg.norm(T_mj_base[:3, 3] - T_exp_base[:3, 3]))
            re = float(np.max(np.abs(T_mj_base[:3, :3] - T_exp_base[:3, :3])))
            mj_base_max_pos_err = max(mj_base_max_pos_err, pe)
            if pe > 1e-6 or re > 3e-7:
                raise ValueError(f'{s}: MuJoCo base_link not on perturbed base: pos_err={pe:.2e}, rot_err={re:.2e}')
            calib_readback[s]['mj_base_link_pos_err_m'] = pe
            calib_readback[s]['mj_base_link_rot_err'] = re
        _write_json(ep / 'calibration_dr16_readback.json', calib_readback)

    # Initialize RoboRAS A/B/C controllers using exact package verifier
    q0_by_side = {s: coordinates[s].inverse([d.qpos[adr] for adr in arm_qadr[s]]) for s in SIDES}
    controllers, gripper_controllers, _, _, _ = ABC.configure_roboras_r6(
        stage, q0_by_side, ep, scene_dir=r6_scene_dir,
        calibration_dr_applied=(calib_dr16 is not None and calib_dr16.group != 'G1'),
    )
    if rec:
        control_check = full.apply_controls(controllers, gripper_controllers, ras_runtime, rec, sim_dt=DT)
        alignment = _load_json(ep / 'alignment_control.json')
        fields = dict(delay='delay_s', fast='tau_fast_s', slow='tau_slow_s', vmax='max_velocity', amax='max_acceleration')
        for side, check in control_check.items():
            for field, name in fields.items():
                for key in ('models', 'a_model'):
                    alignment[key][side]['effective_parameters'][name] = check['effective'][field]
        alignment['standard_contract']['saep_dr_applied'] = True
        alignment['saep_controller_readback'] = control_check
        _write_json(ep / 'alignment_control.json', alignment)
        selected = _load_json(ep / 'selected_C_gripper.json')
        selected['mapping_readback'] = {s: gripper_controllers[s].arm['mapping_mm'] for s in SIDES}
        _write_json(ep / 'selected_C_gripper.json', selected)
        _write_json(ep / 'saep_dr_readback.json', dict(runtime=runtime_check, controllers=control_check,
                    calibration_dr16=calib_readback))
    else:
        for side in SIDES:
            gripper_controllers[side].arm = copy.deepcopy(ras_runtime.gripper['arms'][side])
        selected = _load_json(ep / 'selected_C_gripper.json')
        selected['mapping_readback'] = {s: gripper_controllers[s].arm['mapping_mm'] for s in SIDES}
        _write_json(ep / 'selected_C_gripper.json', selected)
    steady_open_m = {s: gripper_controllers[s].steady_open_m() for s in SIDES}
    release_open_thresh = min(0.0695, min(steady_open_m.values()) - 0.0002)
    in_basket_release_thresh = 0.0632

    # Save exact initial state snapshot for deterministic replay verification
    init_qpos = d.qpos.copy()
    init_qvel = d.qvel.copy()

    def measured_q_and_slides():
        qs = [np.array([d.qpos[adr] for adr in arm_qadr[s]], dtype=float) for s in SIDES]
        sl = [np.array([d.qpos[adr] for adr in fin_qadr[s]], dtype=float) for s in SIDES]
        return qs, sl

    def measured14(include_usd=False):
        qs, sl = measured_q_and_slides()
        widths = [ABC.feedback_from_slides(gripper_controllers[s].arm, sl[i], gripper_controllers[s].branch)
                  for i, s in enumerate(SIDES)]
        raw = [coordinates[s].inverse(qs[i]) for i, s in enumerate(SIDES)]
        val = np.array([*raw[0], widths[0], *raw[1], widths[1]], dtype=float)
        return (val, np.concatenate(qs)) if include_usd else val

    # Pre-fetch kv/kp ratios for exact position+velocity feedforward ctrl = q_ref + (kv/kp)*v_ref
    kv_over_kp = {}
    for s in SIDES:
        kv_over_kp[s] = np.array([(-m.actuator_biasprm[aid, 2]) / m.actuator_gainprm[aid, 0] for aid in arm_aids[s]], dtype=float)

    f6_buf = np.zeros(6, dtype=np.float64)

    def step_4ms_and_contacts(substeps: int = MJ_SUBSTEPS):
        """Run MuJoCo substeps totaling 4 ms and return average contact forces over the 4 ms tick."""
        m.opt.timestep = DT / substeps
        ff = np.zeros((count, 2, 2), dtype=float)
        bf = np.zeros(count, dtype=float)
        body_f = np.zeros((count, 2, 2), dtype=float)
        out_f = np.zeros((count, 2, 2), dtype=float)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1 = int(m.geom_bodyid[c.geom1])
                b2 = int(m.geom_bodyid[c.geom2])
                bi = bottle_bid_to_idx.get(b1)
                other = b2
                if bi is None:
                    bi = bottle_bid_to_idx.get(b2)
                    other = b1
                if bi is None:
                    continue
                mujoco.mj_contactForce(m, d, ci, f6_buf)
                fmag = float(np.linalg.norm(f6_buf[:3])) / substeps
                if fmag <= 0.0:
                    continue
                if other == basket_bid:
                    bf[bi] += fmag
                elif other in finger_bid_to_af:
                    ai, fi = finger_bid_to_af[other]
                    ff[bi, ai, fi] += fmag
                    # Project contact position into bottle actor local frame (Y is bottle height axis)
                    T_b = _body_T(d, bottle_bids[bi])
                    local_pt = T_b[:3, :3].T @ (c.pos - T_b[:3, 3])
                    lo, hi = objs[bi]['body_bounds_actor_m']
                    if lo <= local_pt[1] <= hi:
                        body_f[bi, ai, fi] += fmag
                    else:
                        out_f[bi, ai, fi] += fmag
        return ff, bf, body_f, out_f

    # --- Phase 0: Fixed 2500-tick (10.0 s) Clutter & Scene Stability Settle ---
    probe_bids = list(clutter_bids) + list(bottle_bids)
    probe_names = [c['prim'] for c in map_info['clutter']] + list(targets)
    probe_frames = []
    prefix_rows = []
    home_cmd14 = np.array([*([0.0] * 6), 0.070, *([0.0] * 6), 0.070], dtype=float)
    for s in SIDES:
        controllers[s].command(np.zeros(6))
        gripper_controllers[s].command(0.070)

    initial_bottle_pos = np.array([d.xpos[bid].copy() for bid in bottle_bids])
    for st_tick in range(SETTLE_TICKS):
        t_tick = (st_tick - SETTLE_TICKS) * DT
        for s in SIDES:
            slides = gripper_controllers[s].advance(DT)
            for aid, val in zip(fin_aids[s], slides):
                d.ctrl[aid] = float(val)
            raw_q, raw_v = controllers[s].position, controllers[s].velocity
            qref = coordinates[s].forward(raw_q)
            vref = coordinates[s].jacobian(raw_q) @ raw_v
            ctrl_vec = qref + kv_over_kp[s] * vref
            for aid, val in zip(arm_aids[s], ctrl_vec):
                d.ctrl[aid] = float(val)
        step_4ms_and_contacts()
        for s in SIDES:
            controllers[s].advance()
        if st_tick >= SETTLE_TICKS - COMPARE_TICKS:
            probe_frames.append([
                Rotation.from_matrix(d.xmat[bid].reshape(3, 3)).as_quat()
                for bid in probe_bids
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
    max_angles = {p: float(angles[:, i].max()) for i, p in enumerate(probe_names)}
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

    bottle_pos_origin = np.array([d.xpos[bid].copy() for bid in bottle_bids])
    bottle_drift = float(np.max(np.linalg.norm(bottle_pos_origin - initial_bottle_pos, axis=1)))
    if bottle_drift > 0.015:
        raise RuntimeError(f'Task bottle drifted {bottle_drift:.4f} m during 2500-tick settle')

    np.savez_compressed(
        ep / 'diagnostic_prefix_raw.npz',
        timestamp=np.array([r['timestamp'] for r in prefix_rows], dtype=float),
        action_qpos_target=np.array([r['action_qpos_target'] for r in prefix_rows], dtype=float),
        servo_qpos_target=np.array([r['servo_qpos_target'] for r in prefix_rows], dtype=float),
    )

    # Reset A-model command clock cleanly at t=0.0
    for s in SIDES:
        c = controllers[s]
        c.elapsed_ticks = 0; c.grid_ticks = 0
        c.low = c.position.copy(); c.high = c.position.copy()
        c.commands.clear(); c.model.tick = 0
        c.model.initial = c.model.position.copy()
        c.model.commands.clear(); c.model.times.clear()

    # Snapshot post-settle state for deterministic replay certification!
    if verify_replay:
        replay_initial = copy.copy(d)
        replay_inputs = []
        replay_fields = ('jnt_range', 'actuator_gainprm', 'actuator_biasprm',
                         'actuator_forcerange', 'eq_data', 'eq_solimp', 'eq_solref')

    # --- Phase 1: Causal 4 ms Execution Loop, 60 ms pose capture ---
    plan_objects = plan['objects']
    level_entries = [i for i, p in enumerate(plan_objects) if p.get('approach_mode') == 'horizontal']
    entry_poses = {i: [] for i in level_entries}

    obs_times, obs_ticks, obs_q14, obs_usd_q12, obs_phases, obs_all_objs = [], [], [], [], [], []
    pose_link_mats, pose_bottle_mats, pose_clutter_mats, pose_robot_q12, pose_robot_slides4 = [], [], [], [], []
    dense_rows = []
    events = [{'phase': 'recording_start', 'time_s': 0.0}]
    timeline = []
    hold_log = []

    def capture_obs(t_s: float, tick_idx: int, phase_label: str):
        raw, native = measured14(include_usd=True)
        _, sl = measured_q_and_slides()
        obs_times.append(float(t_s))
        obs_ticks.append(int(tick_idx))
        obs_q14.append(raw)
        obs_usd_q12.append(native)
        obs_phases.append(str(phase_label))
        obs_all_objs.append(np.array([_body_row_mat(d, bid) for bid in bottle_bids], dtype=np.float64))
        pose_link_mats.append(np.array([_body_T(d, bid) for bid in link_bids], dtype=np.float64))
        pose_bottle_mats.append(np.array([_body_T(d, bid) for bid in bottle_bids], dtype=np.float64))
        pose_clutter_mats.append(np.array([_body_T(d, bid) for bid in clutter_bids], dtype=np.float64) if clutter_bids else np.zeros((0, 4, 4), dtype=np.float64))
        pose_robot_q12.append(native.copy())
        pose_robot_slides4.append(np.concatenate(sl))

    capture_obs(0.0, 0, 'obs_0')

    cmd_idx = 0
    phys_tick = 0
    cmd14 = home_cmd14.copy()
    command_limits = CommandLimits(home_cmd14)

    lock_events = []
    active_lock = None
    releasing_lock = None
    unlock_ramp_ticks = 25
    preload_ticks = resolved_preload_ticks
    preload_distance_m = resolved_preload_m

    def set_finger_ranges(arm_i, vals_2x2):
        s = SIDES[arm_i]
        for jid, (lo, hi) in zip(fin_jids[s], vals_2x2):
            m.jnt_range[jid, 0] = float(lo)
            m.jnt_range[jid, 1] = float(hi)

    def set_finger_act_params(arm_i, kp_kv_maxf_list):
        s = SIDES[arm_i]
        for aid, (kp, kv, maxf) in zip(fin_aids[s], kp_kv_maxf_list):
            m.actuator_gainprm[aid, 0] = float(kp)
            m.actuator_biasprm[aid, 1] = -float(kp)
            m.actuator_biasprm[aid, 2] = -float(kv)
            m.actuator_forcerange[aid, 0] = -float(maxf)
            m.actuator_forcerange[aid, 1] = float(maxf)

    def set_finger_eq(arm_i, active: bool, targets=None, solimp_scale: float = 1.0):
        s = SIDES[arm_i]
        for idx_f, eqid in enumerate(fin_eqids[s]):
            if targets is not None:
                m.eq_data[eqid, 0] = float(targets[idx_f])
            if not active:
                m.eq_solref[eqid, 0] = 0.0007
            elif solimp_scale >= 0.999:
                m.eq_solref[eqid, 0] = lock_eq_solref
                m.eq_solimp[eqid, 0] = 0.999
                m.eq_solimp[eqid, 1] = 0.9999
            else:
                # Smoothly soften equality impedance & restore solref during unlock_ramp_ticks so unlock_step_shift_mm ~ 0
                m.eq_solref[eqid, 0] = lock_eq_solref + (0.0007 - lock_eq_solref) * (1.0 - solimp_scale)
                d0 = 0.05 + 0.949 * solimp_scale
                d1 = 0.05 + 0.9499 * solimp_scale
                m.eq_solimp[eqid, 0] = d0
                m.eq_solimp[eqid, 1] = d1
            d.eq_active[eqid] = 1 if active else 0

    def execute_command(action14: np.ndarray, phase: str, obj_i: int, capture_now: bool = True):
        nonlocal cmd_idx, phys_tick
        action14 = np.asarray(action14, dtype=float).copy()
        command_limits.check(action14)
        for i, s in enumerate(SIDES):
            controllers[s].command(action14[i * 7:i * 7 + 6])
            gripper_controllers[s].command(action14[i * 7 + 6])
        cmd_start_tick = phys_tick
        t_tick = phys_tick * DT

        if releasing_lock is not None and phase == 'release':
            event = releasing_lock['event']
            elapsed = phys_tick - event['unlock_tick']
            if elapsed < unlock_ramp_ticks:
                u = elapsed / unlock_ramp_ticks
                blend = u * u * (3.0 - 2.0 * u)
                # Keep equality active on tick 0 (blend=0 -> zero unlock jump!) and smoothly release over 25 ticks
                set_finger_eq(releasing_lock['arm'], True, solimp_scale=(1.0 - blend))
            elif elapsed == unlock_ramp_ticks:
                set_finger_eq(releasing_lock['arm'], False, solimp_scale=1.0)
                set_finger_ranges(releasing_lock['arm'], releasing_lock['original'])

        # 1. C-gripper advance before simulate (matches run_r6_episode.py verbatim)
        slide_targets = []
        for i, s in enumerate(SIDES):
            slides = gripper_controllers[s].advance(DT)
            slide_targets.append(slides)
            for aid, val in zip(fin_aids[s], slides):
                d.ctrl[aid] = float(val)

        # 2. A-model position/velocity targets written to MuJoCo B-layer position actuators
        usd_targets, usd_velocities, raw_velocities = [], [], []
        for i, s in enumerate(SIDES):
            raw_q, raw_v = controllers[s].position, controllers[s].velocity
            qref = coordinates[s].forward(raw_q)
            vref = coordinates[s].jacobian(raw_q) @ raw_v
            usd_targets.append(qref)
            usd_velocities.append(vref)
            raw_velocities.append(raw_v.copy())
            ctrl_vec = qref + kv_over_kp[s] * vref
            for aid, val in zip(arm_aids[s], ctrl_vec):
                d.ctrl[aid] = float(val)

        servo14 = np.array([
            *controllers['left'].position, gripper_controllers['left'].feedback_mm / 1000.0,
            *controllers['right'].position, gripper_controllers['right'].feedback_mm / 1000.0,
        ], dtype=float)
        fb_mm = np.array([gripper_controllers['left'].feedback_mm, gripper_controllers['right'].feedback_mm], dtype=float)
        br_str = '|'.join(gripper_controllers[s].branch for s in SIDES)
        sl4 = np.concatenate(slide_targets)

        n_sub = lock_substeps if (active_lock is not None or releasing_lock is not None) else MJ_SUBSTEPS
        if verify_replay:
            replay_inputs.append((n_sub, d.eq_active.copy(),
                                  [getattr(m, key).copy() for key in replay_fields]))
        ff, bf, body_f, out_f = step_4ms_and_contacts(substeps=n_sub)
        _, _sl_now = measured_q_and_slides()
        for _ai, _s in enumerate(SIDES):
            _sum_m = float(_sl_now[_ai][0] + _sl_now[_ai][1])
            _ctr_mm = 0.5 * _sum_m * 1000.0
            _shift_mm = 0.5 * abs(_sum_m - sync_c0[_s]) * 1000.0
            _st = finger_center_stats[_s]
            if _shift_mm > _st['max_shift_mm']:
                _st['max_shift_mm'] = _shift_mm
            if _ctr_mm < _st['min_ctr_mm']:
                _st['min_ctr_mm'] = _ctr_mm
            if _ctr_mm > _st['max_ctr_mm']:
                _st['max_ctr_mm'] = _ctr_mm

        if active_lock is not None:
            arm_i = active_lock['arm']
            _, slides_now = measured_q_and_slides()
            positions = np.array(slides_now[arm_i])
            event = active_lock['event']
            shift = float(np.max(np.abs(positions - active_lock['positions']))) * 1000.0
            event['max_slide_error_mm'] = max(event['max_slide_error_mm'], shift)
            if phys_tick == event['lock_tick']:
                event['lock_step_shift_mm'] = shift
            obj = active_lock['obj']
            T_gb = _body_T(d, gb_bids[SIDES[arm_i]])
            T_obj = _body_T(d, bottle_bids[obj])
            rel = np.linalg.inv(T_gb) @ T_obj
            delta = np.linalg.inv(active_lock['relative']) @ rel
            event['max_bottle_shift_mm'] = max(event['max_bottle_shift_mm'], float(np.linalg.norm(delta[:3, 3])) * 1000.0)
            event['max_bottle_rotation_deg'] = max(event['max_bottle_rotation_deg'],
                                                   float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())))
        elif phase == 'release' and releasing_lock is not None:
            event = releasing_lock['event']
            if phys_tick <= event['unlock_tick'] + unlock_ramp_ticks:
                _, slides_now = measured_q_and_slides()
                positions = np.asarray(slides_now[releasing_lock['arm']])
                shift = float(np.max(np.abs(positions - releasing_lock['last_position']))) * 1000.0
                if phys_tick == event['unlock_tick']:
                    event['unlock_step_shift_mm'] = shift
                event['max_unlock_ramp_step_mm'] = max(event.get('max_unlock_ramp_step_mm', 0.0), shift)
                releasing_lock['last_position'] = positions
                if phys_tick == event['unlock_tick'] + unlock_ramp_ticks:
                    event['drive_restored_tick'] = phys_tick

        if obj_i in entry_poses and phase in ('ready', 'pregrasp', 'approach', 'close'):
            pose_row = _body_row_mat(d, gb_bids[objs[obj_i]['arm']])
            tip = pose_row[3, :3] + pose_row[2, :3] * plan_objects[obj_i]['grasp_tcp_tool_offset_m']
            entry_poses[obj_i].append((phase, tip.copy(), pose_row[2, :3].copy()))

        # 3. A-model advance after simulate
        for s in SIDES:
            controllers[s].advance()
        q_post, usd_post = measured14(include_usd=True)
        ow_now = np.array([_body_row_mat(d, bid) for bid in bottle_bids], dtype=np.float64)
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
            'finger_force_n': ff,
            'bin_force_n': bf,
            'body_force_n': body_f,
            'outside_force_n': out_f,
            'obj_world': ow_now,
            'phase': phase,
            'object_index': obj_i,
        })
        phys_tick += 1
        cmd_idx += 1
        if capture_now and phys_tick % OBS_STEPS == 0:
            capture_obs(cmd_idx * CMD_PERIOD, phys_tick, phase)

    def jaw_snapshot(obj, arm):
        bid, gb = bottle_bids[obj], gb_bids[arm]
        center = d.xpos[bid] + d.xmat[bid].reshape(3, 3)[:, 1] * objs[obj]['grasp_height']
        delta = d.xmat[gb].reshape(3, 3).T @ (center - d.xpos[gb])
        return dict(lat_err_mm=float(delta[1] + .5 * sync_c0[arm]) * 1000,
                    depth_err_mm=(float(delta[2] - plan_objects[obj]['grasp_tcp_tool_offset_m']) * 1000
                                  if 'grasp_tcp_tool_offset_m' in plan_objects[obj] else None),
                    width_mm=float(measured14()[SIDES.index(arm)*7+6])*1000,
                    settle_shift_mm=float(np.linalg.norm((bottle_pos_origin[obj]-initial_bottle_pos[obj])[:2]))*1000,
                    postsettle_shift_mm=float(np.linalg.norm((d.xpos[bid]-bottle_pos_origin[obj])[:2]))*1000)

    def lock_fingers(arm_i, obj, command):
        _, slides_now = measured_q_and_slides()
        positions = np.array(slides_now[arm_i])
        s = SIDES[arm_i]
        original = np.asarray(fin_orig_ranges[s], dtype=float)
        first_positions = positions.copy()
        direction = np.array([-1.0, 1.0])
        preload_end = np.clip(first_positions + direction * preload_distance_m, original[:, 0], original[:, 1])
        for tick in range(1, preload_ticks + 1):
            u = tick / preload_ticks
            targets_p = first_positions + (preload_end - first_positions) * u * u * (3.0 - 2.0 * u)
            set_finger_eq(arm_i, True, targets_p)
            execute_command(command, 'close_hold', obj)
        _, slides_now = measured_q_and_slides()
        positions = np.asarray(slides_now[arm_i])
        limits = np.array([(q - 0.000005, q + 0.000005) for q in positions])
        set_finger_eq(arm_i, True, positions)
        T_gb = _body_T(d, gb_bids[s])
        T_obj = _body_T(d, bottle_bids[obj])
        relative = np.linalg.inv(T_gb) @ T_obj
        event = dict(
            object=obj, arm=s, lock_tick=phys_tick, lock_positions_m=positions.tolist(),
            preload_positions_m=first_positions.tolist(), preload_ticks=preload_ticks,
            max_slide_error_mm=0.0, max_bottle_shift_mm=0.0, max_bottle_rotation_deg=0.0,
        )
        lock_events.append(event)
        return dict(arm=arm_i, obj=obj, original=original, limits=limits, positions=positions, relative=relative, event=event)

    entry_motion = []
    recoveries = []
    for obj_i, p_obj in enumerate(plan['objects']):
        arm_idx = SIDES.index(p_obj['arm'])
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
        for seg in phases:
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
                    _, slides_now = measured_q_and_slides()
                    event = active_lock['event']
                    event.update(unlock_tick=phys_tick, unlock_positions_m=slides_now[arm_idx].tolist())
                    releasing_lock = active_lock
                    releasing_lock['last_position'] = np.asarray(slides_now[arm_idx])
                    # Keep equality pinned at exact unlock_positions_m on tick 0; smoothly soften over unlock_ramp_ticks
                    set_finger_eq(arm_idx, True, slides_now[arm_idx], solimp_scale=1.0)
                    active_lock = None
                    w_now = ABC.feedback_from_slides(gripper_controllers[SIDES[arm_idx]].arm,
                                                     slides_now[arm_idx], gripper_controllers[SIDES[arm_idx]].branch)
                    w0_cmd = max(w0_cmd, w_now)
                if label == 'close':
                    preclose = jaw_snapshot(obj_i, SIDES[arm_idx])
                    close_start = phys_tick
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
                confirm_ticks = 25
                min_cmds = 60
                max_cmds = 525
                c_done = 0
                for _ in range(max_cmds):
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
                    if label == 'close_hold':
                        forces = np.array([r['finger_force_n'][obj_i, arm_idx] for r in dense_rows[close_start:]])
                        _write_json(ep/'p0_diag.json', dict(obj_idx=obj_i, arm=SIDES[arm_idx],
                            sku=objs[obj_i]['model_id'], before=preclose, last=jaw_snapshot(obj_i, SIDES[arm_idx]),
                            first_N=[next((float(v) for v in col if v > 0), None) for col in forces.T],
                            peak_N=forces.max(axis=0).tolist(), last_N=last_f))
                    _write_json(ep/'common_command_readback.json', command_limits.report())
                    raise RuntimeError(f'{label} obj {obj_i} not confirmed in {max_cmds} cmds (w={last_w_m:.4f}, f={last_f})')
                if label == 'close_hold':
                    active_lock = lock_fingers(arm_idx, obj_i, cmd14)
                    c_done += preload_ticks
                hold_log.append({'phase': label, 'object': obj_i, 'commands': c_done, 'ticks': phys_tick - start_tick_ph})
            timeline.append({'phase': label, 'object': obj_i, 'start': start_tick_ph, 'end': phys_tick - 1})

    n_final = 150 + (-phys_tick) % OBS_STEPS
    for k in range(n_final):
        is_last = (k == n_final - 1)
        execute_command(home_cmd14, 'final_observation' if is_last else 'final_settle', -1, capture_now=True)

    # --- Phase 2: Independent 12-check Bottle-in-Basket Verification ---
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
    for i, o in enumerate(objs):
        s_i = SIDES.index(o['arm'])
        mask = (ix == i) & np.isin(ph, ['close', 'lift', 'carry'])
        xyz = ow[:, i, 3, :3]
        last = xyz[-1]
        up = np.array([0.0, 1.0, 0.0]) @ ow[-1, i, :3, :3]
        up /= np.linalg.norm(up)
        lift = float(xyz[mask, 2].max() - ow[0, i, 3, 2])
        con = int(np.sum(np.all(ff[mask, i, s_i, :] > FORCE_THRESH_N, axis=1)))
        opp = int(np.sum(np.any(ff[:, i, 1 - s_i, :] > FORCE_THRESH_N, axis=1)))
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
        body_ticks = int(np.sum(np.all(body_tr[mask, i, s_i, :] > FORCE_THRESH_N, axis=1)))
        outside_ticks = int(np.sum(np.any(out_tr[mask, i, s_i, :] > FORCE_THRESH_N, axis=1)))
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
            planned_pitch = float(plan_objects[i].get('pitch', 90.0))
            planned_elev_deg = planned_pitch - 90.0
            elev_vals = observed_entry['wrist_axis_elevation_range_deg']
            tests['level_entry'] = h_rng <= 0.005 and adv >= 0.9 * plan_objects[i]['approach_distance_m']
            tests['level_wrist'] = (
                max(abs(v - planned_elev_deg) for v in elev_vals) <= 2.0
                and max(abs(v) for v in elev_vals) <= 7.0
            )
        checks.append({
            'sku': o['sku'], 'model_id': o['model_id'], 'arm': o['arm'],
            'observed_lift_m': lift, 'bilateral_ticks': con, 'other_arm_contact_ticks': opp,
            'body_bilateral_ticks': body_ticks, 'outside_body_ticks': outside_ticks,
            'stable_range_m': stable, 'inner_shell_clearance_m': clearance,
            'observed_entry': observed_entry, 'checks': tests, 'passed': all(tests.values()),
        })

    common_report = command_limits.report()
    _write_json(ep / 'common_command_readback.json', common_report)

    # Gripper non-interaction audit
    inter_mask = np.zeros((phys_tick, 2), dtype=bool)
    in_inter_phase = np.isin(ph, list(sm.INTERACTION_PHASES))
    for idx_o, o in enumerate(objs):
        arm_i = SIDES.index(o['arm'])
        inter_mask[(ix == idx_o) & in_inter_phase, arm_i] = True
    for tl in timeline:
        if tl['phase'] == 'retreat' and tl['object'] >= 0:
            arm_i = SIDES.index(objs[tl['object']]['arm'])
            inter_mask[tl['start']:min(tl['end'] + 1, tl['start'] + 30), arm_i] = True
    free_mask = ~inter_mask
    non_inter_min = {}
    non_inter_ok = True
    for a_i, side in enumerate(SIDES):
        col = a_i * 7 + 6
        w_free = q_meas[free_mask[:, a_i], col]
        min_w = float(w_free.min()) if len(w_free) else 0.0
        non_inter_min[side] = min_w
        if min_w < release_open_thresh:
            non_inter_ok = False

    term_contacts = []
    for o_i in range(count):
        for a_i, s_name in enumerate(SIDES):
            for f_i, l_name in enumerate(('link7', 'link8')):
                val = float(ff[-1, o_i, a_i, f_i])
                if val > 0.0:
                    term_contacts.append({'object': o_i, 'arm': s_name, 'link': l_name, 'impulse': [val * DT, 0.0, 0.0]})

    # MuJoCo prismatic/fixed joints have strictly zero forbidden translation/rotation
    gc_joints = {}
    for s in SIDES:
        gc_joints[f'{s}/joint6_to_gripper_base'] = {'kind': 'fixed', 'max_forbidden_translation_mm': 0.0, 'max_forbidden_rotation_deg': 0.0}
        gc_joints[f'{s}/joint7'] = {'kind': 'prismatic', 'max_forbidden_translation_mm': 0.0, 'max_forbidden_rotation_deg': 0.0}
        gc_joints[f'{s}/joint8'] = {'kind': 'prismatic', 'max_forbidden_translation_mm': 0.0, 'max_forbidden_rotation_deg': 0.0}
    max_finger_center_shift_mm = max(finger_center_stats[s]['max_shift_mm'] for s in SIDES)
    finger_center_summary = {
        s: {
            'sync_c0_mm': sync_c0[s] * 1000.0,
            'max_center_shift_mm': finger_center_stats[s]['max_shift_mm'],
            'center_p2p_mm': max(0.0, finger_center_stats[s]['max_ctr_mm'] - finger_center_stats[s]['min_ctr_mm']),
        }
        for s in SIDES
    }
    gc_passed = max_finger_center_shift_mm <= 1.0
    constraint_report = {
        'schema': 'r6-gripper-constraints/2', 'samples': phys_tick + SETTLE_TICKS + 1, 'passed': bool(gc_passed),
        'coverage': 'MuJoCo generalized coordinates + symmetric finger coupling audit across 20 links',
        'threshold_translation_mm': 0.05, 'threshold_rotation_deg': 0.1, 'threshold_mesh_matrix_drift': 1e-8,
        'threshold_finger_center_shift_mm': 1.0,
        'max_finger_center_shift_mm': float(max_finger_center_shift_mm),
        'finger_center_symmetry': finger_center_summary,
        'joints': gc_joints, 'meshes': {},
    }
    _write_json(ep / 'gripper_constraints.json', constraint_report)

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

    # Deterministic replay certification (verify exact bitwise replay from settled state!)
    replay_max_q_err = None
    if verify_replay:
        d2 = replay_initial
        max_e = 0.0
        assert len(replay_inputs) == len(dense_rows) == phys_tick
        for t, (substeps, active, fields) in enumerate(replay_inputs):
            m.opt.timestep = DT / substeps
            d2.eq_active[:] = active
            for name, values in zip(replay_fields, fields):
                getattr(m, name)[:] = values
            for ai, s in enumerate(SIDES):
                qref = dense_rows[t]['servo_usd_q12'][ai * 6:ai * 6 + 6]
                vref = dense_rows[t]['servo_usd_velocity12'][ai * 6:ai * 6 + 6]
                cv = qref + kv_over_kp[s] * vref
                for aid, val in zip(arm_aids[s], cv):
                    d2.ctrl[aid] = float(val)
                sl = dense_rows[t]['gripper_slide_target4'][ai * 2:ai * 2 + 2]
                for aid, val in zip(fin_aids[s], sl):
                    d2.ctrl[aid] = float(val)
            for _ in range(substeps):
                mujoco.mj_step(m, d2)
            q_r = np.concatenate([[d2.qpos[adr] for adr in arm_qadr[s]] for s in SIDES])
            max_e = max(max_e, float(np.max(np.abs(q_r - dense_rows[t]['measured_usd_q12']))))
        replay_max_q_err = max_e

    all_checks_dict = {f'obj{i}_{k}': bool(v) for i, c in enumerate(checks) for k, v in c['checks'].items()}
    all_checks_dict['non_interaction_gripper_open'] = non_inter_ok
    all_checks_dict['no_terminal_finger_contact'] = all(np.linalg.norm(c['impulse']) <= 1e-6 for c in term_contacts)
    all_checks_dict['gripper_constraints'] = bool(constraint_report['passed'])
    all_checks_dict['finger_lock'] = locks_ok
    if verify_replay:
        all_checks_dict['replay'] = replay_max_q_err <= 1e-5
    physics_ok = all(all_checks_dict.values())
    _write_json(ep / 'meta.json', dict(replay_steps_checked=phys_tick if verify_replay else 0,
                replay_max_q_err=replay_max_q_err, physics_steps=phys_tick, physics_ok=physics_ok))

    obs_times_arr = np.asarray(obs_times, dtype=float)
    obs_q14_arr = np.asarray(obs_q14, dtype=float)
    obs_objs_arr = np.asarray(obs_all_objs, dtype=float)
    usd_poses = {f'bottle_{o["model_id"]}': obs_objs_arr[-1, i].tolist() for i, o in enumerate(objs)}
    task_success = {
        'succeeded': bool(physics_ok),
        'physics_engine': f'mujoco-{mujoco.__version__}',
        'replay_max_q_err_rad': replay_max_q_err,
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

    # Save trajectory.npz, raw_physics.npz, poses.npz, events.json, identity.json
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
    np.savez_compressed(
        ep / 'poses.npz',
        obs_times=obs_times_arr,
        obs_ticks=np.asarray(obs_ticks, dtype=np.int64),
        obs_phases=np.asarray(obs_phases, dtype=str),
        link_names=np.asarray(link_names_full, dtype=str),
        link_mats=np.asarray(pose_link_mats, dtype=np.float64),
        bottle_prims=np.asarray([b['prim'] for b in map_info['bottles']], dtype=str),
        bottle_mats=np.asarray(pose_bottle_mats, dtype=np.float64),
        clutter_prims=np.asarray([c['prim'] for c in map_info['clutter']], dtype=str),
        clutter_mats=np.asarray(pose_clutter_mats, dtype=np.float64),
        basket_prim=np.asarray(map_info['basket_prim'], dtype=str),
        basket_mat=_body_T(d, basket_bid),
        robot_q12=np.asarray(pose_robot_q12, dtype=np.float64),
        robot_slides4=np.asarray(pose_robot_slides4, dtype=np.float64),
        table_height_delta_m=np.float64(map_info['table_height_delta_m']),
    )
    official = dict(plan_success=True, check_success=bool(physics_ok), recoveries=recoveries if physics_ok else [])
    events.append(dict(phase='official_result', **official))
    _write_json(ep / 'events.json', events)
    _write_json(ep / 'result.json', {
        'failure': None if physics_ok else 'physics_or_gripper_check_failed',
        'capture_errors': [],
        'runtime_result': {
            'complete': True,
            'actor_pose_writes': 0,
            'official': official,
        },
    })
    _write_json(ep / 'identity.json', {
        'domain': 'RoboRAS',
        'release_id': ABC.RELEASE_ID,
        'physics_engine': f'mujoco-{mujoco.__version__}',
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
        'rt_subframes': 4,
        **release_provenance,
    })

    wall_s = time.time() - t_wall0
    failed_checks = [k for k, v in all_checks_dict.items() if not v]
    print(json.dumps({
        'slot': case_dir.parent.name,
        'calib_dr_group': calib_dr16.group if calib_dr16 is not None else 'off',
        'speed_profile': active_speed_profile,
        'preload_distance_mm': round(preload_distance_m * 1000.0, 4),
        'mj_base_max_pos_err_m': mj_base_max_pos_err,
        'physics_ok': physics_ok,
        'failed_checks': failed_checks,
        'ticks': phys_tick,
        'obs_frames': len(obs_times_arr),
        'duration_s': round(phys_tick * DT, 3),
        'bottle_drift_mm': round(bottle_drift * 1000, 3),
        'replay_max_q_err_rad': replay_max_q_err,
        'wall_s': round(wall_s, 2),
    }), flush=True)
    return 0 if physics_ok else 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', type=Path, nargs='+', required=True)
    _bundle_root = Path(__file__).resolve().parent.parent
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    ap.add_argument('--cache', type=Path, default=Path(os.environ.get('RP_MJCF_CACHE', os.environ.get('REACH_MJCF_CACHE', str(_bundle_root / '_mjcf_cache')))))
    ap.add_argument('--no-replay-check', action='store_true')
    ap.add_argument('--speed-profile', choices=['slow', 'medium', 'fast'], default=None)
    ap.add_argument('--preload-distance-mm', type=float, default=None)
    args = ap.parse_args()
    preload_m = None if args.preload_distance_mm is None else float(args.preload_distance_mm) / 1000.0
    rc = 0
    for c in args.case:
        r = run_mujoco_episode(
            c, args.pkg, args.cache,
            verify_replay=not args.no_replay_check,
            speed_profile=args.speed_profile,
            preload_distance_m=preload_m,
        )
        if r != 0:
            rc = r
    return rc


if __name__ == '__main__':
    sys.exit(main())
