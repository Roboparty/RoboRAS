"""Decide whether today's visual calibration is compatible with the deployed R2 model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SIDES = ('left', 'right')
CAMERAS = ('head', 'left_wrist', 'right_wrist')
BOUNDS = {'head': [15., 2.], 'wrist': [15., 3.], 'bracket': [10., 5.]}  # mm, degrees per axis
CHECK_THRESHOLDS = {
    'green': {
        'head_med_max': 7.0,
        'left_arm_iou_min': 0.62,
        'right_arm_dt_max': 10.0,
        'home_edge_dt_max': 4.0,
        'home_edge_angle_max': 1.5,
        'twist_edge_dt_max': 6.0,
        'twist_edge_angle_max': 2.0,
        'left_wrist_dt_mean_max': 9.5,
        'left_wrist_iou_mean_min': 0.65,
        'left_wrist_dt_max': 12.0,
        'right_wrist_dt_mean_max': 12.0,
        'right_wrist_iou_mean_min': 0.50,
        'right_wrist_dt_max': 14.0,
    },
    'yellow': {
        'head_med_max': 13.0,
        'left_arm_iou_min': 0.45,
        'right_arm_dt_max': 16.0,
        'home_edge_dt_max': 10.0,
        'home_edge_angle_max': 3.0,
        'twist_edge_dt_max': 12.0,
        'twist_edge_angle_max': 4.0,
        'left_wrist_dt_mean_max': 15.0,
        'right_wrist_dt_mean_max': 18.0,
    },
}
BASE = Path(__file__).resolve().parents[1] / 'assets/sim2real_cal_profile.json'
SCENE = BASE.parents[2] / 'packages/rp121-calib1204/fast/package/scene'
FROZEN = (BASE, SCENE/'manifest.json', SCENE/'calibration/gripper.json', SCENE/'calibration/runtime_model.json')


def safe_output(path, *inputs):
    path = Path(path)
    for p in (*FROZEN, *inputs):
        if p and (path.resolve() == Path(p).resolve() or
                  (path.exists() and Path(p).exists() and path.samefile(p))):
            raise ValueError(f'Refusing to overwrite {p}')
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array(x, shape):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'Expected finite array {shape}')
    return a


def rodrigues_from_rotvec(rv):
    x, y, z = array(rv, (3,))
    theta = np.linalg.norm([x, y, z])
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sinc(theta/np.pi)*K + .5*np.sinc(theta/(2*np.pi))**2*(K @ K)


def rotvec_from_rotmat(R):
    R = array(R, (3, 3))
    if not (np.allclose(R.T @ R, np.eye(3), atol=1e-7, rtol=0) and abs(np.linalg.det(R)-1) <= 1e-7):
        raise ValueError('Not a proper rotation')
    skew = .5*np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    sin = np.linalg.norm(skew)
    theta = np.arctan2(sin, (np.trace(R)-1)/2)
    if theta < 1e-8:
        return skew
    if np.pi-theta < 1e-5:
        axis = np.linalg.eigh((R+R.T)/2)[1][:,-1]
        return theta * (axis if axis @ skew >= 0 else -axis)
    return skew * (theta/sin)


def se3_from_6dof(v6):
    v = array(v6, (6,))
    T = np.eye(4)
    T[:3, :3] = rodrigues_from_rotvec(v[3:])
    T[:3, 3] = v[:3]
    return T


def vec6_from_se3(T):
    T = array(T, (4, 4))
    if not np.allclose(T[3], [0,0,0,1], atol=1e-9, rtol=0):
        raise ValueError('Invalid homogeneous row')
    return np.r_[T[:3,3], rotvec_from_rotmat(T[:3,:3])]


def radii(bounds, kind):
    mm, deg = array(bounds[kind], (2,))
    if min(mm, deg) <= 0:
        raise ValueError('Search radii must be positive')
    return np.repeat([mm/1000, np.deg2rad(deg)], 3)


def compute_delta_vs_base(base_prof, new_prof, bounds=None):
    bounds = BOUNDS if bounds is None else bounds
    deltas = {}
    def measure(name, kind, a, b, left=False):
        vec6_from_se3(a)
        vec6_from_se3(b)
        T = np.eye(4) if np.array_equal(a,b) else (b @ np.linalg.inv(a) if left else np.linalg.solve(a,b))
        v = vec6_from_se3(T)
        ratios = abs(v) / radii(bounds, kind)
        deltas[name] = dict(delta_6dof=v.tolist(), trans_mm=float(np.linalg.norm(v[:3])*1000),
                            rot_deg=float(np.rad2deg(np.linalg.norm(v[3:]))),
                            per_axis_bound_usage=ratios.tolist(), max_bound_usage=float(max(ratios)))
    pair = (base_prof, new_prof)
    measure('head', 'head', *(se3_from_6dof(p['cam_high_delta_6dof']) for p in pair))
    for s in SIDES:
        if any(s not in p.get('T_link_camera_anchored', {}) for p in pair):
            raise ValueError(f'Missing anchored wrist matrix: {s}')
        measure(s+'_wrist', 'wrist', *(array(p['T_link_camera_anchored'][s], (4,4)) for p in pair))
        measure(s+'_bracket', 'bracket', *(se3_from_6dof(p['wrist_bracket_delta_6dof'][s]) for p in pair), left=True)
    return deltas


def matches(a,b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys()==b.keys() and all(matches(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return isinstance(b,list) and len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if type(a) in (int,float):
        return type(b) in (int,float) and abs(a-b)<=1e-9
    return type(a) is type(b) and a==b


def number(v):
    return type(v) in (int,float) and np.isfinite(v)


def check_coverage(cap, report, variants=('base_same_xyz', 'cand_same_xyz')):
    holdout = set(report['holdout_poses'])
    cal = set(report['cal_poses'])
    poses = set(cap['poses'])
    if not holdout or 'home' not in poses or holdout & cal or poses != {'home'} | cal | holdout:
        raise ValueError('Incomplete pose splits')
    for p, row in cap['poses'].items():
        inferred = row.get('split', 'home' if p=='home' else 'holdout' if p.startswith('holdout') else 'cal')
        if inferred != ('home' if p=='home' else 'holdout' if p in holdout else 'cal'):
            raise ValueError('Capture/verification split mismatch: '+p)
    for v in variants:
        summary = report['daily_recal_summary'][v]
        for group,names in [('head',poses-{'home'}),('wrists',poses),('edges',poses & {'home','holdout_2_twist_grip'})]:
            if set(summary[group])!={p+'_'+s for p in names for s in SIDES}:
                raise ValueError('Incomplete measurements: '+group)
        actual = dict(head_med=np.median([summary['head'][p+'_'+s]['median'] for p in holdout for s in SIDES]),
                      left_arm_iou=np.mean([summary['head'][p+'_left']['iou'] for p in holdout]),
                      right_arm_dt=np.mean([summary['head'][p+'_right']['dt'] for p in holdout]),
                      home_edge_dt=max(summary['edges']['home_'+s]['dt'] for s in SIDES))
        for k,val in actual.items():
            if not np.isclose(val,summary[k],atol=1e-9,rtol=0):
                raise ValueError('Inconsistent summary: '+k)


def wrist_tolerances(policy):
    if policy is None:
        return {}
    if not isinstance(policy,dict) or policy.keys()-set(SIDES):
        raise ValueError('Expected wrist tolerance map keyed by left/right')
    for row in policy.values():
        if not (isinstance(row,dict) and row.keys()=={'dt_px','iou'} and
                number(row['dt_px']) and row['dt_px']>=0 and number(row['iou']) and 0<=row['iou']<=1):
            raise ValueError('Expected nonnegative dt_px and iou in [0,1]')
    return policy


def daily_gates(summary, wrist_pass_tolerances=None):
    tolerances = wrist_tolerances(wrist_pass_tolerances)
    base, cand = (summary[k] for k in ('base_same_xyz','cand_same_xyz'))
    gates = dict(nonempty_masks=True, head_non_degradation=True, head_floor=True, right_arm_dt=True,
                 left_arm_iou=True, wrist_non_degradation=True, table_non_degradation=True, home_edge_dt=True)
    for k in ('head_med','right_arm_dt','left_arm_iou','home_edge_dt'):
        if not all(number(v[k]) for v in (base,cand)):
            raise ValueError('Invalid metric: '+k)
    gates.update(head_non_degradation=cand['head_med']<=base['head_med']+1., head_floor=cand['head_med']<=4.,
                 right_arm_dt=cand['right_arm_dt']<=6., left_arm_iou=cand['left_arm_iou']>=.62,
                 home_edge_dt=cand['home_edge_dt']<=4.)
    for group in ('head','wrists','edges'):
        if not base[group] or base[group].keys()!=cand[group].keys():
            raise ValueError('Missing paired measurements: '+group)
        for key,b in base[group].items():
            c=cand[group][key]
            fields=('dt','angle') if group=='edges' else ('dt','iou','real_px','sim_px')
            if not all(number(row[f]) for row in (b,c) for f in fields):
                raise ValueError('Missing metric: '+key)
            if not all(row['dt']>=0 and (row['angle']>=0 if group=='edges' else
                    0<=row['iou']<=1 and number(row['median']) and row['median']>=0) for row in (b,c)):
                raise ValueError('Invalid measurement: '+key)
            if group=='edges':
                gates['table_non_degradation'] &= c['dt']<=b['dt']+2.5 and c['angle']<=b['angle']+.8
            else:
                gates['nonempty_masks'] &= min(b['real_px'],b['sim_px'],c['real_px'],c['sim_px'])>=50
                if group=='wrists':
                    limits = tolerances.get(key.rsplit('_',1)[-1])
                    relative = c['dt']<=b['dt']+1.5 and c['iou']>=b['iou']-.05
                    absolute = limits is not None and c['dt']<=limits['dt_px'] and c['iou']>=limits['iou']
                    gates['wrist_non_degradation'] &= relative or absolute
    return gates


def check_capture(cap):
    if cap['strict_color_lock'] is not True or not cap['poses']:
        raise ValueError('Missing strict color lock or captured poses')
    if len({cap['sdk_serials'][cam] for cam in CAMERAS})!=3:
        raise ValueError('Expected three different SDK serials')
    for cam in CAMERAS:
        row = cap['camera_color_lock'][cam]
        if not (cap['sdk_serials'][cam] and cap['intrinsics'][cam]['serial']==cap['sdk_serials'][cam]
                and number(cap['measured_fps'][cam]) and cap['measured_fps'][cam]>=55
                and all(number(row[k]) and 0<=row[k]<=5 for k in ('raw_clip253_pct','post_trim_clip253_pct'))
                and number(row['deviation']) and 0<=row['deviation']<=.15):
            raise ValueError(f'{cam}: invalid color lock, serial or fps')
    for pose,row in cap['poses'].items():
        for cam in CAMERAS:
            if cam not in row['cameras']:
                raise ValueError(f'{pose}: missing {cam}')
        for side in SIDES:
            e=row['arms'][side]['steady_error_rad']
            if not number(e) or not 0<=e<=.025:
                raise ValueError(f'{pose}/{side}: steady error {e}')


def evaluate_guard(base_prof,new_prof,real_capture=None,verify_report=None,*,allow_profile_only=False,
                   bounds=None,profile_sha256=None,base_sha256=None,capture_sha256=None,wrist_pass_tolerances=None):
    errors, deltas, usage = [], {}, None
    try:
        bounds = new_prof.get('search_bounds_incremental',BOUNDS) if bounds is None else bounds
        deltas = compute_delta_vs_base(base_prof,new_prof,bounds)
        usage=max(r['max_bound_usage'] for r in deltas.values())
        if usage>.50+1e-12:
            errors.append('increment exceeds 50% of an axis radius')
        for k in ('baseline_offset_anchored_rad','gripper_mapping_mm','table_edge_world_m',
                  'finger_offsets','finger_mesh_local_transforms','disable_posture_gravity_flex','target_pkg_id'):
            if not matches(base_prof.get(k),new_prof.get(k)):
                errors.append('physical freeze: '+k)
        for s in SIDES:
            for k in ('base_delta_6dof','q_zero_delta_rad'):
                if np.any(array(new_prof[k][s],(6,)) != 0):
                    errors.append(k+': '+s)
        if base_sha256 and new_prof.get('base_profile_sha256',base_sha256)!=base_sha256:
            errors.append('candidate baseline SHA256 mismatch')
        if real_capture is not None:
            check_capture(real_capture)
        if verify_report is not None:
            if real_capture is not None:
                check_coverage(real_capture,verify_report)
            policy = wrist_tolerances(wrist_pass_tolerances)
            if verify_report.get('wrist_pass_tolerances',{}) != policy:
                raise ValueError('Wrist tolerance policy mismatch')
            actual = daily_gates(verify_report['daily_recal_summary'],policy)
            gates = verify_report['daily_gate']
            if not (actual.keys()<=gates.keys() and all(actual.values()) and all(v is True for v in gates.values())):
                errors.append('verification gate failed')
            for key,val in [('profile_sha256',profile_sha256),('base_profile_sha256',base_sha256),('real_capture_sha256',capture_sha256)]:
                if key in verify_report and verify_report[key]!=val:
                    errors.append(key+' mismatch')
    except (TypeError,ValueError,KeyError,IndexError,AttributeError,np.linalg.LinAlgError) as e:
        errors.append(str(e))
    incomplete = real_capture is None or verify_report is None
    if incomplete and not allow_profile_only:
        errors.append('Both capture and verification evidence are required')
    if errors:
        verdict,code,deploy,collect='ESCALATE_METRIC_RECAL',20,'BLOCK_ALL','BLOCK_ALL'
    elif incomplete:
        verdict=deploy=collect='BLOCK_INCOMPLETE_EVIDENCE'
        code=20
    elif usage<=.30+1e-12 and all(r['trans_mm']<=(2 if k=='head' else 3)+1e-10 and
            r['rot_deg']<=(.2 if k=='head' else 1. if k.endswith('wrist') else 1.5)+1e-10 for k,r in deltas.items()):
        verdict,code,deploy,collect='KEEP_R2',0,'ALLOW_KEEP_R2','ALLOW_KEEP_R2'
    else:
        verdict,code,deploy,collect='DRIFT_DEPLOY_RESET_OR_COLLECT_NEW',10,'BLOCK_OLD_MODEL_RESET_HARDWARE','ALLOW_VERSIONED_PROFILE'
    return dict(decision=verdict, exit_code=code, deploy_action=deploy, collect_action=collect, errors=errors,
                delta_vs_base=deltas, max_bound_usage=usage, search_bounds_incremental=bounds,
                base_profile_sha256=base_sha256, profile_sha256=profile_sha256, real_capture_sha256=capture_sha256)


def merge_check_thresholds(overrides=None):
    merged = {tier: dict(vals) for tier, vals in CHECK_THRESHOLDS.items()}
    if overrides is None:
        return merged
    if not isinstance(overrides, dict) or set(overrides) - {'green', 'yellow'}:
        raise ValueError('Expected check threshold overrides keyed by green/yellow')
    for tier, vals in overrides.items():
        if not isinstance(vals, dict) or set(vals) - set(CHECK_THRESHOLDS[tier]):
            raise ValueError(f'Unknown threshold keys for {tier}')
        for k, v in vals.items():
            if not number(v) or v < 0:
                raise ValueError(f'Invalid threshold {tier}.{k}={v}')
            merged[tier][k] = float(v)
    return merged


def check_only_gates(base_summary, holdout_poses, thresholds=None):
    thr = merge_check_thresholds(thresholds)
    if not holdout_poses:
        raise ValueError('Holdout poses required for check_only_gates')
    for k in ('head_med', 'left_arm_iou', 'right_arm_dt', 'home_edge_dt'):
        if not number(base_summary[k]):
            raise ValueError('Invalid summary metric: ' + k)
    for group in ('head', 'wrists', 'edges'):
        if not base_summary.get(group):
            raise ValueError('Missing summary group: ' + group)
        for key, row in base_summary[group].items():
            fields = ('dt', 'angle') if group == 'edges' else ('dt', 'iou', 'real_px', 'sim_px', 'median')
            if not all(number(row[f]) for f in fields):
                raise ValueError(f'Missing {group} metric: {key}')
            if row['dt'] < 0 or (row['angle'] < 0 if group == 'edges' else not 0 <= row['iou'] <= 1 or row['median'] < 0):
                raise ValueError(f'Invalid {group} measurement: {key}')
    nonempty = all(
        min(row['real_px'], row['sim_px']) >= 50
        for group in ('head', 'wrists')
        for row in base_summary[group].values()
    )
    home_edge_angle = max(base_summary['edges']['home_' + s]['angle'] for s in SIDES)
    lw = [base_summary['wrists'][p + '_left'] for p in holdout_poses]
    rw = [base_summary['wrists'][p + '_right'] for p in holdout_poses]
    derived = {
        'head_med': float(base_summary['head_med']),
        'left_arm_iou': float(base_summary['left_arm_iou']),
        'right_arm_dt': float(base_summary['right_arm_dt']),
        'home_edge_dt': float(base_summary['home_edge_dt']),
        'home_edge_angle': float(home_edge_angle),
        'left_wrist_dt_mean': float(np.mean([r['dt'] for r in lw])),
        'left_wrist_iou_mean': float(np.mean([r['iou'] for r in lw])),
        'left_wrist_dt_max': float(np.max([r['dt'] for r in lw])),
        'right_wrist_dt_mean': float(np.mean([r['dt'] for r in rw])),
        'right_wrist_iou_mean': float(np.mean([r['iou'] for r in rw])),
        'right_wrist_dt_max': float(np.max([r['dt'] for r in rw])),
    }
    twist_keys = tuple('holdout_2_twist_grip_' + s for s in SIDES)
    has_twist = all(k in base_summary['edges'] for k in twist_keys)
    if has_twist:
        derived['twist_edge_dt'] = float(max(base_summary['edges'][k]['dt'] for k in twist_keys))
        derived['twist_edge_angle'] = float(max(base_summary['edges'][k]['angle'] for k in twist_keys))
    elif any(k.startswith('holdout_2_twist_grip_') for k in base_summary['edges']) or 'holdout_2_twist_grip' in holdout_poses:
        raise ValueError('Missing paired holdout_2_twist_grip edges')
    g, y = thr['green'], thr['yellow']
    green_gates = {
        'nonempty_masks': nonempty,
        'head_med': derived['head_med'] <= g['head_med_max'],
        'left_arm_iou': derived['left_arm_iou'] >= g['left_arm_iou_min'],
        'right_arm_dt': derived['right_arm_dt'] <= g['right_arm_dt_max'],
        'home_edge_dt': derived['home_edge_dt'] <= g['home_edge_dt_max'],
        'home_edge_angle': derived['home_edge_angle'] <= g['home_edge_angle_max'],
        'left_wrist_dt_mean': derived['left_wrist_dt_mean'] <= g['left_wrist_dt_mean_max'],
        'left_wrist_iou_mean': derived['left_wrist_iou_mean'] >= g['left_wrist_iou_mean_min'],
        'left_wrist_dt_max': derived['left_wrist_dt_max'] <= g['left_wrist_dt_max'],
        'right_wrist_dt_mean': derived['right_wrist_dt_mean'] <= g['right_wrist_dt_mean_max'],
        'right_wrist_iou_mean': derived['right_wrist_iou_mean'] >= g['right_wrist_iou_mean_min'],
        'right_wrist_dt_max': derived['right_wrist_dt_max'] <= g['right_wrist_dt_max'],
    }
    yellow_gates = {
        'nonempty_masks': nonempty,
        'head_med': derived['head_med'] <= y['head_med_max'],
        'left_arm_iou': derived['left_arm_iou'] >= y['left_arm_iou_min'],
        'right_arm_dt': derived['right_arm_dt'] <= y['right_arm_dt_max'],
        'home_edge_dt': derived['home_edge_dt'] <= y['home_edge_dt_max'],
        'home_edge_angle': derived['home_edge_angle'] <= y['home_edge_angle_max'],
        'left_wrist_dt_mean': derived['left_wrist_dt_mean'] <= y['left_wrist_dt_mean_max'],
        'right_wrist_dt_mean': derived['right_wrist_dt_mean'] <= y['right_wrist_dt_mean_max'],
    }
    if has_twist:
        green_gates['twist_edge_dt'] = derived['twist_edge_dt'] <= g['twist_edge_dt_max']
        green_gates['twist_edge_angle'] = derived['twist_edge_angle'] <= g['twist_edge_angle_max']
        yellow_gates['twist_edge_dt'] = derived['twist_edge_dt'] <= y['twist_edge_dt_max']
        yellow_gates['twist_edge_angle'] = derived['twist_edge_angle'] <= y['twist_edge_angle_max']
    return green_gates, yellow_gates, derived


def evaluate_check_only(base_prof, real_capture=None, check_report=None, *, thresholds=None, base_sha256=None, capture_sha256=None):
    errors, green_gates, yellow_gates, derived, thr = [], {}, {}, {}, None
    try:
        thr = merge_check_thresholds(thresholds)
        if not isinstance(base_prof, dict) or 'target_pkg_id' not in base_prof:
            raise ValueError('Invalid base profile')
        if real_capture is None or check_report is None:
            raise ValueError('Both capture and check-only verification report are required')
        check_capture(real_capture)
        check_coverage(real_capture, check_report, variants=('base_same_xyz',))
        if check_report.get('check_thresholds') != thr:
            raise ValueError('Check threshold policy missing or mismatch')
        for key, val in [('base_profile_sha256', base_sha256), ('real_capture_sha256', capture_sha256)]:
            if val is not None and check_report.get(key) != val:
                errors.append(key + ' missing or mismatch')
        summary = check_report['daily_recal_summary']['base_same_xyz']
        green_gates, yellow_gates, derived = check_only_gates(summary, check_report['holdout_poses'], thr)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as e:
        errors.append(str(e))
    if errors or not yellow_gates or not all(yellow_gates.values()):
        verdict, code, deploy, collect = 'ESCALATE_METRIC_RECAL', 20, 'BLOCK_ALL', 'ESCALATE_METRIC_RECAL'
    elif green_gates and all(green_gates.values()):
        verdict, code, deploy, collect = 'KEEP_R2_SKIP_RECAL', 0, 'ALLOW_KEEP_R2', 'ALLOW_KEEP_R2'
    else:
        verdict, code, deploy, collect = 'NEED_VISUAL_RECAL_OR_RESET', 10, 'BLOCK_OLD_MODEL_RESET_HARDWARE', 'RUN_VISUAL_RECAL'
    return dict(
        decision=verdict,
        exit_code=code,
        deploy_action=deploy,
        collect_action=collect,
        errors=errors,
        green_gates=green_gates,
        yellow_gates=yellow_gates,
        metrics=derived,
        check_thresholds=thr,
        base_profile_sha256=base_sha256,
        real_capture_sha256=capture_sha256,
    )


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-profile',type=Path,default=BASE)
    ap.add_argument('--profile',type=Path)
    ap.add_argument('--real-capture',type=Path)
    ap.add_argument('--verify-report',type=Path)
    ap.add_argument('--wrist-pass-tolerances',type=Path)
    ap.add_argument('--check-thresholds',type=Path)
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--allow-profile-only',action='store_true')
    ap.add_argument('--out-dir',type=Path,required=True)
    a=ap.parse_args()
    if a.check_only:
        if a.allow_profile_only or a.profile:
            ap.error('--check-only cannot combine with --profile or --allow-profile-only')
        paths = (a.base_profile, a.real_capture, a.verify_report)
        out = safe_output(a.out_dir / 'daily_check_decision.json', *paths)
        data, hashes, read_errors = [], [], []
        for p in paths:
            try:
                raw = p.read_bytes() if p else None
                data.append(json.loads(raw) if raw is not None else None)
                hashes.append(hashlib.sha256(raw).hexdigest() if raw is not None else None)
            except (OSError, ValueError) as e:
                data.append(None)
                hashes.append(None)
                read_errors.append(str(e))
        thr = None
        if a.check_thresholds:
            try:
                thr = json.loads(a.check_thresholds.read_bytes())
            except (OSError, ValueError) as exc:
                read_errors.append(str(exc))
        report = evaluate_check_only(data[0], data[1], data[2], thresholds=thr, base_sha256=hashes[0], capture_sha256=hashes[1])
        if read_errors:
            report.update(decision='ESCALATE_METRIC_RECAL', exit_code=20, deploy_action='BLOCK_ALL', collect_action='ESCALATE_METRIC_RECAL')
            report['errors'].extend(read_errors)
        report.update(verify_report_sha256=hashes[2], verification=data[2], capture=data[1])
    else:
        if a.profile is None:
            ap.error('--profile is required unless --check-only is set')
        paths=(a.base_profile,a.profile,a.real_capture,a.verify_report)
        out=safe_output(a.out_dir/'daily_recal_decision.json',*paths)
        data, hashes, read_errors=[],[],[]
        for p in paths:
            try:
                raw=p.read_bytes() if p else None
                data.append(json.loads(raw) if raw is not None else None)
                hashes.append(hashlib.sha256(raw).hexdigest() if raw is not None else None)
            except (OSError,ValueError) as e:
                data.append(None)
                hashes.append(None)
                read_errors.append(str(e))
        policy = None
        if a.wrist_pass_tolerances:
            try:
                policy = wrist_tolerances(json.loads(a.wrist_pass_tolerances.read_bytes()))
            except (ValueError,OSError) as exc:
                read_errors.append(str(exc))
        report=evaluate_guard(*data,wrist_pass_tolerances=policy,allow_profile_only=a.allow_profile_only,base_sha256=hashes[0],
                              profile_sha256=hashes[1],capture_sha256=hashes[2])
        if read_errors:
            report.update(decision='ESCALATE_METRIC_RECAL',exit_code=20,deploy_action='BLOCK_ALL',collect_action='BLOCK_ALL')
            report['errors'].extend(read_errors)
        report.update(verify_report_sha256=hashes[3], verification=data[3], capture=data[2])
    out.parent.mkdir(parents=True,exist_ok=True)
    # Also serialize failed evidence containing IEEE NaN as JSON null.
    def clean(v):
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list): return [clean(x) for x in v]
        return None if isinstance(v,float) and not np.isfinite(v) else v
    out.write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(report['decision'],out)
    return report['exit_code']


if __name__=='__main__':
    raise SystemExit(main())
