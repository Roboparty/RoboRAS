"""RPW1 data + nominal model + v1 parameters. Read-only on the export."""
import json, os, numpy as np, cv2, sys
from scipy.spatial.transform import Rotation as R
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from urdf import load, chain, T_of
P = os.environ.get('ROBORAS_RPW1_DATA_DIR', './data/rpw1').rstrip('/') + '/'
CAMS = {'video4': 'Arm_L7_Link', 'video5': 'Arm_R7_Link', 'd455': 'Head_J2_Link'}
J_CAL = load(P + 'static/robot/calibrated.urdf')
PAR = json.load(open(P + 'results/v1_package/parameters.json'))
V1 = PAR['parameters']; BASEJ = json.load(open(P + 'static/robot/calibrated.urdf.base.json'))
NOMJ = json.load(open(P + 'results/fit_inputs/nominal.json'))['cameras']
BOARDS = json.load(open(P + 'static/boards.json'))
POSES = {p['pose_id']: p for p in map(json.loads, open(P + 'poses/poses.jsonl'))}
DET = json.load(open(P + 'detections/board_corners_static.json'))
def nominal_joints():
    """Undo the v1 corrections (zero offsets, origin deltas) -> nominal joint origins. Rules recovered from the export (see NOTES)."""
    z = V1['joint_zero_offsets_deg']; dl = V1['joint_origin_deltas']; J = {k: dict(v) for k, v in J_CAL.items()}
    for child, j in J.items():
        n = j['name']
        if n not in z and n not in dl: continue
        Rz = R.from_rotvec(j['axis']*np.radians(z.get(n, 0.))).as_matrix()
        d = dl.get(n, {'dxyz_mm': [0, 0, 0], 'drot_xy_deg': [0, 0]}); a, b = np.radians(d['drot_xy_deg']); t = np.array(d['dxyz_mm'])/1e3
        Rd = R.from_rotvec([a, b, 0]).as_matrix(); O = j['O']
        if n in ('Arm_L1_Joint', 'Arm_R1_Joint'):      # J1 delta expressed in the torso frame (before the fixed arm_base joint)
            Fb = J[j['parent']]['O'][:3, :3]; t = Fb.T @ t
        N = np.eye(4); N[:3, :3] = O[:3, :3] @ Rz.T @ Rd.T; N[:3, 3] = O[:3, 3] - t
        j['O'] = N
    return J
J_NOM = nominal_joints()
def views(split=None):
    out = []
    for d in DET:
        if split and d['split_in_existing_fit'] != split: continue
        p = POSES[d['pose_id']]
        out.append(dict(pose_id=d['pose_id'], cam=d['cam'], split=d['split_in_existing_fit'], placement=d['board_placement'], run=p['run'], q=p['q_meas_at_request_rad'],
                        prev=p['approach'].get('previous_waypoint'), boards={b: (np.array([c['xyz_board_m'] for c in v]), np.array([c['uv_px'] for c in v])) for b, v in d['boards'].items()}))
    return out
def project(cam, T_cam_board, xyz, K, D):
    rv = cv2.Rodrigues(T_cam_board[:3, :3])[0]; tv = T_cam_board[:3, 3]
    if cam == 'd455': return cv2.projectPoints(xyz.astype(float), rv, tv, K, np.asarray(D, float))[0].reshape(-1, 2)
    return cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3).astype(float), rv, tv, K, np.asarray(D, float))[0].reshape(-1, 2)
