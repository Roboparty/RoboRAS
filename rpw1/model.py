"""RPW1 calibration model (port of the unified model; see PROTOCOL_zh.md). Parameter vector x; each block switchable."""
import os, numpy as np, cv2, gzip, json, collections
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from rpwdata import *
from urdf import chain
def ex(v):
    T = np.eye(4); T[:3, :3] = R.from_rotvec(v[:3]).as_matrix(); T[:3, 3] = v[3:6]; return T
def logT(T):
    return np.r_[R.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]
CHN = {c: chain(J_NOM, l) for c, l in CAMS.items()}
ZERO_J = [f'Arm_L{k}_Joint' for k in range(1, 7)] + [f'Arm_R{k}_Joint' for k in range(1, 7)] + ['Head_J1_joint']
LINK_J = list(V1['joint_origin_deltas'])          # the same 16 joints as v1
SESS = {'video4': ['lviews-20261118T144515', 'lviews2-20261118T154321', 'farviews-20261119T040306'],
        'video5': ['rviews-20261118T141831', 'rviews2-20261118T155755', 'farviews-20261119T040306'],
        'd455': ['headgrid-20261118T130227', 'headgrid2-20261119T034725']}
INTR0 = {'video4': (np.array(NOMJ['video4']['K']), np.array(NOMJ['video4']['D'])), 'video5': (np.array(NOMJ['video5']['K']), np.array(NOMJ['video5']['D'])),
         'd455': (np.array([[647.280029, 0, 640.990906], [0, 646.920105, 411.717224], [0, 0, 1]]), np.array([-0.051053, 0.057379, -0.000538, 0.001251, -0.01744]))}
MOUNT0 = {c: np.array(NOMJ[c]['T_link_camera']) for c in CAMS}
ALL_J = [f'Arm_L{k}_Joint' for k in range(1, 8)] + [f'Arm_R{k}_Joint' for k in range(1, 8)] + ['Head_J1_joint', 'Head_J2_Joint']
def approach_dirs(joints=None):
    """per pose: dict joint -> sign of the last move into the pose (0 if unknown)."""
    out = {}
    for f in sorted(__import__('glob').glob(P + 'poses/feedback_windows/*.jsonl.gz')):
        for line in gzip.open(f, 'rt'):
            d = json.loads(line); fb = d['joint_feedback']; t0 = d['request_time_s']
            pre = [s for s in fb if s['time'] <= t0]
            if not pre: continue
            q1 = pre[-1]['joint_q']; dirs = {}
            for j in (joints or ZERO_J):
                if j not in q1: continue
                seq = np.array([s['joint_q'][j] for s in pre]); dq = seq[-1] - seq
                big = np.where(np.abs(dq) > np.radians(0.05))[0]
                dirs[j] = float(np.sign(dq[big[-1]])) if len(big) else 0.
            out[d['pose_id']] = dirs
    # fill unknown from the previous waypoint pose, when we have it
    for pid, dirs in out.items():
        p = POSES[pid]; prev = p['approach'].get('previous_waypoint'); pp = POSES.get(p['run'] + '/' + str(prev)) if prev else None
        for j, s in dirs.items():
            if s == 0 and pp is not None:
                dq = p['q_meas_at_request_rad'][j] - pp['q_meas_at_request_rad'][j]
                if abs(dq) > np.radians(0.05): dirs[j] = float(np.sign(dq))
    return out
class Model:
    def __init__(self, blocks, prior):
        self.blocks = blocks; L = collections.OrderedDict(); n = 0
        def add(name, k):
            nonlocal n; L[name] = slice(n, n + k); n += k
        add('base', 6); add('board:P1', 6); add('board:P2', 6)
        for c in CAMS: add('mount:' + c, 6)
        if 'zero' in blocks: add('zero', len(ZERO_J))
        if 'link' in blocks: add('link', 5*len(LINK_J))
        if 'backlash' in blocks: add('backlash', len(ZERO_J))
        if 'session' in blocks:
            for c, rs in SESS.items():
                for r in rs: add(f'session:{c}:{r}', 6)
        if 'flex' in blocks:
            for c in CAMS: add('flex:' + c, 6)
        if 'intr' in blocks:
            for c in CAMS: add('intr:' + c, 6)
        self.L = L; self.n = n
        s = np.full(n, np.inf)                          # prior sd per coordinate (inf = no prior)
        for k, sl in L.items():
            b = k.split(':')[0]
            if b in prior: s[sl] = np.resize(np.asarray(prior[b], float), sl.stop - sl.start)
        self.sd = s
    def unpack(self, x, name, default=None):
        sl = self.L.get(name); return x[sl] if sl is not None else default
    def setup(self, views, init):
        self.views = views; self.init = init       # init: dict base(4x4), board:P1/P2 (4x4)
        self.dirs = json.load(open(os.path.join(os.environ.get("ROBORAS_RPW1_OUT_DIR", "."), "dirs.json"))) if "backlash" in self.blocks else {}
        # gravity reference (centre) per camera: mean over training views, nominal chain + init base
        self.g0 = {}
        for c in CAMS:
            g = [self._link(v, np.zeros(self.n))[:3, :3].T @ np.array([0, 0, 1.]) for v in views if v['cam'] == c and v['split'] == 'train']
            self.g0[c] = np.mean(g, 0) if g else np.zeros(3)
    def _link(self, v, x):
        """world <- camera link for view v."""
        T = self.init['base'] @ ex(self.unpack(x, 'base'))
        z = self.unpack(x, 'zero'); bl = self.unpack(x, 'backlash'); lk = self.unpack(x, 'link'); dirs = self.dirs.get(v['pose_id'], {})
        for j in CHN[v['cam']]:
            O = j['O']; n = j['name']
            if lk is not None and n in LINK_J:
                d = lk[5*LINK_J.index(n): 5*LINK_J.index(n) + 5]; O = O.copy()
                O[:3, 3] = O[:3, 3] + d[:3]; O[:3, :3] = O[:3, :3] @ R.from_rotvec([d[3], d[4], 0]).as_matrix()
            T = T @ O
            if j['type'] == 'revolute':
                q = v['q'][n]
                if n in ZERO_J:
                    k = ZERO_J.index(n)
                    if z is not None: q = q + z[k]
                    if bl is not None: q = q + bl[k]*dirs.get(n, 0.)
                U = np.eye(4); U[:3, :3] = R.from_rotvec(j['axis']*q).as_matrix(); T = T @ U
        return T
    def camera(self, v, x):
        Tl = self._link(v, x); c = v['cam']
        M = MOUNT0[c] @ ex(self.unpack(x, 'mount:' + c))
        s = self.unpack(x, f'session:{c}:{v["run"]}')
        if s is not None: M = M @ ex(s)
        f = self.unpack(x, 'flex:' + c)
        if f is not None:
            g = Tl[:3, :3].T @ np.array([0, 0, 1.]) - self.g0[c]
            M = M @ ex(np.r_[f.reshape(3, 2) @ g[:2], 0, 0, 0])
        return Tl @ M
    def intr(self, c, x):
        K, D = INTR0[c]; K = K.copy(); D = D.copy(); d = self.unpack(x, 'intr:' + c)
        if d is not None:
            K[0, 0] *= 1 + d[0]; K[1, 1] *= 1 + d[1]; K[0, 2] += d[2]; K[1, 2] += d[3]; D[0] += d[4]; D[1] += d[5]
        return K, D
    def board(self, b, placement, x):
        if b == 'A': return np.eye(4)
        return self.init['board:' + placement] @ ex(self.unpack(x, 'board:' + placement))
    def residuals(self, x, views=None):
        out = []
        for v in (self.views if views is None else views):
            C = self.camera(v, x); K, D = self.intr(v['cam'], x); e = []
            for b, (xyz, uv) in v['boards'].items():
                e.append(project(v['cam'], np.linalg.inv(C) @ self.board(b, v['placement'], x), xyz, K, D) - uv)
            out.append(e)
        return out
