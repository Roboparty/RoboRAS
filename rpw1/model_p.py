"""RPW1 with the same parameter blocks as the Piper unified model (paper eq. r2s_fk), one block set per camera chain. See PROTOCOL_zh.md (补充)."""
import os, numpy as np, json, collections
from scipy.spatial.transform import Rotation as R
from model import *
CHAIN_J = {c: [j['name'] for j in CHN[c] if j['type'] == 'revolute' and not j['name'].startswith('Leg_')] for c in CAMS}
def link_x(O):
    z0, z1 = np.array([0., 0., 1.]), O[:3, 2]; x = np.cross(z0, z1)
    if np.linalg.norm(x) < 1e-4:
        x = O[:3, 3] - z0*np.dot(z0, O[:3, 3])
        if np.linalg.norm(x) < 1e-8: x = np.array([1., 0., 0.])
    return x/np.linalg.norm(x)
LX = {j['name']: link_x(j['O']) for c in CAMS for j in CHN[c] if j['name'] in CHAIN_J[c]}
INTR7_SD = [.05, .05, 30, 30, .5, .5, .5]
class ModelP(Model):
    def __init__(self, blocks=('zero', 'link', 'backlash', 'gravity', 'session', 'intr', 'cbase'), prior=None):
        self.blocks = list(blocks); L = collections.OrderedDict(); n = 0
        def add(name, k):
            nonlocal n; L[name] = slice(n, n + k); n += k
        add('base', 6); add('board:P1', 6); add('board:P2', 6)
        for c in CAMS: add('mount:' + c, 6)
        for c in CAMS:
            J = CHAIN_J[c]
            if 'cbase' in blocks: add('cbase:' + c, 6)
            if 'zero' in blocks and len(J) > 2: add('zero:' + c, len(J) - 2)
            if 'link' in blocks: add('link:' + c, 3*len(J))
            if 'backlash' in blocks: add('backlash:' + c, len(J))
            if 'gravity' in blocks: add('gravity:' + c, len(J))
            if 'intr' in blocks: add('intr:' + c, 7)
        if 'session' in blocks:
            for c, rs in SESS.items():
                for r in rs: add(f'session:{c}:{r}', 6)
        self.L = L; self.n = n
        P = dict(cbase=[.005]*3 + [.005]*3, zero=.005, link=[.001, .001, .005], backlash=.002, gravity=.005, session=[.01]*6, intr=INTR7_SD,
                 mount=[.02]*3 + [.005]*3, board=[.02]*3 + [.05]*3) if prior is None else prior
        s = np.full(n, np.inf)
        for k, sl in L.items():
            b = k.split(':')[0]
            if b in P: s[sl] = np.resize(np.asarray(P[b], float), sl.stop - sl.start)
        self.sd = s
    def setup(self, views, init):
        self.views = views; self.init = init; self.g0 = {c: np.zeros(3) for c in CAMS}
        self.dirs = json.load(open(os.path.join(os.environ.get('ROBORAS_RPW1_OUT_DIR', '.'), 'dirs_all.json')))
        x0 = np.zeros(self.n); self.tau = {}
        g = np.array([0, 0, 1.])        # gravity in the world (board A) frame
        for v in views_all():
            T = self.init['base']; P = {}; c = v['cam']
            for j in CHN[c]:
                T = T @ j['O']
                if j['type'] == 'revolute':
                    if j['name'] in CHAIN_J[c]: P[j['name']] = (T[:3, :3] @ j['axis'], T[:3, 3].copy())
                    U = np.eye(4); U[:3, :3] = R.from_rotvec(j['axis']*v['q'][j['name']]).as_matrix(); T = T @ U
            pc = (T @ MOUNT0[c])[:3, 3]
            self.tau[v['pose_id'] + c] = np.array([np.dot(np.cross(P[n][0], g), pc - P[n][1])/0.5 for n in CHAIN_J[c]])
    def _link(self, v, x):
        c = v['cam']; J = CHAIN_J[c]; T = self.init['base'] @ ex(self.unpack(x, 'base'))
        z = self.unpack(x, 'zero:' + c); bl = self.unpack(x, 'backlash:' + c); lk = self.unpack(x, 'link:' + c); gr = self.unpack(x, 'gravity:' + c)
        cb = self.unpack(x, 'cbase:' + c); dirs = self.dirs.get(v['pose_id'], {}); tau = getattr(self, 'tau', {}).get(v['pose_id'] + c)
        if tau is None: gr = None
        for j in CHN[c]:
            n = j['name']
            if n == J[0] and cb is not None: T = T @ ex(cb)          # chain base correction, in the frame just before the first chain joint
            O = j['O']
            if n in J:
                k = J.index(n)
                if lk is not None:
                    da, dd, al = lk[3*k:3*k + 3]; O = O.copy(); O[:3, 3] = O[:3, 3] + da*LX[n] + dd*j['O'][:3, 2]
                    O[:3, :3] = R.from_rotvec(al*LX[n]).as_matrix() @ O[:3, :3]
            T = T @ O
            if j['type'] == 'revolute':
                q = v['q'][n]
                if n in J:
                    k = J.index(n)
                    if z is not None and 0 < k < len(J) - 1: q = q + z[k - 1]
                    if bl is not None: q = q + bl[k]*dirs.get(n, 0.)
                    if gr is not None: q = q + gr[k]*tau[k]
                U = np.eye(4); U[:3, :3] = R.from_rotvec(j['axis']*q).as_matrix(); T = T @ U
        return T
    def camera(self, v, x):
        Tl = self._link(v, x); c = v['cam']; M = MOUNT0[c] @ ex(self.unpack(x, 'mount:' + c))
        s = self.unpack(x, f'session:{c}:{v["run"]}')
        if s is not None: M = M @ ex(s)
        return Tl @ M
    def intr(self, c, x):
        K, D = INTR0[c]; K = K.copy(); D = D.copy(); d = self.unpack(x, 'intr:' + c)
        if d is not None:
            K[0, 0] *= 1 + d[0]; K[1, 1] *= 1 + d[1]; K[0, 2] += d[2]; K[1, 2] += d[3]
            if c == 'd455': D[0] += d[4]; D[1] += d[5]; D[4] += d[6]
            else: D[0] += d[4]; D[1] += d[5]; D[2] += d[6]
        return K, D
def views_all(): return views('train') + views('val')
