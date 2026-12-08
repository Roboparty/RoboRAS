"""Shared loader for the 2026-11-25 paper-method calibration (read-only)."""
import sys, json, copy, math
import numpy as np
sys.path.insert(0, '/tmp/roboras-mapcal')
from ras.robots.piper.calibration.geometry import Geometry, prepare_wrist
from ras.robots.piper.calibration import measurement as M
from ras.robots.piper.calibration.error_options import options
from ras.robots.piper.calibration.selection import _canonical_rows
from ras.align.robot.solve._numeric import pose

DATA = os.environ.get('ROBORAS_DATA_DIR', './data')
_task = _cal = None
def load():
    global _task, _cal
    if _task is None:
        _task = json.load(open(DATA + '/task.json')); _cal = json.load(open(DATA + '/calibration.json'))
    return _task, _cal

class Arm:
    def __init__(self, side, cfg_override=None):
        task, cal = load()
        self.side = side
        self.arm = cal['solver_result']['arms'][side]
        self.p0 = self.arm['parameters']
        self.cfg = dict(self.p0['measurement']['config'], **(cfg_override or {}))
        self.g = Geometry(task['baseline'], task['boards'], side); self.g.error_model = self.cfg
        al = task.get('session_aliases', {})
        rows = _canonical_rows(task.get('wrist', []), al)
        wr = prepare_wrist([r for r in rows if r['role'] == side and r.get('moving', True)], self.g)
        for r in wr: r['session'] = r.get('camera_session', r['session'])
        self.train = wr
        hr = _canonical_rows(task['holdout'].get('wrist', []), al)
        self.hold = prepare_wrist([r for r in hr if r['role'] == side], self.g)
        self.candidate = next(c['candidate'] for c in self.arm['candidates'] if c['id'] == self.arm['selected'])
        m = self.p0['measurement']
        self.nbase = len(self.p0['x'])
        self.extra = {k: slice(*v) for k, v in m['extra_layout'].items()}
        self.n = len(m['global_covariance'])
        self.P_stored = np.asarray(m['global_covariance'], float)
        self.sig = m['corner_sigma_px_used']
        # prior sigmas in physical units, same order as the covariance
        s = list(self.p0['sigma'])
        for k, sl in sorted(self.extra.items(), key=lambda kv: kv[1].start):
            if k.startswith('board:'): s += [self.cfg['board_rotation_sigma_rad']]*3 + [self.cfg['board_translation_sigma_m']]*3
            elif k == 'backlash': s += [self.cfg['backlash_sigma_rad']]*6
            elif k.startswith('session:'): s += [self.cfg['session_mount_sigma']]*6
            elif k == 'intrinsics': s += list(self.cfg['intrinsic_sigma'])
        self.prior_sigma = np.asarray(s, float); assert len(s) == self.n
        self.x0 = self.pack(self.p0)

    def pack(self, p):
        m = p['measurement']; x = np.zeros(self.n); x[:self.nbase] = p['x']
        for k, sl in self.extra.items():
            x[sl] = (m['backlash_rad'] if k == 'backlash' else m['intrinsic_delta'] if k == 'intrinsics'
                     else m['board_delta'][k[6:]] if k.startswith('board:') else m['session_mount'][k[8:]])
        return x

    def unpack(self, x, base=None):
        b = base or self.p0; m0 = b['measurement']
        m = dict(config=self.cfg, sigma_q_rad=self.cfg['sigma_q_rad'], board_delta={}, session_mount={},
                 backlash_rad=np.zeros(6))
        for k, sl in self.extra.items():
            if k == 'backlash': m['backlash_rad'] = x[sl].copy()
            elif k == 'intrinsics': m['intrinsic_delta'] = x[sl].copy()
            elif k.startswith('board:'): m['board_delta'][k[6:]] = x[sl].copy()
            else: m['session_mount'][k[8:]] = x[sl].copy()
        return dict(model=b['model'], level=b['level'], x=x[:self.nbase].copy(),
                    gravity_center=np.asarray(b['gravity_center'], float), measurement=m)

    def noise(self, r): return self.sig['A' if r['board'] == 'A' else 'B']
    def resid(self, x, rows, base=None):
        return M.errors(self.g, rows, self.unpack(x, base))
    def jac(self, x, rows, base=None, h=None):
        """List of per-row Jacobians d(residual)/dx in physical units (central differences)."""
        hs = np.maximum(1e-7, 1e-4*self.prior_sigma) if h is None else h
        cols = []
        for j in range(self.n):
            e = np.zeros(self.n); e[j] = hs[j]
            a = self.resid(x + e, rows, base); b = self.resid(x - e, rows, base)
            cols.append([(u - v).ravel()/(2*hs[j]) for u, v in zip(a, b)])
        return [np.stack([cols[j][i] for j in range(self.n)], axis=1) for i in range(len(rows))]
    def cams(self, x, rows, base=None):
        return M.predict(self.g, rows, self.unpack(x, base))[0]

def se3_log(T):
    from scipy.spatial.transform import Rotation
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]
