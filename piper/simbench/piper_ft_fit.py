"""Fit Piper synthetic benchmark with/without head-camera fingertip-tag observations (PROTOCOL_fingertip_zh.md, v2).
Usage: piper_ft_fit.py <side> <a|c> <ours|conv> [all|nat]
a: wrist board only (head pose / tag mount not used in the fit; head px scored with PnP head pose and nominal tag mount).
c: + head board images + head tag observations; head pose (prior 0.05 rad/50 mm) and tag mount (prior 0.1 rad/20 mm around nominal) estimated."""
import os, sys, json, math, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for _p in (os.path.join(_REPO_ROOT, 'core'), _REPO_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import nh, ftvis
from nh import M
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
SEED = int(os.environ.get('FT_SEED', '0')); SUF = f'_s{SEED}' if SEED else ''
side, setting, method = sys.argv[1:4]; obsset = sys.argv[4] if len(sys.argv) > 4 else 'all'
SOLVE = os.environ.get('ROBORAS_DATA_DIR', './data')
OUT_FT = os.path.join(os.environ.get('ROBORAS_PIPER_OUT_DIR', './piper_out'), 'out_ft2')
D = json.load(open(os.path.join(OUT_FT, f'data_{side}{SUF}.json'))); TRUTH = json.load(open(os.path.join(SOLVE, 'truth.json')))
KH = np.array(D['K']); SIG = 0.3; T_nom = np.array(D['T_nom']); T_true = np.array(D['T_true']); Twh0 = np.array(D['Twh0']); Twh_true = np.array(D['Twh_true'])
def ex(v): T = np.eye(4); T[:3, :3] = R.from_rotvec(v[:3]).as_matrix(); T[:3, 3] = v[3:]; return T
def logT(T): return np.r_[R.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]
A = nh.load_arm(side); byk = {r['key']: r for r in A.train + A.hold}
def row_of(o):
    if o['key'] in byk: return byk[o['key']]
    r = dict(A.train[0]); r['raw_q_rad'] = o['q']; r['requested_q_rad'] = o['q']; r['motion_direction'] = o['motion_direction']; r['key'] = o['key']; return r
O = {s: [o for o in D['obs'] if o['split'] == s and (obsset == 'all' or o['kind'] == 'natural')] for s in ('train', 'hold')}
ROWS = {s: [row_of(o) for o in O[s]] for s in O}; UV = {s: [np.array(o['uv']) for o in O[s]] for s in O}
ps = A.ps.copy()
if method == 'conv':
    for k, sl in A.blocks.items():
        if k == 'backlash' or k.startswith(('session', 'board')): ps[sl] = 1e-9
nA = A.n; sd_extra = np.array([.05]*6 + [.1]*3 + [.02]*3) if setting == 'c' else np.zeros(0)
w0 = nh.weights_b0(A, A.train)
def unpack(y):
    x = A.center + y[:nA]*np.maximum(ps, 1e-12)
    if setting == 'c': e = y[nA:]*sd_extra; return x, Twh0 @ ex(e[:6]), T_nom @ ex(e[6:12])
    return x, Twh0, T_nom
def proj(Twh, P): Ti = np.linalg.inv(Twh); return cv2.projectPoints(P @ Ti[:3, :3].T + Ti[:3, 3], np.zeros(3), np.zeros(3), KH, np.zeros(5))[0].reshape(-1, 2)
def head_res(x, Twh, Tt, split, boards=True):
    p = A.unpack(x); out = []
    if boards:
        for hb in D['head_boards']:
            Tb = M.board_pose(byk[hb['key']], p); P = np.array(hb['grid']); out.append((proj(Twh, P @ Tb[:3, :3].T + Tb[:3, 3]) - np.array(hb['uv'])).ravel())
    if ROWS[split]:
        _, links, _ = M.predict(A.g, ROWS[split], p, None)
        for L, uv in zip(links, UV[split]):
            Twe = L[-1] @ Tt; out.append((proj(Twh, ftvis.TAG @ Twe[:3, :3].T + Twe[:3, 3]) - uv).ravel())
    return np.concatenate(out) if out else np.zeros(0)
def fun(y):
    x, Twh, Tt = unpack(y); r = [nh.resid_vec(A, A.train, x)*w0]
    if setting == 'c': r.append(head_res(x, Twh, Tt, 'train')/SIG)
    return np.concatenate(r + [y])
s = least_squares(fun, np.zeros(nA + len(sd_extra)), method='trf', x_scale='jac', max_nfev=80, xtol=1e-11, ftol=1e-11)
x, Twh, Tt = unpack(s.x)
e = nh.err(A, A.hold, x); wpx = math.sqrt(np.mean([float(np.mean(np.sum(np.asarray(v).reshape(-1, 2)**2, 1))) for v in e]))
_, links, _ = M.predict(A.g, A.hold, A.unpack(x), None)
fl = math.sqrt(np.mean([np.sum((links[i][-1][:3, 3] - np.array(TRUTH[r['key']]['T_world_link6'])[:3, 3])**2) for i, r in enumerate(A.hold)]))*1e3
# head px on held-out tags: all held-out tag obs and natural-only
def hpx(kind):
    keep = [i for i, o in enumerate(O['hold']) if kind == 'all' or o['kind'] == 'natural']
    if not keep: return None
    r = head_res(x, Twh, Tt, 'hold', boards=False).reshape(len(O['hold']), 4, 2)[keep]; return float(np.sqrt(np.mean(np.sum(r**2, -1))))
dH = np.linalg.inv(Twh) @ Twh_true; dT = np.linalg.inv(Tt) @ T_true
out = dict(side=side, setting=setting, method=method, obsset=obsset, face=D['face'], n_tag_obs={k: len(v) for k, v in O.items()},
           n_natural={k: sum(o['kind'] == 'natural' for o in v) for k, v in O.items()}, hold_wrist_px=wpx, flange_mm=fl,
           head_tag_hold_px_all=hpx('all'), head_tag_hold_px_natural=hpx('natural'), n_hold_rows=len(A.hold),
           head_pose_error=dict(rot_mrad=float(1e3*np.linalg.norm(logT(dH)[:3])), pos_mm=float(1e3*np.linalg.norm(dH[:3, 3]))),
           tag_mount_error=dict(pos_mm=float(1e3*np.linalg.norm(dT[:3, 3])), rot_deg=float(np.degrees(np.linalg.norm(logT(dT)[:3])))), delta_true=D['delta_true'], nfev=int(s.nfev))
os.makedirs(OUT_FT, exist_ok=True)
json.dump(out, open(os.path.join(OUT_FT, f'fit_{side}_{setting}_{method}_{obsset}{SUF}.json'), 'w'), indent=1); print(json.dumps(out))
