"""Two-level-noise sandwich covariance (same recipe as recal1127/r2s_newalgo/s2lib.u0_fit) for the RPW1 'ours' fit, and the held-out kappa check
(PROTOCOL: d_i^2 = xi^T (P_i + N_i)^-1 xi, P_i = Jr V Jr^T + Sigma_b[cam]; LS posterior reference P_i = Jr A^-1 Jr^T). Usage: cov_rpw.py fit_ours.json"""
import os, sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
_OUT = os.environ.get('ROBORAS_RPW1_OUT_DIR', './rpw1_out')
from model import *
import fit as F
fj = json.load(open(sys.argv[1])); var = fj['variant']
if fj.get('model') == 'ModelP':
    from model_p import ModelP
    m = ModelP(fj['blocks']); m.init = {k: np.array(v) for k, v in fj['init'].items()}; m.setup(views('train'), m.init)
else:
    blocks, prior = F.VAR[var]
    m = Model(blocks, prior); m.init = {k: np.array(v) for k, v in fj['init'].items()}; m.g0 = {k: np.array(v) for k, v in fj['g0'].items()}
    m.dirs = json.load(open(os.path.join(_OUT, 'dirs.json'))) if 'backlash' in blocks else {}
assert m.n == len(fj['x'])
x = np.array(fj['x']); sig = {tuple(k.split(':')): v for k, v in fj['sig'].items()}
tr = views('train'); va = views('val'); m.views = tr
def resid_view(v, xx, xi=None):
    if xi is None: return np.concatenate([e.ravel() for e in m.residuals(xx, [v])[0]])
    C = m.camera(v, xx) @ ex(xi); K, Dd = m.intr(v['cam'], xx)
    return np.concatenate([(project(v['cam'], np.linalg.inv(C) @ m.board(b, v['placement'], xx), xyz, K, Dd) - uv).ravel() for b, (xyz, uv) in v['boards'].items()])
def wvec(v): return np.concatenate([np.full(2*len(xyz), 1/sig[(v['cam'], b)]) for b, (xyz, uv) in v['boards'].items()])
def block(v):
    e = resid_view(v, x); h = 1e-6; Jx = np.stack([(resid_view(v, x, np.eye(6)[k]*h) - resid_view(v, x, -np.eye(6)[k]*h))/(2*h) for k in range(6)], 1)
    return e, Jx
# parameter Jacobian of all views (central differences, step relative to prior sd or 1e-6)
allv = tr + va; E = {}; JX = {}
for v in allv: E[v['pose_id'] + v['cam']], JX[v['pose_id'] + v['cam']] = block(v)
hs = np.where(np.isfinite(m.sd), np.maximum(1e-4*m.sd, 1e-7), 1e-6); Jp = {k: np.zeros((len(e), m.n)) for k, e in E.items()}
for j in range(m.n):
    dx = np.zeros(m.n); dx[j] = hs[j]
    rp = m.residuals(x + dx, allv); rm = m.residuals(x - dx, allv)
    for v, a, b in zip(allv, rp, rm):
        Jp[v['pose_id'] + v['cam']][:, j] = (np.concatenate([q.ravel() for q in a]) - np.concatenate([q.ravel() for q in b]))/(2*hs[j])
    if j % 40 == 0: print('jac', j, m.n, flush=True)
# per-camera Sigma_b from the training views' rigid residual corrections
out = dict(variant=var, cams={})
XI = {c: [] for c in CAMS}; MI = {c: [] for c in CAMS}; S2 = {}
for v in tr:
    k = v['pose_id'] + v['cam']; w = wvec(v); Jw = JX[k]*w[:, None]; N = np.linalg.inv(Jw.T @ Jw); xi = -N @ Jw.T @ (E[k]*w)
    XI[v['cam']].append(xi); MI[v['cam']].append(N)
Sb = {}
for c in CAMS:
    G = np.array(XI[c]); Cv = np.cov(G.T) - np.mean(MI[c], 0); w_, U = np.linalg.eigh(Cv); Sb[c] = (U*np.maximum(w_, 1e-12)) @ U.T
fin = np.isfinite(m.sd); Am = np.diag(np.where(fin, 1/np.where(fin, m.sd, 1)**2, 0.)); Bm = np.zeros_like(Am)
for v in tr:
    k = v['pose_id'] + v['cam']; w = wvec(v); JW = Jp[k]*(w**2)[:, None]; Kc = JW.T @ JX[k]
    Am += Jp[k].T @ JW; Bm += JW.T @ (JW/(w**2)[:, None]) + Kc @ Sb[v['cam']] @ Kc.T
Ai = np.linalg.pinv(Am); VU = Ai @ Bm @ Ai; VU = (VU + VU.T)/2
CHI2_6_90 = 10.644640675668422; res = {}
for split, vs in (('train', tr), ('val', va)):
    for v in vs:
        k = v['pose_id'] + v['cam']; w = wvec(v); Jw = JX[k]*w[:, None]; N = np.linalg.inv(Jw.T @ Jw); P_ = N @ Jw.T
        xi = -P_ @ (E[k]*w); Jr = P_ @ (Jp[k]*w[:, None])
        for name, S in (('ours', Jr @ VU @ Jr.T + Sb[v['cam']]), ('ls', Jr @ Ai @ Jr.T)):
            T6 = float(xi @ np.linalg.solve(S + N, xi))
            res.setdefault((name, split, v['cam']), []).append(dict(T6=T6, sd_rot_mrad=1e3*np.sqrt(np.trace(S[:3, :3])), sd_pos_mm=1e3*np.sqrt(np.trace(S[3:, 3:])),
                                                                    err_rot_mrad=1e3*np.linalg.norm(xi[:3]), err_pos_mm=1e3*np.linalg.norm(xi[3:])))
rng = np.random.default_rng(0); summ = {}
for (name, split, c), L in sorted(res.items()):
    T6 = np.array([d['T6'] for d in L]); kb = np.sqrt(T6[rng.integers(0, len(T6), (2000, len(T6)))].mean(1)/6)
    summ[f'{name}/{split}/{c}'] = dict(n=len(T6), kappa=float(np.sqrt(T6.mean()/6)), boot05=float(np.quantile(kb, .05)), boot95=float(np.quantile(kb, .95)), cover90=float(np.mean(T6 <= CHI2_6_90)),
        pred_sd_rot_mrad=float(np.sqrt(np.mean([d['sd_rot_mrad']**2 for d in L]))), pred_sd_pos_mm=float(np.sqrt(np.mean([d['sd_pos_mm']**2 for d in L]))),
        err_rot_mrad=float(np.sqrt(np.mean([d['err_rot_mrad']**2 for d in L]))), err_pos_mm=float(np.sqrt(np.mean([d['err_pos_mm']**2 for d in L]))))
for name in ('ours', 'ls'):
    for split in ('train', 'val'):
        T6 = np.concatenate([[d['T6'] for d in L] for (nm, sp, c), L in res.items() if nm == name and sp == split]); kb = np.sqrt(T6[rng.integers(0, len(T6), (2000, len(T6)))].mean(1)/6)
        summ[f'{name}/{split}/all'] = dict(n=len(T6), kappa=float(np.sqrt(T6.mean()/6)), boot05=float(np.quantile(kb, .05)), boot95=float(np.quantile(kb, .95)), cover90=float(np.mean(T6 <= CHI2_6_90)))
out.update(summary=summ, Sb_rot_mrad={c: float(1e3*np.sqrt(np.trace(Sb[c][:3, :3]))) for c in CAMS}, Sb_pos_mm={c: float(1e3*np.sqrt(np.trace(Sb[c][3:, 3:]))) for c in CAMS})
json.dump(out, open(sys.argv[1].replace('fit_', 'cov_'), 'w'), indent=1)
np.savez(sys.argv[1].replace('fit_', 'cov_').replace('.json', '.npz'), V=VU, Ai=Ai, x=x, **{'Sb_' + c: Sb[c] for c in CAMS})
for k, v in summ.items(): print(k, {kk: round(vv, 3) for kk, vv in v.items()})
