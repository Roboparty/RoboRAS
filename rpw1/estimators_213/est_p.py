"""Estimators of the colleague's unified framework (exp_rpw1_v2.py) re-implemented on the full 213-parameter RPW1 model (model_p.ModelP),
same data / split / scoring as Table 1 (raw pixels, per-view equal weight). Usage: est_p.py <c2|tikhonov|eb|lu|ours>
Correspondence with exp_rpw1_v2.py (his line logic, our parameter blocks):
  ours     : fit_p.py 'ours_p' (prior-weighted LS MAP, 3 sigma passes) -- must reproduce 0.74/0.71/0.25.
  c2       : job 12_composed_C2: camera group fit with kinematics at nominal, then 2 rounds of (kinematics | camera fixed) and (camera | kinematics fixed),
             each a prior-weighted LS fit; camera group = base, boards, mounts, intrinsics, per-round mounts; kinematics group = chain bases, zeros, links, backlash, gravity.
  tikhonov : job 13_14: per fold an (almost) unregularised fit (prior x 1e9), linearise at it in prior-scaled coordinates z = dx/sd, ridge
             (J^T J + lam I) dz = -(J^T r + lam z0) on lam in {1e-3..1e4}; folds = k % 5 over the training views of each camera (his rule);
             best lam -> same ridge step from the full unregularised fit. TSVD (keep s > 1e-3 s0) from the same linearisation.
  eb       : job 10_zha_empirical_bayes: 3 rounds of MAP; after each, per-camera residual sigma and, per parameter block, prior sd *= clip(max(rms(x/sd), .2), .2, 5).
  lu       : job 09_lu_config_dependent: full fit with prior x 5, then joint corrections dq_j = phi(u)^T w_j, phi = [sin q, cos q] of the first 4 joints of the
             view's own chain (his code uses the first 4 free joints globally, which are all left-arm joints), on the chain's zero joints; w prior 0.04; x fixed."""
import os, sys, json, time, collections, math, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_OUT = os.environ.get('ROBORAS_RPW1_OUT_DIR', './rpw1_out')
from scipy.optimize import least_squares
from model_p import *
import fit as F
BLK = ('zero', 'link', 'backlash', 'gravity', 'session', 'intr', 'cbase')
CAM_G = ('base', 'board', 'mount', 'intr', 'session'); KIN_G = ('cbase', 'zero', 'link', 'backlash', 'gravity')
m = ModelP(BLK); tr = views('train'); va = views('val'); m.views = tr; m.dirs = {}; m.g0 = {c: np.zeros(3) for c in CAMS}
F.initialise(m, tr); m.setup(tr, m.init)
SD0 = m.sd.copy(); fin0 = np.isfinite(SD0)
def group_idx(groups): return np.array(sorted(i for k, sl in m.L.items() if k.split(':')[0] in groups for i in range(sl.start, sl.stop)))
def resid(x, vs, sig):
    return np.concatenate([ee.ravel()/sig[(v['cam'], b)] for v, e in zip(vs, m.residuals(x, vs)) for b, ee in zip(v['boards'], e)])
def update_sig(x, vs):
    acc = collections.defaultdict(list)
    for v, e in zip(vs, m.residuals(x, vs)):
        for b, ee in zip(v['boards'], e): acc[(v['cam'], b)].append(ee.ravel())
    return {k: float(np.sqrt(np.mean(np.concatenate(a)**2))) for k, a in acc.items()}
def fit(x0, act, sd, vs, sig, nfev=60):
    act = np.asarray(act); f = np.isfinite(sd[act])
    def fun(z):
        x = x0.copy(); x[act] = z
        return np.r_[resid(x, vs, sig), (z[f] - 0.)/sd[act][f]]
    s = least_squares(fun, x0[act], method='trf', x_scale='jac', max_nfev=nfev, xtol=1e-10, ftol=1e-10); x = x0.copy(); x[act] = s.x; return x
def map_fit(act, sd, vs=None, x0=None, passes=3, sig=None, nfev=60):
    vs = tr if vs is None else vs; x = np.zeros(m.n) if x0 is None else x0.copy()
    sig = {(c, b): 1. for c in CAMS for b in 'AB'} if sig is None else dict(sig)
    for _ in range(passes):
        x = fit(x, act, sd, vs, sig, nfev); sig.update(update_sig(x, vs))
    return x, sig
def score(x): return F.score(m, x, tr + va)
ALL = np.arange(m.n); meth = sys.argv[1]; t0 = time.time(); out = dict(method=meth)
if meth == 'ours':
    x, sig = map_fit(ALL, SD0)
elif meth == 'c2':
    cam, kin = group_idx(CAM_G), group_idx(KIN_G)
    x, sig = map_fit(cam, SD0, passes=2, nfev=40)
    for r in range(2):
        x, sig = map_fit(kin, SD0, x0=x, sig=sig, passes=1, nfev=40)
        x, sig = map_fit(cam, SD0, x0=x, sig=sig, passes=1, nfev=40)
elif meth == 'eb':
    sd = SD0.copy(); x = np.zeros(m.n); sig = None
    for r in range(3):
        x, sig = map_fit(ALL, sd, x0=x, sig=sig, passes=1, nfev=40)
        for k, sl in m.L.items():
            I = np.arange(sl.start, sl.stop)
            if not np.isfinite(SD0[I]).all(): continue
            rm = float(np.sqrt(np.mean((x[I]/SD0[I])**2))); sd[I] = SD0[I]*float(np.clip(max(rm, .2), .2, 5.))
    out['prior_scale_by_block'] = {k: float(sd[sl.start]/SD0[sl.start]) for k, sl in m.L.items() if np.isfinite(SD0[sl.start])}
elif meth in ('tikhonov', 'tsvd'):
    from multiprocessing import Pool
    sc = np.where(fin0, SD0, 0.05)        # scaling for the no-prior blocks (base, boards): 0.05 (his base prior sd)
    sd_un = np.where(fin0, SD0*1e9, np.inf)
    def lin(x, vs, sig):
        r0 = resid(x, vs, sig); J = np.zeros((len(r0), m.n)); hs = np.maximum(1e-7, 1e-4*sc)
        for j in range(m.n):
            xp = x.copy(); xp[j] += hs[j]; xm = x.copy(); xm[j] -= hs[j]
            J[:, j] = (resid(xp, vs, sig) - resid(xm, vs, sig))/(2*hs[j])
        return r0, J*sc[None, :]
    lam_grid = (1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4)
    fold = {}
    for c in CAMS:
        sub = [i for i, v in enumerate(tr) if v['cam'] == c]
        for k, i in enumerate(sub): fold[i] = k % 5
    def one_fold(f):
        trf = [v for i, v in enumerate(tr) if fold[i] != f]; vaf = [v for i, v in enumerate(tr) if fold[i] == f]
        xf, sig = map_fit(ALL, sd_un, vs=trf, passes=2, nfev=40); r, J = lin(xf, trf, sig); z0 = xf/sc; res = {}
        for lam in lam_grid:
            dz = np.linalg.solve(J.T @ J + lam*np.eye(m.n), -(J.T @ r + lam*z0)); xc = xf + dz*sc
            ms = [float(np.mean(np.concatenate([np.sum(ee**2, 1) for ee in e]))) for e in m.residuals(xc, vaf)]
            res[lam] = float(np.mean(ms))
        return res
    with Pool(6) as pool:
        jobs = [pool.apply_async(one_fold, (f,)) for f in range(5)]
        full = pool.apply_async(map_fit, (ALL, sd_un), dict(passes=2, nfev=40))
        cv = [j.get() for j in jobs]; xu, sigu = full.get()
    mean_cv = {lam: float(np.mean([c[lam] for c in cv])) for lam in lam_grid}; best = min(mean_cv, key=mean_cv.get)
    r0, Js = lin(xu, tr, sigu)
    xr = xu + np.linalg.solve(Js.T @ Js + best*np.eye(m.n), -(Js.T @ r0 + best*(xu/sc)))*sc
    U, s, Vt = np.linalg.svd(Js, full_matrices=False); keep = s > 1e-3*s[0]
    xt = xu + (Vt[keep].T @ ((U[:, keep].T @ (-r0))/s[keep]))*sc
    out.update(best_lam=best, cv=mean_cv, tsvd_rank=int(keep.sum()), unregularised=score(xu), tsvd=score(xt))
    x = xr
elif meth == 'lu':
    x0, sig = map_fit(ALL, SD0*5, passes=2, nfev=40)
    CJ = {c: [j['name'] for j in CHN[c] if j['type'] == 'revolute' and not j['name'].startswith('Leg_')] for c in CAMS}
    ZJ = {c: CHAIN_J[c][1:-1] for c in CAMS}
    off = {c: sum(len(ZJ[cc])*8 for cc in list(CAMS)[:list(CAMS).index(c)]) for c in CAMS}; nW = sum(len(ZJ[c])*8 for c in CAMS)
    def mod_views(w, vs):
        o = []
        for v in vs:
            c = v['cam']
            if not ZJ[c]: o.append(v); continue
            qs = [v['q'][j] for j in CJ[c][:4]]; phi = np.array([math.sin(q) for q in qs] + [math.cos(q) for q in qs])
            W = w[off[c]:off[c] + 8*len(ZJ[c])].reshape(8, len(ZJ[c])); dq = phi @ W; q = dict(v['q'])
            for k, j in enumerate(ZJ[c]): q[j] = q[j] + float(dq[k])
            o.append(dict(v, q=q))
        return o
    def fun(w): return np.r_[resid(x0, mod_views(w, tr), sig), w/0.04]
    sol = least_squares(fun, np.zeros(nW), method='trf', max_nfev=20, xtol=1e-5, ftol=1e-5)
    sc_ = F.score(m, x0, mod_views(sol.x, tr) + mod_views(sol.x, va)); out['n_w'] = nW
    out['score'] = sc_; out['base_fit_prior5'] = score(x0)
    x = None
if x is not None: out['score'] = score(x)
out['seconds'] = round(time.time() - t0, 1)
s = out['score']; out['hold_px'] = {c: s[f'{c}/val']['pooled'] for c in CAMS}; out['train_px'] = {c: s[f'{c}/train']['pooled'] for c in CAMS}
print(meth, json.dumps(out['hold_px']), json.dumps(out['train_px']), out['seconds'], flush=True)
json.dump(out, open(os.path.join(_OUT, f'est_{meth}.json'), 'w'), indent=1, default=float)
