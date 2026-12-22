"""Shared harness for the new-algorithm search (protocol: PROTOCOL_zh.md). Read-only on data.

Everything here touches ONLY the 11-25 training set (A.train). The confirmation sets (11-25 holdout,
reverse capture, joint scan) are evaluated exclusively by confirm.py, which candidates must not import.

Typical use (run with /tmp/r2s_venv/bin/python, OMP_NUM_THREADS=1):
    import nh
    A = nh.load_arm('left')                       # unified model G (M5G, 73 parameters)
    x = nh.fit_b0(A, A.train)                     # baseline estimator B0
    res = nh.run_cv(A, lambda rows: nh.fit_b0(A, rows), seeds=(0, 1, 2))   # {seed: {pose: mean-square px}}
    nh.save_cv('cv/mycand_left.json', res); print(nh.compare(nh.load_cv('base/b0_left_sel.json'), res))
"""
import os, sys, json, math, copy
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(HERE)
for _p in (HERE, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
from scipy.optimize import least_squares
try:
    from .r2s_common import Arm, M, pose, se3_log            # noqa: F401
except ImportError:
    from r2s_common import Arm, M, pose, se3_log            # noqa: F401
from ras.robots.piper.calibration.geometry import _project, layout
try:
    import cv2; cv2.setNumThreads(1)
except Exception:
    pass

SEL_SEEDS = (0, 1, 2)                 # selection seeds (history: B0 = 3.60 / 6.05 px)
VAL_SEEDS = tuple(range(100, 110))    # validation seeds: run ONCE for a frozen candidate
MODEL = 'M5G'


# ----------------------------------------------------------------------------------------------- loading
def load_arm(side):
    """Arm in the unified model G. Adds: ps (prior sigma), center (prior centre), groups, names, blocks."""
    A = Arm(side)
    if A.p0['model'] != MODEL:
        d0, _, _ = layout(A.p0['model'], A.p0['level']); d1, _, s1 = layout(MODEL, A.p0['level'])
        xo = np.asarray(A.p0['x'], float); xn = np.zeros(len(s1))
        for k, sl in d1.items():
            if k in d0:
                xn[sl] = xo[d0[k]]
        sh = len(s1) - A.nbase; ext0 = A.x0[A.nbase:].copy(); pe = A.prior_sigma[A.nbase:].copy()
        p = copy.deepcopy(A.p0); p['model'] = MODEL; p['x'] = xn.tolist(); p['sigma'] = s1.tolist(); A.p0 = p; A.nbase = len(s1)
        A.extra = {k: slice(v.start + sh, v.stop + sh) for k, v in A.extra.items()}; A.n += sh
        A.prior_sigma = np.r_[s1, pe]; A.x0 = np.r_[xn, ext0]
    A.ps = A.prior_sigma.copy(); A.center = np.zeros(A.n)
    if 'intrinsics' in A.extra:
        D0 = np.asarray(A.train[0]['_data'][3], float).ravel()
        A.center[A.extra['intrinsics']] = [0, 0, 0, 0, D0[0], D0[1], D0[4] if D0.size > 4 else 0.]
    A.blocks = dict(layout(MODEL, A.p0['level'])[0]); A.blocks.update(A.extra)        # name -> slice into x
    A.names = [None]*A.n
    for k, sl in A.blocks.items():
        for i, j in enumerate(range(sl.start, sl.stop)): A.names[j] = f'{k}[{i}]'
    A.groups = sorted({r['case_group'] for r in A.train})
    assert A.n == len(A.prior_sigma) == len(A.names) and len(A.groups) > 0
    return A


# ----------------------------------------------------------------------------------------------- model access
def err(A, rows, x):
    """List (one per row) of (n_corners, 2) pixel residuals predicted - observed."""
    return M.errors(A.g, rows, A.unpack(x), None)

def resid_vec(A, rows, x):
    return np.concatenate([v.ravel() for v in err(A, rows, x)])

def weights_b0(A, rows):
    return np.concatenate([np.full(2*len(r['_data'][0]), 1/A.noise(r)) for r in rows])

def fit_b0(A, rows, x_init=None, w=None, prior_scale=1.0, max_nfev=80):
    """Baseline B0: weighted least-squares MAP (identical to r2s_find/learn_fit.py `fit`).
    w: optional per-residual-coordinate weights (default 1/sigma_board); prior_scale multiplies the prior sigmas."""
    w = weights_b0(A, rows) if w is None else w
    ps = A.ps*prior_scale
    fun = lambda y: np.r_[resid_vec(A, rows, A.center + y*A.ps)*w, y*A.ps/ps]
    y0 = ((A.x0 if x_init is None else x_init) - A.center)/A.ps
    s = least_squares(fun, y0, method='trf', x_scale='jac', max_nfev=max_nfev, xtol=1e-11, ftol=1e-11)
    return A.center + s.x*A.ps

def pose_ms(rows, e):
    """dict pose -> mean-square pixel error (mean over corners per row, then mean over the pose's rows)."""
    g = {}
    for r, v in zip(rows, e): g.setdefault(r['case_group'], []).append(float(np.mean(np.sum(np.asarray(v).reshape(-1, 2)**2, axis=1))))
    return {k: float(np.mean(v)) for k, v in g.items()}

def grp_rms(rows, e):
    return math.sqrt(np.mean(list(pose_ms(rows, e).values())))

def rows_of(A, groups):
    gs = set(groups); return [r for r in A.train if r['case_group'] in gs]


# ----------------------------------------------------------------------------------------------- cross-validation (main metric M)
def cv_folds(A, seed, k=5):
    """[(train_groups, test_groups)] - same split rule as the historical scripts."""
    perm = np.random.default_rng(seed).permutation(len(A.groups)); out = []
    for f in range(k):
        te = [A.groups[i] for i in np.where(perm % k == f)[0]]; out.append(([g for g in A.groups if g not in set(te)], te))
    return out

def run_cv(A, fit_fn, seeds=SEL_SEEDS, verbose=True, store=None):
    """fit_fn(train_rows) -> x (73-vector in model G). Returns {seed: {pose: MS px^2}} (every pose held out once per seed).
    store: optional dict, filled with store[f'{seed}_{fold}'] = x (fold solutions)."""
    out = {}
    for seed in seeds:
        ms = {}
        for f, (tr, te) in enumerate(cv_folds(A, seed)):
            x = fit_fn(rows_of(A, tr)); rt = rows_of(A, te); ms.update(pose_ms(rt, err(A, rt, x)))
            if store is not None: store[f'{seed}_{f}'] = np.asarray(x, float)
        out[int(seed)] = ms
        if verbose: print(f'  cv {A.side} seed {seed}: rms {math.sqrt(np.mean(list(ms.values()))):.4f}', flush=True)
    return out

def run_cv_both(AL, AR, fit_fn, seeds=SEL_SEEDS, verbose=True):
    """Joint two-arm candidates: fit_fn(rows_left, rows_right) -> (x_left, x_right). Fold f of each arm is held out together."""
    out = {'left': {}, 'right': {}}
    for seed in seeds:
        fl, fr = cv_folds(AL, seed), cv_folds(AR, seed); ml, mr = {}, {}
        for (trl, tel), (trr, ter) in zip(fl, fr):
            xl, xr = fit_fn(rows_of(AL, trl), rows_of(AR, trr))
            rt = rows_of(AL, tel); ml.update(pose_ms(rt, err(AL, rt, xl))); rt = rows_of(AR, ter); mr.update(pose_ms(rt, err(AR, rt, xr)))
        out['left'][int(seed)] = ml; out['right'][int(seed)] = mr
        if verbose: print(f'  cv both seed {seed}: left {math.sqrt(np.mean(list(ml.values()))):.4f} right {math.sqrt(np.mean(list(mr.values()))):.4f}', flush=True)
    return out

def save_cv(path, res):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); json.dump({str(k): v for k, v in res.items()}, open(path, 'w'), indent=1)

def load_cv(path):
    return {int(k): v for k, v in json.load(open(path)).items()}

def compare(base, cand):
    """Paired comparison on the seeds both have. Positive diff = candidate better.
    rms_*: sqrt(mean over seeds of MSE_s). se_seed: SE of d_s over seeds. se_pose: SE over poses of the seed-averaged per-pose difference."""
    seeds = sorted(set(base) & set(cand)); poses = sorted(base[seeds[0]])
    B = np.array([[base[s][p] for p in poses] for s in seeds]); C = np.array([[cand[s][p] for p in poses] for s in seeds])
    d_seed = (B - C).mean(1); d_pose = (B - C).mean(0)
    rb, rc = math.sqrt(B.mean()), math.sqrt(C.mean())
    return dict(seeds=seeds, n_poses=len(poses), rms_base=rb, rms_cand=rc, rel_change_pct=100*(rc/rb - 1), mse_diff=float(d_seed.mean()),
                se_seed=float(d_seed.std(ddof=1)/math.sqrt(len(seeds))) if len(seeds) > 1 else None,
                t_seed=float(d_seed.mean()/(d_seed.std(ddof=1)/math.sqrt(len(seeds)))) if len(seeds) > 1 else None,
                se_pose=float(d_pose.std(ddof=1)/math.sqrt(len(poses))), t_pose=float(d_pose.mean()/(d_pose.std(ddof=1)/math.sqrt(len(poses)))),
                poses_better=int((d_pose > 0).sum()))


def b0_fold_solutions(side, which='sel'):
    """Cached B0 solutions of every CV fold: dict f'{seed}_{fold}' -> x. (base/b0_{side}_folds_{which}.npz)"""
    return dict(np.load(os.path.join(HERE, 'base', f'b0_{side}_folds_{which}.npz')))

def b0_cv(side, which='sel'):
    """Cached B0 CV result {seed: {pose: MS}} (base/b0_{side}_{which}.json)."""
    return load_cv(os.path.join(HERE, 'base', f'b0_{side}_{which}.json'))


# ----------------------------------------------------------------------------------------------- S1 learning-curve splits
def s1_split(A, rep, n_test=8):
    """(pool_groups in random order, test_groups). B0 uses pool[:n]."""
    perm = np.random.default_rng(3000 + rep).permutation(len(A.groups)); g = [A.groups[i] for i in perm]
    return g[:-n_test], g[-n_test:]


def run_s1(A, fit_fn, select_fn=None, ns=(15, 20, 25), reps=range(12), verbose=True):
    """S1 learning curve. fit_fn(train_rows) -> x. select_fn(pool_groups, n, rep) -> list of n groups from the pool
    (default: pool[:n], i.e. random). Returns {rep: {n: {pose: MS}}} on the 8 test poses of each repetition."""
    out = {}
    for rep in reps:
        pool, test = s1_split(A, rep); rt = rows_of(A, test); out[int(rep)] = {}
        for n in ns:
            sel = pool[:n] if select_fn is None else list(select_fn(list(pool), n, rep))
            assert len(sel) == n and set(sel) <= set(pool)
            x = fit_fn(rows_of(A, sel)); out[int(rep)][int(n)] = pose_ms(rt, err(A, rt, x))
        if verbose: print(f'  s1 {A.side} rep {rep}: ' + ' '.join(f'n{n}={math.sqrt(np.mean(list(v.values()))):.3f}' for n, v in out[int(rep)].items()), flush=True)
    return out

def save_s1(path, res):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump({str(r): {str(n): v for n, v in d.items()} for r, d in res.items()}, open(path, 'w'), indent=1)

def load_s1(path):
    return {int(r): {int(n): v for n, v in d.items()} for r, d in json.load(open(path)).items()}

def b0_s1(side):
    """Cached B0 S1 result (random pool[:n]) {rep: {n: {pose: MS}}} (base/b0_{side}_s1.json)."""
    return load_s1(os.path.join(HERE, 'base', f'b0_{side}_s1.json'))

def compare_s1(base, cand, n=20, n_cand=None):
    """Paired over repetitions at n poses (candidate may use n_cand != n). Positive diff = candidate better."""
    reps = sorted(set(base) & set(cand)); nc = n if n_cand is None else n_cand
    b = np.array([np.mean(list(base[r][n].values())) for r in reps]); c = np.array([np.mean(list(cand[r][nc].values())) for r in reps]); d = b - c
    rb, rc = math.sqrt(b.mean()), math.sqrt(c.mean()); se = d.std(ddof=1)/math.sqrt(len(reps))
    return dict(n=n, n_cand=nc, reps=len(reps), rms_base=rb, rms_cand=rc, rel_change_pct=100*(rc/rb - 1), mse_diff=float(d.mean()), se=float(se), t=float(d.mean()/se), reps_better=int((d > 0).sum()))


# ----------------------------------------------------------------------------------------------- per-pose rigid structure
def exposures(rows):
    """dict (camera_session, pose) -> row indices: one camera exposure (both boards)."""
    ex = {}
    for i, r in enumerate(rows): ex.setdefault((r['camera_session'], r['case_group']), []).append(i)
    return ex

def cams(A, rows, x):
    return M.predict(A.g, rows, A.unpack(x), None)[0]

def rigid_jac(A, rows, x, idx, cam0=None):
    """Jx (m, 6): d(pixel residuals of rows[idx]) / d(xi), camera pose perturbed as cam @ pose(xi), xi = [rotvec(3), trans(3)] in the camera frame."""
    pa = A.unpack(x); rr = [rows[i] for i in idx]; c0 = cams(A, [rr[0]], x)[0] if cam0 is None else cam0
    def res(v):
        c = c0 @ pose(v)
        return np.concatenate([(_project(np.linalg.inv(c) @ M.board_pose(r, pa), r['_data'][0], *M.intrinsics(r, pa)) - r['_data'][1]).ravel() for r in rr])
    return np.stack([(res(1e-6*np.eye(6)[j]) - res(-1e-6*np.eye(6)[j]))/2e-6 for j in range(6)], axis=1)

def param_jac(A, rows, x, h=None):
    """List (per row) of (2*n_corners, n_params) Jacobians of pixel residuals w.r.t. x (central differences, physical units)."""
    return A.jac(x, rows, None, h)

def campose_jac(A, rows, x):
    """(len(rows), 6, n): d(se3 log of camera-pose change, camera frame, [rot, trans]) / dx at the commands of `rows`."""
    C0 = cams(A, rows, x); hs = np.maximum(1e-7, 1e-4*A.ps); J = np.zeros((len(rows), 6, A.n))
    for j in range(A.n):
        e = np.zeros(A.n); e[j] = hs[j]; Cp = cams(A, rows, x + e); Cm = cams(A, rows, x - e)
        for i in range(len(rows)): J[i, :, j] = (se3_log(np.linalg.inv(C0[i]) @ Cp[i]) - se3_log(np.linalg.inv(C0[i]) @ Cm[i]))/(2*hs[j])
    return J

def joint_jac(A, rows, x, h=1e-6):
    """(len(rows), 6, 6): d(camera-pose change, camera frame [rot, trans]) / d(joint angle offsets) at each row's command."""
    pa = A.unpack(x); C0 = M.predict(A.g, rows, pa, None)[0]; J = np.zeros((len(rows), 6, 6))
    for j in range(6):
        d = np.zeros((len(rows), 6)); d[:, j] = h
        Cp = M.predict(A.g, rows, pa, d)[0]; Cm = M.predict(A.g, rows, pa, -d)[0]
        for i in range(len(rows)): J[i, :, j] = (se3_log(np.linalg.inv(C0[i]) @ Cp[i]) - se3_log(np.linalg.inv(C0[i]) @ Cm[i]))/(2*h)
    return J

def pose_xi(A, rows, x):
    """Per pose (both sessions pooled): least-squares rigid camera-pose correction xi (6,), its pixel Jacobian, residual before/after.
    Returns dict pose -> dict(xi, Jx, e, e_after, idx, q)."""
    e = err(A, rows, x); out = {}; by = {}
    for (ses, g), idx in exposures(rows).items(): by.setdefault(g, []).append(idx)
    for g, idxs in by.items():
        Jx = np.vstack([rigid_jac(A, rows, x, idx) for idx in idxs]); ev = np.concatenate([e[i].ravel() for idx in idxs for i in idx])
        xi = np.linalg.lstsq(Jx, -ev, rcond=None)[0]
        out[g] = dict(xi=xi, Jx=Jx, e=ev, e_after=ev + Jx @ xi, idx=[i for idx in idxs for i in idx], q=np.asarray(rows[idxs[0][0]]['requested_q_rad'], float))
    return out


# ----------------------------------------------------------------------------------------------- S2 score
def s2_score(e, Jx, S, sigma):
    """(L, z) for one test pose: C = sigma^2 I + Jx S Jx^T; L = (logdet C + e^T C^-1 e)/m; z = e^T C^-1 e / m. Woodbury, S may be singular."""
    m = len(e); w, V = np.linalg.eigh((S + S.T)/2); keep = w > 1e-18; Lh = V[:, keep]*np.sqrt(w[keep]); U = Jx @ Lh
    K = np.eye(U.shape[1]) + U.T @ U/sigma**2; q = (e @ e - (e @ U) @ np.linalg.solve(K, U.T @ e)/sigma**2)/sigma**2
    return float((2*m*math.log(sigma) + np.linalg.slogdet(K)[1] + q)/m), float(q/m)
