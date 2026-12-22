"""Shared infrastructure for the secondary metric S2 (calibration of the predictive uncertainty of the wrist-camera pose).
Protocol: PROTOCOL_zh.md sec. 5 + 更正 1. Only touches the 11-25 training set.

A method is a function   method_fn(ctx) -> {test_pose: S (6x6)}
  S = predictive covariance of that pose's shared rigid camera-pose error xi = [rotvec (rad) x3, translation (m) x3],
  camera perturbed as cam @ pose(xi) (camera frame), i.e. parameter-estimation fluctuation + model discrepancy.
ctx (built by fold_ctx from ONE cross-validation fold; point estimate = cached B0 fold solution):
  ctx['A'], ctx['x'] (B0 fold solution, 73), ctx['sig'] (common corner sigma per board [A, B], px per coordinate),
  ctx['train'][g] : full block of a training pose (see `blocks`), INCLUDING residuals e and the rigid fit xi
  ctx['test'][g]  : the same block for a held-out pose WITHOUT e / xi (commands, Jacobians and visibility only)
Scoring is done here (score_pose), identically for every method; the corner noise sigma is common to all methods.

    import nh, s2lib
    A = nh.load_arm('left')
    res = s2lib.run_s2(A, s2lib.method_u0)                       # baseline U0, selection seeds
    print(s2lib.compare_s2(s2lib.load_s2('base/u0_left_sel.json'), res))
"""
import os, json, math
import numpy as np
try:
    from . import nh
    from .nh import M
except ImportError:
    import nh
    from nh import M

CHI2_6_90 = 10.644640675668422


# ----------------------------------------------------------------------------------------------- per-pose blocks
def blocks(A, x, groups=None):
    """dict pose -> block, all quantities evaluated at parameters x, both sessions and both boards of the pose stacked:
      q (6,) command; m; e (m,) pixel residuals pred-obs; Jx (m,6) d e/d xi (shared rigid camera-pose perturbation, per-exposure camera);
      J (m,73) d e/d params; G (m,6) d e/d joint-angle offsets; bid (m,) board 0=A 1=B; su (m,) B0 corner sigma; ex (m,) exposure index;
      nex; Jc (6,73) d camera pose/d params and Jqc (6,6) d camera pose/d joint offsets (camera frame, first exposure; command only)."""
    groups = list(A.groups if groups is None else groups); rows = nh.rows_of(A, groups); pa = A.unpack(x)
    e = nh.err(A, rows, x); Jp = nh.param_jac(A, rows, x); h = 1e-6; Gc = []
    for j in range(6):
        d = np.zeros((len(rows), 6)); d[:, j] = h
        a = M.errors(A.g, rows, pa, d); b = M.errors(A.g, rows, pa, -d); Gc.append([(u - v).ravel()/(2*h) for u, v in zip(a, b)])
    C0 = nh.cams(A, rows, x); out = {}; rep = {}
    for (ses, g), idx in sorted(nh.exposures(rows).items(), key=lambda kv: (kv[0][1], kv[0][0])):
        Jx = nh.rigid_jac(A, rows, x, idx, cam0=C0[idx[0]])
        b = out.setdefault(g, dict(e=[], Jx=[], J=[], G=[], bid=[], su=[], ex=[], nex=0, q=np.asarray(rows[idx[0]]['requested_q_rad'], float)))
        rep.setdefault(g, idx[0]); k = 0
        for i in idx:
            n = e[i].size; b['e'].append(e[i].ravel()); b['J'].append(Jp[i]); b['G'].append(np.stack([Gc[j][i] for j in range(6)], axis=1))
            b['bid'].append(np.full(n, 0 if rows[i]['board'] == 'A' else 1)); b['su'].append(np.full(n, A.noise(rows[i]))); b['ex'].append(np.full(n, b['nex'])); k += n
        b['Jx'].append(Jx); b['nex'] += 1; assert Jx.shape[0] == k
    gs = list(out); rr = [rows[rep[g]] for g in gs]; Jc = nh.campose_jac(A, rr, x); Jqc = nh.joint_jac(A, rr, x)
    for i, g in enumerate(gs):
        b = out[g]
        for k in ('e', 'bid', 'su', 'ex'): b[k] = np.concatenate(b[k])
        for k in ('Jx', 'J', 'G'): b[k] = np.vstack(b[k])
        b['m'] = len(b['e']); b['Jc'] = Jc[i]; b['Jqc'] = Jqc[i]
    return out

def common_sigma(blks, iters=3):
    """Corner sigma per board [A, B] (px per coordinate): residual after the per-pose shared rigid fit, dof-corrected (6 per pose)."""
    sig = np.ones(2)
    for _ in range(iters):
        rss = np.zeros(2); dof = np.zeros(2)
        for b in blks.values():
            w = 1/sig[b['bid']]; xi = np.linalg.lstsq(b['Jx']*w[:, None], -b['e']*w, rcond=None)[0]; r = b['e'] + b['Jx'] @ xi
            for k in (0, 1):
                mk = b['bid'] == k
                if mk.any(): rss[k] += r[mk] @ r[mk]; dof[k] += mk.sum() - 6*mk.sum()/len(r)
        sig = np.where(dof > 0, np.sqrt(rss / np.maximum(dof, 1.0)), 1.0)
    return sig

def add_rigid(b, sig, with_xi=True):
    """Adds the whitened rigid summaries: N (6,6) image-noise covariance of the shared rigid fit, Jr (6,73) = N Jx^T W J (parameter error as seen
    by the rigid fit), Jq (6,6) = N Jx^T W G (joint offsets as seen by the rigid fit), and (training poses only) xi (6,) = -N Jx^T W e, rss."""
    w = 1/sig[b['bid']]; Jw = b['Jx']*w[:, None]; N = np.linalg.inv(Jw.T @ Jw); P = N @ Jw.T
    b['N'] = N; b['Jr'] = P @ (b['J']*w[:, None]); b['Jq'] = P @ (b['G']*w[:, None])
    if with_xi and 'e' in b:
        ew = b['e']*w; b['xi'] = -P @ ew; b['rss_w'] = float(ew @ ew - (Jw.T @ ew) @ N @ (Jw.T @ ew))
    return b


# ----------------------------------------------------------------------------------------------- scoring (identical for all methods)
def score_pose(b, S, sig):
    """Protocol score for one held-out pose. C = diag(sig_board^2) + Jx S Jx^T.
    L = (logdet C + e^T C^-1 e)/m (lower better); 6-dim part: T6 = xi^T (S+N)^-1 xi, L6 = logdet(S+N) + T6, z6 = T6/6."""
    S = np.asarray(S, float); S = (S + S.T)/2; w, V = np.linalg.eigh(S); S = (V*np.maximum(w, 0)) @ V.T
    ws = 1/sig[b['bid']]; ew = b['e']*ws; Jw = b['Jx']*ws[:, None]; m = b['m']
    L1, z = nh.s2_score(ew, Jw, S, 1.0); L = L1 + float(2*np.log(sig[b['bid']]).sum())/m
    N = np.linalg.inv(Jw.T @ Jw); xi = -N @ (Jw.T @ ew); SN = S + N; T6 = float(xi @ np.linalg.solve(SN, xi))
    return dict(L=float(L), z=float(z), L6=float(np.linalg.slogdet(SN)[1] + T6), T6=T6, z6=T6/6, m=int(m), cover90=bool(T6 <= CHI2_6_90),
                rot_sd_mrad=float(1e3*math.sqrt(max(np.trace(S[:3, :3]), 0))), pos_sd_mm=float(1e3*math.sqrt(max(np.trace(S[3:, 3:]), 0))))


# ----------------------------------------------------------------------------------------------- fold context + runner
_CTX = {}
def fold_ctx(A, x, train_groups, test_groups, key=None):
    """(ctx for the method, full test blocks for the scorer). Test blocks handed to the method carry no residuals."""
    if key is not None and key in _CTX: return _CTX[key]
    blks = blocks(A, x); tr = {g: blks[g] for g in train_groups}; sig = common_sigma(tr)
    for g in tr: add_rigid(tr[g], sig)
    full = {g: blks[g] for g in test_groups}; te = {}
    for g in test_groups:
        t = {k: v for k, v in full[g].items() if k != 'e'}; te[g] = add_rigid(t, sig, with_xi=False)
    out = (dict(A=A, x=np.asarray(x, float), sig=sig, train=tr, test=te), full)
    if key is not None: _CTX[key] = out
    return out

def run_s2(A, method_fn, seeds=nh.SEL_SEEDS, which='sel', verbose=True, cache=True):
    """method_fn(ctx) -> {test_pose: S}. Returns {seed: {pose: score dict}} (every training pose held out once per seed)."""
    sols = nh.b0_fold_solutions(A.side, which); out = {}
    for seed in seeds:
        res = {}
        for f, (tr, te) in enumerate(nh.cv_folds(A, seed)):
            ctx, full = fold_ctx(A, sols[f'{seed}_{f}'], tr, te, key=(A.side, which, seed, f) if cache else None)
            S = method_fn(ctx)
            for g in te: res[g] = score_pose(full[g], S[g], ctx['sig'])
        out[int(seed)] = res
        if verbose:
            print(f'  s2 {A.side} seed {seed}: L {np.mean([v["L"] for v in res.values()]):.4f}  L6 {np.mean([v["L6"] for v in res.values()]):.3f}'
                  f'  z6 {np.mean([v["z6"] for v in res.values()]):.3f}  cover90 {np.mean([v["cover90"] for v in res.values()]):.3f}', flush=True)
    return out

def save_s2(path, res):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); json.dump({str(k): v for k, v in res.items()}, open(path, 'w'), indent=1)

def load_s2(path):
    return {int(k): v for k, v in json.load(open(path)).items()}

def summary(res):
    v = [p for s in res.values() for p in s.values()]
    return dict(L=float(np.mean([p['L'] for p in v])), L6=float(np.mean([p['L6'] for p in v])), z6=float(np.mean([p['z6'] for p in v])),
                z6_median=float(np.median([p['z6'] for p in v])), cover90=float(np.mean([p['cover90'] for p in v])),
                rot_sd_mrad=float(np.sqrt(np.mean([p['rot_sd_mrad']**2 for p in v]))), pos_sd_mm=float(np.sqrt(np.mean([p['pos_sd_mm']**2 for p in v]))))

def compare_s2(base, cand, key='L'):
    """Paired comparison (positive dL = candidate better, i.e. lower score). t_seed over seeds, t_pose over poses (seed-averaged)."""
    seeds = sorted(set(base) & set(cand)); poses = sorted(base[seeds[0]])
    B = np.array([[base[s][p][key] for p in poses] for s in seeds]); C = np.array([[cand[s][p][key] for p in poses] for s in seeds])
    ds = (B - C).mean(1); dp = (B - C).mean(0); sb, sc = summary({s: base[s] for s in seeds}), summary({s: cand[s] for s in seeds})
    return dict(key=key, seeds=seeds, n_poses=len(poses), base=float(B.mean()), cand=float(C.mean()), diff=float(ds.mean()),
                t_seed=float(ds.mean()/(ds.std(ddof=1)/math.sqrt(len(seeds)))) if len(seeds) > 1 else None,
                t_pose=float(dp.mean()/(dp.std(ddof=1)/math.sqrt(len(poses)))), poses_better=int((dp > 0).sum()),
                z6_base=sb['z6'], z6_cand=sc['z6'], cover90_base=sb['cover90'], cover90_cand=sc['cover90'],
                L6_base=sb['L6'], L6_cand=sc['L6'])


# ----------------------------------------------------------------------------------------------- baseline U0 (frozen recipe, per fold)
def u0_fit(A, blks):
    """Two-level-noise sandwich of r2s_find/cov_unified.py on the given training blocks.
    Returns dict(Sb (6,6) constant per-pose bias covariance in the camera frame, spx [A,B] per-exposure corner sigma, VU (73,73) sandwich, Ai Laplace)."""
    T = []
    for g, b in blks.items():
        for k in range(b['nex']):
            mk = b['ex'] == k; T.append(dict(group=g, e=b['e'][mk], Jx=b['Jx'][mk], board=b['bid'][mk]))
    rss = np.zeros(2); dof = np.zeros(2)
    for t in T:
        xi = np.linalg.lstsq(t['Jx'], -t['e'], rcond=None)[0]; r = t['e'] + t['Jx'] @ xi; t['xi'] = xi
        for k in (0, 1):
            mk = t['board'] == k
            if mk.any(): rss[k] += r[mk] @ r[mk]; dof[k] += mk.sum() - 6*mk.sum()/len(r)
    spx = np.where(dof > 0, np.sqrt(rss / np.maximum(dof, 1.0)), 1.0); XI, MI = {}, {}
    for t in T:
        s2 = spx[t['board']]**2; JtJi = np.linalg.inv(t['Jx'].T @ t['Jx'])
        XI.setdefault(t['group'], []).append(t['xi']); MI.setdefault(t['group'], []).append(JtJi @ (t['Jx'].T*s2) @ t['Jx'] @ JtJi)
    G = np.asarray([np.mean(v, 0) for v in XI.values()]); corr = np.mean([np.sum(v, 0)/len(v)**2 for v in MI.values()], 0)
    w, V = np.linalg.eigh(np.cov(G.T) - corr); Sb = (V*np.maximum(w, 1e-12)) @ V.T
    Am = np.diag(1/A.ps**2).copy(); Bm = np.zeros_like(Am)
    for b in blks.values():
        JW = b['J']/(b['su']**2)[:, None]; s2 = spx[b['bid']]**2; K = JW.T @ b['Jx']
        Am += b['J'].T @ JW; Bm += (JW.T*s2) @ JW + K @ Sb @ K.T
    Ai = np.linalg.inv(Am); VU = Ai @ Bm @ Ai
    return dict(Sb=Sb, spx=spx, VU=(VU + VU.T)/2, Ai=Ai, xi_groups=dict(zip(XI.keys(), G)))

def method_u0(ctx):
    """U0: S = Jr V_U Jr^T + Sigma_b."""
    f = u0_fit(ctx['A'], ctx['train']); return {g: t['Jr'] @ f['VU'] @ t['Jr'].T + f['Sb'] for g, t in ctx['test'].items()}

def method_u0_jc(ctx):
    """Cross-check: U0 with the camera-pose Jacobian (ignores board-pose / intrinsics parameter uncertainty)."""
    f = u0_fit(ctx['A'], ctx['train']); return {g: t['Jc'] @ f['VU'] @ t['Jc'].T + f['Sb'] for g, t in ctx['test'].items()}

def method_laplace(ctx):
    """Reference: plain Laplace posterior, no model-discrepancy term."""
    f = u0_fit(ctx['A'], ctx['train']); return {g: t['Jr'] @ f['Ai'] @ t['Jr'].T for g, t in ctx['test'].items()}

def b0_u0(side, which='sel'):
    """Cached U0 S2 result (base/u0_{side}_{which}.json)."""
    return load_s2(os.path.join(nh.HERE, 'base', f'u0_{side}_{which}.json'))
