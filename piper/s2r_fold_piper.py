"""S2R fold rows for Piper (11-27 data, unified M5G, 73 params), rule = RPW1 "口径 1":
workspace queries = held-out poses; G_i = Jr (parameter Jacobian projected by the per-pose rigid camera fit, 6 x p, rot first); W = I, equal weights;
V = A^-1 (B + Sigma0^-1) A^-1; nu = board-B segment poses (12) + per-round mount deviations from their mean (the mean is folded into the mount, theta);
theta = mount 6 + base 6 + zero 4 = 16. Same K / capture / truncation / folding definitions as manifold_core.s2r_orthogonal_equivalent_projection."""
import os, sys, json, math, copy, numpy as np
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / 'core'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import nh, s2lib
from core.manifold_core import s2r_orthogonal_equivalent_projection
_OUT = os.environ.get('ROBORAS_PIPER_OUT_DIR', './piper_out')
side = sys.argv[1]; A = nh.load_arm(side); x = nh.fit_b0(A, A.train)
tr = s2lib.blocks(A, x); sig = s2lib.common_sigma(tr)
for b in tr.values(): s2lib.add_rigid(b, sig)
f = s2lib.u0_fit(A, tr)
H = copy.copy(A); H.train = A.hold; H.groups = sorted({r['case_group'] for r in A.hold})
te = s2lib.blocks(H, x); G = []
for g, b in sorted(te.items()):
    s2lib.add_rigid(b, sig, with_xi=False); G.append(b['Jr'])
G = np.array(G); P0 = np.diag(1/A.ps**2); V = f['VU'] + f['Ai'] @ P0 @ f['Ai']
blk = A.blocks; names = A.names
nu = [i for k, sl in blk.items() if k.startswith(('board:', 'session:')) for i in range(sl.start, sl.stop)]
keep = [i for i in range(A.n) if i not in nu]
S = np.zeros((len(keep), A.n)); S[np.arange(len(keep)), keep] = 1
ms = blk['mount']; sess = [k for k in blk if k.startswith('session:')]
for k in sess:
    for a, j in zip(range(ms.start, ms.stop), range(blk[k].start, blk[k].stop)): S[keep.index(a), j] += 1/len(sess)
xs = S @ x; Vs = S @ V @ S.T; Gs = G[:, :, keep]
kn = [names[i] for i in keep]; EFF = [i for i, n in enumerate(kn) if n.split('[')[0] in ('mount', 'base', 'zero')]
pr = s2r_orthogonal_equivalent_projection(list(Gs), [g[:, EFF] for g in Gs], xs, Vs, Sigma_b_list=f['Sb'], reg_eps=0.0)
et = [g @ xs - g[:, EFF] @ xs[EFF] for g in Gs]; ef = [g @ xs - g[:, EFF] @ pr['theta_eff_hat'] for g in Gs]
r = lambda E, s: math.sqrt(np.mean([np.sum(e[s]**2) for e in E]))*1e3
fam = {}
for i, n in enumerate(kn): fam.setdefault(n.split('[')[0], []).append(i)
out = dict(side=side, data='2026-11-27 recalibration, unified M5G', p_full=A.n, p_after_nu=len(keep), q_sim=len(EFF), n_queries=len(Gs),
           nu_blocks={k: [sl.start, sl.stop] for k, sl in blk.items() if k.startswith(('board:', 'session:'))},
           orthogonality_fro_err=pr['orthogonality_fro_err'], pythagorean_trace_err=pr['pythagorean_trace_err'], variance_explained_ratio=pr['variance_explained_ratio'],
           trunc_pos_mm=r(et, slice(3, 6)), trunc_rot_mrad=r(et, slice(0, 3)), fold_pos_mm=r(ef, slice(3, 6)), fold_rot_mrad=r(ef, slice(0, 3)),
           trunc_contrib_by_block={k: [1e3*math.sqrt(np.mean([np.sum((g[:, I] @ xs[I])[3:]**2) for g in Gs])), 1e3*math.sqrt(np.mean([np.sum((g[:, I] @ xs[I])[:3]**2) for g in Gs]))] for k, I in fam.items() if k not in ('mount', 'base', 'zero')},
           hold_px_obs_check=None)
# literal (no nu marginalisation) for reference
prl = s2r_orthogonal_equivalent_projection(list(G), [g[:, [i for i, n in enumerate(names) if n.split('[')[0] in ('mount', 'base', 'zero')]] for g in G], x, V, Sigma_b_list=f['Sb'], reg_eps=0.0)
E0 = [i for i, n in enumerate(names) if n.split('[')[0] in ('mount', 'base', 'zero')]
out['literal_no_nu'] = dict(variance_explained_ratio=prl['variance_explained_ratio'], trunc=[r([g @ x - g[:, E0] @ x[E0] for g in G], slice(3, 6)), r([g @ x - g[:, E0] @ x[E0] for g in G], slice(0, 3))],
                            fold=[r([g @ x - g[:, E0] @ prl['theta_eff_hat'] for g in G], slice(3, 6)), r([g @ x - g[:, E0] @ prl['theta_eff_hat'] for g in G], slice(0, 3))])
print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}, indent=0))
os.makedirs(_OUT, exist_ok=True)
json.dump(out, open(os.path.join(_OUT, f's2r_fold_piper_{side}.json'), 'w'), indent=1)
