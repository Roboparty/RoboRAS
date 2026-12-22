"""Same as s2r_fold_rpw.py but with the paper's split (method section, eq. s2r_K-s2r_eff): nu (board-B placements, per-round mount deviations
from their per-camera mean) marginalised with a linear operator S; the per-camera mean round correction is folded into that camera's mount (theta)."""
import os, sys, json, math, numpy as np
from pathlib import Path
_RPW = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_RPW))
sys.path.insert(0, str(_RPW.parent))
_OUT = os.environ.get('ROBORAS_RPW1_OUT_DIR', './rpw1_out')
from model_p import *
from core.manifold_core import s2r_orthogonal_equivalent_projection
fj = json.load(open(os.path.join(_OUT, 'fit_ours_p.json'))); cz = np.load(os.path.join(_OUT, 'cov_ours_p.npz')); x = cz['x']
m = ModelP(fj['blocks']); L = m.L; G = np.load(os.path.join(_OUT, 's2r/G_val.npy'))
fin = np.isfinite(m.sd); P0 = np.diag(np.where(fin, 1/np.where(fin, m.sd, 1)**2, 0.)); V = cz['V'] + cz['Ai'] @ P0 @ cz['Ai']
keep = [i for k, sl in L.items() if not k.startswith(('board', 'session')) for i in range(sl.start, sl.stop)]
S = np.zeros((len(keep), m.n)); S[np.arange(len(keep)), keep] = 1
for c, runs in SESS.items():
    ms = L['mount:' + c]; rows = [keep.index(i) for i in range(ms.start, ms.stop)]
    for r in runs:
        ss = L[f'session:{c}:{r}']
        for a, j in zip(rows, range(ss.start, ss.stop)): S[a, j] += 1/len(runs)
xs = S @ x; Vs = S @ V @ S.T; Gs = G[:, :, keep]
names = [k for k, sl in L.items() if not k.startswith(('board', 'session')) for _ in range(sl.start, sl.stop)]
EFF = [i for i, k in enumerate(names) if k.split(':')[0] in ('cbase', 'zero', 'mount')]
Sb = np.mean([cz['Sb_' + c] for c in CAMS], 0)
pr = s2r_orthogonal_equivalent_projection(list(Gs), [g[:, EFF] for g in Gs], xs, Vs, Sigma_b_list=Sb, reg_eps=0.0)
et = [g @ xs - g[:, EFF] @ xs[EFF] for g in Gs]; ef = [g @ xs - g[:, EFF] @ pr['theta_eff_hat'] for g in Gs]
r = lambda E, s: math.sqrt(np.mean([np.sum(e[s]**2) for e in E]))*1e3
out = dict(p_full_model=m.n, p_after_nu=len(keep), q_sim=len(EFF), n_queries=len(Gs), orthogonality_fro_err=pr['orthogonality_fro_err'], pythagorean_trace_err=pr['pythagorean_trace_err'],
           variance_explained_ratio=pr['variance_explained_ratio'], trunc_pos_mm=r(et, slice(3, 6)), trunc_rot_mrad=r(et, slice(0, 3)), fold_pos_mm=r(ef, slice(3, 6)), fold_rot_mrad=r(ef, slice(0, 3)))
va = views('val')
for c in CAMS:
    I = [i for i, v in enumerate(va) if v['cam'] == c]
    out.setdefault('per_camera', {})[c] = dict(n=len(I), trunc=[r([et[i] for i in I], slice(3, 6)), r([et[i] for i in I], slice(0, 3))], fold=[r([ef[i] for i in I], slice(3, 6)), r([ef[i] for i in I], slice(0, 3))])
fam = {}
for i, k in enumerate(names): fam.setdefault(k.split(':')[0], []).append(i)
out['trunc_contrib_by_block'] = {f: [1e3*math.sqrt(np.mean([np.sum((g[:, I] @ xs[I])[3:]**2) for g in Gs])), 1e3*math.sqrt(np.mean([np.sum((g[:, I] @ xs[I])[:3]**2) for g in Gs]))] for f, I in fam.items() if f not in ('cbase', 'zero', 'mount')}
print(json.dumps(out, indent=1))
os.makedirs(os.path.join(_OUT, 's2r'), exist_ok=True)
json.dump(out, open(os.path.join(_OUT, 's2r/s2r_fold_rpw1_213_nu_marginalised_chainbase.json'), 'w'), indent=1)
