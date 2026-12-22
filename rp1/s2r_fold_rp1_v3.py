"""Table IV RP1 row on the v3 fingertip calibration (same rule 1 as s2r_fold_rp1.py): artifact from rp1_ft3_more.py bounds16 (job 16 + tag mount).
Layout: his 128 + tag mount ee:left 6 + ee:right 6 = 140. nu = boardB (6) + e4 (6) + tag mounts (12): calibration-only auxiliaries, marginalised. theta = base + zero (22)."""
import os, sys, json, math, numpy as np; sys.path.insert(0, os.environ.get('ROBORAS_RP1_EXP_DIR', '.'))
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.manifold_core import s2r_orthogonal_equivalent_projection
H = os.environ.get('ROBORAS_RP1_OUT_DIR', '.')
d = np.load(H + '/s2r_artifact_rp1.npz'); G = d['G_fl']; V = d['V_god']; ia = d['idx_act']; x = d['x_hat'][ia]
assert len(ia) == 140 and (ia == np.arange(140)).all() and list(d['zero_sl']) == [24, 40]
nu = list(range(104, 110)) + list(range(122, 128)) + list(range(128, 140)); keep = [i for i in range(140) if i not in nu]
print('max |G| on nu / tag columns:', float(np.abs(G[:, :, nu]).max()), float(np.abs(G[:, :, 128:]).max()))
def run(Gm, xm, Vm, eff):
    pr = s2r_orthogonal_equivalent_projection(list(Gm), [g[:, eff] for g in Gm], xm, Vm, Sigma_b_list=None, reg_eps=0.0)
    et = [g @ xm - g[:, eff] @ xm[eff] for g in Gm]; ef = [g @ xm - g[:, eff] @ pr['theta_eff_hat'] for g in Gm]
    r = lambda E, s: math.sqrt(np.mean([np.sum(e[s]**2) for e in E]))*1e3
    return dict(q_sim=len(eff), variance_explained_ratio=pr['variance_explained_ratio'], trunc_pos_mm=r(et, slice(3, 6)), trunc_rot_mrad=r(et, slice(0, 3)), fold_pos_mm=r(ef, slice(3, 6)), fold_rot_mrad=r(ef, slice(0, 3)))
eff = list(range(0, 6)) + list(range(24, 40)); km = {i: k for k, i in enumerate(keep)}
out = dict(p_full=140, p_after_nu=len(keep), n_queries=len(G), nu=['boardB (6)', 'e4 (6)', 'tag mount L/R (12)'],
           rule1_nu_marginalised=run(G[:, :, keep], x[keep], V[np.ix_(keep, keep)], [km[i] for i in eff]))
print(json.dumps(out, indent=1)); json.dump(out, open(H + '/s2r_fold_rp1_v3.json', 'w'), indent=1)
