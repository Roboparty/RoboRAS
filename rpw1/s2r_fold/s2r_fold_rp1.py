"""RP1 row by the same rule (口径 1), using the colleague's artifact as is (G_fl = flange queries, V_god, x_hat).
Layout recovered from exp_rp1_static_v2.py: base 6 | mount x3 roles 18 | zero 16 | link 48 | backlash 16 | boardB 6 | intr x3 12 | e4 6 = 128.
nu = boardB (6) + e4 board deformation (6); no capture rounds in this synthetic set. theta = base + zero (22), as in his row."""
import sys, json, math, numpy as np; sys.path.insert(0, '/tmp/s2rfold')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from core.manifold_core import s2r_orthogonal_equivalent_projection
d = np.load('/tmp/s2rfold/rp1/s2r_artifact_rp1.npz'); G = d['G_fl']; V = d['V_god']; x = d['x_hat'][d['idx_act']]; ia = d['idx_act']
assert list(d['zero_sl']) == [24, 40] and list(d['base_sl']) == [0, 6] and len(ia) == 128 and (ia == np.arange(128)).all()
L = dict(base=(0, 6), mount=(6, 24), zero=(24, 40), link=(40, 88), backlash=(88, 104), boardB=(104, 110), intr=(110, 122), e4=(122, 128))
nu = list(range(104, 110)) + list(range(122, 128)); keep = [i for i in range(128) if i not in nu]
print('max |G| on nu columns:', float(np.abs(G[:, :, nu]).max()), ' on mount columns:', float(np.abs(G[:, :, 6:24]).max()))
def run(Gm, xm, Vm, eff):
    pr = s2r_orthogonal_equivalent_projection(list(Gm), [g[:, eff] for g in Gm], xm, Vm, Sigma_b_list=None, reg_eps=0.0)
    et = [g @ xm - g[:, eff] @ xm[eff] for g in Gm]; ef = [g @ xm - g[:, eff] @ pr['theta_eff_hat'] for g in Gm]
    r = lambda E, s: math.sqrt(np.mean([np.sum(e[s]**2) for e in E]))*1e3
    return dict(q_sim=len(eff), variance_explained_ratio=pr['variance_explained_ratio'], orthogonality_fro_err=pr['orthogonality_fro_err'], pythagorean_trace_err=pr['pythagorean_trace_err'],
                trunc_pos_mm=r(et, slice(3, 6)), trunc_rot_mrad=r(et, slice(0, 3)), fold_pos_mm=r(ef, slice(3, 6)), fold_rot_mrad=r(ef, slice(0, 3)))
eff_full = list(range(0, 6)) + list(range(24, 40))
lit = run(G, x, V, eff_full)
km = {i: k for k, i in enumerate(keep)}; eff_k = [km[i] for i in eff_full]
nuv = run(G[:, :, keep], x[keep], V[np.ix_(keep, keep)], eff_k)
out = dict(p_full=128, p_after_nu=len(keep), n_queries=len(G), nu=['boardB (6)', 'e4 board deformation (6)'], rule1_nu_marginalised=nuv, literal_no_nu=lit)
print(json.dumps(out, indent=1)); json.dump(out, open('/tmp/s2rfold/rp1/s2r_fold_rp1.json', 'w'), indent=1)
