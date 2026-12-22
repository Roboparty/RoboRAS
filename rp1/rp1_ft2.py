"""RP1 static benchmark + head-camera fingertip tags, PROTOCOL_fingertip_zh.md 补充判据 v2 (visibility/occlusion filter, supplementary poses).
Imports the colleague's module read-only; none of his files is modified. Usage: rp1_ft2.py <a|c> <ours|conv> [all|nat]"""
import sys, os, json, math, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
SRC = os.environ.get('ROBORAS_RP1_EXP_DIR', '.'); sys.path.insert(0, SRC)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import exp_rp1_static_v2 as X
sys.path.insert(0, os.path.dirname(HERE))
from core.manifold_core import se3_exp, se3_log, so3_log, so3_exp
from core import ftvis
SEED = int(os.environ.get('FT_SEED', '0')); SUF = (f'_s{SEED}' if SEED else '') + ('_ts' if os.environ.get('FT_TAGSIG', '0') == '1' else '')
setting, method = sys.argv[1], sys.argv[2]; obsset = sys.argv[3] if len(sys.argv) > 3 else 'all'
ds = X.build_rp1_static_dataset_v2(seed=20261201); gt = ds['gt']; AJ = ds['active_joints']
rng = np.random.default_rng(20261204 + 1000*SEED)
delta = {s: np.r_[rng.normal(0, math.radians(3.0), 3), rng.normal(0, 0.005, 3)] for s in ('left', 'right')}
T_nom = {'left': ds['T_ee_l_nom'].copy(), 'right': ds['T_ee_r_nom'].copy()}
K_gt = {}
for r in ('head', 'left', 'right'):
    K = ds['K_nom'][r].copy(); di = gt['intr'][r]; K[0, 0] *= 1 + di[0]; K[1, 1] *= 1 + di[1]; K[0, 2] += di[2]; K[1, 2] += di[3]; K_gt[r] = K
pts_ee = X.make_fingertip_marker(0.026); W, H = 1280, 720
assert np.allclose(np.abs(pts_ee[:, :2]).max(), 0.013) and np.allclose(pts_ee[:, 2], 0)
def fk_frames(role, q, a):
    """true FK (same as the generator's eval_fk) returning every frame along the chain"""
    T = ds['T_w_base_nom'] @ se3_exp(gt['base']); out = [T.copy()]
    for j in ds['chains'][role]:
        O = j['O'].copy(); name = j['name']
        if j['type'] == 'revolute' and name in AJ:
            k = AJ.index(name); dl = gt['link'][3*k:3*k + 3]; O[:3, 3] = O[:3, 3] + np.array([dl[0], dl[1], 0.]); O[:3, :3] = so3_exp(np.array([dl[2], 0., 0.])) @ O[:3, :3]
        T = T @ O
        if j['type'] == 'revolute':
            qq = q.get(name, 0.)
            if name in AJ: k = AJ.index(name); qq = qq + gt['zero'][k] + gt['backlash'][k]*a.get(name, 0.)
            U = np.eye(4); U[:3, :3] = so3_exp(j['axis']*qq); T = T @ U
        out.append(T.copy())
    return out
def cam_true(role, q, a): return fk_frames(role, q, a)[-1] @ ds['mounts_nom'][role] @ se3_exp(gt['mount'][role])
def merged(frames):
    pts = [frames[0][:3, 3]]
    for T in frames[1:]:
        if np.linalg.norm(T[:3, 3] - pts[-1]) > .02: pts.append(T[:3, 3])
    return pts
GLO, GHI = np.array([-.04, -.04, -.09]), np.array([.04, .04, 0.])          # gripper box in the flange frame (tag at z = -0.10)
from scipy.spatial.transform import Rotation as _R
def _rot_to(n):
    n = np.array(n, float); z = np.array([0, 0, 1.]); v = np.cross(z, n); sn = np.linalg.norm(v); c = z @ n
    if sn < 1e-9: return np.eye(3) if c > 0 else np.diag([1., -1., -1.])
    return _R.from_rotvec(v/sn*math.atan2(sn, c)).as_matrix()
def _cands():
    """v3 candidate tag mounts on the gripper (PROTOCOL v2 补记 3): 4 side faces x stand-off {5 cm on the face, 8 cm on a small bracket} x z {-3, -6, -9 cm}
    x 5 orientations (face normal, and tilted +-35 deg about the flange z axis / about the in-face horizontal axis), plus the fingertip end face (z = -10 cm, 5 orientations)"""
    out = {}; z = np.array([0, 0, 1.])
    def tilts(n):
        t = np.cross(n, z); t = t/np.linalg.norm(t) if np.linalg.norm(t) > 1e-9 else np.array([1., 0, 0]); a = math.radians(35)
        return {'0': n, 'zp': _R.from_rotvec(z*a).apply(n), 'zm': _R.from_rotvec(-z*a).apply(n), 'tp': _R.from_rotvec(t*a).apply(n), 'tm': _R.from_rotvec(-t*a).apply(n)}
    for fn, n in (('+x', [1, 0, 0]), ('-x', [-1, 0, 0]), ('+y', [0, 1, 0]), ('-y', [0, -1, 0])):
        n = np.array(n, float)
        for off in (.05, .08):
            for zz in (-.03, -.06, -.09):
                for tn, nn in tilts(n).items(): out[f'{fn}_o{int(off*100)}_z{int(-zz*100)}_{tn}'] = (nn, list(n*off + np.array([0, 0, zz])))
    for tn, nn in tilts(np.array([0, 0, -1.])).items(): out[f'-z_end_{tn}'] = (nn, [0, 0, -.10])
    return out
FACES = _cands()
def tag_T(side, face, Tmount=None): T = np.eye(4); T[:3, :3] = _rot_to(FACES[face][0]); T[:3, 3] = FACES[face][1]; return T
def scene(q, a):
    fr = {s: fk_frames(s, q, a) for s in ('left', 'right')}
    segs = []
    for s in fr: P = merged(fr[s][3:]); segs += [(P[i], P[i + 1]) for i in range(len(P) - 1)]   # arm only (from the shoulder); torso excluded
    return fr, segs
def vis(q, a, side, Ttag_fl, Twc, fr, segs):
    Tfl = fr[side][-1]; ok, why, uv = ftvis.check(Tfl @ Ttag_fl, Twc, K_gt['head'], W, H, segs, Tfl, GLO, GHI, [(cam_true(s, q, a)[:3, 3], .03) for s in ('left', 'right')])
    if ok:   # the other arm's gripper box
        o = 'right' if side == 'left' else 'left'; P = ftvis.TAG @ (Tfl @ Ttag_fl)[:3, :3].T + (Tfl @ Ttag_fl)[:3, 3]
        for pt in P:
            e = pt + (Twc[:3, 3] - pt)/np.linalg.norm(Twc[:3, 3] - pt)*0.002
            if ftvis.seg_box(Twc[:3, 3], e, fr[o][-1], GLO, GHI): return False, 'occ_gripper', None
    return ok, why, uv
# face sign by nominal visibility on training poses
def head_cam(p):
    h = [o for o in p['obs'] if o['cam'] == 'head']
    return (h[0]['T_w_c_gt'] @ se3_exp(h[0]['b_true'])) if h else cam_true('head', p['q'], p['a']) @ se3_exp(np.zeros(6))
cnt = {s: {} for s in ('left', 'right')}
for sg in FACES:
    c = {'left': 0, 'right': 0}
    for p in ds['train']:
        fr, segs = scene(p['q'], p['a']); Twc = head_cam(p)
        for s in ('left', 'right'): c[s] += vis(p['q'], p['a'], s, tag_T(s, sg), Twc, fr, segs)[0]
    for s in c: cnt[s][sg] = c[s]
SIGN = {s: max(cnt[s], key=cnt[s].get) for s in cnt}         # face chosen per arm (mirror-symmetric arms)
for s in T_nom: T_nom[s] = tag_T(s, SIGN[s])
T_true = {s: T_nom[s] @ se3_exp(delta[s]) for s in T_nom}
ds['T_ee_l_nom'], ds['T_ee_r_nom'] = T_nom['left'], T_nom['right']
nrng = np.random.default_rng(20261205 + 1000*SEED); stats = {}
def add_tag_obs(p, split, kind, Twc_true, b_h, reasons, per_side):
    fr, segs = scene(p['q'], p['a']); n = 0
    for side in ('left', 'right'):
        bt = np.r_[nrng.normal(0, .002, 3), nrng.normal(0, .001, 3)]; Tt = T_true[side] @ se3_exp(bt)
        ok, why, uv = vis(p['q'], p['a'], side, Tt, Twc_true, fr, segs); reasons[why] = reasons.get(why, 0) + 1
        if ok:
            p['obs'].append(dict(cam='head', target='ee_' + side, xyz_local=pts_ee, uv=uv + nrng.normal(0, gt['sigma_px']['head'], uv.shape), b_true=b_h, T_w_c_gt=None, kind=kind))
            per_side[side] += 1; n += 1
    return n
for split in ('train', 'hold'):
    reasons = {}; per = {'left': 0, 'right': 0}
    for p in ds[split]:
        heads = [o for o in p['obs'] if o['cam'] == 'head']
        p['obs'] = [o for o in p['obs'] if not o['target'].startswith('ee_')]
        if heads: b_h = heads[0]['b_true']; Twc = heads[0]['T_w_c_gt'] @ se3_exp(b_h)
        else: b_h = np.r_[nrng.normal(0, gt['sigma_b_rot']['head'], 3), nrng.normal(0, gt['sigma_b_tr']['head'], 3)]; Twc = cam_true('head', p['q'], p['a']) @ se3_exp(b_h)
        add_tag_obs(p, split, 'natural', Twc, b_h, reasons, per)
    stats[split] = dict(poses=len(ds[split]), natural=dict(per), reasons=reasons)
# supplementary poses (head-tag only), sampled with the generator's own joint ranges
TARGET = {'train': 36, 'hold': 12}; MIN = {'train': 20, 'hold': 6}; srng = np.random.default_rng(20261214 + 1000*SEED); supp = {'train': [], 'hold': []}
def sample_q():
    q = {n: 0. for n in AJ}; a = {n: float(srng.choice([-1., 1.])) for n in AJ}
    q['waist_roll_joint'] = float(srng.uniform(-.10, .10)); q['waist_yaw_joint'] = float(srng.uniform(-.22, .22))
    for s in ('left', 'right'):
        for nm, lo, hi in (('shoulder_pitch', -.85, -.15), ('shoulder_roll', -.35, .35), ('shoulder_yaw', -.45, .45), ('elbow', -1.35, -.35), ('wrist_roll', -.65, .65), ('wrist_yaw', -.55, .55), ('wrist_pitch', -.55, .55)):
            q[f'{s}_{nm}_joint'] = float(srng.uniform(lo, hi))
    return q, a
def coll_ok(fr):
    """between-arm check only (the original generator applies no within-arm check; shoulder joint origins are too close for the capsule test)"""
    P = {s: merged(fr[s][3:]) for s in fr}; S = {s: [(P[s][i], P[s][i + 1]) for i in range(len(P[s]) - 1)] for s in P}
    for a_ in S['left'][-3:]:
        for b_ in S['right'][-3:]:
            if ftvis.seg_seg_dist(*a_, *b_) < .10: return False
    return np.linalg.norm(fr['left'][-1][:3, 3] - fr['right'][-1][:3, 3]) >= .15
for split in ('train', 'hold'):
    st = stats[split]; st['supplement'] = {'left': 0, 'right': 0}; tries = 0
    need = {s: max(0, TARGET[split] - st['natural'][s]) if st['natural'][s] < MIN[split] else 0 for s in ('left', 'right')}
    while any(v > 0 for v in need.values()) and tries < 20000:
        tries += 1; q, a = sample_q(); fr, _ = scene(q, a)
        if not coll_ok(fr): continue
        b_h = np.r_[srng.normal(0, gt['sigma_b_rot']['head'], 3), srng.normal(0, gt['sigma_b_tr']['head'], 3)]; Twc = cam_true('head', q, a) @ se3_exp(b_h)
        p = dict(pose_id=f'supp_{split}_{tries}', q=q, q_enc=q, a=a, obs=[], T_fl_l_gt=fr['left'][-1], T_fl_r_gt=fr['right'][-1])
        per = {'left': 0, 'right': 0}; add_tag_obs(p, split, 'supplement', Twc, b_h, {}, per)
        p['obs'] = [o for o in p['obs'] if need[o['target'][3:]] > 0]
        for o in p['obs']: need[o['target'][3:]] -= 1; st['supplement'][o['target'][3:]] += 1
        if p['obs']: supp[split].append(p)
    st['supp_tries'] = tries
if obsset == 'nat': supp = {'train': [], 'hold': []}
ds['train'] = ds['train'] + supp['train']
TAGSIG = os.environ.get('FT_TAGSIG', '0') == '1'
class Solver(X.RP1StaticSolverV2):
    def __init__(self, ds, est_ee):
        super().__init__(ds); self.est_ee = est_ee
        if TAGSIG: self.sigma_px['head_tag'] = self.sigma_px['head']
        if est_ee:
            for s in ('left', 'right'): self.L['ee:' + s] = slice(self.n, self.n + 6); self.n += 6
            self.prior_sigma = np.r_[self.prior_sigma, [0.1]*3 + [0.02]*3, [0.1]*3 + [0.02]*3]
    def residuals(self, x, poses, mask=None, use_e4=False, use_ee=True, use_encoder=False):
        out = self._res(x, poses, mask, use_e4, use_ee, use_encoder)
        return [('head_tag' if (TAGSIG and t.startswith('ee_')) else c, t, e) for c, t, e in out]
    def fit(self, blocks, manifold=True, robust='huber', use_e4=True, use_ee=True, use_encoder=False, prior_scale=1.0, x_init=None, x_center=None, x_fixed_base=None, max_iter=24, poses_override=None):
        if not TAGSIG: return super().fit(blocks, manifold, robust, use_e4, use_ee, use_encoder, prior_scale, x_init, x_center, x_fixed_base, max_iter, poses_override)
        # same as the colleague's fit, with the working sigma re-estimated for the tag group as well (fair: same for every method)
        tr_poses = self.ds['train'] if poses_override is None else poses_override; mask = self.make_mask(blocks); idx_act = np.where(mask > 0.5)[0]
        base_x = np.zeros(self.n) if x_fixed_base is None else x_fixed_base.copy(); x_cur = base_x.copy() if x_init is None else x_init.copy()
        xc = np.zeros(self.n) if x_center is None else x_center.copy(); sig_work = dict(self.sigma_px)
        for _ in range(2):
            def res_vis_fn(xv):
                errs = self.residuals(xv, tr_poses, mask=None, use_e4=use_e4, use_ee=use_ee, use_encoder=use_encoder)
                return np.concatenate([e.ravel()/sig_work[c] for c, _, e in errs])
            sol = X.solve_manifold_lm(res_vis_fn=res_vis_fn, x_init=x_cur, idx_act=idx_act, prior_sigma=self.prior_sigma, x_center=xc, se3_rot_slices=self.se3_rot_slices, s1_indices=self.s1_indices,
                                      manifold=manifold, robust=robust, huber_delta=2.5, prior_scale=prior_scale, max_iter=max_iter, x_fixed_base=base_x)
            x_cur = sol['x']; errs = self.residuals(x_cur, tr_poses, mask=None, use_e4=use_e4, use_ee=use_ee, use_encoder=use_encoder)
            for r in tuple(self.roles) + ('head_tag',):
                vals = [e.ravel() for c, _, e in errs if c == r]
                if vals:
                    v = np.concatenate(vals)
                    sig_work[r] = max(self.sigma_px[r], 1.4826*float(np.median(np.abs(v)))) if robust == 'huber' else max(self.sigma_px[r], float(np.sqrt(np.mean(v**2))))
        self.last_sig_work = sig_work
        return dict(x=x_cur, mask=mask, idx_act=idx_act, sig_work=sig_work, sig_px=dict(self.sigma_px), hold=self.score_holdout(x_cur, mask=None, use_e4=use_e4, use_encoder=use_encoder))
    def _res(self, x, poses, mask=None, use_e4=False, use_ee=True, use_encoder=False):
        if not self.est_ee: return super().residuals(x, poses, mask, use_e4, use_ee, use_encoder)
        xv = x if mask is None else (x*mask); Tl0, Tr0 = self.ds['T_ee_l_nom'], self.ds['T_ee_r_nom']
        try:
            self.ds['T_ee_l_nom'] = Tl0 @ se3_exp(xv[self.L['ee:left']]); self.ds['T_ee_r_nom'] = Tr0 @ se3_exp(xv[self.L['ee:right']])
            return super().residuals(x, poses, mask, use_e4, use_ee, use_encoder)
        finally:
            self.ds['T_ee_l_nom'], self.ds['T_ee_r_nom'] = Tl0, Tr0
prob = Solver(ds, est_ee=(setting == 'c')); use_ee = setting == 'c'
FULL = ('base', 'mount', 'boardB', 'zero', 'link', 'backlash', 'intr', 'e4') + (('ee:left', 'ee:right') if setting == 'c' else ())
CONV = ('base', 'mount', 'boardB', 'zero', 'link', 'intr') + (('ee:left', 'ee:right') if setting == 'c' else ())
t0 = time.time()
if method == 'ours': r = prob.fit(FULL, manifold=True, robust='huber', use_e4=True, use_ee=use_ee, max_iter=26)
else: r = prob.fit(CONV, manifold=False, robust='linear', use_e4=False, use_ee=use_ee, max_iter=22)
h = dict(r['hold']); ncam = {}
for p in ds['hold']:
    for o in p['obs']:
        if o['target'] in ('A', 'B'): ncam[o['cam']] = ncam.get(o['cam'], 0) + 1
h['wrist_px'] = math.sqrt((ncam['left']*h['left']**2 + ncam['right']*h['right']**2)/(ncam['left'] + ncam['right']))
def head_px(poses):
    he = [e for c, t, e in prob.residuals(r['x'], poses, use_e4=True, use_ee=True) if t.startswith('ee_')]
    return float(np.sqrt(np.mean(np.concatenate([np.sum(e**2, 1) for e in he])))) if he else None
h['head_tag_hold_px_natural'] = head_px(ds['hold']); h['head_tag_hold_px_all'] = head_px(ds['hold'] + supp['hold'])
def edges(poses):
    L = [min(np.linalg.norm(o['uv'][i] - o['uv'][(i + 1) % 4]) for i in range(4)) for p in poses for o in p['obs'] if o['target'].startswith('ee_')]
    return [float(min(L)), float(np.median(L)), float(max(L))] if L else None
def diag():
    errs = prob.residuals(r['x'], ds['train'], use_e4=(method == 'ours'), use_ee=use_ee); sw = r['sig_work']; d = {}
    for kind in ('board', 'tag'):
        v = np.concatenate([e.ravel()/sw[c] for c, t, e in errs if c in ('head', 'head_tag') and (t.startswith('ee_') == (kind == 'tag'))] or [np.zeros(1)])
        d[kind] = dict(frac_over_huber=float(np.mean(np.abs(v) > 2.5)), rms_norm=float(np.sqrt(np.mean(v**2))))
    d['sig_work'] = {k: float(v) for k, v in sw.items()}; return d
out_edges = dict(train=edges(ds['train']), hold=edges(ds['hold'] + supp['hold']))
out = dict(diag=diag(), face_top=sorted(((v, k) for k, v in cnt['left'].items()), reverse=True)[:3] + sorted(((v, k) for k, v in cnt['right'].items()), reverse=True)[:3], edge_px_min_med_max=out_edges, setting=setting, method=method, obsset=obsset, tag_face_sign=SIGN,  stats=stats, n_supp_poses={k: len(v) for k, v in supp.items()},
           delta_true={s: dict(rot_deg=float(np.degrees(np.linalg.norm(delta[s][:3]))), pos_mm=float(1e3*np.linalg.norm(delta[s][3:]))) for s in delta},
           hold=h, seconds=round(time.time() - t0, 1), n_params=int(prob.n))
err = {}
for s in ('left', 'right'):
    est = se3_exp(r['x'][prob.L['ee:' + s]]) if setting == 'c' else np.eye(4)
    dT = np.linalg.inv(est) @ se3_exp(delta[s]); err[s] = dict(pos_mm=float(1e3*np.linalg.norm(dT[:3, 3])), rot_deg=float(np.degrees(np.linalg.norm(so3_log(dT[:3, :3])))))
out['tag_mount_error'] = err
json.dump(out, open(f'{HERE}/out2_{setting}_{method}_{obsset}{SUF}.json', 'w'), indent=1, default=float)
print(json.dumps(out, default=float))
