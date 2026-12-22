"""Generate fingertip-tag head-camera observations for the Piper synthetic benchmark (PROTOCOL_fingertip_zh.md, 补充判据 v2). Usage: piper_ft_data.py <side>
Writes ../out_ft2/data_<side>.json (+ .npz-free plain lists)."""
import os, sys, json, math, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for _p in (os.path.join(_REPO_ROOT, 'core'), _REPO_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import nh, ftvis
from nh import M
from scipy.spatial.transform import Rotation as R
side = sys.argv[1]; SEED = int(os.environ.get('FT_SEED', '0')); SUF = f'_s{SEED}' if SEED else ''
SOLVE = os.environ.get('ROBORAS_DATA_DIR', './data'); TRUTH = json.load(open(SOLVE + '/truth.json'))
_DEFAULT_HEAD = {
    'cameras': {
        'head': {
            'K': [
                [1370.201416015625, 0.0, 958.5931396484375],
                [0.0, 1368.423095703125, 570.7257080078125],
                [0.0, 0.0, 1.0],
            ],
            'resolution': [1920, 1080],
        }
    },
    'solver_result': {
        'T_world_camera': [
            [0.999800244117465, 0.019898737301271948, -0.0018740641589617018, 0.16064419159657756],
            [-0.016883214623275196, 0.7906449384597902, -0.6120421050482544, 0.4321604268794997],
            [-0.01069714572404073, 0.6119514862648258, 0.7908229571349263, -0.5944035636797982],
            [0.0, 0.0, 0.0, 1.0],
        ]
    },
}
_head_path = os.environ.get('ROBORAS_PIPER_HEAD_JSON')
HEAD = json.load(open(_head_path)) if _head_path else _DEFAULT_HEAD
KH = np.array(HEAD['cameras']['head']['K']); WH, HH = HEAD['cameras']['head']['resolution']; SIG = 0.3
def ex(v): T = np.eye(4); T[:3, :3] = R.from_rotvec(v[:3]).as_matrix(); T[:3, 3] = v[3:]; return T
rng = np.random.default_rng(20261204 + 1000*SEED + (0 if side == 'left' else 1))
A = nh.load_arm(side); tr = TRUTH['_' + side]; x_true = np.array(tr['x_true']); pt = A.unpack(x_true); comp = np.array(tr['compliance'])
dh = np.r_[rng.normal(0, .002, 3), rng.normal(0, .002, 3)]; Twh0 = np.array(HEAD['solver_result']['T_world_camera']); Twh_true = Twh0 @ ex(dh)
dtag = np.r_[rng.normal(0, math.radians(3), 3), rng.normal(0, .005, 3)]
rng2 = np.random.default_rng(20261214 + 1000*SEED + (0 if side == 'left' else 1))
LIM = np.array([[-2.618, 2.618], [0, 3.14], [-2.967, 0], [-1.745, 1.745], [-1.22, 1.22], [-2.094, 2.094]])
GLO, GHI = np.array([-.04, -.04, 0.]), np.array([.04, .04, .13])
def truth_pred(rows):
    cam, links, _ = M.predict(A.g, rows, pt, None); g = np.array([0, 0, 1.]); delta = np.zeros((len(rows), 6))
    for i in range(len(rows)):
        pc = cam[i][:3, 3]
        for j in range(6):
            Tj = links[i][j + 1]; e = Tj[:3, :3] @ A.g.axes[j]; tau = np.dot(np.cross(e, g), pc - Tj[:3, 3])/0.5; delta[i, j] = comp[j]*tau**2
    return M.predict(A.g, rows, pt, delta)
def rot_to(n):
    n = np.array(n, float); z = np.array([0, 0, 1.]); v = np.cross(z, n); s = np.linalg.norm(v); c = z @ n
    if s < 1e-9: return np.eye(3) if c > 0 else R.from_rotvec([np.pi, 0, 0]).as_matrix()
    return R.from_rotvec(v/s*math.atan2(s, c)).as_matrix()
FACES = {'+x': ([1, 0, 0], [.05, 0, .10]), '-x': ([-1, 0, 0], [-.05, 0, .10]), '+y': ([0, 1, 0], [0, .05, .10]), '-y': ([0, -1, 0], [0, -.05, .10]), '+z': ([0, 0, 1], [0, 0, .14])}
def tnom(f): T = np.eye(4); T[:3, :3] = rot_to(FACES[f][0]); T[:3, 3] = FACES[f][1]; return T
def vis(cam, links, Tt):
    L = links[-1]; return ftvis.check(L @ Tt, Twh_true, KH, WH, HH, ftvis.segments([T[:3, 3] for T in links]), L, GLO, GHI, [(cam[:3, 3], .03)])
def reps(rows):
    seen = {}
    for r in rows: seen.setdefault((r['camera_session'], r['case_group']), r)
    return list(seen.values())
REP = {'train': reps(A.train), 'hold': reps(A.hold)}
PRED = {s: truth_pred(REP[s]) for s in REP}
cnt = {f: sum(vis(PRED['train'][0][i], PRED['train'][1][i], tnom(f))[0] for i in range(len(REP['train']))) for f in FACES}
face = max(cnt, key=cnt.get); T_nom = tnom(face); T_true = T_nom @ ex(dtag)
def obs_from(rows, cams, links, kind, split):
    out = []; reasons = {}
    for r, c, L in zip(rows, cams, links):
        b = np.r_[rng.normal(0, .002, 3), rng.normal(0, .001, 3)]; Tt = T_true @ ex(b)
        ok, why, _ = vis(c, L, Tt); reasons[why] = reasons.get(why, 0) + 1
        if not ok: continue
        P = ftvis.TAG @ (L[-1] @ Tt)[:3, :3].T + (L[-1] @ Tt)[:3, 3]; Ti = np.linalg.inv(Twh_true)
        uv = cv2.projectPoints(P @ Ti[:3, :3].T + Ti[:3, 3], np.zeros(3), np.zeros(3), KH, np.zeros(5))[0].reshape(-1, 2) + rng.normal(0, SIG, (4, 2))
        out.append(dict(kind=kind, split=split, key=r['key'], q=list(r['raw_q_rad']), motion_direction=list(r['motion_direction']), uv=uv.tolist(), T_world_link6_true=L[-1].tolist()))
    return out, reasons
obs = []; stats = {}
for s in ('train', 'hold'):
    o, rs = obs_from(REP[s], PRED[s][0], PRED[s][1], 'natural', s); obs += o; stats[s] = dict(exposures=len(REP[s]), natural=len(o), reasons=rs)
TARGET = {'train': 36, 'hold': 12}; MIN = {'train': 30, 'hold': 10}
def selfcoll_ok(links):
    pts0 = [links[0][:3, 3]]
    for T in links[1:]:
        if np.linalg.norm(T[:3, 3] - pts0[-1]) > .02: pts0.append(T[:3, 3])   # merge joint origins closer than 2 cm
    segs = [(pts0[i], pts0[i + 1]) for i in range(len(pts0) - 1)]
    for i in range(len(segs)):
        for j in range(i + 2, len(segs)):
            if ftvis.seg_seg_dist(*segs[i], *segs[j]) < .07: return False
    Tb = np.linalg.inv(links[0]); tip = links[-1] @ np.array([0, 0, .14, 1])
    pts = [T[:3, 3] for T in links] + [tip[:3]]
    return all((Tb[:3, :3] @ p + Tb[:3, 3])[2] >= -.02 for p in pts)
for s in ('train', 'hold'):
    nat = stats[s]['natural']; stats[s]['supplement'] = 0; stats[s]['supp_tries'] = 0
    if nat >= MIN[s]: continue
    need = TARGET[s] - nat; base = A.train if s == 'train' else A.hold; tries = 0
    while need > 0 and tries < 20000:
        tries += 1; r0 = base[rng2.integers(len(base))]; q = np.clip(np.array(r0['raw_q_rad']) + rng2.uniform(-.4, .4, 6), LIM[:, 0], LIM[:, 1])
        r = dict(r0); r['raw_q_rad'] = q.tolist(); r['requested_q_rad'] = q.tolist(); r['key'] = f'supp_{side}_{s}_{tries}'
        c, l, _ = truth_pred([r])
        if not selfcoll_ok(l[0]): continue
        o, _ = obs_from([r], c, l, 'supplement', s)
        if o: obs += o; need -= 1; stats[s]['supplement'] += 1
    stats[s]['supp_tries'] = tries
# head images of the boards: one per capture session per board
grid = np.array([[(ix + 1)*.02, (iy + 1)*.02, 0.] for iy in range(8) for ix in range(13)]); w = tr['warp']; hb = []
for ses in sorted({r['camera_session'] for r in A.train}):
    for bd in sorted({r['board'] for r in A.train if r['camera_session'] == ses}):
        r0 = next(r for r in A.train if r['camera_session'] == ses and r['board'] == bd); ww = w['A' if bd == 'A' else 'B']
        P = grid.copy(); P[:, 2] += ww[0]*P[:, 0]**2 + ww[1]*P[:, 0]*P[:, 1] + ww[2]*P[:, 1]**2
        Tb = M.board_pose(r0, pt); Pw = P @ Tb[:3, :3].T + Tb[:3, 3]; Ti = np.linalg.inv(Twh_true)
        uv = cv2.projectPoints(Pw @ Ti[:3, :3].T + Ti[:3, 3], np.zeros(3), np.zeros(3), KH, np.zeros(5))[0].reshape(-1, 2)
        m = (uv[:, 0] > 15) & (uv[:, 0] < WH - 15) & (uv[:, 1] > 15) & (uv[:, 1] < HH - 15)
        hb.append(dict(key=r0['key'], grid=grid[m].tolist(), uv=(uv[m] + rng.normal(0, SIG, (m.sum(), 2))).tolist()))
OUT_FT = os.path.join(os.environ.get('ROBORAS_PIPER_OUT_DIR', './piper_out'), 'out_ft2')
os.makedirs(OUT_FT, exist_ok=True)
out = dict(side=side, face=face, face_counts_nominal=cnt, T_nom=T_nom.tolist(), T_true=T_true.tolist(), Twh_true=Twh_true.tolist(), Twh0=Twh0.tolist(), K=KH.tolist(), res=[WH, HH],
           delta_true=dict(rot_deg=float(np.degrees(np.linalg.norm(dtag[:3]))), pos_mm=float(1e3*np.linalg.norm(dtag[3:]))), stats=stats, obs=obs, head_boards=hb)
json.dump(out, open(os.path.join(OUT_FT, f'data_{side}{SUF}.json'), 'w'))
print(json.dumps(dict(side=side, face=face, cnt=cnt, stats=stats)))
