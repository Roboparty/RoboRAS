"""Fit a model variant on the training views, score train + held-out. Usage: fit.py <variant> [outname]"""
import os, sys, json, time, collections, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
_OUT = os.environ.get('ROBORAS_RPW1_OUT_DIR', './rpw1_out')
from model import *
VAR = {
 'ours':    (['zero', 'link', 'backlash', 'session', 'flex', 'intr'], dict(zero=.005, link=[.001]*3 + [.005]*2, backlash=.002, session=[.01]*3 + [.01]*3, flex=.005, intr=[.05, .05, 30, 30, .5, .5], mount=[.02]*3 + [.02]*3, board=[.02]*3 + [.05]*3)),
 'conv':    (['zero', 'link', 'intr'], dict(link=[.01]*3 + [.05]*2)),
 'nominal': ([], {}),
 'fixmount': ([], dict(mount=1e-9)),
 'twostep': (['zero', 'link'], dict(link=[.01]*3 + [.05]*2, mount=1e-9)),
}
def pnp(c, xyz, uv, K, D):
    if c == 'd455':
        ok, rv, tv = cv2.solvePnP(xyz.astype(float), uv.astype(float), K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        un = cv2.fisheye.undistortPoints(uv.reshape(-1, 1, 2).astype(float), K, D).reshape(-1, 2)
        ok, rv, tv = cv2.solvePnP(xyz.astype(float), un, np.eye(3), np.zeros(5), flags=cv2.SOLVEPNP_ITERATIVE)
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv.ravel(); return T   # cam <- board
def se3_mean(Ts):
    Ts = np.asarray(Ts); M = np.eye(4); M[:3, :3] = R.from_matrix(Ts[:, :3, :3]).mean().as_matrix(); M[:3, 3] = np.median(Ts[:, :3, 3], 0); return M
def initialise(m, tr):
    m.init = dict(base=np.eye(4), **{'board:P1': np.eye(4), 'board:P2': np.eye(4)}); x0 = np.zeros(m.n); m.g0 = {c: np.zeros(3) for c in CAMS}
    Bs = []
    for v in tr:
        if 'A' not in v['boards']: continue
        K, D = INTR0[v['cam']]; Tca = pnp(v['cam'], *v['boards']['A'], K, D)
        Bs.append(np.linalg.inv(Tca) @ np.linalg.inv(m._link(v, x0) @ MOUNT0[v['cam']]))
    if not Bs:   # no view of board A (head camera alone): world := board B at P1; board:P1 is then fixed by the caller
        for v in tr:
            if v['placement'] == 'P1' and 'B' in v['boards']:
                K, D = INTR0[v['cam']]; Bs.append(np.linalg.inv(pnp(v['cam'], *v['boards']['B'], K, D)) @ np.linalg.inv(m._link(v, x0) @ MOUNT0[v['cam']]))
        m.init['base'] = se3_mean(Bs); m.no_A = True
        m.init['board:P2'] = se3_mean([m.camera(v, x0) @ pnp(v['cam'], *v['boards']['B'], *INTR0[v['cam']]) for v in tr if v['placement'] == 'P2' and 'B' in v['boards']]) if any(v['placement'] == 'P2' for v in tr) else np.eye(4)
        return 0
    m.init['base'] = se3_mean(Bs)
    for pl in ('P1', 'P2'):
        Ts = []
        for v in tr:
            if v['placement'] != pl or 'B' not in v['boards']: continue
            K, D = INTR0[v['cam']]; Ts.append(m.camera(v, x0) @ pnp(v['cam'], *v['boards']['B'], K, D))
        m.init['board:' + pl] = se3_mean(Ts)
    return len(Bs)
def score(m, x, V):
    per = collections.defaultdict(list)
    for v, e in zip(V, m.residuals(x, V)):
        ms = float(np.mean(np.concatenate([np.sum(ee**2, 1) for ee in e]))); per[(v['cam'], v['split'])].append(ms); per[('all', v['split'])].append(ms)
    return {f'{c}/{s}': dict(n=len(a), pooled=float(np.sqrt(np.mean(a))), mean_view=float(np.mean(np.sqrt(a)))) for (c, s), a in sorted(per.items())}
def fit(variant, max_nfev=60, verbose=True, cams=None, mount0=None):
    if mount0: MOUNT0.update({c: np.asarray(T, float) for c, T in mount0.items()})
    blocks, prior = VAR[variant]; m = Model(blocks, prior); tr = [v for v in views('train') if cams is None or v['cam'] in cams]; va = [v for v in views('val') if cams is None or v['cam'] in cams]
    m.views = tr; m.dirs = json.load(open(os.path.join(_OUT, 'dirs.json'))) if 'backlash' in blocks else {}
    m.no_A = False; nA = initialise(m, tr); m.setup(tr, m.init)
    if m.no_A: m.sd[m.L['board:P1']] = 1e-9
    sig = {(c, b): 1. for c in CAMS for b in 'AB'}
    fin = np.isfinite(m.sd); x = np.zeros(m.n); t0 = time.time()
    for it in range(3):
        def fun(y):
            r = []
            for v, e in zip(tr, m.residuals(y)):
                for b, ee in zip(v['boards'], e): r.append(ee.ravel()/sig[(v['cam'], b)])
            return np.r_[np.concatenate(r), y[fin]/m.sd[fin]]
        sol = least_squares(fun, x, method='trf', x_scale='jac', max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
        x = sol.x; acc = collections.defaultdict(list)
        for v, e in zip(tr, m.residuals(x)):
            for b, ee in zip(v['boards'], e): acc[(v['cam'], b)].append(ee.ravel())
        sig = {k: (float(np.sqrt(np.mean(np.concatenate(acc[k])**2))) if k in acc else 1.) for k in sig}
        if verbose: print(f'  [{variant}] pass {it} cost {sol.cost:.1f} nfev {sol.nfev} {time.time()-t0:.0f}s sig ' + ' '.join(f'{k[0]}{k[1]}:{s:.2f}' for k, s in sig.items() if k in acc), flush=True)
    return m, x, sol, sig, score(m, x, tr + va)
if __name__ == '__main__':
    var = sys.argv[1]
    mount0 = None
    if var == 'twostep':   # step 1: OpenCV Park hand-eye per camera (rpw2/factory intrinsics); step 2: kinematics with the cameras fixed
        mount0 = {c: np.array(w['X']) for c, w in json.load(open(os.path.join(_OUT, 'tools/out_axyb_py.json')))['opencv_Park'].items()}
    m, x, sol, sig, sc = fit(var, mount0=mount0)
    print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in sc.items()}, indent=0))
    json.dump(dict(variant=var, layout={k: [s.start, s.stop] for k, s in m.L.items()}, x=x.tolist(), sig={f'{k[0]}:{k[1]}': v for k, v in sig.items()},
                   init={k: v.tolist() for k, v in m.init.items()}, g0={k: v.tolist() for k, v in m.g0.items()}, score=sc, cost=sol.cost, nfev=int(sol.nfev)),
              open(os.path.join(_OUT, f'fit_{sys.argv[2] if len(sys.argv) > 2 else var}.json'), 'w'))
