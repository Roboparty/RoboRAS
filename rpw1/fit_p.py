"""Fit the Piper-identical model on RPW1 training views; score train + held-out. Usage: fit_p.py [variant] -> $ROBORAS_RPW1_OUT_DIR/fit_<variant>.json"""
import os, sys, json, time, collections, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
_OUT = os.environ.get('ROBORAS_RPW1_OUT_DIR', './rpw1_out')
from model_p import *
import fit as F
VARS = {'ours_p': ('zero', 'link', 'backlash', 'gravity', 'session', 'intr', 'cbase'),
        'conv_p': ('zero', 'link', 'gravity', 'intr', 'cbase'),          # conventional joint LS: no backlash, no per-round mount terms
        'twostep_p': ('zero', 'link', 'gravity', 'cbase')}                # step 2 of two-step: cameras (mount, intrinsics) fixed from step 1
var = sys.argv[1] if len(sys.argv) > 1 else 'ours_p'
if var == 'twostep_p':
    MOUNT0.update({c: np.array(w['X']) for c, w in json.load(open(os.path.join(_OUT, 'tools/out_axyb_py.json')))['opencv_Park'].items()})
m = ModelP(VARS[var]);
if var == 'twostep_p':
    for c in CAMS: m.sd[m.L['mount:' + c]] = 1e-9
tr = views('train'); va = views('val'); m.views = tr; m.dirs = {}
m.g0 = {c: np.zeros(3) for c in CAMS}
F.initialise(m, tr); m.setup(tr, m.init)
sig = {(c, b): 1. for c in CAMS for b in 'AB'}; fin = np.isfinite(m.sd); x = np.zeros(m.n); t0 = time.time()
from scipy.optimize import least_squares
for it in range(3):
    def fun(y):
        r = []
        for v, e in zip(tr, m.residuals(y)):
            for b, ee in zip(v['boards'], e): r.append(ee.ravel()/sig[(v['cam'], b)])
        return np.r_[np.concatenate(r), y[fin]/m.sd[fin]]
    sol = least_squares(fun, x, method='trf', x_scale='jac', max_nfev=60, xtol=1e-10, ftol=1e-10); x = sol.x; acc = collections.defaultdict(list)
    for v, e in zip(tr, m.residuals(x)):
        for b, ee in zip(v['boards'], e): acc[(v['cam'], b)].append(ee.ravel())
    sig = {k: (float(np.sqrt(np.mean(np.concatenate(acc[k])**2))) if k in acc else 1.) for k in sig}
    print(f'  [{var}] pass {it} cost {sol.cost:.1f} nfev {sol.nfev} {time.time()-t0:.0f}s n_params {m.n} sig ' + ' '.join(f'{k[0]}{k[1]}:{s:.2f}' for k, s in sig.items() if k in acc), flush=True)
sc = F.score(m, x, tr + va)
print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in sc.items()}))
json.dump(dict(variant=var, model='ModelP', blocks=VARS[var], layout={k: [s.start, s.stop] for k, s in m.L.items()}, x=x.tolist(), sig={f'{k[0]}:{k[1]}': v for k, v in sig.items()},
               init={k: v.tolist() for k, v in m.init.items()}, score=sc, cost=sol.cost, nfev=int(sol.nfev)), open(os.path.join(_OUT, f'fit_{var}.json'), 'w'))
