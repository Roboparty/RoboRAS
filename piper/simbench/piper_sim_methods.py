"""Piper synthetic benchmark: methods + scoring (held-out px per observation, flange = link6 position vs truth, world = registered board-A frame).
Usage: piper_sim_methods.py <side> <ours|conv|export|tools <json>|twostep <json>>"""
import os, sys, json, math, copy, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for _p in (os.path.join(_REPO_ROOT, 'core'), _REPO_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import nh
from nh import M
from scipy.optimize import least_squares
SOLVE = os.environ.get('ROBORAS_DATA_DIR', './data'); TRUTH = json.load(open(SOLVE + '/truth.json'))
side, what = sys.argv[1], sys.argv[2]; A = nh.load_arm(side); OUT = os.environ.get('ROBORAS_PIPER_OUT_DIR', './piper_out'); os.makedirs(OUT, exist_ok=True)
def score(Ax, x, rows=None):
    rows = Ax.hold if rows is None else rows; e = nh.err(Ax, rows, x)
    px = math.sqrt(np.mean([float(np.mean(np.sum(np.asarray(v).reshape(-1, 2)**2, 1))) for v in e]))
    _, links, _ = M.predict(Ax.g, rows, Ax.unpack(x), None)
    fl = math.sqrt(np.mean([np.sum((links[i][-1][:3, 3] - np.array(TRUTH[r['key']]['T_world_link6'])[:3, 3])**2) for i, r in enumerate(rows)]))*1e3
    return px, fl
def fit_sub(Ax, free_blocks=None, fixed_blocks=(), nfev=80):
    ps = Ax.ps.copy()
    for k, sl in Ax.blocks.items():
        if (free_blocks is not None and k not in free_blocks and not any(k.startswith(f + ':') for f in free_blocks)) or k in fixed_blocks or any(k.startswith(f + ':') for f in fixed_blocks):
            ps[sl] = 1e-9
    A2 = copy.copy(Ax); A2.ps = ps
    w = nh.weights_b0(Ax, Ax.train); fun = lambda y: np.r_[nh.resid_vec(Ax, Ax.train, Ax.center + y*np.maximum(ps, 1e-12))*w, y]
    y0 = np.zeros(Ax.n); s = least_squares(fun, y0, method='trf', x_scale='jac', max_nfev=nfev, xtol=1e-11, ftol=1e-11)
    return Ax.center + s.x*np.maximum(ps, 1e-12)
res = {}
if what == 'ours':
    x = nh.fit_b0(A, A.train); res['本文方法'] = dict(zip(('hold_px', 'flange_mm'), score(A, x)), train_px=score(A, x, A.train)[0])
elif what == 'conv':      # conventional joint LS: no backlash, per-round mount or board-B terms (same input as ours)
    x = fit_sub(A, fixed_blocks=('backlash', 'session', 'board')); res['传统联合最小二乘'] = dict(zip(('hold_px', 'flange_mm'), score(A, x)), train_px=score(A, x, A.train)[0])
elif what == 'export':    # hand-eye pose pairs: hand = base->link6 (nominal), eye = world->camera from RANSAC PnP on the synthetic points + registered board
    p0 = A.unpack(np.zeros(A.n)); _, links, _ = M.predict(A.g, A.train, p0, None); rows = []
    for r, L in zip(A.train, links):
        p, uv, K, D, Bw = r['_data']
        sys.path.insert(0, HERE); from pnp_planar import pnp_planar
        Tcb = pnp_planar(p, uv, K, D)          # RANSAC inliers + IPPE + refine (EPnP-only version gave mirrored planar solutions on some views)
        rows.append(dict(key=r['key'], T_base_link=(np.linalg.inv(A.g.base) @ L[-1]).tolist(), T_cam_board=Tcb.tolist(), T_board_cam=(np.asarray(Bw) @ np.linalg.inv(Tcb)).tolist()))
    json.dump({side: rows}, open(f'{OUT}/pairs_{side}.json', 'w')); print(side, len(rows)); sys.exit()
elif what == 'robotcal':
    import yaml
    y = yaml.safe_load(open(os.environ.get('ROBORAS_ROBOTCAL_YAML', 'robotcal_output.yaml')))
    A2 = copy.deepcopy(A); A2.g.mount = np.asarray(y['frames'][side + '_camera_fixed'], float)
    x0 = np.zeros(A.n); x0[A.blocks['zero']] = [y['joint_offsets'][f'{side}_joint{k}'] for k in (2, 3, 4, 5)]
    A2.center = A2.center + x0                     # joint offsets 2-5 fixed at robot_calibration's values; base re-estimated
    x = fit_sub(A2, free_blocks=('base',)); res['robot_calibration'] = dict(zip(('hold_px', 'flange_mm'), score(A2, x)), train_px=score(A2, x, A2.train)[0])
elif what in ('tools', 'twostep'):
    src = json.load(open(sys.argv[3]))
    for name, v in src.items():
        X = v.get(side, {}).get('X') if isinstance(v.get(side), dict) else None
        if X is None or not np.all(np.isfinite(np.array(X, float))): res[name] = dict(error='no solution'); continue
        A2 = copy.deepcopy(A); A2.g.mount = np.asarray(X, float)
        if what == 'tools': x = fit_sub(A2, free_blocks=('base',))          # mount fixed at the tool's X; base re-estimated from the training views
        else: x = fit_sub(A2, fixed_blocks=('mount', 'session', 'intrinsics'))   # two-step: camera from step 1 fixed, kinematics fitted
        res[name + ('' if what == 'tools' else ' (two-step)')] = dict(zip(('hold_px', 'flange_mm'), score(A2, x)), train_px=score(A2, x, A2.train)[0])
        print(side, name, res[name + ('' if what == 'tools' else ' (two-step)')], flush=True)
print(side, json.dumps(res, ensure_ascii=False), flush=True)
json.dump(res, open(f'{OUT}/{what}_{side}_{os.getpid()}.json', 'w'), indent=1, ensure_ascii=False)
