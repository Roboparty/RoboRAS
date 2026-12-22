"""Generate the synthetic Piper benchmark in place of solve/task.json image points (11-27 poses, split, visible corners). PROTOCOL: simbench_20261203/PROTOCOL_zh.md.
Truth = real 11-27 unified-model fit + N(0, (0.5 prior sd)^2) (intrinsics: realistic deviation), plus out-of-model: 2% train outliers (14 px),
quadratic joint compliance c_j*tau_j^2 (tau = gravity torque of a point load at the camera about joint j, / 0.5 m), board warp, per-exposure rigid b ~ (2 mrad, 1 mm), 0.3 px noise."""
import os, sys, json, shutil, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for _p in (os.path.join(_REPO_ROOT, 'core'), _REPO_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import nh
from nh import M
rng = np.random.default_rng(20261203)
SOLVE = os.environ.get('ROBORAS_DATA_DIR', './data')
_real_task = os.path.join(SOLVE, 'task.json.real')
if not os.path.exists(_real_task):
    shutil.copy2(os.path.join(SOLVE, 'task.json'), _real_task)
task = json.load(open(_real_task))
truth = {}; newuv = {}
for side in ('left', 'right'):
    A = nh.load_arm(side); x_fit = nh.fit_b0(A, A.train)
    dev = 0.5*A.ps.copy(); I = A.blocks.get('intrinsics')
    if I is not None: dev[I] = [0.005, 0.005, 5., 5., 0.01, 0.01, 0.005]
    for k, sl in A.blocks.items():
        if k.startswith('board:'): dev[sl] = [0.004]*3 + [0.004]*3      # board-B placement deviation: 4 mrad / 4 mm (prior sd 20 mrad / 50 mm is a loose prior; same as the wheeled arm)
    x_true = x_fit + rng.normal(0, dev); pt = A.unpack(x_true)
    c = rng.normal(0, 0.003, 6); w = {b: rng.normal(0, 0.03, 3) for b in ('A', 'B')}
    g = np.array([0, 0, 1.])
    for split, rows in (('train', A.train), ('hold', A.hold)):
        cam, links, _ = M.predict(A.g, rows, pt, None)
        delta = np.zeros((len(rows), 6))
        for i in range(len(rows)):
            pc = cam[i][:3, 3]
            for j in range(6):
                Tj = links[i][j + 1]; e = Tj[:3, :3] @ A.g.axes[j]; tau = np.dot(np.cross(e, g), pc - Tj[:3, 3])/0.5
                delta[i, j] = c[j]*tau**2
        rw = []
        for r in rows:
            r2 = dict(r); p, uv, K, D, B = r['_data']; ww = w['A' if r['board'] == 'A' else 'B']
            pw = np.array(p, float).copy(); pw[:, 2] += ww[0]*pw[:, 0]**2 + ww[1]*pw[:, 0]*pw[:, 1] + ww[2]*pw[:, 1]**2
            r2['_data'] = (pw, uv, K, D, B); rw.append(r2)
        pred = [e + r['_data'][1] for e, r in zip(M.errors(A.g, rw, pt, delta), rw)]
        camt, linkt, _ = M.predict(A.g, rows, pt, delta)
        for (ses, grp), idx in nh.exposures(rows).items():
            b = np.r_[rng.normal(0, .002, 3), rng.normal(0, .001, 3)]
            Jx = nh.rigid_jac(A, rw, x_true, idx, cam0=camt[idx[0]]); k = 0; db = Jx @ b
            for i in idx:
                n = pred[i].size; pred[i] = pred[i] + db[k:k + n].reshape(-1, 2); k += n
        for i, r in enumerate(rows):
            u = pred[i] + rng.normal(0, 0.3, pred[i].shape)
            if split == 'train':
                o = rng.random(len(u)) < 0.02; u[o] += rng.normal(0, 14., (o.sum(), 2))
            newuv[r['key']] = u
            truth[r['key']] = dict(split=split, side=side, T_world_link6=linkt[i][-1].tolist(), case_group=r['case_group'])
    truth['_' + side] = dict(x_true=x_true.tolist(), x_fit=x_fit.tolist(), compliance=c.tolist(), warp={k: v.tolist() for k, v in w.items()})
    print(side, 'done', flush=True)
n = 0
for coll in (task['wrist'], task['holdout']['wrist']):
    for r in coll:
        if r['key'] in newuv: r['image_points'] = newuv[r['key']].tolist(); n += 1
json.dump(task, open(SOLVE + '/task.json', 'w')); json.dump(truth, open(SOLVE + '/truth.json', 'w'))
print('rows replaced', n)
