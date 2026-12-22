#!/usr/bin/env python3
"""calib_cov.py -- 给一次 RoboRAS layered 标定算每日检查要用的参数协方差，并做对半检验。离线，不访问设备。

    calib_cov.py cov   --solve SOLVE_DIR --out COV_DIR [--roboras CODE] [--code R2S_CODE]
    calib_cov.py check --solve SOLVE_DIR --out COV_DIR --seeds 101 202 303

cov：在标定存档的参数处（不重拟合，用 calibration.json 里选中的模型，左右臂可以不同）算
  V      两级噪声三明治协方差：A^-1 B A^-1，A = sum J^T W J + 先验，B 里每个姿态的协方差 =
         图像噪声 + Jx Sigma_b Jx^T（每姿态一个刚体相机位姿偏差 Sigma_b，按矩估计）。
  Sigma_b、图像噪声：在训练姿态上估计，定义与 rss2027 的 r2s_find/cov_unified.py 相同。
  写出 cov_{left,right}.npz（names、x_map、V_actual、Sigma_b、prior_sigma、model）和 cov_summary.json。
check：把训练姿态随机分成两半，各自重新拟合（加权最小二乘 + 同一先验，起点为存档参数），
  比较两半在留出姿态上预测的腕部相机位姿之差与 V 预测的差：统计量 T 应约为 1。
  判据沿用 2026-11-26 的事先约定：24 次划分中至少 18 次 T 在 0.5–2，且中位数在 0.7–1.5。
  注意：12-04 的存档解用的是 soft-L1 稳健损失（f_scale = 3 个噪声单位），这里的协方差和对半重拟合按平方损失算，
  对大残差（超过约 3 倍噪声）的观测权重偏大，是近似。
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('left', 'right')


def setup(roboras, code, solve):
    roboras_dir = Path(roboras)
    code_dir = Path(code)
    if roboras_dir.is_dir() and str(roboras_dir) not in sys.path:
        sys.path.insert(0, str(roboras_dir))
    import ras  # noqa: F401  (this copy wins over the path r2s_common adds)
    for _cand in (code_dir / 'r2s_newalgo', code_dir / 'r2s_algo', code_dir):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    import r2s_common
    r2s_common.DATA = str(Path(solve).resolve()); r2s_common._task = r2s_common._cal = None
    import nh
    return r2s_common, nh


def names_of(A):
    from ras.robots.piper.calibration.geometry import layout
    names = [None]*A.n
    for k, sl in list(layout(A.p0['model'], A.p0['level'])[0].items()) + list(A.extra.items()):
        for i, j in enumerate(range(sl.start, sl.stop)): names[j] = f'{k}[{i}]'
    return names


def center_of(A):
    c = np.zeros(A.n)
    if 'intrinsics' in A.extra:
        D0 = np.asarray(A.train[0]['_data'][3], float).ravel(); c[A.extra['intrinsics']] = [0, 0, 0, 0, D0[0], D0[1], D0[4] if D0.size > 4 else 0.]
    return c


def sandwich(A, nh, x, rows):
    """(V, Sigma_b, image noise [A, B], Laplace) at parameters x on the given training rows."""
    from ras.robots.piper.calibration.geometry import _project
    pa = A.unpack(x); ex = {}
    for i, r in enumerate(rows): ex.setdefault((r['camera_session'], r['case_group']), []).append(i)
    Jp = A.jac(x, rows); rs = A.resid(x, rows); C0 = A.cams(x, [rows[v[0]] for v in ex.values()]); T = []
    for (key, idx), c0 in zip(ex.items(), C0):
        rr = [rows[i] for i in idx]
        def res(v, c0=c0, rr=rr):
            c = c0 @ nh.pose(v)
            return np.concatenate([(_project(np.linalg.inv(c) @ nh.M.board_pose(r, pa), r['_data'][0], *nh.M.intrinsics(r, pa)) - r['_data'][1]).ravel() for r in rr])
        Jx = np.stack([(res(1e-6*np.eye(6)[j]) - res(-1e-6*np.eye(6)[j]))/2e-6 for j in range(6)], axis=1)
        T.append(dict(group=rr[0]['case_group'], e=np.concatenate([rs[i].ravel() for i in idx]), J=np.vstack([Jp[i] for i in idx]), Jx=Jx,
                      su=np.concatenate([np.full(rs[i].size, A.noise(rows[i])) for i in idx]),
                      board=np.concatenate([np.full(rs[i].size, 0 if rows[i]['board'] == 'A' else 1) for i in idx])))
    rss = [0., 0.]; dof = [0., 0.]; XI = {}; MI = {}
    for t in T:
        xi = np.linalg.lstsq(t['Jx'], -t['e'], rcond=None)[0]; r = t['e'] + t['Jx'] @ xi; t['xi'] = xi
        for b in (0, 1):
            m = t['board'] == b
            if m.any(): rss[b] += r[m] @ r[m]; dof[b] += m.sum() - 6*m.sum()/len(r)
    spx = [math.sqrt(rss[b]/dof[b]) if dof[b] > 0 else 1.0 for b in (0, 1)]
    for t in T:
        s2 = np.where(t['board'] == 0, spx[0], spx[1])**2; JtJi = np.linalg.inv(t['Jx'].T @ t['Jx'])
        XI.setdefault(t['group'], []).append(t['xi']); MI.setdefault(t['group'], []).append(JtJi @ (t['Jx'].T*s2) @ t['Jx'] @ JtJi)
    G = np.asarray([np.mean(v, 0) for v in XI.values()]); corr = np.mean([np.sum(v, 0)/len(v)**2 for v in MI.values()], 0)
    w, U = np.linalg.eigh(np.cov(G.T) - corr); Sb = U @ np.diag(np.maximum(w, 1e-12)) @ U.T
    by = {}
    for t in T: by.setdefault(t['group'], []).append(t)
    Am = np.diag(1/A.prior_sigma**2).copy(); Bm = np.zeros_like(Am)
    for ts in by.values():
        J = np.vstack([t['J'] for t in ts]); Jx = np.vstack([t['Jx'] for t in ts]); su = np.concatenate([t['su'] for t in ts])
        s2 = np.concatenate([np.where(t['board'] == 0, spx[0], spx[1])**2 for t in ts])
        C = np.diag(s2) + Jx @ Sb @ Jx.T; JW = J/(su**2)[:, None]; Am += J.T @ JW; Bm += JW.T @ C @ JW
    Ai = np.linalg.inv(Am); V = Ai @ Bm @ Ai
    return (V + V.T)/2, Sb, spx, Ai, int((w < 0).sum())


def campose_jac(A, nh, x, rows):
    H0 = A.cams(x, rows); hs = np.maximum(1e-7, 1e-4*A.prior_sigma); J = np.zeros((len(rows), 6, A.n))
    for j in range(A.n):
        e = np.zeros(A.n); e[j] = hs[j]; Cp = A.cams(x + e, rows); Cm = A.cams(x - e, rows)
        for i in range(len(rows)): J[i, :, j] = (nh.se3_log(np.linalg.inv(H0[i]) @ Cp[i]) - nh.se3_log(np.linalg.inv(H0[i]) @ Cm[i]))/(2*hs[j])
    return H0, J


def hold_reps(A):
    hk = {}
    for i, r in enumerate(A.hold): hk.setdefault((r['camera_session'], r['case_group']), i)
    return [A.hold[i] for i in hk.values()]


def cmd_cov(a, r2s, nh):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); summary = {}
    for side in ARMS:
        t0 = time.time(); A = r2s.Arm(side); x = A.x0.copy()
        hold = nh.grp_rms(A.hold, nh.err(A, A.hold, x)); stored = (A.arm.get('holdout', {}).get('wrist') or {}).get('corner_rms_px')
        if stored is not None and abs(hold - stored) > 0.01: raise SystemExit('%s: 复算留出误差 %.4f 与存档 %.4f 不一致，代码版本不对' % (side, hold, stored))
        V, Sb, spx, Ai, neg = sandwich(A, nh, x, A.train)
        _, Jh = campose_jac(A, nh, x, hold_reps(A))
        sd = lambda P: dict(rot_mrad=1e3*math.sqrt(np.mean([np.trace(c[:3, :3]) for c in np.einsum('iaj,jk,ibk->iab', Jh, P, Jh)])),
                            pos_mm=1e3*math.sqrt(np.mean([np.trace(c[3:, 3:]) for c in np.einsum('iaj,jk,ibk->iab', Jh, P, Jh)])))
        np.savez(out / f'cov_{side}.npz', names=np.asarray(names_of(A)), x_map=x, prior_sigma=A.prior_sigma, V_actual=V, V_laplace=Ai, Sigma_b=Sb,
                 model=np.asarray(A.p0['model']), level=np.asarray(A.p0['level']))
        summary[side] = dict(model=A.p0['model'], level=A.p0['level'], selected=A.arm['selected'], n_params=int(A.n), train_poses=len({r['case_group'] for r in A.train}),
                             holdout_px_pose_mean=hold, holdout_px_stored=stored, image_noise_px_per_coord=dict(A=spx[0], B=spx[1]), corner_sigma_used=A.sig,
                             pose_bias_Sigma_b=dict(rot_mrad=1e3*math.sqrt(np.trace(Sb[:3, :3])), pos_mm=1e3*math.sqrt(np.trace(Sb[3:, 3:])), negative_eigs_clipped=neg),
                             wrist_camera_pose_sd_at_holdout=dict(sandwich=sd(V), laplace=sd(Ai)), sec=round(time.time() - t0, 1))
        print(side, json.dumps(summary[side], ensure_ascii=False), flush=True)
    summary['definition'] = __doc__.split('cov：')[1].split('check：')[0].strip()
    summary['solve'] = str(Path(a.solve).resolve())
    (out / 'cov_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')


def cmd_check(a, r2s, nh):
    from scipy.optimize import least_squares
    out = Path(a.out); res = {}
    for side in a.sides:
        A = r2s.Arm(side); ps = A.prior_sigma; center = center_of(A); hrows = hold_reps(A)
        def half(rows):
            w = np.concatenate([np.full(2*len(r['_data'][0]), 1/A.noise(r)) for r in rows])
            fun = lambda y: np.r_[np.concatenate([v.ravel() for v in nh.M.errors(A.g, rows, A.unpack(center + y*ps))])*w, y]
            s = least_squares(fun, (A.x0 - center)/ps, method='trf', x_scale='jac', max_nfev=80, xtol=1e-11, ftol=1e-11); x = center + s.x*ps
            V, Sb, _, Ai, _ = sandwich(A, nh, x, rows); C, Jh = campose_jac(A, nh, x, hrows)
            return dict(C=C, Jh=Jh, V=V, L=Ai)
        groups = sorted({r['case_group'] for r in A.train}); recs = []
        for seed in a.seeds:
            rng = np.random.Generator(np.random.PCG64(seed))
            for k in range(a.splits):
                t0 = time.time(); perm = rng.permutation(len(groups)); ha = {groups[i] for i in perm[:len(groups)//2]}
                p = half([r for r in A.train if r['case_group'] in ha]); q = half([r for r in A.train if r['case_group'] not in ha])
                d = [nh.se3_log(np.linalg.inv(ca) @ cb) for ca, cb in zip(p['C'], q['C'])]; rec = dict(seed=seed, k=k)
                for nm in ('V', 'L'):
                    covs = [ja @ p[nm] @ ja.T + jb @ q[nm] @ jb.T for ja, jb in zip(p['Jh'], q['Jh'])]
                    rec['T_' + nm] = float(np.mean([u @ np.linalg.solve(c, u)/6 for u, c in zip(d, covs)]))
                rec.update(obs_rot_mrad=1e3*math.sqrt(np.mean([u[:3] @ u[:3] for u in d])), obs_pos_mm=1e3*math.sqrt(np.mean([u[3:] @ u[3:] for u in d])), sec=round(time.time() - t0, 1))
                recs.append(rec); print(side, json.dumps(rec), flush=True)
        T = np.array([r['T_V'] for r in recs]); TL = np.array([r['T_L'] for r in recs]); n = len(T); inside = int(((T >= .5) & (T <= 2)).sum())
        res[side] = dict(n=n, T_median=float(np.median(T)), T_iqr=np.percentile(T, [25, 75]).tolist(), in_0p5_2=inside, TL_median=float(np.median(TL)),
                         passed=bool(inside >= math.ceil(.75*n) and .7 <= np.median(T) <= 1.5), splits=recs)
        print(side, {k: v for k, v in res[side].items() if k != 'splits'}, flush=True)
    res['criterion'] = '至少 75% 的划分 T 在 0.5–2，且 T 中位数在 0.7–1.5（2026-11-26 事先约定：24 次中 >= 18 次）'
    out.mkdir(parents=True, exist_ok=True); f = out / 'covcheck_summary.json'; old = json.loads(f.read_text()) if f.is_file() else {}; old.update(res); f.write_text(json.dumps(old, ensure_ascii=False, indent=1) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=('cov', 'check')); ap.add_argument('--solve', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--roboras', default=str(HERE.parent)); ap.add_argument('--code', default=str(HERE.parent / 'core'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[101, 202, 303]); ap.add_argument('--splits', type=int, default=8); ap.add_argument('--sides', nargs='+', default=list(ARMS))
    a = ap.parse_args(); r2s, nh = setup(a.roboras, a.code, a.solve)
    (cmd_cov if a.mode == 'cov' else cmd_check)(a, r2s, nh)


if __name__ == '__main__':
    sys.exit(main())
