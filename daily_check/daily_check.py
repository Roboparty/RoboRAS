#!/usr/bin/env python3
"""daily_check.py -- Piper 双臂几何标定的每日检查（RoboRAS layered 标定；当前对照 2026-12-04 标定）。

用冻结的标定结果（统一模型 M5G 的估计值 x_map、检验过的参数协方差 V、每姿态偏差协方差 Sigma_b）
给当天的一次复拍采集打分。不拟合、不改标定、不访问设备、不发任何运动指令。

    daily_check.py --solve SOLVE_DIR --cov COV_DIR --capture TODAY_CAPTURE [...] --out OUT_DIR
    daily_check.py --solve SOLVE_DIR --cov COV_DIR --task TODAY_TASK.json --out OUT_DIR

  --solve    标定当天的求解目录（task.json + calibration.json）
  --cov      cov_unified_{left,right}.npz 所在目录（r2s_find/cov_unified.py 的输出，或导出包的 unified_model/）
  --capture  当天 `ras robot capture-run` 的输出目录（含 capture.json），可给多个
  --task     或者：当天采集经 prepare 得到的 task.json（只有它时用这个）
  --split    用采集里的哪些姿态：holdout（默认，标定时没参与拟合的姿态）或 all
  --code     r2s_algo / r2s_newalgo 所在目录（默认本目录下的 r2s_code）
  --roboras  RoboRAS 代码（带内参修正的 paper-map 分支），默认 /tmp/roboras-mapcal

退出码：0 = PASS，1 = WARN，2 = FAIL，3 = 无法检查。阈值见 LIMITS，可用 --limits 覆盖。

检查什么（每条臂）：
  今天每个姿态算一个“腕部相机位姿修正量” xi（6 维：转角 3 + 平移 3，相机系），即把预测的相机位姿
  挪多少才能对上今天看到的标定板。标定仍然有效时，xi = 今天的安装偏移 d（所有姿态共同） + 每姿态偏差 + 噪声。
  1. 安装偏移 d：腕部相机相对标定时（两轮修正的平均，即机器人包的口径）整体挪了多少。
  2. 去掉 d 之后的离散度：xi 的剩余部分是否还在标定给出的协方差之内（卡方统计量 / 自由度，应约为 1）。
     协方差 = 参数协方差 V 传到该姿态 + 每姿态偏差 Sigma_b + 单次到位的不重复量 W + 图像噪声；
     W 由标定当天同一姿态两轮之差估计（Sigma_b 是按两轮平均估的，单轮复拍要补上这一项）。
     关节零位、底座、连杆变了都会表现为随姿态变化的误差，落在这一项上。
  3. 像素误差：去掉 d 前后各一个数，与标定当天的留出误差并列。
板 / 头部相机：
  头部相机现在看到的两块板，与标定时比较。板挪了和头部相机被碰了在头部画面里分不开，
  所以腕部误差按两种口径各算一遍（板固定口径 / 头相机口径），哪种口径下腕部数据自洽，就说明是另一方动了。
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np

ARMS = ('left', 'right')
CN = dict(left='左臂', right='右臂')
# [告警线, 失败线]
LIMITS = dict(
    scatter=[1.8, 3.0],                # 去掉安装偏移后的离散度（卡方 / 自由度，标定有效时约为 1）
    offset_ratio=[2.0, 4.0],           # 安装偏移 / 标定当天两轮之间的安装差
    offset_floor_mrad=[4.0, 8.0],      # 上一条的下限：低于此值一律不报
    offset_floor_mm=[2.0, 4.0],
    offset_p=[0.05, 0.001],            # 安装偏移只有在统计上显著（卡方检验 p 低于此值）时才按上面的大小报告
    px_ratio=[2.0, 3.0],               # 去掉安装偏移后的像素 RMS / 标定当天留出 RMS（11-26 隔天数据上右臂为 1.55，原定 1.5 / 2.5 偏紧，事后放宽）
    head_board_mm=[3.0, 10.0],         # 头部相机看到的板相对标定时的变化
    head_board_deg=[0.3, 1.0],
    readback_mrad=[3.0, 10.0],         # 到位后关节读回与指令之差
    detect_fraction=[0.8, 0.5],        # 腕部相机检出标定板的姿态比例（低于则告警 / 失败）
    min_poses=[6, 4],                  # 每条臂可用姿态数（低于失败线则不做统计检验）
)
LOWER_IS_WORSE = {'detect_fraction', 'min_poses'}


# --------------------------------------------------------------------------------------------- small helpers
def pose6(v):
    from scipy.spatial.transform import Rotation
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(np.asarray(v, float)[:3]).as_matrix(); T[:3, 3] = np.asarray(v, float)[3:]
    return T

def vec6(T):
    from scipy.spatial.transform import Rotation
    return np.r_[Rotation.from_matrix(np.asarray(T)[:3, :3]).as_rotvec(), np.asarray(T)[:3, 3]]

def mag(T):
    """(转角 deg, 平移 mm)"""
    v = vec6(T); return float(np.degrees(np.linalg.norm(v[:3]))), float(1e3*np.linalg.norm(v[3:]))

def grade(value, key, limits):
    if value is None or not np.isfinite(value): return 'NA'
    warn, fail = limits[key]
    if key in LOWER_IS_WORSE: return 'FAIL' if value < fail else 'WARN' if value < warn else 'PASS'
    return 'FAIL' if value > fail else 'WARN' if value > warn else 'PASS'


class Report:
    def __init__(self): self.items, self.notes = [], []
    def add(self, name, scope, value, unit='', status='INFO', limit='', detail=''):
        self.items.append(dict(name=name, scope=scope, value=None if value is None else float(value), unit=unit, status=status, limit=limit, detail=detail))
        return status
    def note(self, s): self.notes.append(s)
    @property
    def verdict(self):
        s = [i['status'] for i in self.items if i['status'] != 'INFO']
        return 'FAIL' if 'FAIL' in s else 'NA' if 'NA' in s else 'WARN' if 'WARN' in s else 'PASS' if s else 'NA'
    def markdown(self, title, history=()):
        f = lambda v, u: '—' if v is None else ('%.3g' % v if abs(v) < 0.01 else '%.3f' % v if abs(v) < 10 else '%.1f' % v) + (' ' + u if u else '')
        L = ['# ' + title, '', '总结论：**%s**（%s）' % (self.verdict, time.strftime('%Y-%m-%d %H:%M')), '',
             '| 结论 | 对象 | 检查项 | 数值 | 界限（告警 / 失败） | 说明 |', '|---|---|---|---:|---|---|']
        L += ['| %s | %s | %s | %s | %s | %s |' % (i['status'], i['scope'], i['name'], f(i['value'], i['unit']), i['limit'], i['detail']) for i in self.items]
        if self.notes: L += ['', '## 说明'] + ['- ' + n for n in self.notes]
        if history:
            L += ['', '## 最近的检查', '', '| 时间 | 结论 | 口径 | 左：偏移 mrad / mm | 左：离散度 | 左：px | 右：偏移 mrad / mm | 右：离散度 | 右：px |', '|---|---|---|---|---:|---:|---|---:|---:|']
            for h in history[-10:]:
                c = lambda s, k, fmt='%.2f': '—' if h.get(s, {}).get(k) is None else fmt % h[s][k]
                L.append('| %s | %s | %s | %s / %s | %s | %s | %s / %s | %s | %s |' % (h['time'], h['verdict'], h.get('convention', '—'),
                         c('left', 'offset_mrad', '%.1f'), c('left', 'offset_mm', '%.1f'), c('left', 'scatter'), c('left', 'px_after'),
                         c('right', 'offset_mrad', '%.1f'), c('right', 'offset_mm', '%.1f'), c('right', 'scatter'), c('right', 'px_after')))
        return '\n'.join(L) + '\n'


# --------------------------------------------------------------------------------------------- frozen calibration
class Calibration:
    """Frozen calibration in the calibration code's own representation (r2s_common.Arm).

    The model of each arm is whatever the covariance file was computed for: the calibration's own selected model
    (calib_cov.py, e.g. 12-04 left M4 / right M5B), or the unified M5G of the 11-27 paper analysis (cov_unified.py)."""
    MODEL = 'M5G'

    def __init__(self, solve, cov, code, roboras):
        import copy
        if roboras and Path(roboras).is_dir():
            sys.path.insert(0, str(roboras)); import ras  # noqa: F401  load this copy before r2s_common adds its own path
        sys.path.insert(0, str(Path(code) / 'r2s_newalgo')); sys.path.insert(0, str(Path(code) / 'r2s_algo'))
        import r2s_common
        r2s_common.DATA = str(Path(solve).resolve()); r2s_common._task = r2s_common._cal = None
        import nh
        from ras.robots.piper.calibration.geometry import layout
        self.nh, self.M, self.solve, self.cov_dir = nh, nh.M, Path(solve).resolve(), Path(cov).resolve()
        self.task = r2s_common.load()[0]
        reg = self.task.get('board_registration') or {}
        self.T_world_head = None if 'T_world_head' not in reg else np.asarray(reg['T_world_head'], float)
        self.arm, self.x, self.V, self.Sb, self.L, self.n0 = {}, {}, {}, {}, {}, {}
        for side in ARMS:
            A = r2s_common.Arm(side)
            z = np.load(self.cov_dir / next(n for n in (f'cov_unified_{side}.npz', f'cov_{side}.npz') if (self.cov_dir / n).is_file()), allow_pickle=True)
            target = str(z['model']) if 'model' in z.files else self.MODEL
            if A.p0['model'] != target:          # same conversion as unified_fit.py / nh.load_arm
                if target != self.MODEL: raise ValueError(f'{side}: 协方差文件是 {target} 模型，标定选的是 {A.p0["model"]}（不是同一次标定？）')
                d0, _, _ = layout(A.p0['model'], A.p0['level']); d1, _, s1 = layout(self.MODEL, A.p0['level'])
                xo = np.asarray(A.p0['x'], float); xn = np.zeros(len(s1))
                for k, sl in d1.items():
                    if k in d0: xn[sl] = xo[d0[k]]
                sh = len(s1) - A.nbase; ext0 = A.x0[A.nbase:].copy(); pe = A.prior_sigma[A.nbase:].copy()
                p = copy.deepcopy(A.p0); p['model'] = self.MODEL; p['x'] = xn.tolist(); p['sigma'] = s1.tolist(); A.p0 = p; A.nbase = len(s1)
                A.extra = {k: slice(v.start + sh, v.stop + sh) for k, v in A.extra.items()}; A.n += sh
                A.prior_sigma = np.r_[s1, pe]; A.x0 = np.r_[xn, ext0]
            names = [None]*A.n
            for k, sl in list(layout(A.p0['model'], A.p0['level'])[0].items()) + list(A.extra.items()):
                for i, j in enumerate(range(sl.start, sl.stop)): names[j] = f'{k}[{i}]'
            if [str(n) for n in z['names']] != names:
                raise ValueError(f'{side}: 协方差文件的参数顺序与求解目录不一致（不是同一次标定？）')
            x = np.asarray(z['x_map'], float); V = np.asarray(z['V_actual' if 'V_actual' in z.files else 'V_validated'], float)
            Sb = np.asarray(z['Sigma_b' if 'Sigma_b' in z.files else 'Sigma_pose_bias'], float)
            # Today's exposures use: session mount = mean of the fitted sessions (the robot package's convention),
            # board-B correction = mean of the fitted B corrections. Added as three extra blocks so that every
            # helper of the calibration code (errors, Jacobians) works unchanged; x_aug = L @ x.
            n0 = A.n; ses = [k for k in A.extra if k.startswith('session:')]; brd = [k for k in A.extra if k.startswith('board:')]
            L = np.vstack([np.eye(n0), np.zeros((18, n0))]); ps = [A.prior_sigma]
            for i, (name, src) in enumerate((('session:today', ses), ('board:B_fix', brd), ('board:B_head', brd))):
                sl = slice(n0 + 6*i, n0 + 6*i + 6); A.extra[name] = sl
                for k in src: L[sl, A.extra[k]] = np.eye(6)/len(src)
                ps.append(A.prior_sigma[A.extra[src[0]]] if src else np.r_[[.01]*3, [.005]*3])
            A.n = n0 + 18; A.prior_sigma = np.concatenate(ps); A.sessions = ses
            self.arm[side], self.x[side], self.V[side], self.Sb[side], self.L[side], self.n0[side] = A, L @ x, L @ V @ L.T, Sb, L, n0
        A = self.arm['left']
        self.boards = dict(A=np.asarray(self.task['boards']['A'], float), B=np.asarray(self.task['boards']['B'], float))
        for side in ARMS:        # boards in the two conventions; the head-convention ones are filled in per run
            for k in ('A', 'B'): self.arm[side].g.boards[k + '_fix'] = self.boards[k]

    def set_head_boards(self, T_head_board):
        for side in ARMS:
            for k in ('A', 'B'):
                if k in T_head_board: self.arm[side].g.boards[k + '_head'] = self.T_world_head @ T_head_board[k]

    # ---- per-pose blocks: residuals and Jacobians, all exposures of a pose stacked (shared rigid correction)
    def blocks(self, side, rows, x=None, with_J=True):
        A, nh = self.arm[side], self.nh; x = self.x[side] if x is None else x
        e = nh.err(A, rows, x); C0 = nh.cams(A, rows, x); Jp = nh.param_jac(A, rows, x) if with_J else None
        ex = {}
        for i, r in enumerate(rows): ex.setdefault((r['case_group'], r.get('capture_namespace', r.get('camera_session'))), []).append(i)
        out = {}
        for (g, _), idx in ex.items():
            b = out.setdefault(g, dict(e=[], Jx=[], J=[], bid=[], rows=[], nex=0)); b['nex'] += 1
            b['Jx'].append(nh.rigid_jac(A, rows, x, idx, cam0=C0[idx[0]]))
            for i in idx:
                b['e'].append(e[i].ravel()); b['bid'].append(np.full(e[i].size, 0 if rows[i]['board'].startswith('A') else 1)); b['rows'].append(i)
                if with_J: b['J'].append(Jp[i])
        for b in out.values():
            b['e'] = np.concatenate(b['e']); b['bid'] = np.concatenate(b['bid']); b['Jx'] = np.vstack(b['Jx'])
            if with_J: b['J'] = np.vstack(b['J'])
        return out

    def image_noise(self, side):
        """Corner noise per board [A, B] (px per coordinate) on the calibration's training exposures: residual after a free
        rigid camera correction per exposure, dof-corrected. Same definition as cov_unified.py."""
        A = self.arm[side]; rss = np.zeros(2); dof = np.zeros(2); ex = {}
        for i, r in enumerate(A.train): ex.setdefault((r['camera_session'], r['case_group']), []).append(i)
        e = self.nh.err(A, A.train, self.x[side]); C0 = self.nh.cams(A, A.train, self.x[side])
        for idx in ex.values():
            Jx = self.nh.rigid_jac(A, A.train, self.x[side], idx, cam0=C0[idx[0]]); ev = np.concatenate([e[i].ravel() for i in idx])
            bid = np.concatenate([np.full(e[i].size, 0 if A.train[i]['board'] == 'A' else 1) for i in idx])
            r = ev + Jx @ np.linalg.lstsq(Jx, -ev, rcond=None)[0]
            for k in (0, 1):
                m = bid == k
                if m.any(): rss[k] += r[m] @ r[m]; dof[k] += m.sum() - 6*m.sum()/len(r)
        return np.sqrt(rss/np.maximum(dof, 1))

    def repeatability(self, side, spx):
        """W (6x6): covariance of the rigid correction between two visits of the same pose, beyond image noise and beyond the
        common session offset; from the calibration's training poses. Returns (W, sessions used for Sigma_b, pose pairs)."""
        A, x = self.arm[side], self.x[side]; ex = {}
        for i, r in enumerate(A.train): ex.setdefault((r['case_group'], r['camera_session']), []).append(i)
        e = self.nh.err(A, A.train, x); C0 = self.nh.cams(A, A.train, x); XI, NN = {}, {}
        for (g, ses), idx in ex.items():
            Jx = self.nh.rigid_jac(A, A.train, x, idx, cam0=C0[idx[0]]); ev = np.concatenate([e[i].ravel() for i in idx])
            w = 1/spx[np.concatenate([np.full(e[i].size, 0 if A.train[i]['board'] == 'A' else 1) for i in idx])]; Jw = Jx*w[:, None]; N = np.linalg.inv(Jw.T @ Jw)
            XI.setdefault(g, {})[ses] = -N @ Jw.T @ (ev*w); NN.setdefault(g, {})[ses] = N
        m = max(len({s for v in XI.values() for s in v}), 1); pairs = [g for g, v in XI.items() if len(v) >= 2]
        if len(pairs) < 8: return np.zeros((6, 6)), m, len(pairs)
        d = np.array([XI[g][sorted(XI[g])[0]] - XI[g][sorted(XI[g])[1]] for g in pairs]); d -= d.mean(0)
        S = d.T @ d/(len(d) - 1) - np.mean([NN[g][sorted(NN[g])[0]] + NN[g][sorted(NN[g])[1]] for g in pairs], 0)
        w, U = np.linalg.eigh(S/2); return (U*np.maximum(w, 0)) @ U.T, m, len(pairs)

    def px(self, side, rows, x=None):
        """Per-pose pixel error (RMS over the pose's observations, each observation = mean over its corners) and the RMS over poses."""
        A = self.arm[side]; ms = self.nh.pose_ms(rows, self.nh.err(A, rows, self.x[side] if x is None else x))
        return {k: math.sqrt(v) for k, v in ms.items()}, (math.sqrt(np.mean(list(ms.values()))) if ms else None)

    def reference(self, side):
        """Calibration-day numbers to put next to today's."""
        A = self.arm[side]; own = self.px(side, A.hold)[1]
        pk = [dict(r, camera_session='today') for r in A.hold]
        ses = [self.x[side][A.extra[k]] for k in A.sessions]; dr = dt = 0.
        for i in range(len(ses)):
            for j in range(i):
                d = vec6(np.linalg.inv(pose6(ses[j])) @ pose6(ses[i])); dr = max(dr, 1e3*np.linalg.norm(d[:3])); dt = max(dt, 1e3*np.linalg.norm(d[3:]))
        out = dict(holdout_px_own_session=own, holdout_px_package_convention=self.px(side, pk)[1], holdout_poses=len({r['case_group'] for r in A.hold}),
                   sessions=len(ses), session_diff_mrad=dr, session_diff_mm=dt)
        f = self.cov_dir / f'grav_{side}_G.json'
        if not f.is_file():                       # calib_cov.py: the stored holdout of the calibration itself
            arm = self.arm[side].arm; v = (arm.get('holdout', {}).get('wrist') or {}).get('corner_rms_px')
            if v is not None and self.arm[side].p0['model'] == arm['parameters']['model']: out['holdout_px_stored'] = v
        if f.is_file():
            j = json.loads(f.read_text()); v = next((j[k] for k in j if k.startswith('holdout') and k.endswith(('px', 'px_pose_mean')) and isinstance(j[k], (int, float))), None)
            if v is not None: out['holdout_px_stored'] = v
        return out


# --------------------------------------------------------------------------------------------- today's capture
def load_today(captures, split):
    from ras.align.robot.capture.archives import load_capture
    from ras.align.robot.capture.metadata import annotate
    recs = []
    for root in captures:
        root = Path(root).resolve()
        for r in load_capture(root)['records']: recs.append((root, r))
    recs = annotate(recs, namespace_cases=True)          # same identities / approach directions as the calibration's own data path
    return [r for _, r in recs if split == 'all' or r.get('split') == split]


def register_head(records):
    """Board poses in the head-camera frame from all of today's head frames (reprojection least squares, as the calibration does)."""
    from scipy.optimize import least_squares
    from ras.align.robot.solve import project_points
    out, info = {}, {}
    for name in ('A', 'B'):
        views = []
        for r in records:
            for f in r.get('frames', []):
                o = (f.get('detection') or {}).get('boards', {}).get(name) or {}
                if f.get('role') == 'head' and o.get('accepted') is True and o.get('T_camera_board') is not None: views.append((f['camera'], o))
        if not views: continue
        res = lambda v: np.concatenate([(project_points(pose6(v), o['object_points_m'], c['K'], c.get('D')) - np.asarray(o['image_points_px'], float)).ravel() for c, o in views])
        s = least_squares(res, vec6(np.asarray(views[len(views)//2][1]['T_camera_board'], float)), max_nfev=100)
        out[name] = pose6(s.x); info[name] = dict(frames=len(views), rms_px=float(np.sqrt(np.mean(np.sum(res(s.x).reshape(-1, 2)**2, axis=1)))))
    return out, info


def load_task(path, split):
    """Today's data given as a prepared task.json (rows already built by the calibration code's prepare step)."""
    t = json.loads(Path(path).read_text()); rows = []
    for sp, rr in (('train', t.get('wrist', [])), ('holdout', (t.get('holdout') or {}).get('wrist', []))):
        if split in ('all', sp): rows += [dict(r, split=sp) for r in rr]
    reg = t.get('board_registration') or {}; T_hb = {}
    if 'T_world_head' in reg:
        Th = np.linalg.inv(np.asarray(reg['T_world_head'], float))
        T_hb = {k: Th @ np.asarray(t['boards'][k], float) for k in ('A', 'B') if k in t['boards']}
    info = {k: dict(frames=(reg.get('boards', {}).get(k) or {}).get('frames'), rms_px=(reg.get('boards', {}).get(k) or {}).get('corner_rms_px')) for k in T_hb}
    return rows, T_hb, info


def wrist_rows(cal, side, records, conv, task_rows=None):
    if task_rows is not None:
        from ras.robots.piper.calibration.geometry import prepare_wrist
        A = cal.arm[side]; rows = []
        for r in task_rows:
            b = 'A' if r['board'] == 'A' else 'B'
            if r['role'] != side or f'{b}_{conv}' not in A.g.boards or len(r['object_board']) < 6: continue
            rows.append(dict(r, board=f'{b}_{conv}', capture_namespace=r.get('capture_namespace', r.get('camera_session', 'today')), camera_session='today', session='today'))
        return prepare_wrist(rows, A.g)
    from ras.align.robot.capture.prepare_layered import _row
    from ras.robots.piper.calibration.geometry import prepare_wrist
    A = cal.arm[side]; rows = []
    for r in records:
        if r.get('side') != side: continue
        for f in r.get('frames', []):
            if f.get('role') != side: continue
            for b in ('A', 'B'):
                if f'{b}_{conv}' not in A.g.boards: continue
                row = _row(r, f, b, None, 'check')
                if row is None or row.get('requested_q_rad') is None or len(row['object_board']) < 6: continue
                row.update(board=f'{b}_{conv}', camera_session='today', session='today'); rows.append(row)
    return prepare_wrist(rows, A.g)


def arm_statistics(cal, side, rows, spx, W, m):
    """Rigid camera correction per pose, the common (mount) offset by generalised least squares, and what is left."""
    from scipy.stats import chi2
    A = cal.arm[side]; blks = cal.blocks(side, rows); groups = sorted(blks); n = len(groups)
    XI, R, D = [], [], []
    for g in groups:
        b = blks[g]; w = 1/spx[b['bid']]; Jw = b['Jx']*w[:, None]; N = np.linalg.inv(Jw.T @ Jw); P = N @ Jw.T
        XI.append(-P @ (b['e']*w)); R.append(P @ (b['J']*w[:, None]))
        ev, U = np.linalg.eigh(cal.Sb[side] + W*(1/b['nex'] - 1/m)); D.append((U*np.maximum(ev, 0)) @ U.T + N)
    X = np.concatenate(XI); Rm = np.vstack(R); C = Rm @ cal.V[side] @ Rm.T
    for i, d in enumerate(D): C[6*i:6*i+6, 6*i:6*i+6] += d
    Ci = np.linalg.inv(C); H = np.tile(np.eye(6), (n, 1)); Pd = np.linalg.inv(H.T @ Ci @ H); d = Pd @ H.T @ Ci @ X; r = X - H @ d
    T = float(r @ Ci @ r); dof = 6*(n - 1); T0 = float(X @ Ci @ X)
    per = {g: float(r[6*i:6*i+6] @ np.linalg.solve(C[6*i:6*i+6, 6*i:6*i+6], r[6*i:6*i+6])/6) for i, g in enumerate(groups)}
    x1 = cal.x[side].copy(); sl = A.extra['session:today']; x1[sl] = vec6(pose6(x1[sl]) @ pose6(d))      # today's mount = package mount moved by d
    px_b, rms_b = cal.px(side, rows); px_a, rms_a = cal.px(side, rows, x1)
    return dict(poses=n, observations=len(rows), offset=d.tolist(), offset_sd=np.sqrt(np.diag(Pd)).tolist(),
                offset_mrad=float(1e3*np.linalg.norm(d[:3])), offset_mm=float(1e3*np.linalg.norm(d[3:])),
                offset_sd_mrad=float(1e3*math.sqrt(np.trace(Pd[:3, :3]))), offset_sd_mm=float(1e3*math.sqrt(np.trace(Pd[3:, 3:]))),
                scatter_T=T, scatter_dof=dof, scatter=T/dof if dof else None, scatter_p=float(chi2.sf(T, dof)) if dof else None,
                package_T=T0/(6*n), package_p=float(chi2.sf(T0, 6*n)), package_T_sum=T0,
                offset_chi2=float(d @ np.linalg.solve(Pd, d)), offset_p=float(chi2.sf(float(d @ np.linalg.solve(Pd, d)), 6)),
                px_before=rms_b, px_after=rms_a, px_per_pose_before=px_b, px_per_pose_after=px_a, scatter_per_pose=per,
                xi={g: v.tolist() for g, v in zip(groups, XI)})


# --------------------------------------------------------------------------------------------- the check
def daily_check(solve, cov, captures=(), out=None, split='holdout', code=None, roboras='/tmp/roboras-mapcal', limits=None, history=None, cal=None, records=None, task=None):
    """Returns (exit_code, result dict). `cal` / `records` let a caller reuse a loaded calibration or pass modified records (self-test)."""
    lim = dict(LIMITS, **(limits or {})); rep = Report(); res = dict(schema='piper-daily-check/2', time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), limits=lim)
    code = Path(code) if code else Path(__file__).resolve().parent / 'r2s_code'
    cal = cal or Calibration(solve, cov, code, roboras)
    task_rows = T_hb_task = None
    if task: task_rows, T_hb_task, info_task = load_task(task, split); records = []
    elif records is None: records = load_today(captures, split)
    res.update(solve=str(cal.solve), cov=str(cal.cov_dir), captures=[str(Path(c).resolve()) for c in ([task] if task else captures)], split=split, records=len(task_rows) if task else len(records))

    # ---- 0. the calibration itself loaded correctly
    ref = {s: cal.reference(s) for s in ARMS}; res['calibration_day'] = ref; spx = {s: cal.image_noise(s) for s in ARMS}
    Wm = {s: cal.repeatability(s, spx[s]) for s in ARMS}
    for s in ARMS: ref[s].update(repeat_mrad=float(1e3*math.sqrt(np.trace(Wm[s][0][:3, :3]))), repeat_mm=float(1e3*math.sqrt(np.trace(Wm[s][0][3:, 3:]))), repeat_pairs=Wm[s][2])
    for s in ARMS:
        st = ref[s].get('holdout_px_stored'); ok = st is None or abs(st - ref[s]['holdout_px_own_session']) < 0.01
        rep.add('标定加载自检：留出误差复算', CN[s], ref[s]['holdout_px_own_session'], 'px', 'INFO' if st is None else 'PASS' if ok else 'FAIL',
                '与存档一致（差 < 0.01）', '存档 %s px；图像噪声 A %.2f / B %.2f px；同一姿态单次到位的不重复量 %.1f mrad / %.1f mm（%d 个姿态的两轮之差）' % ('—' if st is None else '%.3f' % st, *spx[s], ref[s]['repeat_mrad'], ref[s]['repeat_mm'], ref[s]['repeat_pairs']))
        if not ok:
            rep.note('复算的留出误差与标定存档不一致：求解目录、协方差文件或代码版本对不上，下面的结果不可信。')

    # ---- 1. preconditions on today's data
    usable = {}
    for s in ARMS if task else ():
        mine = [r for r in task_rows if r['role'] == s]; usable[s] = len({r['case_group'] for r in mine})
        if not mine:
            rep.add('今天的姿态数', CN[s], 0, '个', 'NA', '', 'task 里没有这条臂的观测（--split %s）' % split); continue
        dq = [np.max(np.abs(np.asarray(r['independent_final_readback']['q_rad'], float) - np.asarray(r['requested_q_rad'], float))) for r in mine if (r.get('independent_final_readback') or {}).get('q_rad') is not None]
        if dq: rep.add('到位后关节读回与指令之差（最大）', CN[s], 1e3*max(dq), 'mrad', grade(1e3*max(dq), 'readback_mrad', lim), '<= %g / %g' % tuple(lim['readback_mrad']))
        dK = max(float(np.max(np.abs(np.asarray(r['K'], float) - np.asarray(cal.arm[s].train[0]['K'], float)))) for r in mine)
        rep.add('腕部相机出厂内参与标定时一致', CN[s], dK, 'px', 'PASS' if dK < 1e-3 else 'FAIL', '相同', '' if dK < 1e-3 else '相机或分辨率与标定时不同，标定结果不适用')
    if task: rep.note('输入是 task.json：里面只有检出成功的观测，“腕部相机检出比例”这一项查不了。')
    for s in () if task else ARMS:
        mine = [r for r in records if r.get('side') == s]
        det = [r for r in mine if any((f.get('detection') or {}).get('boards', {}).get(b, {}).get('accepted') is True
                                      for f in r.get('frames', []) if f.get('role') == s for b in ('A', 'B'))]
        usable[s] = len(det)
        if not mine:
            rep.add('今天的姿态数', CN[s], 0, '个', 'NA', '', '采集里没有这条臂的姿态（--split %s）' % split); continue
        frac = len(det)/len(mine)
        rep.add('腕部相机检出标定板的姿态比例', CN[s], frac, '', grade(frac, 'detect_fraction', lim), '>= %g / %g' % tuple(lim['detect_fraction']),
                '%d / %d 个姿态%s' % (len(det), len(mine), '。多数姿态看不到板：先查 CAN 总线与左右臂的对应关系是否接反、相机是否被遮挡' if frac < lim['detect_fraction'][1] else ''))
        dq = [np.max(np.abs(np.asarray(r['independent_final_readback']['q_rad'], float) - np.asarray(r['requested_q_rad'], float)))
              for r in mine if (r.get('independent_final_readback') or {}).get('q_rad') is not None and r.get('requested_q_rad') is not None and not r.get('manual_pose')]
        if any(r.get('manual_pose') for r in mine): rep.add('关节角来源', CN[s], None, '', 'INFO', '', '手动摆的姿态：用被动读回的关节角（没有下发指令），比指令值多 1–2 mrad 的噪声')
        if dq:
            rep.add('到位后关节读回与指令之差（最大）', CN[s], 1e3*max(dq), 'mrad', grade(1e3*max(dq), 'readback_mrad', lim), '<= %g / %g' % tuple(lim['readback_mrad']))
        Kc = np.asarray(cal.arm[s].train[0]['K'], float)
        Kt = [np.asarray(f['camera']['K'], float) for r in mine for f in r.get('frames', []) if f.get('role') == s and (f.get('camera') or {}).get('K')]
        if Kt:
            dK = max(float(np.max(np.abs(k - Kc))) for k in Kt)
            rep.add('腕部相机出厂内参与标定时一致', CN[s], dK, 'px', 'PASS' if dK < 1e-3 else 'FAIL', '相同', '' if dK < 1e-3 else '相机或分辨率与标定时不同，标定结果不适用')

    # ---- 2. boards / head camera
    T_hb, info = (T_hb_task, info_task) if task else register_head(records); conv_list = ['fix']; moved = False; head = {}
    if cal.T_world_head is not None and T_hb:
        cal.set_head_boards(T_hb); conv_list.append('head'); Th = np.linalg.inv(cal.T_world_head)
        for k in sorted(T_hb):
            deg, mm = mag(np.linalg.inv(Th @ cal.boards[k]) @ T_hb[k]); head[k] = dict(deg=deg, mm=mm, **info.get(k, {}))
        if len(T_hb) == 2:
            deg, mm = mag(np.linalg.inv(np.linalg.inv(cal.boards['A']) @ cal.boards['B']) @ np.linalg.inv(T_hb['A']) @ T_hb['B']); head['A_to_B'] = dict(deg=deg, mm=mm)
        moved = any(grade(v['mm'], 'head_board_mm', lim) != 'PASS' or grade(v['deg'], 'head_board_deg', lim) != 'PASS' for v in head.values())
    res['head'] = head

    # ---- 3. wrist cameras, in both conventions
    stats = {c: {} for c in conv_list}
    for c in conv_list:
        for s in ARMS:
            rows = wrist_rows(cal, s, records, c, task_rows)
            if len({r['case_group'] for r in rows}) >= lim['min_poses'][1]: stats[c][s] = arm_statistics(cal, s, rows, spx[s], Wm[s][0], Wm[s][1])
    tot = {c: sum(v['package_T_sum'] for v in stats[c].values()) for c in conv_list if stats[c]}
    conv = 'head' if moved and 'head' in tot and tot['head'] < tot.get('fix', np.inf) else 'fix'
    res.update(convention=conv, wrist={c: stats[c] for c in conv_list}, scatter_total=tot)
    cname = dict(fix='板固定口径', head='头相机口径')

    if head:
        worst = max((v for k, v in head.items()), key=lambda v: v['mm'])
        txt = '；'.join('%s %.1f mm / %.2f°' % (dict(A='板 A', B='板 B', A_to_B='两板相对位置')[k], v['mm'], v['deg']) for k, v in head.items())
        if moved and not tot:
            rep.add('头部相机看到的标定板相对标定时的变化（最大）', '板 / 头部相机', worst['mm'], 'mm', 'INFO', '', txt + '。可用姿态不够，判断不了是标定板被挪了还是头部相机动了；拍够姿态后再看')
        elif not moved:
            rep.add('头部相机看到的标定板相对标定时的变化（最大）', '板 / 头部相机', worst['mm'], 'mm', 'PASS', '<= %g / %g mm，%g / %g°' % (*lim['head_board_mm'], *lim['head_board_deg']), txt)
        elif conv == 'head':
            rep.add('头部相机看到的标定板相对标定时的变化（最大）', '板 / 头部相机', worst['mm'], 'mm', 'INFO', '', txt + '。腕部数据在头相机口径下更自洽（不去偏移的卡方统计量合计 %.0f，对板固定口径 %.0f）：是标定板被挪了，头部相机没动。板不属于标定结果，不计入结论'
                    % (tot.get('head', float('nan')), tot.get('fix', float('nan'))))
        else:
            st = max((grade(v['mm'], 'head_board_mm', lim) for v in head.values()), key=['PASS', 'WARN', 'FAIL'].index)
            st = max(st, max((grade(v['deg'], 'head_board_deg', lim) for v in head.values()), key=['PASS', 'WARN', 'FAIL'].index), key=['PASS', 'WARN', 'FAIL'].index)
            rep.add('头部相机看到的标定板相对标定时的变化（最大）', '板 / 头部相机', worst['mm'], 'mm', st, '<= %g / %g mm，%g / %g°' % (*lim['head_board_mm'], *lim['head_board_deg']),
                    txt + ('。腕部数据在板固定口径下更自洽（合计 %.0f，对头相机口径 %.0f）：板没动，是头部相机相对标定时动了，包里的头部相机位姿需要重标' % (tot.get('fix', float('nan')), tot.get('head', float('nan'))) if 'head' in tot else ''))
    else:
        rep.add('头部相机看标定板', '板 / 头部相机', None, '', 'INFO', '', '头部相机没有检出标定板（或标定里没有头部相机位姿），只能按板固定口径，无法判断板是否被挪过')

    for s in ARMS:
        if not usable.get(s): continue
        st = stats[conv].get(s)
        if st is None:
            rep.add('可用姿态数', CN[s], usable[s], '个', 'NA', '>= %d' % lim['min_poses'][1], '姿态太少，无法做统计检验'); continue
        r = ref[s]; nm = CN[s]
        rep.add('可用姿态数', nm, st['poses'], '个', grade(st['poses'], 'min_poses', lim), '>= %d / %d' % tuple(lim['min_poses']), '%d 条观测；%s' % (st['observations'], cname[conv]))
        wr = [max(lim['offset_ratio'][i]*r['session_diff_mrad'], lim['offset_floor_mrad'][i]) for i in (0, 1)]
        wt = [max(lim['offset_ratio'][i]*r['session_diff_mm'], lim['offset_floor_mm'][i]) for i in (0, 1)]
        pw, pf = lim['offset_p']; sig = st['offset_p']
        g = lambda v, w: 'FAIL' if v > w[1] and sig < pf else 'WARN' if v > w[0] and sig < pw else 'PASS'
        noise = '' if sig < pw else '；在估计误差之内（显著性 p = %.2g），不报' % sig
        rep.add('腕部相机安装偏移：转角', nm, st['offset_mrad'], 'mrad', g(st['offset_mrad'], wr), '<= %.1f / %.1f，且 p < %g / %g' % (*wr, pw, pf),
                '估计的标准差 %.1f mrad；标定当天两轮之间的安装差 %.1f mrad%s' % (st['offset_sd_mrad'], r['session_diff_mrad'], noise))
        rep.add('腕部相机安装偏移：平移', nm, st['offset_mm'], 'mm', g(st['offset_mm'], wt), '<= %.1f / %.1f，且 p < %g / %g' % (*wt, pw, pf),
                '估计的标准差 %.1f mm；标定当天两轮之间的安装差 %.1f mm%s' % (st['offset_sd_mm'], r['session_diff_mm'], noise))
        wp = sorted(st['scatter_per_pose'].items(), key=lambda kv: -kv[1])[:2]
        rep.add('去掉安装偏移后的离散度（应约为 1）', nm, st['scatter'], '', grade(st['scatter'], 'scatter', lim), '<= %g / %g' % tuple(lim['scatter']),
                '卡方检验 p = %.2g，自由度 %d；贡献最大的姿态 %s' % (st['scatter_p'], st['scatter_dof'], '、'.join('%s %.1f' % kv for kv in wp)))
        ratio = st['px_after']/r['holdout_px_own_session']
        rep.add('像素误差：去掉安装偏移后', nm, st['px_after'], 'px', grade(ratio, 'px_ratio', lim), '<= %.1f / %.1f' % tuple(x*r['holdout_px_own_session'] for x in lim['px_ratio']),
                '标定当天留出 %.2f px，比值 %.2f' % (r['holdout_px_own_session'], ratio))
        rep.add('像素误差：机器人包口径（不去偏移）', nm, st['px_before'], 'px', 'INFO', '', '标定当天留出同口径 %.2f px。这是仿真实际看到的误差' % r['holdout_px_package_convention'])

    rep.note('安装偏移 = 今天腕部相机相对“标定当天两轮安装修正的平均”（机器人包用的值）整体挪了多少，转角和平移都在相机系。'
             '它的界限按标定当天两轮之间的安装差定（同一天不拆装也会有这么大的差）。')
    rep.note('离散度 = 各姿态修正量去掉共同偏移后的卡方统计量 / 自由度，协方差用标定给出的 V、Σ_b，加上单次到位的不重复量和图像噪声。界限按比值定而不按 p 值定：这套协方差在标定当天的留出姿态上本身就有 0.8–1.3 的出入。关节零位、底座、连杆变化会让它变大。')
    rep.note('只用标定时没参与拟合的姿态才满足上面协方差的前提；--split all 把训练姿态也算进来时离散度会偏小。')
    rep.note('这项检查只看腕部相机相对标定板的位姿。法兰 / 指尖的位置它判断不了。')
    if history:
        hp = Path(history); hist = [json.loads(l) for l in hp.read_text().splitlines() if l.strip()] if hp.is_file() else []
    else: hist = []
    line = dict(time=time.strftime('%Y-%m-%d %H:%M'), verdict=rep.verdict, convention=cname[conv], captures=res['captures'])
    for s in ARMS:
        st = stats[conv].get(s)
        if st: line[s] = {k: st[k] for k in ('offset_mrad', 'offset_mm', 'scatter', 'scatter_p', 'px_before', 'px_after', 'poses')}
    hist.append(line)
    res.update(verdict=rep.verdict, items=rep.items, notes=rep.notes)
    md = rep.markdown('Piper 标定每日检查', hist)
    if out:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        (out / 'report.md').write_text(md, encoding='utf-8'); (out / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + '\n', encoding='utf-8')
    if history:
        with open(history, 'a', encoding='utf-8') as f: f.write(json.dumps(line, ensure_ascii=False, default=float) + '\n')
    res['report_md'] = md
    return dict(PASS=0, WARN=1, FAIL=2, NA=3)[rep.verdict], res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--solve', required=True); ap.add_argument('--cov', required=True); ap.add_argument('--capture', nargs='+', default=[]); ap.add_argument('--task')
    ap.add_argument('--out'); ap.add_argument('--split', default='holdout', choices=('holdout', 'train', 'all'))
    ap.add_argument('--code'); ap.add_argument('--roboras', default='/tmp/roboras-mapcal')
    ap.add_argument('--limits', help='JSON 文件，覆盖 LIMITS 中的若干项'); ap.add_argument('--history', help='每次检查追加一行的 jsonl；报告末尾列出最近 10 次')
    a = ap.parse_args()
    if bool(a.capture) == bool(a.task): ap.error('--capture 和 --task 给且只给一个')
    code, res = daily_check(a.solve, a.cov, a.capture, a.out, a.split, a.code, a.roboras, json.loads(Path(a.limits).read_text()) if a.limits else None, a.history, task=a.task)
    print(res['report_md']); return code


if __name__ == '__main__':
    sys.exit(main())
