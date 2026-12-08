#!/usr/bin/env python3
"""make_plan.py -- 从已有的采集计划里挑几个姿态，生成每日检查用的复拍计划。不访问设备、不发运动指令。

    make_plan.py --plan PLAN.json --out check-plan.json [--per-arm 6] [--solve SOLVE_DIR --cov COV_DIR]

路径安全的依据（本程序不做新的净距计算，也不需要规划器）：
  原计划里每个姿态都有 return_check：该姿态与零位之间关节空间直线上的净距采样检查（另一条臂在零位）。
  capture-run 走的就是关节空间直线，换臂时先让上一条臂回零。
  所以复拍计划让左右臂交替：每个姿态都从零位出发、拍完回零位，走的每一段都是原计划查过的线段。
  写出前会按 capture-run 的执行顺序模拟一遍，任何一段不是“零位 <-> 已查姿态”就拒绝写出。
这个依据只在以下前提下成立，程序查不了，要现场确认：
  * 原计划生成之后，工位里没有新增或挪动障碍物（桌面物品、相机支架、标定板的支撑）；
  * CAN 总线与左右臂的对应关系和 hardware 里写的一致（接口名会随 USB 插拔顺序变）；
  * 夹爪开度与原计划的包络一致。
  净距检查是 0.025 rad 采样，不是连续碰撞证明；真机运行必须有人守在急停旁。

选哪些姿态：
  给了 --solve / --cov 时，按冻结标定挑“关节零位变化最容易被看出来”的一组：零位变化在各姿态上引起的
  相机位姿变化彼此差别越大越好（差别小就会被当成安装偏移）。并排除参与过拟合的姿态。
  不给时退回到关节空间里彼此最远的一组。
"""
import argparse, hashlib, itertools, json, math, sys
from pathlib import Path
import numpy as np

ARMS = ('left', 'right')


def expected_samples(q, step):
    x = float(np.max(np.abs(q)))/step
    return {max(2, int(math.ceil(x - 1e-9)) + 1), max(2, int(math.ceil(x + 1e-9)) + 1)}


def candidates(plan, side, pool, min_corners, min_margin):
    out, why = [], {}
    for c in plan.get('accepted', []):
        if c.get('side') != side: continue
        rc = c.get('return_check') or {}; q = np.asarray(c['q_rad'], float); reason = None
        if pool != 'all' and c.get('split') != pool: reason = '不在所选的姿态池（--pool）'
        elif rc.get('safe') is not True or rc.get('failures'): reason = '没有通过的回零检查'
        elif rc.get('minimum_margin_m') is None or rc['minimum_margin_m'] < min_margin: reason = '回零检查余量不足'
        elif rc.get('samples') not in expected_samples(q, rc.get('sampling_step_rad', .025)): reason = '回零检查的采样数与“到全零位”不符（原计划的起点不是全零位？）'
        elif min((c.get('predicted_robust_corners') or c.get('predicted_corners') or {'A': 0}).values()) < min_corners: reason = '预测可见角点太少'
        if reason: why[reason] = why.get(reason, 0) + 1
        else: out.append(c)
    return out, why


def sensitivity(cal, dc, side, cands):
    """Per candidate: whitened (6x5) change of the wrist-camera pose per unit offset of joints 1-5.
    Joint 6 is left out: the camera is fixed to link 6, so a joint-6 offset is exactly a mount offset."""
    A = cal.arm[side]; spx = cal.image_noise(side); W, m, _ = cal.repeatability(side, spx)
    rows = [dict(requested_q_rad=list(c['q_rad']), raw_q_rad=list(c['q_rad']), motion_direction=[0]*6, camera_session='today') for c in cands]
    J = cal.nh.joint_jac(A, rows, cal.x[side])[:, :, :5]
    ev, U = np.linalg.eigh(cal.Sb[side] + W*(1 - 1/m)); S = (U*np.maximum(ev, 1e-12)) @ U.T      # one visit per pose
    Lc = np.linalg.cholesky(S)
    return np.array([np.linalg.solve(Lc, j) for j in J])


def centred_information(G):
    D = G - G.mean(0); return np.einsum('kij,kil->jl', D, D)


def select(cands, n, G=None):
    if len(cands) <= n: return list(range(len(cands)))
    if G is None:           # farthest point in joint space
        q = np.array([c['q_rad'] for c in cands]); idx = [int(np.argmax(np.linalg.norm(q, axis=1)))]
        while len(idx) < n: idx.append(max((i for i in range(len(q)) if i not in idx), key=lambda i: min(np.linalg.norm(q[i] - q[j]) for j in idx)))
        return idx
    score = lambda idx: float(np.linalg.slogdet(centred_information(G[list(idx)]) + 1e-9*np.eye(G.shape[2]))[1])
    idx = list(max(itertools.combinations(range(len(cands)), 2), key=score))
    while len(idx) < n: idx.append(max((i for i in range(len(cands)) if i not in idx), key=lambda i: score(idx + [i])))
    improved = True
    while improved:         # exchange pass
        improved = False
        for a in range(n):
            for i in range(len(cands)):
                if i in idx: continue
                trial = idx[:a] + [i] + idx[a+1:]
                if score(trial) > score(idx) + 1e-9: idx, improved = trial, True
    return idx


def detectable(G, idx, line):
    """Joint offset (mrad) at which the expected scatter statistic reaches `line`, per joint 1-5, for the chosen poses."""
    I = centred_information(G[list(idx)]); dof = 6*(len(idx) - 1)
    return [1e3*math.sqrt((line - 1)*dof/max(I[j, j], 1e-30)) for j in range(I.shape[0])]


def simulate(plan):
    """Replay capture-run's motion order. Every move must be zero <-> a pose with a passed return check, other arm at zero."""
    at = {s: None for s in ARMS}; prev = None; moves = []     # None = at zero
    by = {c['id']: c for c in plan['accepted']}
    for c in plan['accepted']:
        s = c['side']
        if prev is not None and prev != s: moves.append((prev, at[prev], None)); at[prev] = None
        other = ARMS[1 - ARMS.index(s)]
        if at[other] is not None: raise ValueError('另一条臂不在零位时就要动：' + c['id'])
        if at[s] is not None: raise ValueError('同一条臂连续两个姿态之间没有回零：%s -> %s' % (at[s], c['id']))
        if (c.get('return_check') or {}).get('safe') is not True: raise ValueError('姿态没有通过的回零检查：' + c['id'])
        moves.append((s, None, c['id'])); at[s] = c['id']; prev = s
    for s in ARMS:
        if at[s] is not None: moves.append((s, at[s], None)); at[s] = None
    for s, a, b in moves:
        if (a is None) == (b is None) or (a or b) not in by: raise ValueError('出现了未经检查的路径段')
    return moves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', required=True, help='已有的采集计划（含每个姿态的 return_check）'); ap.add_argument('--out', required=True)
    ap.add_argument('--per-arm', type=int, default=6); ap.add_argument('--pool', default='holdout', choices=('holdout', 'train', 'all'))
    ap.add_argument('--min-corners', type=int, default=16, help='每块板预测可见角点数的下限'); ap.add_argument('--min-margin', type=float, default=0., help='回零检查余量下限 m（余量已扣除规划器要求的净距）')
    ap.add_argument('--solve'); ap.add_argument('--cov'); ap.add_argument('--code'); ap.add_argument('--roboras', default='/tmp/roboras-mapcal')
    a = ap.parse_args()
    if a.per_arm < 4: ap.error('每条臂至少 4 个姿态（每日检查的统计检验需要）')
    if Path(a.out).exists(): ap.error('输出文件已存在：' + a.out)
    src = Path(a.plan); plan = json.loads(src.read_text()); cal = dc = None
    if bool(a.solve) != bool(a.cov): ap.error('--solve 和 --cov 要一起给')
    if a.solve:
        sys.path.insert(0, str(Path(__file__).resolve().parent)); import daily_check as dc
        cal = dc.Calibration(a.solve, a.cov, Path(a.code) if a.code else Path(__file__).resolve().parent / 'r2s_code', a.roboras)
    chosen, summary = {}, {}
    for s in ARMS:
        cands, why = candidates(plan, s, a.pool, a.min_corners, a.min_margin); G = None
        if cal is not None:
            tq = np.array([r['requested_q_rad'] for r in cal.arm[s].train]); keep = [c for c in cands if np.min(np.max(np.abs(tq - np.asarray(c['q_rad'])), axis=1)) > 1e-3]
            if len(keep) < len(cands): why['参与过标定拟合'] = len(cands) - len(keep)
            cands = keep
        if len(cands) < a.per_arm:
            print('%s：可用姿态只有 %d 个，不够 %d 个。被排除的原因：%s' % (s, len(cands), a.per_arm, why)); return 2
        if cal is not None: G = sensitivity(cal, dc, s, cands)
        idx = select(cands, a.per_arm, G)
        chosen[s] = sorted((cands[i] for i in idx), key=lambda c: -c['return_check']['minimum_margin_m'])
        summary[s] = dict(pool=len(cands), excluded=why, selected=[c['id'] for c in chosen[s]], min_return_margin_m=min(c['return_check']['minimum_margin_m'] for c in chosen[s]),
                          criterion='joint-zero sensitivity (D-optimal after removing the common offset)' if G is not None else 'farthest point in joint space')
        if G is not None:
            first = list(range(a.per_arm))
            summary[s].update(joint_offset_mrad_at_warn=detectable(G, idx, dc.LIMITS['scatter'][0]), joint_offset_mrad_at_fail=detectable(G, idx, dc.LIMITS['scatter'][1]),
                              joint_offset_mrad_at_warn_first_n=detectable(G, first, dc.LIMITS['scatter'][0]))
    accepted = []
    for k in range(a.per_arm):
        for s in ARMS:
            c = chosen[s][k]
            accepted.append(dict({key: c[key] for key in ('id', 'pose_id', 'side', 'q_rad', 'source', 'predicted_corners', 'predicted_robust_corners', 'predicted_camera', 'predicted_coverage', 'reference_frame') if key in c},
                                 split='holdout', source_split=c.get('split'), status='planned', predicted_only=True, return_check=c['return_check'],
                                 path_check=dict(c['return_check'], note='approach from zero along the same joint-space line as return_check, reversed')))
    out = {k: v for k, v in plan.items() if k not in ('accepted', 'rejected', 'coverage', 'required', 'shortfall', 'advice', 'checks')}
    out.update(accepted=accepted, rejected=[], plan_mode='daily_check', status='planned', hardware_executed=False, source_plan=str(src.resolve()),
               source_plan_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), required=dict(train=0, holdout=a.per_arm), shortfall={}, coverage=summary,
               route='alternating arms; every pose is approached from zero and followed by a return to zero (other arm at zero)',
               limitations=list(plan.get('limitations', [])) + ['no new clearance computation: every segment reuses the source plan\'s per-pose return_check',
                    'valid only if the workcell obstacles, the bus-to-arm mapping and the gripper envelope are the same as when the source plan was made'])
    moves = simulate(out); out['route_segments'] = len(moves)
    Path(a.out).write_text(json.dumps(out) + '\n')
    print('已写入 %s：每臂 %d 个姿态，共 %d 段运动，全部是“零位 <-> 已查姿态”。原计划 sha256 %s' % (a.out, a.per_arm, len(moves), out['source_plan_sha256'][:12]))
    for s in ARMS:
        v = summary[s]; print('\n%s：从 %d 个可用姿态里选（%s）；回零检查最小余量 %.1f mm' % (dict(left='左臂', right='右臂')[s], v['pool'], '按零位敏感度' if 'joint_offset_mrad_at_warn' in v else '按关节空间最远', 1e3*v['min_return_margin_m']))
        print('  ' + ' '.join(v['selected']))
        if v['excluded']: print('  被排除：' + '；'.join('%s %d 个' % kv for kv in v['excluded'].items()))
        if 'joint_offset_mrad_at_warn' in v:
            f = lambda x: ' / '.join('%.1f' % u for u in x)
            print('  预计能报出的零位偏移 J1–J5（mrad）：告警 %s；失败 %s' % (f(v['joint_offset_mrad_at_warn']), f(v['joint_offset_mrad_at_fail'])))
            print('  对照：按原计划顺序取前 %d 个时，告警线 %s' % (a.per_arm, f(v['joint_offset_mrad_at_warn_first_n'])))
    hw = plan.get('hardware') or {}
    print('\n运行前现场确认：\n  1. 原计划生成之后工位里没有新增或挪动障碍物；\n  2. 今天的总线对应关系：计划里写的是 %s —— 用当天的证据核对（各适配器的 USB 路径 / 序列号），不要沿用以前的结论；\n  3. 有人守在急停旁。'
          % (json.dumps(hw.get('buses')) if hw.get('buses') else '（计划里没有 hardware，必须用 --config 给）'))
    print('第一、二个姿态拍完后先看一眼各自腕部相机有没有检出标定板，没有就停。')
    print('\n  PIPER_OPERATOR_AT_ESTOP=CONFIRMED $P -m ras robot capture-run --plan %s --config hardware.json --out NEW_DIR\n  daily_check.py --solve SOLVE_DIR --cov COV_DIR --capture NEW_DIR --out NEW_DIR/check --history history.jsonl' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
