#!/usr/bin/env python3
"""manual_shoot.py -- 手动摆姿态、逐组拍摄，拍完直接出每日检查报告（命令行版）。在 Piper 工控机上运行。

    ./run.sh                      # 交互：摆好姿态按回车拍一组，输入 q 结束并评分
    ./run.sh --shots 1 --no-wait  # 不等回车，按当前姿态拍一组（自检用）
    ./ui.sh                       # 网页界面版（三路画面 + 结果表），见 shoot_ui.py

做法：
  你用示教或遥操作把机械臂摆到任意能让腕部相机看到标定板的姿态，停稳后按回车。
  程序被动读两条臂的关节角（只听 CAN，不发任何指令），三台相机各取一帧，检测标定板，
  告诉你每台腕部相机看到了多少角点。一组里两条臂可以都摆，也可以只摆一条。
  每条臂至少 4 个、建议 6 个以上彼此差别明显的姿态。输入 q 后调用 daily_check 评分。
它不动机械臂、不改标定。标定板放在哪都可以，拍摄期间别碰它；头部相机要能看到板。

开拍前自动核对：每条臂的 CAN 适配器序列号要与 arm_adapters.json 一致（接口名会随 USB 插拔顺序变）。
拍摄中自动核对：哪条臂的关节角变了，就应该是哪台腕部相机的画面变；对不上会立刻提示。
"""
import argparse, sys
from pathlib import Path
from shoot_session import ShootSession, NotStill, CN, HERE


def arguments(ap):
    ap.add_argument('--solve', required=True); ap.add_argument('--cov', required=True); ap.add_argument('--code', required=True); ap.add_argument('--roboras', required=True)
    ap.add_argument('--config', required=True, help='hardware.json：buses、cameras、lock_dir'); ap.add_argument('--adapters', default=str(HERE / 'arm_adapters.json'))
    ap.add_argument('--out', help='输出目录（默认 runs/日期-时间）'); ap.add_argument('--history', default=str(HERE / 'history.jsonl'))
    ap.add_argument('--still-mrad', type=float, default=2.0); ap.add_argument('--min-corners', type=int, default=12)


def session(a, out=None):
    return ShootSession(a.solve, a.cov, a.code, a.roboras, a.config, a.adapters, out or a.out, a.history, a.still_mrad, a.min_corners, log=lambda s: print(s, flush=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); arguments(ap)
    ap.add_argument('--shots', type=int, default=0, help='拍够这么多组就结束（0 = 直到输入 q）'); ap.add_argument('--no-wait', action='store_true', help='不等回车')
    a = ap.parse_args(); s = session(a)
    if s.out.exists(): ap.error('输出目录已存在：%s' % s.out)
    print('核对 CAN 适配器：'); bad = False
    for side, bus, got, want, ok in s.adapters():
        print('  %s -> %s，适配器序列号 %s%s' % (CN[side], bus, got, '' if ok else '   << 与登记的 %s 不符' % want)); bad |= not ok
    if bad:
        print('适配器与左右臂的对应关系和登记的不一致：先改 %s 里的 buses（或确认适配器是否换到了另一条臂上并更新 %s），再运行。' % (a.config, a.adapters)); return 3
    try:
        s.open()
        while not a.shots or s.n < a.shots:
            if not a.no_wait:
                try: line = input('\n第 %d 组：摆好姿态、停稳后按回车拍摄（q 结束并评分）> ' % (s.n + 1)).strip().lower()
                except (EOFError, KeyboardInterrupt): print(); line = 'q'
                if line in ('q', 'quit', 'exit'): break
            try: r = s.shoot()
            except NotStill as exc: print('    ' + str(exc)); continue
            if not r['ok']: print('    ' + r['text']); continue
            if r.get('warning'): print('\n!!! ' + r['warning'] + '\n')
            print('    %s    | 已有可用姿态：左 %d，右 %d' % (r['text'], r['usable']['left'], r['usable']['right']), flush=True)
    finally:
        s.close()
        if s.tx0 is not None:
            print('\nCAN 发送计数（前 -> 后）：' + '，'.join('%s %d -> %d' % (b, s.tx0[b], s.tx1[b]) for b in s.tx0) + ('' if s.tx0 == s.tx1 else '   << 期间有程序在发 CAN 指令（不是本程序；遥操作时属正常）'))
    shots = s.n; code, res = s.finish()
    if res is None:
        print('一组都没拍，已退出。' if shots == 0 else '没有一组看到标定板，无法评分。'); return 3
    if s.warnings: print('注意：拍摄中出现过“关节角与画面对不上”的提示，下面的结果不可信。')
    print('\n' + res['report_md']); print('报告：%s' % (s.out / 'check' / 'report.md'))
    return code


if __name__ == '__main__':
    sys.exit(main())
