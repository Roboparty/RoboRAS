#!/usr/bin/env python3
"""shoot_session.py -- 手动摆姿态拍摄的一次会话：被动读关节角、三台相机取帧、检测标定板、评分。

命令行入口 manual_shoot.py 调用这一份会话逻辑。不发任何 CAN 指令，不动机械臂。
"""
import json, os, shutil, sys, threading, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
_REPO_ROOT = str(HERE.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
ARMS = ('left', 'right'); CN = dict(left='左臂', right='右臂')


def adapter_serial(bus):
    try: return (Path(os.path.realpath(f'/sys/class/net/{bus}/device')).parent / 'serial').read_text().strip()
    except OSError: return None


class NotStill(RuntimeError): pass


class ShootSession:
    def __init__(self, solve, cov, code, roboras, config, adapters=None, out=None, history=None, still_mrad=2.0, min_corners=12, log=print):
        self.solve, self.cov, self.code, self.roboras = solve, cov, code, roboras
        self.cfg = json.loads(Path(config).read_text()); self.buses = self.cfg['buses']
        self.expected = json.loads(Path(adapters or HERE / 'arm_adapters.json').read_text())
        self.out = Path(out) if out else HERE / 'runs' / time.strftime('%Y%m%d-%H%M%S')
        self.history = str(history or HERE / 'history.jsonl'); self.still, self.min_corners, self.log = 1e-3*still_mrad, min_corners, log
        self.records, self.shots, self.warnings, self.n = [], [], [], 0
        self.fb, self.cams, self.locks, self.cal, self.dc = {}, None, None, None, None
        self.prev_q, self.prev_img, self.tx0, self.tx1 = {}, {}, None, None
        self.lock = threading.Lock(); self.opened = False

    # ---- preconditions
    def adapters(self):
        """[(side, bus, serial found, serial expected, ok)]"""
        return [(s, self.buses[s], adapter_serial(self.buses[s]), self.expected.get(s), adapter_serial(self.buses[s]) == self.expected.get(s)) for s in ARMS]

    def tx(self):
        return {b: int(Path(f'/sys/class/net/{b}/statistics/tx_packets').read_text()) for b in self.buses.values()}

    def open(self):
        if self.out.exists(): raise FileExistsError('输出目录已存在：%s' % self.out)
        if not all(a[4] for a in self.adapters()): raise RuntimeError('CAN 适配器与左右臂的对应关系和登记的不一致')
        sys.path.insert(0, str(HERE)); import daily_check as dc
        self.dc = dc; self.log('加载标定…'); self.cal = dc.Calibration(self.solve, self.cov, self.code, self.roboras)
        from ras.robots.piper.feedback import PassiveFeedback
        from ras.robots.piper.cameras import RealSenseSet
        from ras.robots.piper.ownership import DeviceLocks
        self.boards0 = {k: dict(T_world_board=self.cal.boards[k].tolist()) for k in ('A', 'B')}
        self.out.mkdir(parents=True); (self.out / 'snapshots').mkdir(); self.tx0 = self.tx()
        try:
            cams = self.cfg['cameras']
            self.locks = DeviceLocks(self.cfg['lock_dir'], ['camera_' + c['serial'] for c in cams.values()] + ['camera_' + r for r in cams]); self.locks.acquire()
            for s in ARMS: self.fb[s] = PassiveFeedback(s, self.buses[s], self.out)        # receive-only sockets
            self.log('打开相机…'); self.cams = RealSenseSet(cams); time.sleep(.6); self.opened = True
        except BaseException:
            self.close(); raise

    # ---- live views
    def latest(self, role):
        """Newest colour image of a camera (BGR array), or None."""
        if not self.cams: return None
        with self.cams.lock: row = self.cams.frames.get(role)
        return None if row is None else row['image']

    def joints(self):
        out = {}
        for s in ARMS:
            try: out[s] = list(self.fb[s].read()['q_rad'])
            except Exception: out[s] = None
        return out

    def usable(self):
        return {s: sum(r['side'] == s for r in self.records) for s in ARMS}

    def _stable(self, tries):
        for _ in range(tries):
            rows = {s: [] for s in ARMS}
            for _ in range(6):
                for s in ARMS: rows[s].append(self.fb[s].read())
                time.sleep(.1)
            span = {s: float(np.max(np.ptp([r['q_rad'] for r in rows[s]], axis=0))) for s in ARMS}
            if max(span.values()) < self.still: return rows
            self.log('    机械臂还在动（%s），等它停稳…' % '，'.join('%s %.1f mrad' % (CN[s], 1e3*v) for s, v in span.items()))
        raise NotStill('机械臂还在动，停稳后再拍')

    # ---- one shot
    def shoot(self, tries=40):
        """Returns dict(ok, shot, text, head, arms, usable, warning). Raises NotStill if the arms keep moving."""
        import cv2
        from ras.align.robot.capture.dataset import enrich_capture, readback_contract
        with self.lock:
            cal = self.cal; rows = self._stable(tries); num = self.n + 1; folder = self.out / 'snapshots' / ('shot_%02d' % num); folder.mkdir()
            frames = self.cams.snapshot(folder); after = {s: self.fb[s].read() for s in ARMS}
            if max(float(np.max(np.abs(np.asarray(after[s]['q_rad']) - np.asarray(rows[s][-1]['q_rad'])))) for s in ARMS) > self.still:
                shutil.rmtree(folder); return dict(ok=False, text='拍摄瞬间机械臂动了，这一组作废，重拍。', usable=self.usable())
            for f in frames:                       # depth is not used by the check; keep the disk free
                if f.get('depth'): (folder / f.pop('depth')).unlink(missing_ok=True)
            q = {s: np.mean([r['q_rad'] for r in rows[s]] + [after[s]['q_rad']], axis=0) for s in ARMS}
            head_T = None if cal.T_world_head is None else cal.T_world_head.tolist()
            # boards as the head camera sees them now -> prior for telling the two identical boards apart in the wrist images
            probe = dict(side=None, frames=[dict(f) for f in frames if f['role'] == 'head'])
            enrich_capture(probe, folder, None, context=dict(boards=self.boards0, T_world_head=head_T))
            hb = probe['frames'][0]['detection']['boards'] if probe['frames'] else {}
            seen = lambda k: (hb.get(k) or {}).get('accepted') and hb[k].get('T_camera_board') is not None
            boards = {k: dict(T_world_board=(cal.T_world_head @ np.asarray(hb[k]['T_camera_board'], float)).tolist()) if head_T is not None and seen(k) else self.boards0[k] for k in ('A', 'B')}
            head = {k: len(hb[k]['object_points_m']) for k in ('A', 'B') if (hb.get(k) or {}).get('accepted')}
            head_fr = next((f for f in frames if f['role'] == 'head'), None)
            from finger_check import MAX_IPPE_RMS_PX, detect_head_markers
            if head_fr is not None:
                hbgr = cv2.imread(str(folder / head_fr['image']))
                fmarks = detect_head_markers(hbgr, head_fr['camera']['K'], head_fr['camera'].get('D', [0.0]*5))
            else:
                fmarks = []
            clean_fmarks = [m for m in fmarks if float(m.get('min_ippe_rms_px', 9e9)) <= MAX_IPPE_RMS_PX]
            img = {f['role']: cv2.resize(cv2.cvtColor(cv2.imread(str(folder / f['image'])), cv2.COLOR_BGR2GRAY), (320, 180)).astype(float) for f in frames}
            arms, new = {}, []
            for s in ARMS:
                pred = cal.nh.cams(cal.arm[s], [dict(requested_q_rad=q[s].tolist(), raw_q_rad=q[s].tolist(), motion_direction=[0]*6, camera_session='today')], cal.x[s])[0]
                rec = dict(case_id='shot_%02d_%s' % (num, s), pose_id='shot_%02d_%s' % (num, s), split='holdout', directory='snapshots/' + folder.name, session_id=self.out.name,
                           board_B_session=self.out.name, side=s, requested_q_rad=q[s].tolist(), requested_q_source='manual pose: mean passive readback (no command was sent)',
                           feedback=[readback_contract(r) for r in rows[s]] + [readback_contract(after[s])], frames=[json.loads(json.dumps(f)) for f in frames],
                           independent_final_readback=readback_contract(after[s]), hardware_executed=False, manual_pose=True, shot=num)
                enrich_capture(rec, folder, None, context=dict(boards=boards, T_world_head=head_T, predicted_camera=pred.tolist()))
                for f in rec['frames']:
                    if f.get('role') == 'head':
                        f.setdefault('detection', {})['finger_markers'] = fmarks
                det = next(f for f in rec['frames'] if f['role'] == s)['detection']['boards']
                arms[s] = {k: len(det[k]['object_points_m']) for k in ('A', 'B') if (det.get(k) or {}).get('accepted') and len(det[k].get('object_points_m') or []) >= self.min_corners}
                if arms[s] or clean_fmarks: new.append(rec)
            warning = None
            if self.prev_q:                         # which arm moved vs which wrist image changed
                dq = {s: float(np.max(np.abs(q[s] - self.prev_q[s]))) for s in ARMS}; di = {s: float(np.abs(img[s] - self.prev_img[s]).mean()) for s in ARMS}
                for s in ARMS:
                    o = ARMS[1 - ARMS.index(s)]
                    if dq[s] > .05 and dq[o] < .01 and di[s] < 3 and di[o] > 6:
                        warning = '第 %d 组：%s的关节角变了 %.2f rad，但画面在变的是%s的腕部相机——CAN 总线和左右臂很可能对应反了，停下来检查。' % (num, CN[s], dq[s], CN[o])
                        self.warnings.append(warning)
            self.prev_q, self.prev_img, self.n = q, img, num; self.records += new
            fmt = lambda d: ' '.join('%s:%d' % kv for kv in d.items())
            text = '头部 %s；指尖码(ID=1): %d个；左腕部 %s；右腕部 %s' % (fmt(head) or '无板', len(clean_fmarks), fmt(arms['left']) or '无板', fmt(arms['right']) or '无板')
            shot = dict(shot=num, head=head, finger_id1=len(clean_fmarks), arms=arms, time=time.strftime('%H:%M:%S'))
            self.shots.append(shot); self._save()
            return dict(ok=True, text=text, usable=self.usable(), warning=warning, **shot)

    def undo(self):
        """Drop the most recent shot."""
        with self.lock:
            if not self.shots: return None
            num = self.shots.pop()['shot']; self.records = [r for r in self.records if r.get('shot') != num]
            shutil.rmtree(self.out / 'snapshots' / ('shot_%02d' % num), ignore_errors=True); self.prev_q, self.prev_img = {}, {}; self._save(); return num

    def _save(self):
        (self.out / 'capture.json').write_text(json.dumps(dict(schema='ras/capture-run/1', hardware_executed=False, manual=True, records=self.records, expected_cases=[])))

    # ---- end
    def close(self):
        if self.cams: self.cams.close(); self.cams = None
        for f in self.fb.values(): f.close()
        self.fb = {}
        if self.locks: self.locks.close(); self.locks = None
        if self.tx0 is not None and self.tx1 is None: self.tx1 = self.tx()
        self.opened = False

    def finish(self):
        """Close the devices and score. Returns (exit code, result dict) or (3, None) when there is nothing to score."""
        self.close()
        if self.n == 0:
            shutil.rmtree(self.out, ignore_errors=True); return 3, None
        (self.out / 'shoot.json').write_text(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), shots=self.n, buses=self.buses, adapters={b: adapter_serial(b) for b in self.buses.values()},
                                                             can_tx_before=self.tx0, can_tx_after=self.tx1, bus_arm_warnings=self.warnings), ensure_ascii=False, indent=1))
        if not self.records: return 3, None
        code, res = self.dc.daily_check(self.solve, self.cov, [self.out], self.out / 'check', split='all', code=self.code, roboras=self.roboras, history=self.history, cal=self.cal)
        return (2 if self.warnings else code), res
