"""Sequential capture/sysid execution, adapted from the dated collection scripts."""
from ras.core.compat import schema_id as _schema_id
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from ras.align.robot.io import read, write
from ras.align.robot.capture.planning import freeze_cases
from ras.align.robot.capture.protocol import validate_capture
from ras.robots.piper.ownership import DeviceLocks, HardwareBusy, assert_idle, inspect_owners


def config_from(data=None):
    cfg = dict(data or {})
    cfg.setdefault('buses', {'left': 'can1', 'right': 'can0'})
    cfg.setdefault('lock_dir', str(Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / 'ras-locks'))
    if set(cfg['buses']) != {'left', 'right'} or len(set(cfg['buses'].values())) != 2:
        raise ValueError('配置需指定左右臂两个不同 CAN 接口')
    if any(not isinstance(b, str) or not b or '/' in b for b in cfg['buses'].values()):
        raise ValueError('无效 CAN 接口名')
    return cfg


def plan_cases(plan):
    # Existing plan output's accepted list is already in execution order.
    cases = plan.get('accepted', plan.get('cases'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('plan 需要非空 accepted 或 cases 列表')
    frozen = freeze_cases(cases)
    ids = set()
    for row in frozen:
        cid = str(row['id'])
        if cid in ids or not cid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in cid):
            raise ValueError('案例 ID 须唯一且仅含英数字/下划线/连字符')
        ids.add(cid)
        if row.get('side') not in ('left', 'right') or len(row['q_rad']) != 6:
            raise ValueError('每个姿态需要 side=left/right 和六个 q_rad')
    return frozen


def short_excitation(anchor, joint, kind, amplitude, period=.06):
    """Historical step/ramp and optional chirp, played as native MOVE J targets."""
    t = np.arange(0., 2.4 + period / 2, period)
    if kind == 'step':
        values = np.where((t >= .48) & (t < 1.68), amplitude, 0.)
    elif kind == 'ramp':
        values = amplitude * np.maximum(0., 1 - np.abs(t - 1.2) / .72)
    elif kind == 'chirp':
        # Sweep toward the same legal side as step/ramp when zero is a joint
        # boundary; the cosine carrier retains changing frequency and a smooth
        # zero envelope at both ends, without crossing the other side of zero.
        phase = 2 * np.pi * (.25 * t + .3 * t ** 2)
        values = amplitude * .5 * (1 - np.cos(phase)) * np.sin(np.pi * t / t[-1]) ** 2
    else:
        raise ValueError('未知辨识激励')
    q = np.tile(np.asarray(anchor, dtype=float), (len(t), 1))
    q[:, joint] += values
    q[0] = q[-1] = anchor
    return t, q


class Session:
    def __init__(self, output, cfg, cameras=False):
        self.out, self.cfg, self.use_cameras = Path(output), config_from(cfg), cameras
        self.arms, self.feedback, self.cameras, self.locks = {}, {}, None, None
        self.stopped, self.handlers = False, {}
        self.result = dict(schema='ras/live-run/1', status='starting',
                           hardware_config=self.cfg,
                           hardware_executed=False, motion_started=False,
                           parameter_writes=0, zero_writes=0, exposure_writes=0,
                           cases=[], warnings=[], firmware_before={}, firmware_after={})
        self.commands = None

    def event(self, warning, **fields):
        self.result['warnings'].append(dict(warning=warning, monotonic_s=time.monotonic(), **fields))

    def save(self):
        write(self.out / 'result.json', self.result)

    def _signal(self, signum, frame):
        self.stopped = True
        raise InterruptedError('收到停止信号 ' + str(signum))

    def open(self):
        from ras.robots.piper.feedback import PassiveFeedback
        from ras.robots.registry import create_driver
        buses = self.cfg['buses']
        self.result['ownership_before'] = assert_idle(buses.values())
        names = list(buses.values())
        if self.use_cameras:
            cams = self.cfg.get('cameras', {})
            if set(cams) != {'head', 'left', 'right'}:
                raise ValueError('plan.hardware.cameras 需要 head/left/right 序列号')
            names += ['camera_' + c['serial'] for c in cams.values()]
            names += ['camera_' + role for role in cams]
        self.locks = DeviceLocks(self.cfg['lock_dir'], names)
        self.locks.acquire()
        assert_idle(buses.values())
        self.commands = (self.out / 'commands.jsonl').open('x', encoding='utf-8', buffering=1)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            self.handlers[sig] = signal.signal(sig, self._signal)
        for side, bus in buses.items():
            self.feedback[side] = PassiveFeedback(side, bus, self.out)
            self.feedback[side].monitor_exclusive = True
        self.wait(.5, health=False)
        # Passive receivers open before SDK connections; all parameter queries
        # and initial feedback remain auditable in raw CAN.
        for side, bus in buses.items():
            self.arms[side] = create_driver('piper', side=side, bus=bus, output=self.out, feedback=self.feedback[side])
            self.arms[side].connect()
            self.result['firmware_before'][side] = self.arms[side].query_firmware_limits()
        self.result['hardware_executed'] = True
        self.result['initial_feedback'] = self.states()
        if self.use_cameras:
            from ras.robots.piper.cameras import RealSenseSet
            self.cameras = RealSenseSet(self.cfg['cameras'])
        self.save()

    def states(self):
        return {side: feedback.read() for side, feedback in self.feedback.items()}

    def check(self):
        if self.stopped:
            raise InterruptedError('命令通道已停止')
        self.states()
        for arm in self.arms.values():
            arm.health(require_enabled=arm.enabled)

    def wait(self, seconds, health=True):
        end = time.monotonic() + seconds
        samples = []
        while time.monotonic() < end:
            if health:
                self.check()
                samples.append(self.states())
            time.sleep(min(.02, max(0, end - time.monotonic())))
        return samples

    def send(self, side, q, speed, case_id):
        if self.cfg.get('acquisition_deadline') and not any(s in case_id for s in ('home', 'disabled-retrace', 'fault_hold')):
            from datetime import datetime
            if datetime.now().astimezone() >= datetime.fromisoformat(self.cfg['acquisition_deadline']):
                raise TimeoutError('Acquisition deadline reached: only finalization motion allowed')
        self.check()
        arm = self.arms[side]
        if not arm.enabled:
            arm.enable()
        stamp = time.monotonic()
        quantized = arm.move_j(q, speed)
        ended = time.monotonic()
        self.result['motion_started'] = True
        row = dict(side=side, case_id=case_id, command_t=stamp, sdk_finished_t=ended,
                   requested_q_rad=np.asarray(q).tolist(), command_q=quantized,
                   speed_percent=speed, actual_feedback=self.feedback[side].read())
        self.commands.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        if ended - stamp > .015:
            self.event('SDK 发送耗时', seconds=ended - stamp, side=side)
        return row

    def move(self, side, target, case_id, home=False):
        arm = self.arms[side]
        _, target = arm.validate(target)
        start = np.array(self.feedback[side].read()['q_rad'])
        distance = float(np.max(np.abs(target - start)))
        if distance < 1e-6:
            return self.settle(side, target, case_id)
        # Same minimum-jerk law used by collect_current; limits are read from
        # firmware, never changed. Home keeps the existing 0.05 rad/s prior.
        vmax = min(.05 if home else .25, *(r['max_velocity_rad_s'] * .2 for r in arm.limits))
        amax = min(.025 if home else 4., *(r['max_acceleration_rad_s2'] for r in arm.limits))
        duration = max(.6, 1.875 * distance / vmax, np.sqrt(5.78 * distance / amax))
        count = int(np.ceil(duration / .06))
        # Use elapsed wall clock, never catch up overdue samples in a burst.
        begin = time.monotonic()
        while True:
            elapsed = time.monotonic() - begin
            alpha = min(1., elapsed / duration)
            q = start + (target - start) * (10 * alpha ** 3 - 15 * alpha ** 4 + 6 * alpha ** 5)
            self.send(side, q, 20, case_id)
            if alpha == 1:
                break
            self.wait(.06)
        return self.settle(side, target, case_id)

    def settle(self, side, target, case_id):
        anchor, samples, end = None, [], time.monotonic() + 12
        previous = None
        while time.monotonic() < end:
            self.check()
            state = self.feedback[side].read()
            if not samples or state['monotonic_s'] > samples[-1]['monotonic_s']:
                samples.append(state)
            q = np.array(state['q_rad'])
            # Stability is measured from actual feedback, independent of target
            # tracking error. Timeout/endpoint error are diagnostic warnings.
            if previous is None or np.max(abs(q - previous)) < .002:
                anchor = state['monotonic_s'] if anchor is None else anchor
                if state['monotonic_s'] - anchor >= 1.2:
                    break
            else:
                anchor = None
            previous = q
            time.sleep(.02)
        else:
            self.event('静止等待超时，保留实际状态', case_id=case_id)
        error = float(np.max(abs(np.asarray(samples[-1]['q_rad']) - target)))
        if error > .005:
            self.event('终点跟踪误差，仅告警', case_id=case_id, error_rad=error)
        return samples

    def home(self):
        for side in ('right', 'left'):
            self.move(side, np.zeros(6), side + '_home', home=True)
        result = self.states()
        if any(max(abs(q) for q in row['q_rad']) > .005 for row in result.values()):
            raise RuntimeError('回零任务未成功，保留实际读回')
        self.result['home_readback'] = result
        self.save()

    def recover(self, exc):
        self.result.update(status='failed', error=repr(exc))
        if isinstance(exc, HardwareBusy):
            for arm in self.arms.values():
                arm.motion_open = False
            self.result['recovery'] = '他人占用：关闭自己的发送，未回零、未向他人的任务发急停'
            return
        # Camera/decode/interrupt failure: stop target progression, hold actual
        # state, then return slowly when firmware feedback remains healthy.
        # A latched estop or SDK failure is NEVER reset to force a return.
        self.stopped = False
        try:
            if not self.result['motion_started']:
                self.result['recovery'] = '未发送运动，无需回退'
                return
            self.check()
            if any(arm.failed_send for arm in self.arms.values()):
                raise RuntimeError('SDK 发送失败，禁止自动恢复运动')
            for side, arm in self.arms.items():
                if arm.enabled:
                    self.send(side, self.feedback[side].read()['q_rad'], 20, 'fault_hold')
            self.home()
            self.result['recovery'] = '已停止目标推进并低速回零'
        except BaseException as recovery:
            self.result['recovery_error'] = repr(recovery)
            self.result['recovery'] = '故障/急停仍在，未复位；请求急停并保留现场'
            for arm in self.arms.values():
                try:
                    arm.emergency_stop()
                except BaseException as stop_error:
                    self.result.setdefault('stop_errors', []).append(repr(stop_error))

    def close(self):
        errors = []
        for side, arm in self.arms.items():
            try:
                if not any(f.external_motion for f in self.feedback.values()):
                    self.result['firmware_after'][side] = arm.query_limits()
            except BaseException as exc:
                errors.append('query:' + repr(exc))
            try:
                arm.close()
            except BaseException as exc:
                errors.append('sdk_close:' + repr(exc))
        if self.cameras:
            self.cameras.close()
        for feedback in self.feedback.values():
            feedback.close()
        if self.commands:
            self.commands.close()
        # Keep device locks while opening a wholly new receive-only observer.
        if self.result['hardware_executed']:
            from ras.robots.piper.feedback import PassiveFeedback
            observers = {}
            final_dir = self.out / 'independent_final'
            final_dir.mkdir()
            before = {bus: int((Path('/sys/class/net') / bus / 'statistics/tx_packets').read_text())
                      for bus in self.cfg['buses'].values()}
            try:
                for side, bus in self.cfg['buses'].items():
                    observers[side] = PassiveFeedback(side, bus, final_dir)
                time.sleep(.6)
                final = {side: ob.read() for side, ob in observers.items()}
                after = {bus: int((Path('/sys/class/net') / bus / 'statistics/tx_packets').read_text()) for bus in before}
                self.result['independent_final'] = dict(feedback=final, zero_tx=before == after,
                    zero_confirmed=before == after and all(max(abs(q) for q in r['q_rad']) <= .005 for r in final.values()))
            except BaseException as exc:
                errors.append('final_readback:' + repr(exc))
            finally:
                for ob in observers.values():
                    ob.close()
        if self.locks:
            self.locks.close()
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)
        self.result['firmware_unchanged'] = bool(self.result['firmware_before']) and self.result['firmware_before'] == self.result['firmware_after']
        try:
            self.result['ownership_after'] = inspect_owners(self.cfg['buses'].values())
        except BaseException as exc:
            errors.append('ownership_after:' + repr(exc))
        self.result['close_errors'] = errors
        if self.result['status'] == 'completed' and (errors or not self.result['firmware_unchanged'] or
                not self.result.get('independent_final', {}).get('zero_confirmed')):
            self.result['status'] = 'failed_finalization'
        self.save()


@contextmanager
def session(output, cfg, cameras=False, cases=None, source_plan=None):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    s = Session(out, cfg, cameras=cameras)
    if cases is not None:
        s.result['cases'] = [dict(row, status='not_started') for row in cases]
    if source_plan is not None:
        write(out / 'plan.json', source_plan)
        s.result['plan_rejected_or_unselected'] = source_plan.get('rejected', [])
    s.save()
    try:
        s.open()
        yield s
        s.result['status'] = 'completed'
    except BaseException as exc:
        s.recover(exc)
        raise
    finally:
        s.close()


def home_run(output, config=None):
    with session(output, config) as s:
        s.home()
    return s.result


def capture_run(plan_path, output, config=None, robot_spec=None):
    plan = read(plan_path)
    cases = plan_cases(plan)
    cfg = config_from(config or plan.get('hardware'))
    from ras.robots.spec import load_spec
    robot_spec = robot_spec or load_spec()
    inputs = robot_spec.validate_inputs()
    for name, camera in robot_spec.cameras.items():
        if camera.config.get('intrinsics_file') and name in cfg.get('cameras', {}):
            file = Path(camera.config['intrinsics_file'])
            if not file.is_absolute():
                file = robot_spec.source.parent / file
            cfg['cameras'][name] = {**cfg['cameras'][name], 'intrinsics_file': str(file.resolve())}
    with session(output, cfg, cameras=True, cases=cases, source_plan=plan) as s:
        s.result['input_validation'] = inputs
        s.result['cases'] = [dict(row, status='not_started') for row in cases]
        s.result['plan_rejected_or_unselected'] = plan.get('rejected', [])
        s.result['plan_sha256'] = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
        write(s.out / 'plan.json', plan)
        s.save()
        # Validate every frozen target before sending the first target.
        for case in cases:
            s.arms[case['side']].validate(case['q_rad'])
        s.home()
        records, previous_side = [], None
        for case, ledger in zip(cases, s.result['cases']):
            side, cid = case['side'], str(case['id'])
            if previous_side is not None and previous_side != side:
                s.move(previous_side, np.zeros(6), cid + '_other_home', home=True)
            ledger['status'] = 'running'
            s.save()
            try:
                samples = s.move(side, case['q_rad'], cid)
                # Bracket even the newest continuously acquired camera frames.
                s.wait(.1)
                folder = s.out / 'snapshots' / cid
                folder.mkdir(parents=True)
                frames = s.cameras.snapshot(folder)
                after = s.feedback[side].read()
                if after['monotonic_s'] > samples[-1]['monotonic_s']:
                    samples.append(after)
                from ras.align.robot.capture.dataset import readback_contract
                record = dict(case_id=cid, pose_id=case['pose_id'], split=case['split'], directory=f'snapshots/{cid}',
                              session_id=s.out.name, board_B_session=plan.get('board_B_session', s.out.name),
                              side=side, requested_q_rad=case['q_rad'], feedback=[readback_contract(r) for r in samples],
                              raw_feedback=samples,
                              frames=frames, independent_final_readback=readback_contract(after),
                              required_targets=plan.get('required_targets', {'head': ['A'], 'left': ['A'], 'right': ['A']}),
                              clock_note='monotonic_s is host arrival; native camera timestamps and exposure metadata are separate, not synchronized',
                              hardware_executed=True)
                from ras.align.robot.capture.dataset import enrich_capture
                enrich_capture(record, folder, plan.get('targets'))
                diagnostic = validate_capture(record)
                record['diagnostic'] = diagnostic
                if not diagnostic['accepted']:
                    s.event('采集质量诊断，仅告警', case_id=cid, reasons=diagnostic['reasons'])
                write(folder / 'record.json', record)
                records.append(record)
                write(s.out / 'capture.json', dict(schema='ras/capture-run/1',
                    hardware_executed=True, records=records, expected_cases=cases))
                ledger.update(status='completed', record=f'snapshots/{cid}/record.json')
                print(json.dumps(dict(case_id=cid, side=side, status='completed'), ensure_ascii=False), flush=True)
            except BaseException as exc:
                ledger.update(status='failed', error=repr(exc))
                raise
            finally:
                s.save()
            previous_side = side
        s.home()
        from ras.align.robot.capture.dataset import export_solver_inputs
        export_solver_inputs(records, cases, s.out, s.result['plan_sha256'], plan)
    return s.result


def controller_run(output, config=None, sides=('left', 'right'), speeds=(20, 50, 100),
                   amplitude=.04, chirp=False, split=None):
    if split not in (None, 'train', 'holdout'):
        raise ValueError('Controller split must be train or holdout')
    if not np.isfinite(amplitude) or amplitude <= 0 or not sides or any(v not in ('left', 'right') for v in sides):
        raise ValueError('辨识需要正的有限 amplitude 和 left/right 臂')
    if not speeds or any(isinstance(v, bool) or int(v) != v or not 1 <= v <= 100 for v in speeds):
        raise ValueError('档位须为 1..100 整数')
    with session(output, config) as s:
        s.home()
        cases = []
        for side in sides:
            for speed in speeds:
                for joint in range(6):
                    bounds = s.arms[side].limits[joint]
                    sign = 1 if bounds['upper_rad'] >= amplitude else -1
                    anchor = np.zeros(6)
                    for kind in (('step', 'ramp', 'chirp') if chirp else ('step', 'ramp')):
                        cid = f'{side}_s{speed}_j{joint+1}_{kind}'
                        t, q = short_excitation(anchor, joint, kind, amplitude * sign)
                        for target in q:
                            s.arms[side].validate(target)
                        cases.append(dict(id=cid, side=side, speed_percent=speed, joint=joint + 1,
                                          kind=kind, q=q, times=t, status='not_started'))
        s.result['cases'] = [{k: v for k, v in row.items() if k not in ('q', 'times')} for row in cases]
        s.save()
        for case, ledger in zip(cases, s.result['cases']):
            side, cid = case['side'], case['id']
            ledger['status'] = 'running'
            s.save()
            try:
                s.move(side, case['q'][0], cid + '_approach', home=True)
                initial = s.feedback[side].read()
                commands, samples = [], [initial]
                for target in case['q']:
                    commands.append(s.send(side, target, case['speed_percent'], cid))
                    # Never burst overdue MOVE J commands. Actual timestamps
                    # rather than ideal ticks are the solver's command clock.
                    observed = s.wait(.06)
                    samples.extend(r[side] for r in observed)
                samples.extend(s.settle(side, case['q'][-1], cid))
                samples = list({r['host_monotonic_ns']: r for r in samples}.values())
                samples.sort(key=lambda r: r['monotonic_s'])
                origin = samples[0]['monotonic_s']
                begin = max(origin, commands[0]['command_t'])
                grid = np.arange(begin, samples[-1]['monotonic_s'], .005)
                if len(grid) < 2:
                    raise ValueError('控制器反馈不足，不能生成 trace')
                measured = np.column_stack([np.interp(grid, [r['monotonic_s'] for r in samples],
                    [r['q_rad'][j] for r in samples]) for j in range(6)])
                trace = dict(command_t=[r['command_t'] - origin for r in commands],
                             command_q=[r['command_q'] for r in commands], grid=(grid - origin).tolist(),
                             measured_q=measured.tolist(), initial=initial['q_rad'])
                name = cid + '.json'
                write(s.out / name, dict(mode='controller', traces=[trace], acceleration=case['speed_percent'] == 100,
                                        split=split, independent=split is not None, fit_permitted=split != 'holdout',
                                        side=side, speed_percent=case['speed_percent'],
                                        trace_metadata={k: v for k, v in case.items() if k not in ('q', 'times')},
                                        raw_feedback=samples, sdk_commands=commands,
                                        resampling='linear actual feedback; no extrapolation; 5ms uniform grid'))
                ledger.update(status='completed', trace=name)
            except BaseException as exc:
                ledger.update(status='failed', error=repr(exc))
                raise
            finally:
                s.save()
        for side in sides:
            for speed in speeds:
                sources = [s.out / c['trace'] for c in s.result['cases'] if c['side'] == side and c['speed_percent'] == speed]
                write(s.out / f'controller_{side}_s{speed}.json', dict(mode='controller', acceleration=speed == 100,
                    split=split, independent=split is not None, fit_permitted=split != 'holdout',
                    side=side, speed_percent=speed,
                    traces=[trace for p in sources for trace in read(p)['traces']],
                    sources=[p.name for p in sources]))
        s.home()
    return s.result
