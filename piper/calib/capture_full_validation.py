"""Supervised full calibration collection; no enable or gripper calls.

Default is offline validation. --shadow opens passive feedback with every TX gate
closed. --collect requires that shadow plus an operator at the physical E-stop.
Successful return follows the reviewed reverse path. Fault/stop never returns home.
"""
import argparse
import gzip
import queue
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
from robot.controller.piper import system_identification_hardware as hw
from robot.controller.piper import factory
from robot.controller.piper.joint_limits import sdk_joint_bounds, SDK_PARAMETER_SOURCE
from robot.controller.piper.preflight import resolve_can_interface_by_serial
from robot.runtime.input.keyboard_monitor import PosixKeyboardTerminal
from ras.robots.piper.ownership import DeviceLocks, assert_idle

ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'full-calibration-01/validation-plan.json'
SERIAL = dict(left='002D002C5246571120393733', right='001A00325631511920313857')
STEP = .005
PERIOD = .05


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate(plan):
    low, high = map(np.array, sdk_joint_bounds())
    if not plan['selection_complete']:
        raise ValueError('Pose selection incomplete')
    if plan['safety'] != dict(lower_rad=low.tolist(), upper_rad=high.tolist()):
        raise ValueError('SDK bounds changed')
    for p, digest in plan['source_hashes'].items():
        if sha(p) != digest:
            raise ValueError('Frozen input changed: '+p)
    for side in SERIAL:
        selected=plan['arms'][side]['selected']
        if len(selected)!=6 or sum(r['split']=='holdout' for r in selected)!=6:
            raise ValueError('Requires six frozen independent validation poses per arm')
        previous=np.zeros(6)
        for row in plan['arms'][side]['selected']:
            if not np.allclose(row['previous_q_rad'],previous,atol=1e-12,rtol=0):
                raise ValueError('Connector start differs from actual sequence')
            q = np.array(row['q_rad'])
            enc = np.rint(q*factory.JOINT_SCALE_RAD_TO_SDK)/factory.JOINT_SCALE_RAD_TO_SDK
            if q.shape != (6,) or not np.isfinite(q).all() or np.any(enc<low) or np.any(enc>high):
                raise ValueError('Illegal encoded target')
            if not row['from_previous_path']['safe']:
                raise ValueError('Unsafe connector')
            if not row['eligible'] or not row['from_zero_path']['safe'] or min(row['predicted_corners'].values())<12:
                raise ValueError('Unreviewed path/visibility')
            previous=q
    return dict(safety=dict(lower=list(low)+[0.]+list(low)+[0.],
                            upper=list(high)+[70.]+list(high)+[70.]))


def targets(start, end):
    start, end = np.asarray(start), np.asarray(end)
    n = max(1, int(np.ceil(np.max(abs(end-start))/STEP)))
    return [start+(end-start)*i/n for i in range(1,n)]+[end.copy()]


class Bundle:
    def __init__(self, out, stop):
        self.stream = gzip.open(out/'events.jsonl.gz', 'xt', compresslevel=1)
        self.lock, self.stop = threading.Lock(), stop
        self.seq = 0
        self.queue=queue.Queue(maxsize=20000)
        self.error=None
        self.worker=threading.Thread(target=self._write,daemon=True)
        self.worker.start()
    def _write(self):
        try:
            while True:
                first=self.queue.get()
                if first is None:return
                batch=[first]
                for _ in range(127):
                    try:item=self.queue.get_nowait()
                    except queue.Empty:break
                    if item is None:
                        self.stream.write(''.join(json.dumps(r,allow_nan=False)+'\n' for r in batch))
                        return
                    batch.append(item)
                if time.monotonic_ns()-batch[0]['mono_ns']>2_000_000_000:
                    raise RuntimeError('Archive queue older than 2 seconds')
                self.stream.write(''.join(json.dumps(r,allow_nan=False)+'\n' for r in batch))
        except BaseException as exc:
            self.error=exc;self.stop.set()
    def event(self, event, **row):
        with self.lock:
            try:
                if self.error:raise RuntimeError('Archive writer failed') from self.error
                self.queue.put_nowait(dict(seq=self.seq,event=event,wall_ns=time.time_ns(),
                                           mono_ns=time.monotonic_ns(),**row))
                self.seq += 1
            except BaseException:
                self.stop.set()
                raise
    def close(self):
        try:
            if self.worker.is_alive():self.queue.put(None,timeout=2)
            self.worker.join(timeout=5)
            if self.worker.is_alive():raise RuntimeError('Archive writer failed to stop')
            if self.error:raise RuntimeError('Archive writer failed') from self.error
        finally:self.stream.close()


def check_samples(ports, stop, expected=None, tolerance=.08):
    if stop.is_set():
        raise InterruptedError('Stop gate closed')
    rows = {s:p.sample(require_enabled=True) for s,p in ports.items()}
    for s,row in rows.items():
        t = row['telemetry']
        if t['arm_status']['teach_status'] != 0 or t['arm_status']['status'] != 0:
            raise RuntimeError('Arm not in normal non-teach status: '+s)
        if any(m[k] for m in t['motor_drivers'] for k in
               ('voltage_too_low','motor_overheating','driver_overheating','collision','stall','overcurrent','driver_error')):
            raise RuntimeError('Driver fault: '+s)
        if expected is not None and np.max(abs(np.array(row['q_rad'])-expected[s])) > tolerance:
            raise RuntimeError('Tracking/stationary error: '+s)
    return rows


def move(ports, bundle, stop, side, start, end):
    port = ports[side]
    other = 'right' if side=='left' else 'left'
    expected = {side:np.asarray(start),other:np.zeros(6)}
    check_samples(ports,stop,expected,.008)
    port.arm()
    try:
        for q in targets(start,end):
            tick = time.monotonic()
            rows=check_samples(ports,stop,expected)
            if np.max(abs(np.array(rows[other]['q_rad'])))>.008:
                raise RuntimeError('Inactive arm moved')
            bundle.event('target',side=side,q_rad=q.tolist(),feedback=rows)
            port.send(q, deadline_ns=time.monotonic_ns()+40_000_000)
            expected[side]=q
            elapsed=time.monotonic()-tick
            if elapsed>PERIOD:
                raise RuntimeError('Motion loop exceeded 50 ms; closed without catch-up')
            if stop.wait(PERIOD-elapsed):
                raise InterruptedError('Operator stop')
        # Do not send while waiting for physical settling.
        port.tx.motion_open=False
        stable=None
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            rows=check_samples(ports,stop,expected)
            error=max(np.max(abs(np.array(rows[s]['q_rad'])-expected[s])) for s in ports)
            bundle.event('settle',side=side,feedback=rows,error_rad=float(error))
            stable=(stable or time.monotonic()) if error<=.006 else None
            if stable and time.monotonic()-stable>=.5:
                return rows
            stop.wait(.025)
        raise TimeoutError('Pose did not settle within 0.006 rad for 0.5 s')
    finally:
        port.tx.motion_open=False


def capture(ports,bundle,stop,side,q,out):
    expected={s:(np.array(q) if s==side else np.zeros(6)) for s in ports}
    log=(out.parent/(out.name+'.stdout')).open('x')
    child=subprocess.Popen([sys.executable,str(ROOT/'camera_preflight.py'),'--output',str(out)],
                           stdout=log,stderr=subprocess.STDOUT)
    samples=[]
    try:
        deadline=time.monotonic()+60
        while child.poll() is None:
            if time.monotonic()>deadline:
                raise TimeoutError('Camera capture timeout')
            rows=check_samples(ports,stop,expected,.006)
            row=dict(wall_ns=time.time_ns(),feedback=rows)
            samples.append(row)
            bundle.event('capture_feedback',capture=out.name,sample=row)
            stop.wait(.025)
        if child.returncode:
            raise RuntimeError('Camera process failed; see '+str(log.name))
        # Serialize one snapshot at a time. A single large json.dumps can hold
        # the GIL long enough to starve SocketCAN readers after image capture.
        with (out/'synchronized_feedback.json').open('x') as f:
            f.write('[\n')
            for i,snapshot in enumerate(samples):
                if i:f.write(',\n')
                f.write(json.dumps(snapshot))
            f.write('\n]\n')
        cam=json.loads((out/'result.json').read_text())
        if not cam['can_tx_unchanged']:
            raise RuntimeError('Unexpected CAN transmission during capture')
        for role in ('head',side):
            stamp=cam['cameras'][role]['capture_time_ns']
            if not samples or min(abs(x['wall_ns']-stamp) for x in samples)>100_000_000:
                raise RuntimeError('Camera lacks feedback within 100 ms')
    finally:
        if child.poll() is None:
            child.terminate()
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill();child.wait(timeout=2)
        log.close()


def reacquire_stationary_feedback(ports,bundle,stop,expected):
    """Wait with all send gates closed; stale feedback never authorizes a send."""
    if any(p.tx.motion_open for p in ports.values()):
        raise RuntimeError('Feedback reacquisition requires closed command gates')
    deadline=time.monotonic()+2
    good=0
    while time.monotonic()<deadline:
        try:
            rows=check_samples(ports,stop,expected,.006)
            good+=1;bundle.event('fresh_stationary_readback',feedback=rows)
            if good>=3:return
        except RuntimeError as exc:
            if stop.is_set() or not str(exc).startswith('Joint feedback stale'):raise
            good=0
        if stop.wait(.025):raise InterruptedError('Stopped during feedback reacquisition')
    raise TimeoutError('No stable fresh feedback after camera archive')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--shadow',action='store_true');mode.add_argument('--collect',action='store_true')
    ap.add_argument('--output',type=Path);ap.add_argument('--shadow-result',type=Path)
    ap.add_argument('--per-arm',type=int,choices=(6,),default=6)
    ap.add_argument('--start-at-left-pose',action='store_true',
                    help='Explicit continuation after a stopped capture at the first left pose; no automatic recovery')
    args=ap.parse_args()
    plan=json.loads(PLAN.read_text());config=validate(plan)
    recovery_path=ROOT/'full-calibration-01/validation-home-recovery-v2.json'
    recovery=json.loads(recovery_path.read_text())
    recovery_q=np.array(recovery['initial_left_q_rad'])
    lo,hi=map(np.array,sdk_joint_bounds())
    if recovery_q.shape!=(6,) or not np.isfinite(recovery_q).all() or np.any(recovery_q<lo) or np.any(recovery_q>hi) or np.max(abs(recovery_q))>.006:
        raise ValueError('Invalid frozen near-zero recovery start')
    for name,digest in recovery['source_sha256'].items():
        if sha(name)!=digest:raise ValueError('Recovery source changed')
    frozen=ROOT/'full-calibration-01/solve1/freeze.json'
    if args.collect:
        receipt=json.loads(frozen.read_text())
        if receipt['calibration_sha256']!=sha(frozen.parent/'calibration.json'):
            raise ValueError('Calibration changed after freeze')
    provenance={str(p):sha(p) for p in [Path(__file__),PLAN,Path(hw.__file__),Path(factory.__file__),
                                       SDK_PARAMETER_SOURCE,ROOT/'camera_preflight.py']}
    import piper_sdk
    provenance[str(recovery_path)]=sha(recovery_path)
    provenance.update({str(p):sha(p) for p in Path(piper_sdk.__file__).parent.rglob('*.py')})
    if not args.shadow and not args.collect:
        print(json.dumps(dict(validated=True,provenance=provenance,
                              selected={s:[r['id'] for r in plan['arms'][s]['selected'][:args.per_arm]] for s in SERIAL}),indent=2));return
    if args.output is None: raise ValueError('--output required')
    if args.collect:
        if os.environ.get('PIPER_OPERATOR_AT_ESTOP')!='CONFIRMED' or not sys.stdin.isatty():
            raise RuntimeError('Physical E-stop operator and interactive terminal required')
        evidence=json.loads(args.shadow_result.read_text())
        if (not evidence.get('shadow_passed') or evidence['provenance']!=provenance
                or evidence.get('start_at_left_pose',False)!=args.start_at_left_pose):
            raise RuntimeError('Matching successful zero-TX shadow required')
        if not 0<=time.time_ns()-evidence['ended_wall_ns']<=3600_000_000_000:
            raise RuntimeError('Shadow is older than one hour')
    if shutil.disk_usage(ROOT).free<250*1024**2: raise RuntimeError('Insufficient disk space')
    out=args.output;out.mkdir(exist_ok=False)
    stop=threading.Event();bundle=Bundle(out,stop);ports={};locks=None;term=None;keythread=None
    result=dict(mode='collect' if args.collect else 'shadow',provenance=provenance,
                start_at_left_pose=args.start_at_left_pose,
                completed_captures=[],accepted=False,status='failed')
    oldsignals={sig:signal.signal(sig,lambda *_:stop.set()) for sig in (signal.SIGINT,signal.SIGTERM)}
    was_gc_enabled=gc.isenabled();gc.disable()
    try:
        buses={s:resolve_can_interface_by_serial(v) for s,v in SERIAL.items()}
        socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW).close()
        assert_idle(buses.values())
        locks=DeviceLocks(ROOT.parents[1]/'system_identification_locks',buses.values());locks.acquire()
        assert_idle(buses.values())
        result['tx_before']={s:hw.can_tx_count(b) for s,b in buses.items()}
        for s,b in buses.items():
            ports[s]=hw.HardwarePort(b,s,config,bundle,stop);ports[s].open()
        stop.wait(.8)
        initial={s:np.zeros(6) for s in ports}
        initial['left']=recovery_q.copy()
        if args.start_at_left_pose:
            initial['left']=np.array(plan['arms']['left']['selected'][0]['q_rad'])
        for _ in range(30):
            rows=check_samples(ports,stop,initial,.006)
            bundle.event('baseline',feedback=rows);stop.wait(.025)
        if args.shadow:
            capture(ports,bundle,stop,'left',initial['left'],out/'camera-stress')
            reacquire_stationary_feedback(ports,bundle,stop,initial)
            for tick in range(500):
                rows=check_samples(ports,stop,initial,.006)
                bundle.event('suppressed_target',tick=tick,feedback=rows)
                stop.wait(.01)
        if args.collect:
            term=PosixKeyboardTerminal();term.open()
            def keyboard():
                try:
                    while not stop.is_set():
                        if term.read_char(.025) in ('q','d',' '): stop.set()
                except BaseException: stop.set()
            keythread=threading.Thread(target=keyboard,daemon=True);keythread.start()
            print('q/d/SPACE stops sending; no automatic recovery on failure.',flush=True)
            for s,p in ports.items():
                p.monitor_exclusive=True
            print('Explicit completion of interrupted left zero return',flush=True)
            move(ports,bundle,stop,'left',recovery_q,np.zeros(6))
            for side in SERIAL:
                previous=np.zeros(6)
                chosen=plan['arms'][side]['selected'][:args.per_arm]
                first=np.array(chosen[0]['q_rad']);pilot=first*(.02/np.max(abs(first)))
                resuming=args.start_at_left_pose and side=='left'
                if not resuming:
                    print(side+' small-step check',flush=True)
                    move(ports,bundle,stop,side,np.zeros(6),pilot)
                    move(ports,bundle,stop,side,pilot,np.zeros(6))
                for index,r in enumerate(chosen):
                    print('Moving to '+r['id'],flush=True)
                    q=np.array(r['q_rad'])
                    if not (resuming and index==0):
                        if r['via_home'] and np.any(previous):
                            move(ports,bundle,stop,side,previous,np.zeros(6));previous=np.zeros(6)
                        move(ports,bundle,stop,side,previous,q)
                    capture(ports,bundle,stop,side,q,out/r['id'])
                    reacquire_stationary_feedback(ports,bundle,stop,
                                                   {s:(q if s==side else np.zeros(6)) for s in ports})
                    result['completed_captures'].append(dict(id=r['id'],side=side,split=r['split'],requested_q_rad=q.tolist()))
                    print('Captured '+r['id']+' ('+str(index+1)+'/6, '+r['split']+')',flush=True)
                    previous=q
                    if index==len(chosen)-1:
                        print(side+' returning to zero',flush=True)
                        move(ports,bundle,stop,side,q,np.zeros(6));previous=np.zeros(6)
                    if shutil.disk_usage(out).free<200*1024**2: raise RuntimeError('Disk reserve reached')
        result['status']='completed'
    except BaseException as exc:
        result['error']=repr(exc)
        print('Stopped: '+repr(exc),file=sys.stderr,flush=True)
    finally:
        stop.set()
        for p in ports.values():p.disarm()
        if keythread:keythread.join(timeout=.5)
        if term:
            try:term.close()
            except BaseException as exc:result['terminal_close_error']=repr(exc);result['status']='failed'
        for s,p in ports.items():
            try:p.close()
            except BaseException as exc:result['close_error_'+s]=repr(exc);result['status']='failed'
        if locks:locks.close()
        for sig,handler in oldsignals.items():signal.signal(sig,handler)
        result['tx_after']={s:hw.can_tx_count(p.interface) for s,p in ports.items()}
        result['sdk_frames']={s:p.tx.count if p.tx else 0 for s,p in ports.items()}
        result['tx_delta']={s:v-result.get('tx_before',{}).get(s,v) for s,v in result['tx_after'].items()}
        if args.shadow:result['shadow_passed']=result['status']=='completed' and all(v==0 for v in result['tx_delta'].values())
        elif result['tx_delta']!=result['sdk_frames']:result['status']='failed';result['tx_count_mismatch']=True
        result['ended_wall_ns']=time.time_ns()
        try:bundle.close()
        except BaseException as exc:result['archive_error']=repr(exc);result['status']='failed'
        if was_gc_enabled:gc.enable()
        result['events_sha256']=sha(out/'events.jsonl.gz')
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='completed' or (args.shadow and not result['shadow_passed']):raise SystemExit(2)


if __name__=='__main__':main()
