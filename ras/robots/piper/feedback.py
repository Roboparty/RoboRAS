"""Independent receive-only SocketCAN feedback, adapted from RawCAN (2026-10-19).

Preserves kernel wall timestamps and receive monotonic timestamps separately.
No SDK or sending methods are used here.
"""
import json
import math
from collections import deque
from pathlib import Path
import socket
import struct
import threading
import time

from ras.robots.piper.ownership import HardwareBusy


class PassiveFeedback:
    def __init__(self, side, bus, output):
        self.side, self.bus = side, bus
        self.error, self.latest, self.pairs, self.gripper = None, None, {}, None
        self.stopped = threading.Event()
        self.pending, self.pending_lock = deque(maxlen=512), threading.Lock()
        self.monitor_exclusive, self.external_motion = False, None
        self.raw = self.samples = self.sock = self.thread = None
        try:
            self.raw = (Path(output) / (side + '_raw_can.jsonl')).open('x', encoding='utf-8')
            self.samples = (Path(output) / (side + '_feedback.jsonl')).open('x', encoding='utf-8')
            self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            self.sock.setsockopt(socket.SOL_SOCKET, 35, 1)  # SO_TIMESTAMPNS
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
            self.sock.settimeout(.1)
            self.sock.bind((bus,))
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def _loop(self):
        try:
            while not self.stopped.is_set():
                try:
                    packet, ancillary, flags, _ = self.sock.recvmsg(16, 128)
                except socket.timeout:
                    continue
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                    raise RuntimeError('Truncated CAN data')
                cid, size, data = struct.unpack('=IB3x8s', packet)
                mono, wall, kernel = time.monotonic_ns(), time.time_ns(), None
                for level, kind, value in ancillary:
                    if level == socket.SOL_SOCKET and kind == 35:
                        sec, ns = struct.unpack('@ll', value[:struct.calcsize('@ll')])
                        kernel = sec * 1_000_000_000 + ns
                if kernel is None or cid & 0x20000000:
                    raise RuntimeError('Missing kernel timestamp or CAN error')
                row = dict(can_id=cid, data_hex=data[:size].hex(), kernel_time_ns=kernel,
                           host_monotonic_ns=mono, host_time_ns=wall)
                self.raw.write(json.dumps(row) + '\n')
                if cid in (0x150, 0x151, 0x155, 0x156, 0x157, 0x159, 0x471):
                    own = False
                    with self.pending_lock:
                        for intent in list(self.pending):
                            if intent[:2] == (cid, data[:size]) and 0 <= mono - intent[2] < 1_000_000_000:
                                self.pending.remove(intent)
                                own = True
                                break
                    if self.monitor_exclusive and not own:
                        self.external_motion = row
                if cid == 0x2A8:
                    self.gripper = (struct.unpack('>i', data[:4])[0] / 1000., kernel)
                if cid in (0x2A5, 0x2A6, 0x2A7):
                    self.pairs[cid] = ([v * math.pi / 180000 for v in struct.unpack('>ii', data)], kernel)
                if cid != 0x2A7 or len(self.pairs) != 3 or self.gripper is None:
                    continue
                stamps = [self.pairs[i][1] for i in (0x2A5, 0x2A6, 0x2A7)]
                q = sum([self.pairs[i][0] for i in (0x2A5, 0x2A6, 0x2A7)], [])
                self.latest = dict(side=self.side, q_rad=q, gripper_mm=self.gripper[0],
                                   qpos_rad_mm=q + [self.gripper[0]],
                                   pair_kernel_time_ns=stamps, gripper_kernel_time_ns=self.gripper[1],
                                   host_monotonic_ns=mono, host_time_ns=wall,
                                   monotonic_s=(mono - (wall - min(stamps))) / 1e9,
                                   source='independent_socketcan', independent=True)
                self.samples.write(json.dumps(self.latest) + '\n')
        except BaseException as exc:
            self.error = repr(exc)

    def read(self):
        # Image/JSON work can briefly starve Python receiver threads. Yield to
        # the receiver and drain its queue; never return an old measurement.
        end = time.monotonic() + .75
        while self.latest is not None and not self.error and not self.external_motion:
            stamps = self.latest['pair_kernel_time_ns'] + [self.latest['gripper_kernel_time_ns']]
            if 0 <= (time.time_ns() - min(stamps)) / 1e9 <= .25:
                break
            if time.monotonic() >= end:
                break
            time.sleep(.005)
        if self.external_motion:
            raise HardwareBusy('检测到其他控制器运动指令；停止自己的发送，不接管：' + str(self.external_motion))
        if self.error or self.latest is None:
            raise RuntimeError('Feedback unavailable: ' + str(self.error))
        row = dict(self.latest)
        stamps = row['pair_kernel_time_ns'] + [row['gripper_kernel_time_ns']]
        if not 0 <= (time.time_ns() - min(stamps)) / 1e9 <= .25:
            raise RuntimeError('Actual feedback stale')
        return row

    def intent(self, cid, payload):
        with self.pending_lock:
            self.pending.append((cid, bytes(payload), time.monotonic_ns()))

    def close(self):
        self.stopped.set()
        if self.thread:
            self.thread.join(2)
        if self.sock:
            self.sock.close()
        for f in (self.raw, self.samples):
            if f:
                f.close()
