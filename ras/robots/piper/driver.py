"""Minimal SDK MOVE J port, extracted from the existing SweepArm/Recorder path.

Explicit enable, MOVE J, stop, read-only limit queries and ordinary gripper
motion may leave the transport. Parameter, zero and exposure writes are blocked.
"""
import json
import math
import time

import numpy as np


def allowed_frame(cid, data, motion_open, gripper_open=False):
    d = bytes(data)
    if len(d) != 8:
        return False
    if cid == 0x472:
        return 1 <= d[0] <= 6 and d[1] in (1, 2) and d[2:] == bytes(6)
    if not motion_open:
        return False
    if cid == 0x471:
        return d == bytes([7, 2, 0, 0, 0, 0, 0, 0])
    if cid == 0x151:
        return d[:2] == bytes([1, 1]) and 1 <= d[2] <= 100 and d[3:] == bytes(5)
    if cid == 0x150:
        return d == bytes([1, 0, 0, 0, 0, 0, 0, 0])  # stop, never reset
    if cid == 0x159:
        import struct
        angle, effort, code, set_zero = struct.unpack('>ihBB', d)
        return gripper_open and 0 <= angle <= 100000 and 0 <= effort <= 5000 and code == 1 and set_zero == 0
    return cid in (0x155, 0x156, 0x157)


class PiperArm:
    def __init__(self, side, bus, output, feedback):
        # Optional dependency: never imported by offline commands.
        try:
            from piper_sdk import C_PiperInterface_V2
        except ImportError as exc:
            raise ImportError("Piper 真机运动需要 pip install '.[hardware]' 和 Linux SocketCAN") from exc
        self.side, self.bus, self.feedback = side, bus, feedback
        self.sdk, self.tx = None, None
        self.motion_open, self.failed_send = False, False
        self.limits, self.enabled = None, False
        try:
            self.tx = (output / (side + '_sdk_tx.jsonl')).open('x', encoding='utf-8')
            self.sdk = C_PiperInterface_V2(can_name=bus, start_sdk_joint_limit=False,
                                         start_sdk_gripper_limit=False)
            transport = self.sdk.GetCanBus()
            original = transport.SendCanMessage
            self._transport, self._original_send = transport, original

            def send(cid, data):
                if not allowed_frame(cid, data, self.motion_open, getattr(self, '_gripper_open', False)):
                    raise RuntimeError('禁止参数/零位/非授权写入: ' + hex(cid))
                stamp = time.monotonic_ns()
                self.tx.write(json.dumps(dict(can_id=cid, data_hex=bytes(data).hex(),
                                              monotonic_ns=stamp)) + '\n')
                self.feedback.intent(cid, data)
                try:
                    result = original(cid, data)
                    if result != transport.CAN_STATUS.SEND_MESSAGE_SUCCESS:
                        raise RuntimeError('SDK CAN send failed: ' + str(result))
                    return result
                except BaseException:
                    self.failed_send = True
                    self.motion_open = False
                    raise

            transport.SendCanMessage = send
            self._send_wrapper = send
            self.sdk.ConnectPort(can_init=False, piper_init=False)
        except BaseException:
            self.close()
            raise

    def query_limits(self):
        rows = []
        for joint in range(1, 7):
            values = {}
            for kind in (1, 2):
                getter = self.sdk.GetCurrentMotorAngleLimitMaxVel if kind == 1 else self.sdk.GetCurrentMotorMaxAccLimit
                stamp = float(getter().time_stamp)
                self.sdk.SearchMotorMaxAngleSpdAccLimit(joint, kind)
                end = time.monotonic() + 2
                while True:
                    message = getter()
                    item = (message.current_motor_angle_limit_max_vel if kind == 1
                            else message.current_motor_max_acc_limit)
                    motor = item.motor_num if kind == 1 else item.joint_motor_num
                    if float(message.time_stamp) > stamp and int(motor) == joint:
                        break
                    if time.monotonic() > end:
                        raise TimeoutError('只读固件限位查询无应答')
                    time.sleep(.01)
                if kind == 1:
                    values.update(lower_raw=int(item.min_angle_limit), upper_raw=int(item.max_angle_limit),
                                  speed_raw=int(item.max_joint_spd))
                else:
                    values['acceleration_raw'] = int(item.max_joint_acc)
            values.update(lower_rad=math.radians(values['lower_raw'] / 10),
                          upper_rad=math.radians(values['upper_raw'] / 10),
                          max_velocity_rad_s=values['speed_raw'] / 1000,
                          max_acceleration_rad_s2=values['acceleration_raw'] / 1000)
            if (values['lower_rad'] >= values['upper_rad'] or
                    min(values['max_velocity_rad_s'], values['max_acceleration_rad_s2']) <= 0):
                raise ValueError('固件限位/速度/加速度不可读；不写入修复')
            rows.append(values)
        if self.limits is None:
            self.limits = rows
        return rows

    def validate(self, target):
        q = np.asarray(target, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or self.limits is None:
            raise ValueError('需要六个有限关节角与实测固件限位')
        encoded = np.rint(q * 180000 / np.pi).astype(int)
        actual_target = encoded * np.pi / 180000
        from ras.robots.piper.limits import validate
        validate(q, [r['lower_rad'] for r in self.limits], [r['upper_rad'] for r in self.limits])
        validate(actual_target, [r['lower_rad'] for r in self.limits], [r['upper_rad'] for r in self.limits])
        if any(x < r['lower_rad'] or x > r['upper_rad'] for x, r in zip(actual_target, self.limits)):
            raise ValueError('关节目标超出只读固件限位')
        return encoded, actual_target

    def health(self, require_enabled=True):
        self.feedback.read()
        message = self.sdk.GetArmStatus()
        status = message.arm_status
        if not 0 <= time.time() - float(message.time_stamp) <= .5:
            raise RuntimeError('机器人状态反馈不可读/过期')
        if int(status.arm_status) or int(status.err_code):
            raise RuntimeError(f'固件故障/急停: {status.arm_status}/{status.err_code}')
        if int(status.ctrl_mode) == 2 or int(status.mode_feed) == 4 or int(status.teach_status) in (1, 3, 4, 5, 7):
            raise RuntimeError('示教/MIT 状态不接管、不复位')
        low = self.sdk.GetArmLowSpdInfoMsgs()
        if require_enabled:
            for index in range(1, 7):
                motor = getattr(low, f'motor_{index}')
                if not motor.foc_status.driver_enable_status:
                    raise RuntimeError('关节驱动未使能')
        return dict(ctrl_mode=int(status.ctrl_mode), status=int(status.arm_status),
                    error_code=int(status.err_code), timestamp=float(message.time_stamp))

    def enable(self):
        self.health(require_enabled=False)
        # Preload measured position, avoiding any historical target on enable.
        self.motion_open = True
        self.move_j(self.feedback.read()['q_rad'], 20, require_enabled=False)
        self.sdk.EnableArm(7, 2)
        end = time.monotonic() + 3
        while True:
            try:
                self.health()
                self.enabled = True
                return
            except RuntimeError:
                if time.monotonic() > end:
                    raise
                time.sleep(.02)

    def move_j(self, target, speed_percent, require_enabled=True):
        if isinstance(speed_percent, bool) or int(speed_percent) != speed_percent or not 1 <= speed_percent <= 100:
            raise ValueError('MOVE J 档位须为 1..100 的整数')
        self.health(require_enabled=require_enabled)
        encoded, quantized = self.validate(target)
        self.sdk.MotionCtrl_2(ctrl_mode=1, move_mode=1, move_spd_rate_ctrl=int(speed_percent))
        self.sdk.JointCtrl(*[int(v) for v in encoded])
        return quantized.tolist()

    def emergency_stop(self):
        # Never clear an existing emergency stop or disable load-bearing motors.
        self.motion_open = True
        try:
            self.sdk.MotionCtrl_1(emergency_stop=1)
        finally:
            self.motion_open = False

    def close(self):
        self.motion_open = False
        sdk, tx = self.sdk, self.tx
        transport = getattr(self, '_transport', None)
        if transport is not None and transport.SendCanMessage is getattr(self, '_send_wrapper', None):
            transport.SendCanMessage = self._original_send
        self.sdk = self.tx = None
        try:
            if sdk:
                sdk.DisconnectPort(thread_timeout=1.)
        finally:
            if tx:
                tx.close()


class PiperDriver(PiperArm):
    """RobotDriver 的 Piper 实现；Session 可传入先启动的独立观察器。

    SDK 构造时不访问设备；connect 显式打开。夹爪行程由现场配置给出。
    """
    def __init__(self, side='left', bus=None, output=None, feedback=None,
                 gripper_max_opening_m=None, **config):
        from pathlib import Path
        self.side = side
        self.bus = bus or ('can1' if side == 'left' else 'can0')
        self.output = Path(output) if output is not None else None
        self.feedback = feedback
        self.gripper_max_opening_m = gripper_max_opening_m
        self.lock_dir = config.get("lock_dir")
        self._owns_feedback = feedback is None
        self._connected = False
        self._gripper_open = False
        self._device_lock = None
        self.sdk = self.tx = None
        self.motion_open = False

    def connect(self):
        if self._connected:
            return
        if self.output is None:
            raise ValueError('Piper connect 需要独立日志 output 目录')
        if self._owns_feedback:
            from ras.robots.piper.ownership import assert_idle, DeviceLocks
            from ras.robots.piper.feedback import PassiveFeedback
            from pathlib import Path
            import os
            assert_idle([self.bus])
            self.output.mkdir(parents=True, exist_ok=True)
            self._device_lock = DeviceLocks(self.lock_dir or Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / 'ras-locks', [self.bus])
            self._device_lock.acquire()
            try:
                assert_idle([self.bus])
                self.feedback = PassiveFeedback(self.side, self.bus, self.output)
                self.feedback.monitor_exclusive = True
                end = time.monotonic() + 3
                while True:
                    try:
                        self.feedback.read()
                        break
                    except RuntimeError:
                        if time.monotonic() >= end:
                            raise
                        time.sleep(.02)
            except BaseException:
                self.close()
                raise
        try:
            super().__init__(self.side, self.bus, self.output, self.feedback)
            self._connected = True
        except BaseException:
            self.close()
            raise

    def read_state(self):
        from ras.robots.protocol import RobotState
        from ras.robots.spec import load_spec
        if not self._connected:
            raise RuntimeError('Piper 尚未 connect')
        row = self.feedback.read()
        return RobotState(self.side, tuple(j.name for j in load_spec().arms[self.side].joints),
                          tuple(row['q_rad']), row['gripper_mm'] / 1000,
                          row['monotonic_s'], 'host_monotonic_mapped_kernel', row)

    def query_firmware_limits(self):
        if not self._connected:
            raise RuntimeError('Piper 尚未 connect')
        return self.query_limits()

    def move_gripper(self, opening_m, *, effort):
        if (self.gripper_max_opening_m is None or not np.isfinite(self.gripper_max_opening_m) or
                not 0 < self.gripper_max_opening_m <= .1):
            raise ValueError('需提供现场 gripper_max_opening_m；不改夹爪行程配置')
        if (not np.isfinite(opening_m) or not 0 <= opening_m <= self.gripper_max_opening_m or
                not np.isfinite(effort) or not 0 <= effort <= 5):
            raise ValueError('夹爪目标超出显式行程或 SDK 力矩范围')
        self.health(require_enabled=self.enabled)
        self.motion_open, self._gripper_open = True, True
        try:
            # SDK: 0.001 mm / 0.001 N.m；enable=1，set_zero=0。
            self.sdk.GripperCtrl(round(opening_m * 1e6), round(effort * 1000), 1, 0)
        finally:
            self._gripper_open = False
        return self.read_state()

    def home(self):
        from ras.robots.spec import load_spec
        self.read_state()
        target = load_spec().arms[self.side].home_rad
        if self.limits is None:
            self.query_firmware_limits()
        if not self.enabled:
            self.enable()
        self.move_j(target, 20)
        end = time.monotonic() + 120
        while time.monotonic() < end:
            self.health()
            state = self.read_state()
            if max(abs(a-b) for a, b in zip(state.q_rad, target)) <= .005:
                return state
            time.sleep(.02)
        raise TimeoutError('Piper home 独立读回未到达零位')

    def stop(self):
        self.emergency_stop()

    def close(self):
        try:
            super().close()
        finally:
            self._connected = False
            if self._owns_feedback and self.feedback is not None:
                self.feedback.close()
                self.feedback = None
            if self._device_lock:
                self._device_lock.close()
                self._device_lock = None
