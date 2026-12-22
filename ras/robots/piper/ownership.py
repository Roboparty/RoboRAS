"""Linux ownership checks shared by capture, sysid and home."""
from pathlib import Path
import os
import re
import subprocess


class HardwareBusy(RuntimeError):
    pass


def is_device_process(command):
    """Identify hardware users, without treating an offline archive as a robot.

    Kernel CAN and video owners remain authoritative checks regardless of the
    executable name. Queue/finalization names cover the existing handover path.
    """
    return any(word in command.lower() for word in
               ('collect', 'record_trajectory', 'head_reset', 'head_gate',
                'deploy', 'inference', 'deferred_supplement', 'finalize_robot',
                'final_hardware', 'wrist_support', 'controller-id', 'capture-run',
                'ras robot home'))


def inspect_owners(buses):
    can = {p.name: p.read_text() for p in Path('/proc/net/can').glob('rcvlist_*')}
    if not can:
        raise RuntimeError('Linux SocketCAN receive lists unavailable')
    receivers = [line.strip() for value in can.values() for line in value.splitlines()
                 if any(re.match(r'^\s*' + re.escape(bus) + r'\s', line) for bus in (*buses, 'any'))]
    nodes = sorted(str(p) for p in Path('/dev').glob('video*'))
    video = subprocess.run(['fuser', *nodes], capture_output=True, text=True,
                           timeout=10) if nodes else None
    if video is not None and video.returncode not in (0, 1):
        raise RuntimeError('Cannot inspect camera owners: ' + video.stderr)
    # Ignore this process and its launcher ancestors, never another controller.
    ancestors, pid = set(), os.getpid()
    while pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        try:
            pid = int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    processes = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if int(path.parent.name) in ancestors:
                continue
            words = path.read_bytes().decode(errors='replace').split('\0')
            if not words or not any('python' in w for w in words[:1]):
                continue
            command = ' '.join(words)
            if is_device_process(command):
                processes.append(dict(pid=int(path.parent.name), command=command))
        except (OSError, ValueError):
            continue
    return dict(can=can, receivers=receivers, camera_pids=video.stdout.strip() if video else '',
                camera_details=video.stderr.strip() if video else '', processes=processes)


def assert_idle(buses):
    result = inspect_owners(buses)
    if result['receivers'] or result['camera_pids'] or result['processes']:
        raise HardwareBusy('他人正在使用设备；等待释放，不抢占：' + str(result))
    return result


class DeviceLocks:
    def __init__(self, root, names):
        self.root, self.names, self.files = Path(root), sorted(set(names)), []

    def acquire(self):
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            for name in self.names:
                f = (self.root / (name + '.lock')).open('a')
                self.files.append(f)
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.close()
            raise

    def close(self):
        for f in reversed(self.files):
            f.close()
        self.files.clear()
