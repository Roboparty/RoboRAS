"""Bounded receive-only inspection; no SDK controller instance or transmit calls."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ras.robots.piper.feedback import PassiveFeedback
from ras.robots.piper.ownership import assert_idle, DeviceLocks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--can-left', default=os.environ.get('ROBORAS_CAN_LEFT', 'can0'))
    ap.add_argument('--can-right', default=os.environ.get('ROBORAS_CAN_RIGHT', 'can1'))
    args = ap.parse_args()
    try:
        import can
        from piper_sdk.protocol.protocol_v2.piper_protocol_v2 import C_PiperParserV2
        from piper_sdk.piper_msgs.msg_v2 import PiperMessage
    except ImportError as exc:
        raise ImportError("Requires hardware extras: pip install -e '.[hardware]'") from exc
    out = Path(args.output)
    out.mkdir(exist_ok=False)
    buses = dict(left=args.can_left, right=args.can_right)
    # Load the kernel receive-only socket facility before inspecting receive lists.
    socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW).close()
    result = dict(camera_opened=False, sdk_instances=0, motion_sends=0, buses=buses, feedback={}, errors={})
    def save():
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    def tx():
        return {s:int((Path('/sys/class/net')/b/'statistics/tx_packets').read_text()) for s,b in buses.items()}
    locks = DeviceLocks(os.environ.get('ROBORAS_LOCK_DIR', '/tmp/roboras_device_locks'),list(buses.values()))
    receivers = {}
    result['tx_before'] = tx()
    try:
        result['owners_before'] = assert_idle(buses.values())
        locks.acquire()
        assert_idle(buses.values())
        for side,bus in buses.items():
            state = (Path('/sys/class/net')/bus/'operstate').read_text().strip()
            if state != 'up':
                raise RuntimeError(bus+' is not UP')
            receivers[side] = PassiveFeedback(side,bus,out)
            receivers[side].monitor_exclusive = True
        time.sleep(3)
        result['measurement_time_ns'] = time.time_ns()
        for side,reader in receivers.items():
            try:
                result['feedback'][side] = reader.read()
            except Exception as exc:
                result['errors'][side] = repr(exc)
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        for r in receivers.values():
            r.close()
        locks.close()
        result['tx_after'] = tx()
        result['can_tx_unchanged'] = result['tx_before'] == result['tx_after']
        save()
    parser = C_PiperParserV2()
    result['decoded_status'] = {}
    for side in buses:
        status = dict(motors={})
        path = out/(side+'_raw_can.jsonl')
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                cid = row['can_id']
                if cid != 0x2A1 and not 0x261 <= cid <= 0x266:
                    continue
                msg = PiperMessage()
                parser.DecodeMessage(can.Message(arbitration_id=cid,data=bytes.fromhex(row['data_hex']),
                    is_extended_id=False,timestamp=row['kernel_time_ns']/1e9),msg)
                if cid == 0x2A1:
                    a = msg.arm_status_msgs
                    status['arm'] = {k:getattr(a,k) for k in ('ctrl_mode','arm_status','mode_feed','teach_status','motion_status','err_code')}
                    status['arm']['kernel_time_ns'] = row['kernel_time_ns']
                else:
                    m = getattr(msg,'arm_low_spd_feedback_'+str(cid-0x260))
                    status['motors'][str(cid-0x260)] = dict(foc_status_code=m.foc_status_code,
                        flags=vars(m.foc_status),voltage_V=m.vol/10,kernel_time_ns=row['kernel_time_ns'])
        result['decoded_status'][side] = status
    save()
    print(json.dumps({k:v for k,v in result.items() if k != 'owners_before'},ensure_ascii=False))
    return int(bool(result['errors']) or not result['can_tx_unchanged'])


if __name__ == '__main__':
    raise SystemExit(main())
