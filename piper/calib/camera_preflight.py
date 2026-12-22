"""Camera-only reconnaissance. No CAN sockets, SDK, motion or calibration writes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pyrealsense2 as rs

EXPECTED_USB = dict(head="214523023652", left="401323026486", right="401323028203")
LOCK_ROOT = Path(os.environ.get('ROBORAS_LOCK_DIR', '/tmp/roboras_device_locks'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def usb_identity(device):
    port = Path(device.get_info(rs.camera_info.physical_port)).resolve()
    for p in (port, *port.parents):
        if (p / 'serial').is_file() and (p / 'idVendor').is_file():
            return (p / 'serial').read_text().strip(), str(p)
    raise RuntimeError('Cannot resolve SDK physical port to USB device: ' + str(port))


def tx_counts():
    return {p.name: int((p / 'statistics/tx_packets').read_text())
            for p in Path('/sys/class/net').glob('can*')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    out = Path(args.output)
    if shutil.disk_usage(out.parent).free < 100 * 1024**2:
        raise RuntimeError('Less than 100 MiB available for small preflight capture')
    out.mkdir(exist_ok=False)
    result = dict(time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  camera_only=True, sdk_motion_calls=0, fitted=False, accepted=False,
                  expected_usb=EXPECTED_USB, cameras={},
                  realsense_module=rs.__file__, tx_before=tx_counts())
    locks = []
    try:
        LOCK_ROOT.mkdir(parents=True, exist_ok=True)
        devices = list(rs.context().query_devices())
        by_usb = {}
        for device in devices:
            usb, port = usb_identity(device)
            if usb in by_usb:
                raise RuntimeError('Duplicate USB serial: ' + usb)
            by_usb[usb] = (device, port)
        if not set(EXPECTED_USB.values()) <= set(by_usb):
            raise RuntimeError('Expected cameras absent: ' + repr(set(EXPECTED_USB.values()) - set(by_usb)))
        names = ['camera_' + role for role in EXPECTED_USB]
        names += ['camera_' + sn for sn in EXPECTED_USB.values()]
        names += ['camera_' + d.get_info(rs.camera_info.serial_number) for d, _ in by_usb.values()]
        for name in sorted(set(names)):
            f = (LOCK_ROOT / (name + '.lock')).open('a')
            locks.append(f)
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        nodes = sorted(str(p) for p in Path('/dev').glob('video*'))
        owners = subprocess.run(['fuser', *nodes], capture_output=True, text=True, timeout=10)
        result['camera_owners_before'] = dict(code=owners.returncode, stdout=owners.stdout, stderr=owners.stderr)
        if owners.returncode != 1:
            raise RuntimeError('Cameras occupied or ownership query failed')
        for role, usb in EXPECTED_USB.items():
            device, port = by_usb[usb]
            sn = device.get_info(rs.camera_info.serial_number)
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_device(sn)
            cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
            profile = pipe.start(cfg)
            try:
                end = time.monotonic() + 10
                for _ in range(30):
                    if time.monotonic() > end:
                        raise TimeoutError('Warmup deadline exceeded')
                    frames = pipe.wait_for_frames(1500)
                color = frames.get_color_frame()
                img = np.asanyarray(color.get_data()).copy()
                intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                row = dict(usb_serial=usb, sdk_serial=sn, usb_path=port,
                           serial_equal=usb == sn, image=role+'.png',
                           resolution=[intr.width, intr.height],
                           K=[[intr.fx,0,intr.ppx],[0,intr.fy,intr.ppy],[0,0,1]],
                           D=list(intr.coeffs), distortion_model=str(intr.model),
                           frame_number=int(color.get_frame_number()),
                           capture_time_ns=time.time_ns(), camera_timestamp_ms=color.get_timestamp())
                if not cv2.imwrite(str(out/row['image']), img):
                    raise OSError('Image save failed')
                row['image_sha256'] = hashlib.sha256((out/row['image']).read_bytes()).hexdigest()
                observations = {}
                for name in ('DICT_5X5_100','DICT_4X4_100','DICT_6X6_250'):
                    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,name)))
                    corners, ids, _ = det.detectMarkers(img)
                    observations[name] = dict(ids=[] if ids is None else ids.flatten().tolist(),
                                              corners=[c.reshape(4,2).tolist() for c in corners])
                row['marker_observations'] = observations
                result['cameras'][role] = row
                preview = cv2.resize(img,(640,360))
                cv2.putText(preview, role+' USB '+usb, (12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
                cv2.imwrite(str(out/(role+'-preview.jpg')),preview)
            finally:
                pipe.stop()
            write(out/'result.json',result)
        result['status'] = 'camera_capture_completed'
    except BaseException as exc:
        result['status'] = 'failed'
        result['error'] = repr(exc)
        raise
    finally:
        for f in reversed(locks):
            f.close()
        result['tx_after'] = tx_counts()
        result['can_tx_unchanged'] = result['tx_before'] == result['tx_after']
        write(out/'result.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
