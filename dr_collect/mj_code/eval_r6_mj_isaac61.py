"""Closed-loop evaluation harness for RAS-Scene r6 dual-arm Piper (MuJoCo 250 Hz + Isaac Sim 6.1 --serve).

Connects a persistent `render_isaac_r6_61.py --serve PORT` renderer to live MuJoCo poses,
verifying:
1. Closed-loop 3-view (`head_camera`, `left_camera`, `right_camera`) serving latency & sync.
2. Exact parity (`first_image_diff` and multi-frame mean abs pixel diff) between closed-loop
   `--serve` frames, batch-rendered `episode/rgb_snapshots.npz`, and optional PhysX reference.
"""
import argparse
import io
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np

CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def _decode_snap(npz_path: Path, cam: str, idx: int) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as z:
        offs = z[f'{cam}_offsets']
        raw = z[f'{cam}_bytes'][int(offs[idx]):int(offs[idx + 1])]
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _send_npz(fh, **kwargs):
    buf = io.BytesIO()
    np.savez(buf, **kwargs)
    payload = buf.getvalue()
    fh.write(struct.pack('<I', len(payload)))
    fh.write(payload)
    fh.flush()


def _recv_npz(fh):
    head = fh.read(4)
    if len(head) < 4:
        return None
    nbytes = struct.unpack('<I', head)[0]
    with np.load(io.BytesIO(fh.read(nbytes)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', type=Path, nargs='+', required=True)
    _bundle_root = Path(__file__).resolve().parent.parent
    ap.add_argument('--ref-root', type=Path, default=_bundle_root / 'ref_physx')
    ap.add_argument('--pkg', type=Path, default=Path(os.environ.get('RP_PKG_DIR', str(_bundle_root / 'packages/rp121-calib1204/fast/package'))))
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--subframes', type=int, default=4)
    ap.add_argument('--check-frames', type=int, nargs='+', default=[0, 50, 100, 150],
                    help='Observation frame indices to test via --serve')
    ap.add_argument('--python', type=str, default=sys.executable)
    args = ap.parse_args()

    # Bind ephemeral TCP listener on 127.0.0.1
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    renderer_script = Path(__file__).resolve().parent / 'render_isaac_r6_61.py'
    cmd = [
        args.python, str(renderer_script),
        '--pkg', str(args.pkg),
        '--gpu', str(args.gpu),
        '--subframes', str(args.subframes),
        '--serve', str(port),
    ]
    print(f'Launching persistent Isaac 6.1 renderer on 127.0.0.1:{port} (GPU {args.gpu})...', flush=True)
    proc = subprocess.Popen(cmd)

    srv.settimeout(180.0)
    try:
        conn, _ = srv.accept()
    except Exception:
        proc.kill()
        proc.wait()
        raise RuntimeError('Isaac 6.1 --serve failed to connect within 180s; see renderer log')
    fh = conn.makefile('rwb')

    results = []
    try:
        for case_dir in args.case:
            case_dir = case_dir.resolve()
            slot = case_dir.parent.name
            ep = case_dir / 'episode'
            t_load0 = time.time()
            _send_npz(fh, cmd=np.asarray('episode'), case_dir=np.asarray(str(case_dir)))
            ack = _recv_npz(fh)
            assert ack is not None and int(ack['ok']) == 1
            load_s = time.time() - t_load0

            poses = np.load(ep / 'poses.npz', allow_pickle=False)
            n_total = len(poses['obs_times'])
            indices = [i for i in args.check_frames if 0 <= i < n_total]
            batch_snap = ep / 'rgb_snapshots.npz'
            ref_snap = args.ref_root / slot / 'case/episode/rgb_snapshots.npz'
            if not ref_snap.exists():
                ref_snap = args.ref_root / slot / 'attempt/case/episode/rgb_snapshots.npz'

            per_frame = []
            t_frames0 = time.time()
            for idx in indices:
                c_mats = poses['clutter_mats'][idx] if len(poses['clutter_prims']) else np.zeros((0, 4, 4), dtype=np.float64)
                _send_npz(
                    fh,
                    cmd=np.asarray('frame'),
                    link_names=poses['link_names'],
                    link_mats=poses['link_mats'][idx],
                    bottle_prims=poses['bottle_prims'],
                    bottle_mats=poses['bottle_mats'][idx],
                    clutter_prims=poses['clutter_prims'],
                    clutter_mats=c_mats,
                    time_s=np.float64(poses['obs_times'][idx]),
                )
                resp = _recv_npz(fh)
                assert resp is not None
                row = {'frame': int(idx), 'attempts': int(resp['attempts']), 'vs_batch': {}, 'vs_physx': {}}
                for cam in CAMERAS:
                    img_srv = resp[cam]
                    if batch_snap.exists():
                        img_bat = _decode_snap(batch_snap, cam, idx)
                        row['vs_batch'][cam] = round(float(np.mean(np.abs(img_srv.astype(np.float32) - img_bat.astype(np.float32)))), 3)
                    if ref_snap.exists():
                        img_ref = _decode_snap(ref_snap, cam, idx)
                        row['vs_physx'][cam] = round(float(np.mean(np.abs(img_srv.astype(np.float32) - img_ref.astype(np.float32)))), 3)
                per_frame.append(row)
            dt_frames = time.time() - t_frames0
            res = {
                'slot': slot,
                'load_s': round(load_s, 2),
                'n_checked': len(indices),
                'ms_per_3view_frame': round(1000.0 * dt_frames / max(len(indices), 1), 1),
                'first_frame_vs_batch': per_frame[0]['vs_batch'] if per_frame else {},
                'first_frame_vs_physx': per_frame[0]['vs_physx'] if per_frame else {},
                'frames': per_frame,
            }
            results.append(res)
            print('EVAL_SERVE', json.dumps(res), flush=True)

        _send_npz(fh, cmd=np.asarray('quit'))
    finally:
        fh.close()
        conn.close()
        srv.close()
        proc.wait(timeout=30)

    print('ALL_EVAL_DONE', json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
