"""Model-independent RoboRAS `ras-policy-jsonl/1` policy adapter & multi-lane TCP server.

Modes:
  - hold:    holds initial home command (0% SR smoke/wiring baseline).
  - oracle:  replays recorded 60ms `signals/label` from HDF5 matching `(slot, seed)` (parity gate).
  - factory: loads `--factory module:callable --weights <path>` implementing:
               factory(weights=..., device=...) -> policy with
               .reset(context_dict) -> dict (optional metadata)
               .predict(observation_dict) -> np.ndarray shape [N, 14] or dict(actions=..., execute_steps=...)

Can run either over stdin/stdout JSONL (`--policy-cmd`) or as a concurrent TCP server (`--serve-tcp 127.0.0.1:PORT`)
so one GPU-resident model checkpoint serves N parallel Isaac evaluation lanes cleanly.
"""
import argparse
import base64
import importlib
import json
from pathlib import Path
import socket
import socketserver
import sys
import threading

import cv2
import numpy as np

GRIPPER_MAX_M = 0.070


def decode_jpeg_rgb(b64_str: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Failed to decode JPEG image')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class HoldPolicy:
    def __init__(self, chunk_len: int = 16):
        self.chunk_len = int(chunk_len)
        self.home = None

    def reset(self, req: dict) -> dict:
        self.home = np.asarray(req['initial_command'], dtype=np.float64)
        return {'mode': 'hold', 'chunk_len': self.chunk_len}

    def predict(self, obs: dict, step_idx: int) -> dict:
        chunk = np.repeat(self.home[None, :], self.chunk_len, axis=0)
        return {'actions': chunk.tolist(), 'execute_steps': self.chunk_len}


class OracleHdf5Policy:
    """Lookup recorded `episode.hdf5` `signals/label` by seed or slot for closed-loop parity certification."""
    allow_privileged_reset = True

    def __init__(self, oracle_root: Path, chunk_len: int = 1):
        import h5py
        self.h5py = h5py
        self.chunk_len = int(chunk_len)
        self.by_seed = {}
        self.by_slot = {}
        root = Path(oracle_root).resolve()
        for h5_p in sorted(root.rglob('episode.hdf5')):
            ep_dir = h5_p.parent
            slot_full = ep_dir.name
            meta_p = ep_dir / 'metadata.json'
            if meta_p.is_file():
                seed = int(json.loads(meta_p.read_text(encoding='utf-8'))['scene_seed'])
                self.by_seed[seed] = h5_p
            else:
                parts = slot_full.rsplit('-', 1)
                if len(parts) == 2 and parts[1].isdigit():
                    self.by_seed[int(parts[1])] = h5_p
            self.by_slot[slot_full] = h5_p
        if not self.by_seed and not self.by_slot:
            raise FileNotFoundError(f'No episode.hdf5 found under {root}')
        self.labels = None

    def reset(self, req: dict) -> dict:
        seed = int(req.get('seed', -1))
        slot = str(req.get('slot', ''))
        h5_p = self.by_seed.get(seed) or self.by_slot.get(slot)
        if h5_p is None:
            for k, v in self.by_slot.items():
                if slot and k.startswith(slot):
                    h5_p = v
                    break
        if h5_p is None:
            raise KeyError(f'No oracle HDF5 found for seed={seed} slot={slot!r}')
        with self.h5py.File(h5_p, 'r') as f:
            raw = np.asarray(f['signals/label'][:], dtype=np.float64)
        raw[:, [6, 13]] /= GRIPPER_MAX_M
        self.labels = raw
        return {'mode': 'oracle', 'hdf5': str(h5_p), 'steps': int(len(raw))}

    def predict(self, obs: dict, step_idx: int) -> dict:
        if self.labels is None:
            raise RuntimeError('OraclePolicy not reset')
        if step_idx >= len(self.labels):
            act = self.labels[-1:]
        else:
            end = min(len(self.labels), step_idx + self.chunk_len)
            act = self.labels[step_idx:end]
        return {'actions': act.tolist(), 'execute_steps': int(len(act))}


class FactoryPolicyWrapper:
    """Wrap any user `module:callable` without modifying simulator scripts."""

    def __init__(self, spec: str, weights: str = None, device: str = 'cuda'):
        mod_name, fn_name = spec.split(':', 1)
        fn = getattr(importlib.import_module(mod_name), fn_name)
        self.impl = fn(weights=weights, device=device)

    def reset(self, req: dict) -> dict:
        res = self.impl.reset(req)
        return res if isinstance(res, dict) else {'mode': 'factory', 'ok': True}

    def predict(self, obs: dict, step_idx: int) -> dict:
        decoded = {k: decode_jpeg_rgb(v) for k, v in obs['images'].items()}
        payload = {**obs, 'rgb_images': decoded}
        out = self.impl.predict(payload)
        if isinstance(out, dict):
            return out
        arr = np.asarray(out, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None]
        return {'actions': arr.tolist(), 'execute_steps': int(len(arr))}


def handle_stream(rf, wf, make_session, lock=None):
    session = make_session()
    step_idx = 0
    for line in rf:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            op = req.get('op')
            if op == 'close':
                wf.write(json.dumps({'closed': True}) + '\n')
                wf.flush()
                return
            if op == 'end_episode':
                wf.write(json.dumps({'episode_closed': True}) + '\n')
                wf.flush()
                continue
            if op == 'reset':
                step_idx = 0
                if lock:
                    with lock:
                        resp = session.reset(req)
                else:
                    resp = session.reset(req)
            elif op == 'predict':
                obs = req['observation']
                if lock:
                    with lock:
                        resp = session.predict(obs, step_idx)
                else:
                    resp = session.predict(obs, step_idx)
                step_idx += int(resp.get('execute_steps', len(resp.get('actions', []))))
            else:
                raise ValueError(f'Unknown op={op!r}')
            wf.write(json.dumps(resp, allow_nan=False) + '\n')
            wf.flush()
        except Exception as exc:
            print(f'[eval_policy_adapter] error: {exc!r}', file=sys.stderr, flush=True)
            wf.write(json.dumps({'error': repr(exc)}) + '\n')
            wf.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['hold', 'oracle', 'factory'], default='hold')
    ap.add_argument('--chunk-len', type=int, default=1)
    ap.add_argument('--oracle-root', type=Path, default=None)
    ap.add_argument('--factory', type=str, default=None, help='module:callable returning object with .reset(req) and .predict(obs)')
    ap.add_argument('--weights', type=str, default=None)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--serve-tcp', type=str, default=None, help='Optional host:port to serve multi-lane TCP JSONL requests')
    args = ap.parse_args()

    shared_lock = threading.Lock()
    if args.mode == 'factory':
        if not args.factory:
            ap.error('--mode factory requires --factory module:callable')
        shared_factory = FactoryPolicyWrapper(args.factory, args.weights, args.device)
        make_session = lambda: shared_factory
    elif args.mode == 'oracle':
        if not args.oracle_root:
            ap.error('--mode oracle requires --oracle-root')
        shared_oracle = OracleHdf5Policy(args.oracle_root, chunk_len=args.chunk_len)
        make_session = lambda: shared_oracle
    else:
        make_session = lambda: HoldPolicy(chunk_len=args.chunk_len)

    if args.serve_tcp:
        host, port_s = args.serve_tcp.rsplit(':', 1)

        class ThreadedServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                rf = self.rfile
                wf = self.wfile
                # Wrap binary streams as UTF-8 line-buffered text streams
                import io
                tr = io.TextIOWrapper(rf, encoding='utf-8')
                tw = io.TextIOWrapper(wf, encoding='utf-8', write_through=True)
                handle_stream(tr, tw, make_session, lock=shared_lock)

        with ThreadedServer((host, int(port_s)), Handler) as srv:
            print(f'[eval_policy_adapter] Listening on {host}:{port_s} mode={args.mode}', file=sys.stderr, flush=True)
            srv.serve_forever()
    else:
        handle_stream(sys.stdin, sys.stdout, make_session, lock=None)


if __name__ == '__main__':
    main()
