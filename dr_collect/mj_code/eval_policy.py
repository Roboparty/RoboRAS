"""Concurrent RoboRAS-aligned closed-loop simulation evaluator for Dual-Arm Piper v4.

Connects:
- Frozen unseen evaluation bank (`eval_manifest.py` -> `cases.json`)
- Isolated per-episode MuJoCo 250 Hz physics (`run_r6_mujoco.py --eval-config`)
- Persistent per-lane Isaac Sim 6.1 Q95 JPEG `--serve` renderer
- External model-independent policy (`--policy-cmd` subprocess OR `--policy-tcp host:port`)

Never replaces failed policy episodes; retries only `prepolicy_infrastructure_crash` (up to 3x on same seed).
Reports both `first_conservative` and `effective` SR with Wilson 95% CI plus group/pair/SKU breakdowns.
"""
import argparse
from collections import Counter
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess as sp
import sys
import threading
import time

import cv2
import numpy as np

from eval_protocol import CAMERAS, JsonlSubprocessPolicy, clone_case_for_work, send_npz
from spec_physics import CODE, PKG, ROOT, dump
from spec_render import admit, apps


def wilson_ci95(successes: int, count: int):
    if count <= 0:
        return None
    z = 1.959963984540054
    p = successes / count
    denom = 1.0 + z * z / count
    center = (p + z * z / (2.0 * count)) / denom
    half = z * math.sqrt(p * (1.0 - p) / count + z * z / (4.0 * count * count)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def render_mp4_from_npz(npz_path: Path, mp4_path: Path, slot: str, passed: bool, fps: float = 16.6667):
    with np.load(npz_path, allow_pickle=False) as z:
        steps = z['steps']
        if not len(steps):
            return
        w, h = 320, 240
        banner_h = 28
        out_w, out_h = w * 3, h + banner_h
        ffmpeg = os.environ.get('RP_FFMPEG', '/usr/bin/ffmpeg')
        proc = sp.Popen(
            [
                ffmpeg, '-y', '-loglevel', 'error',
                '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'bgr24',
                '-s', f'{out_w}x{out_h}', '-r', f'{fps:.4f}', '-i', '-',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(mp4_path),
            ],
            stdin=sp.PIPE,
        )
        try:
            status = 'PASS' if passed else 'FAIL'
            color = (0, 255, 160) if passed else (80, 140, 255)
            for idx in range(len(steps)):
                panels = []
                for cam in CAMERAS:
                    offs = z[f'{cam}_offsets']
                    jpg = z[f'{cam}_bytes'][int(offs[idx]):int(offs[idx + 1])]
                    bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                    if bgr is None:
                        bgr = np.zeros((h, w, 3), dtype=np.uint8)
                    elif bgr.shape[:2] != (h, w):
                        bgr = cv2.resize(bgr, (w, h))
                    panels.append(bgr)
                canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                canvas[banner_h:, :] = np.hstack(panels)
                txt = f'{slot} | step={int(steps[idx]):03d} ({int(steps[idx])*0.06:.2f}s) | end={status} | head | left | right'
                cv2.putText(canvas, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
                proc.stdin.write(canvas.tobytes())
        finally:
            if proc.stdin:
                proc.stdin.close()
            rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f'ffmpeg failed encoding {mp4_path} (rc={rc})')


class _LanePolicyBridge:
    """Keep 1 persistent JsonlSubprocessPolicy alive per lane and serve episodes cleanly over local TCP."""

    def __init__(self, policy_cmd: list, stderr_path: Path, timeout_s: float):
        self.policy_cmd = list(policy_cmd)
        self.stderr_path = Path(stderr_path)
        self.timeout_s = float(timeout_s)
        self.client = None
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.bind(('127.0.0.1', 0))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self._stop = False
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def _ensure_client(self):
        if self.client is None or self.client.proc.poll() is not None:
            if self.client is not None:
                self.client.close()
            self.client = JsonlSubprocessPolicy(self.policy_cmd, self.stderr_path, timeout=self.timeout_s)
        return self.client

    def _serve_loop(self):
        self.srv.settimeout(0.5)
        while not self._stop:
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                rf = conn.makefile('r', encoding='utf-8', buffering=1)
                wf = conn.makefile('w', encoding='utf-8', buffering=1)
                for line in rf:
                    if not line.strip():
                        continue
                    try:
                        req = json.loads(line)
                        if req.get('op') == 'close':
                            wf.write(json.dumps({'closed': True}) + '\n')
                            wf.flush()
                            break
                        cli = self._ensure_client()
                        resp = cli._request(req)
                        wf.write(json.dumps(resp, allow_nan=False) + '\n')
                        wf.flush()
                    except Exception as exc:
                        wf.write(json.dumps({'error': repr(exc)}) + '\n')
                        wf.flush()
                        if self.client is not None:
                            self.client.close()
                            self.client = None

    def reset_process(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def close(self):
        self._stop = True
        try:
            self.srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)
        self.reset_process()


def _metric_block(outcomes: list) -> dict:
    n = len(outcomes)
    succ = sum(bool(o.get('goal_satisfied')) for o in outcomes)
    return {
        'episodes': n,
        'successes': succ,
        'success_rate': round(succ / n, 4) if n else None,
        'wilson95': wilson_ci95(succ, n),
        'categories': dict(Counter(o.get('category', 'unknown') for o in outcomes)),
    }


def _run_lane(lane_i: int, gpu: int, uuid: str, items: list, opts, out_dir: Path, run_tag: str):
    lane_dir = out_dir / f'lane-{lane_i}'
    lane_dir.mkdir(parents=True, exist_ok=True)
    portroot = lane_dir / 'portable'
    prewarmed = ROOT / 'bench/prewarmed'
    if not portroot.exists():
        if prewarmed.is_dir():
            shutil.copytree(prewarmed, portroot)
        else:
            portroot.mkdir(parents=True, exist_ok=True)

    render_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        RP_PHYSICS_GPU='0',
        RP_PORTABLE_ROOT=str(portroot),
    )
    if opts.total_lanes > 1:
        cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else []
        if cpus:
            cores = cpus[lane_i::opts.total_lanes] or cpus
            render_cmd_prefix = ['taskset', '-c', ','.join(map(str, cores))]
        else:
            render_cmd_prefix = []
        render_env.update(RP_KIT_THREADS='4', RP_RGB_WARMUP_S=str(opts.warmup_s))
    else:
        render_cmd_prefix = []

    bridge = _LanePolicyBridge(opts.policy_cmd, lane_dir / 'policy_stderr.log', opts.policy_timeout_s) if opts.policy_cmd else None
    policy_tcp = f'127.0.0.1:{bridge.port}' if bridge else opts.policy_tcp

    def _start_renderer(restart_idx: int):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        srv.listen(1)
        srv.settimeout(420.0)
        rlog = (lane_dir / f'render_r{restart_idx}.log').open('w', encoding='utf-8')
        rcmd = [
            *render_cmd_prefix,
            sys.executable, '-u', str(CODE / 'render_isaac_r6_61.py'),
            '--gpu', str(gpu), '--pkg', str(PKG), '--subframes', str(opts.subframes),
            '--serve', str(srv.getsockname()[1]),
        ]
        proc = sp.Popen(rcmd, env=render_env, stdout=rlog, stderr=sp.STDOUT)
        try:
            conn, _ = srv.accept()
        except Exception:
            proc.kill()
            proc.wait(timeout=15)
            rlog.close()
            srv.close()
            raise RuntimeError(f'Isaac --serve timed out on lane-{lane_i} GPU {gpu}; inspect {lane_dir / f"render_r{restart_idx}.log"}')
        srv.close()
        if not opts.skip_gpu_admit:
            active = apps()
            if proc.pid in active and active[proc.pid] != uuid:
                proc.kill()
                proc.wait(timeout=15)
                raise RuntimeError(f'GPU placement mismatch on lane-{lane_i}: pid {proc.pid} got {active[proc.pid]} != {uuid}')
        return proc, conn, rlog

    def _stop_renderer(proc, conn, rlog):
        if conn is not None:
            try:
                with conn.makefile('rwb') as rf:
                    send_npz(rf, cmd=np.asarray('quit'))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except sp.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except sp.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
        if rlog is not None:
            rlog.close()

    restart_idx = 0
    proc, conn, rlog = _start_renderer(restart_idx)
    slot_results = []
    try:
        for row in items:
            slot = row['slot']
            src_case = Path(row['case_abs']).resolve()
            attempts_records = []
            for att in range(3):
                ep_root = out_dir / 'runs' / slot / f'attempt-{att}'
                work_case = ep_root / 'case'
                clone_case_for_work(src_case, work_case, PKG, expected_scene_sha=row.get('scene_usda_sha256'))

                need_video = (
                    opts.record_video == 'all'
                    or (opts.record_video == 'first5' and int(row['index']) < 5)
                    or opts.record_video == 'failed'
                )
                npz_rec = (ep_root / 'eval_frames.npz') if need_video else None
                cfg_path = ep_root / 'eval_config.json'
                outcome_path = ep_root / 'policy_outcome.json'
                trace_path = ep_root / 'policy_trace.jsonl'
                cfg = {
                    'render_fd': conn.fileno(),
                    'policy_tcp': policy_tcp,
                    'allow_privileged_reset': opts.oracle_reset,
                    'max_steps': int(opts.max_steps),
                    'early_stop': not opts.no_early_stop,
                    'rate_limit': bool(opts.rate_limit),
                    'action_clip': str(opts.action_clip.resolve()) if opts.action_clip else None,
                    'policy_timeout_s': float(opts.policy_timeout_s),
                    'trace_path': str(trace_path),
                    'outcome_path': str(outcome_path),
                    'record_jpegs_npz': str(npz_rec) if npz_rec else None,
                }
                dump(cfg_path, cfg)

                phys_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', REACH_SPEED_PROFILE=opts.speed_profile)
                plog = ep_root / 'physics.log'
                cmd = [
                    sys.executable, '-B', str(CODE / 'run_r6_mujoco.py'),
                    '--case', str(work_case), '--pkg', str(PKG), '--cache', str(ROOT / 'mjcf_cache'),
                    '--speed-profile', opts.speed_profile, '--gripper-hold', opts.gripper_hold,
                    '--eval-config', str(cfg_path),
                ]
                t0 = time.monotonic()
                with plog.open('w', encoding='utf-8') as pf:
                    rc = sp.call(cmd, env=phys_env, pass_fds=(conn.fileno(),), stdout=pf, stderr=sp.STDOUT)
                wall_s = round(time.monotonic() - t0, 2)

                if rc == 0 and outcome_path.is_file():
                    outcome = json.loads(outcome_path.read_text(encoding='utf-8'))
                    outcome['attempt'] = att
                    outcome['wall_s'] = wall_s
                    outcome['group'] = row.get('group', outcome.get('group', 'G5'))
                    outcome['skus'] = row.get('skus', outcome.get('skus', []))
                    outcome['slot'] = slot
                    if npz_rec and npz_rec.is_file():
                        keep_vid = opts.record_video in ('all', 'first5') or (opts.record_video == 'failed' and not outcome['goal_satisfied'])
                        if keep_vid:
                            render_mp4_from_npz(npz_rec, ep_root / 'eval.mp4', slot, outcome['goal_satisfied'])
                        if not opts.keep_npz:
                            npz_rec.unlink(missing_ok=True)
                    attempts_records.append(outcome)
                    print(f'[eval_policy] {slot} (att={att}, gpu={gpu}) -> {outcome["category"]} steps={outcome["steps_executed"]} wall={wall_s}s', flush=True)
                    break
                else:
                    tail = plog.read_text(errors='replace')[-1200:]
                    infra_rec = {
                        'schema': 'ras-piper-eval-outcome/1',
                        'slot': slot,
                        'seed': int(row['seed']),
                        'skus': list(row['skus']),
                        'group': row['group'],
                        'attempt': att,
                        'wall_s': wall_s,
                        'category': 'prepolicy_infrastructure_crash',
                        'goal_satisfied': False,
                        'failure_reason': f'rc={rc}: {tail[-400:]}',
                    }
                    attempts_records.append(infra_rec)
                    print(f'[eval_policy] {slot} (att={att}) INFRA CRASH rc={rc}; restarting lane-{lane_i}...', flush=True)
                    _stop_renderer(proc, conn, rlog)
                    if bridge:
                        bridge.reset_process()
                    restart_idx += 1
                    proc, conn, rlog = _start_renderer(restart_idx)
            slot_results.append({
                'slot': slot,
                'index': int(row['index']),
                'seed': int(row['seed']),
                'group': row['group'],
                'skus': list(row['skus']),
                'attempts': attempts_records,
                'first': attempts_records[0],
                'effective': next((a for a in attempts_records if a['category'] != 'prepolicy_infrastructure_crash'), attempts_records[-1]),
            })
    finally:
        _stop_renderer(proc, conn, rlog)
        if bridge:
            bridge.close()
    return slot_results


def build_summary(manifest: dict, slot_records: list, opts, elapsed_s: float) -> dict:
    slot_records = sorted(slot_records, key=lambda r: r['index'])
    firsts = [r['first'] for r in slot_records]
    effs = [r['effective'] for r in slot_records]
    groups = {}
    for g in sorted({r['group'] for r in slot_records}):
        sub = [r['effective'] for r in slot_records if r['group'] == g]
        groups[g] = _metric_block(sub)
    pairs = {}
    for pk in sorted({f'{r["skus"][0]}_{r["skus"][1]}' for r in slot_records}):
        sub = [r['effective'] for r in slot_records if f'{r["skus"][0]}_{r["skus"][1]}' == pk]
        pairs[pk] = _metric_block(sub)
    by_sku = {}
    for sku in sorted({int(s) for r in slot_records for s in r['skus']}):
        sub = [r['effective'] for r in slot_records if sku in r['skus']]
        by_sku[str(sku)] = _metric_block(sub)

    n_done = len(slot_records)
    return {
        'schema': 'ras-piper-eval-summary/1',
        'manifest_sha256': manifest.get('_manifest_sha256'),
        'manifest_selected_by_expert_success': manifest.get('selected_by_expert_success', False),
        'n_planned': int(manifest['n']),
        'n_completed': n_done,
        'complete': n_done == int(manifest['n']),
        'elapsed_s': round(elapsed_s, 2),
        'ep_hr_gpu': round(n_done * 3600.0 / max(elapsed_s, 1e-6) / len(opts.gpus), 2),
        'protocol': {
            'schema': 'ras-policy-jsonl/1',
            'speed_profile': opts.speed_profile,
            'gripper_hold': opts.gripper_hold,
            'rate_limit': bool(opts.rate_limit),
            'action_clip': str(opts.action_clip) if opts.action_clip else None,
            'max_steps': int(opts.max_steps),
            'gpus': opts.gpus,
            'workers_per_gpu': opts.workers_per_gpu,
        },
        'first_conservative': _metric_block(firsts),
        'effective': _metric_block(effs),
        'by_group': groups,
        'by_pair': pairs,
        'by_sku': by_sku,
        'records': slot_records,
    }


def render_markdown(summary: dict) -> str:
    eff = summary['effective']
    fst = summary['first_conservative']
    lines = [
        '# Dual-Arm Piper Closed-Loop Simulation Evaluation Report',
        '',
        f"- Planned/Completed: `{summary['n_completed']}/{summary['n_planned']}` | `selected_by_expert_success={summary['manifest_selected_by_expert_success']}` | `gripper_hold={summary['protocol']['gripper_hold']}` | `rate_limit={summary['protocol']['rate_limit']}` | `speed_profile={summary['protocol']['speed_profile']}`",
        f"- Runtime: `{summary['elapsed_s']}s` (`{summary['ep_hr_gpu']} ep/hr/GPU` across GPUs `{summary['protocol']['gpus']}`)",
        '',
        '| Scope | Success / Total | SR | Wilson 95% CI | Categories |',
        '| --- | --- | --- | --- | --- |',
    ]
    for label, blk in [('effective', eff), ('first_conservative', fst)]:
        sr = f"{100*blk['success_rate']:.2f}%" if blk['success_rate'] is not None else '—'
        ci = f"[{100*blk['wilson95'][0]:.1f}%, {100*blk['wilson95'][1]:.1f}%]" if blk['wilson95'] else '—'
        lines.append(f"| `{label}` | `{blk['successes']}/{blk['episodes']}` | **{sr}** | {ci} | `{json.dumps(blk['categories'])}` |")
    if summary['by_sku']:
        lines += ['', '## Per-SKU Effective SR', '', '| SKU | Success / Total | SR |', '| --- | --- | --- |']
        for k, blk in summary['by_sku'].items():
            lines.append(f"| SKU `{k}` | `{blk['successes']}/{blk['episodes']}` | {100*blk['success_rate']:.1f}% |")
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True, help='Path to frozen eval cases.json')
    ap.add_argument('--oracle-reset', action='store_true', help='Oracle parity only: send slot, seed and SKUs to the configured oracle')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--policy-cmd', nargs='+', default=None, help='Subprocess command implementing ras-policy-jsonl/1')
    ap.add_argument('--policy-tcp', type=str, default=None, help='host:port of persistent ras-policy-jsonl/1 TCP server')
    ap.add_argument('--gpus', nargs='+', type=int, required=True)
    ap.add_argument('--workers-per-gpu', type=int, default=1)
    ap.add_argument('--max-steps', type=int, default=400)
    ap.add_argument('--speed-profile', choices=['slow', 'medium', 'fast'], default='medium')
    ap.add_argument('--gripper-hold', choices=['auto', 'off'], default='auto')
    ap.add_argument('--action-clip', type=Path, default=None, help='Optional normalization.json providing clip_low/clip_high')
    ap.add_argument('--rate-limit', action='store_true', help='Enable RoboRAS LP rate projection on 60ms semantic commands')
    ap.add_argument('--no-early-stop', action='store_true')
    ap.add_argument('--record-video', choices=['all', 'failed', 'first5', 'none'], default='failed')
    ap.add_argument('--keep-npz', action='store_true')
    ap.add_argument('--subframes', type=int, default=4)
    ap.add_argument('--warmup-s', type=int, default=240)
    ap.add_argument('--policy-timeout-s', type=float, default=240.0)
    ap.add_argument('--skip-gpu-admit', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='Evaluate only first K manifest cases')
    a = ap.parse_args()

    if bool(a.policy_cmd) == bool(a.policy_tcp):
        ap.error('Provide exactly one of --policy-cmd or --policy-tcp')
    if a.policy_cmd and len(a.policy_cmd) == 1:
        a.policy_cmd = shlex.split(a.policy_cmd[0])
    if a.policy_cmd and any(Path(v).resolve() == Path(__file__).with_name('eval_policy_adapter.py').resolve() for v in a.policy_cmd):
        a.oracle_reset |= ['--mode', 'oracle'] in [a.policy_cmd[i:i+2] for i in range(len(a.policy_cmd))]
    if a.workers_per_gpu < 1 or len(set(a.gpus)) != len(a.gpus):
        ap.error('Invalid GPU/worker configuration')

    manifest_path = a.manifest.resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode('utf-8'))
    manifest['_manifest_sha256'] = hashlib.sha256(manifest_bytes).hexdigest()
    bank_root = manifest_path.parent
    records = manifest['records'][:a.limit] if a.limit else manifest['records']
    for r in records:
        case_abs = (bank_root / r['case_rel']).resolve() if 'case_rel' in r else Path(r['case']).resolve()
        if not case_abs.is_dir():
            raise FileNotFoundError(f'Missing manifest case dir: {case_abs}')
        r['case_abs'] = str(case_abs)

    out_dir = a.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / 'mjcf_cache'
    if not (cache_dir / 'cache_meta.json').is_file():
        print('[eval_policy] Prebuilding single-process MJCF cache...', flush=True)
        sp.run([sys.executable, '-B', str(CODE / 'usd_to_mjcf.py'), '--pkg', str(PKG), '--cache', str(cache_dir)], check=True)

    if a.skip_gpu_admit:
        from spec_render import boards
        b = boards()
        uuids = {g: b[g][0] for g in a.gpus}
    else:
        uuids = admit(a.gpus, out_dir / 'admission.json')

    lanes = [g for _ in range(a.workers_per_gpu) for g in a.gpus][:max(1, len(records))]
    a.total_lanes = len(lanes)
    assignments = [records[i::len(lanes)] for i in range(len(lanes))]
    run_tag = str(int(time.time()))

    t0 = time.monotonic()
    all_slots = []
    with cf.ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        futs = [
            pool.submit(_run_lane, idx, gpu, uuids[gpu], batch, a, out_dir, run_tag)
            for idx, (gpu, batch) in enumerate(zip(lanes, assignments))
            if batch
        ]
        for fut in futs:
            all_slots.extend(fut.result())
    elapsed = time.monotonic() - t0

    summary = build_summary(manifest, all_slots, a, elapsed)
    dump(out_dir / 'summary.json', summary)
    (out_dir / 'eval_report.md').write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps({
        'complete': summary['complete'],
        'effective': summary['effective'],
        'first_conservative': summary['first_conservative'],
        'ep_hr_gpu': summary['ep_hr_gpu'],
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
