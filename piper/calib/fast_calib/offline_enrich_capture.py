#!/usr/bin/env python3
"""Parallel offline ChArUco/marker detection and RoboRAS dataset finalizer.

Reads lightweight per-pose snapshots/{cid}/record_raw.json (or existing
record.json with --overwrite), runs native RoboRAS enrich_capture() and
validate_capture() in parallel across CPU cores, and writes bit-exact native
snapshots/{cid}/record.json, capture.json, head_pnp.json, and evaluation.json.
"""
import os

for _env_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_env_var, '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2

cv2.setNumThreads(1)

from ras.align.robot.capture.dataset import check_dataset, enrich_capture, export_solver_inputs
from ras.align.robot.capture.protocol import validate_capture
from ras.align.robot.io import read, write
from ras.robots.piper.runtime import plan_cases

# Fork-inherited read-only state for worker processes
_CTX = {}


def _init_worker():
    cv2.setNumThreads(1)


def _enrich_one(item):
    idx, cid = item
    capture_dir = _CTX['capture_dir']
    folder = capture_dir / 'snapshots' / cid
    raw_path = folder / 'record_raw.json'
    rec_path = folder / 'record.json'

    if raw_path.exists():
        record = read(raw_path)
    elif _CTX['overwrite'] and rec_path.exists():
        record = read(rec_path)
    elif rec_path.exists() and not _CTX['overwrite']:
        raise FileNotFoundError(f'Found {rec_path} without record_raw.json; pass --overwrite to re-detect.')
    else:
        raise FileNotFoundError(f'Missing {raw_path} and {rec_path}')

    record.pop('diagnostic', None)
    for frame in record.get('frames', []):
        frame.pop('detection', None)

    planned = _CTX['planned_by_id'].get(cid, {})
    context = dict(
        boards=_CTX['boards'],
        T_world_head=_CTX['T_world_head'],
        predicted_camera=planned.get('predicted_camera'),
    )
    enrich_capture(record, folder, _CTX['targets'], context=context)
    diagnostic = validate_capture(record)
    record['diagnostic'] = diagnostic
    write(rec_path, record)
    return idx, cid, record, bool(diagnostic.get('accepted')), list(diagnostic.get('reasons', []))


def enrich_capture_dir(capture_dir, *, workers=8, plan_path=None, overwrite=False, skip_check=False):
    capture_dir = Path(capture_dir).resolve()
    t0 = time.monotonic()

    resolved_plan_path = Path(plan_path).resolve() if plan_path else (capture_dir / 'plan.json')
    plan = read(resolved_plan_path)
    cases = plan_cases(plan)

    session_path = capture_dir / 'session.json'
    result_path = capture_dir / 'result.json'
    plan_sha256 = None
    for meta_path in (session_path, result_path):
        if meta_path.exists():
            meta = read(meta_path)
            if meta.get('plan_sha256'):
                plan_sha256 = meta['plan_sha256']
                break
    if not plan_sha256:
        plan_sha256 = hashlib.sha256(resolved_plan_path.read_bytes()).hexdigest()

    planned_by_id = {str(row.get('id')): row for row in plan.get('accepted', plan.get('cases', []))}

    _CTX.clear()
    _CTX['capture_dir'] = capture_dir
    _CTX['overwrite'] = bool(overwrite)
    _CTX['planned_by_id'] = planned_by_id
    _CTX['boards'] = plan.get('boards')
    _CTX['T_world_head'] = plan.get('T_world_head')
    _CTX['targets'] = plan.get('targets')

    tasks = [(idx, str(c['id'])) for idx, c in enumerate(cases)]
    results = [None] * len(tasks)

    n_workers = max(1, min(int(workers), len(tasks)))
    t_det0 = time.monotonic()
    if n_workers == 1:
        _init_worker()
        for item in tasks:
            idx, cid, rec, acc, reasons = _enrich_one(item)
            results[idx] = (cid, rec, acc, reasons)
    else:
        mp_ctx = multiprocessing.get_context('fork')
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx, initializer=_init_worker) as pool:
            for idx, cid, rec, acc, reasons in pool.map(_enrich_one, tasks, chunksize=4):
                results[idx] = (cid, rec, acc, reasons)
    t_det = time.monotonic() - t_det0

    records = [row[1] for row in results]
    capture_data = dict(schema='ras/capture-run/1', hardware_executed=True, records=records, expected_cases=cases)

    t_write0 = time.monotonic()
    write(capture_dir / 'capture.json', capture_data)
    export_solver_inputs(records, cases, capture_dir, plan_sha256, plan)
    t_write = time.monotonic() - t_write0

    check_res = None
    if not skip_check:
        check_res = check_dataset(capture_data, capture_dir)
        if check_res['errors']:
            raise RuntimeError('check_dataset failed: ' + str(check_res['errors'][:5]))

    total_s = time.monotonic() - t0
    diag_accepted = sum(1 for row in results if row[2])
    board_hits = {role: {'A': 0, 'B': 0} for role in ('head', 'left', 'right')}
    for rec in records:
        for fr in rec.get('frames', []):
            role = fr.get('role')
            if role in board_hits:
                boards = fr.get('detection', {}).get('boards', {})
                for b in ('A', 'B'):
                    if boards.get(b, {}).get('T_camera_board') is not None:
                        board_hits[role][b] += 1

    print(
        f'=== Offline Enrich Complete ({total_s:.2f} s total: detect={t_det:.2f} s [{len(records)/max(t_det,1e-6):.1f} poses/s], '
        f'write+export={t_write:.2f} s, workers={n_workers}) ==='
    )
    print(f'  dir={capture_dir}')
    print(f'  records={len(records)}/{len(cases)}, validate_capture accepted={diag_accepted}/{len(records)}')
    for role in ('head', 'left', 'right'):
        print(f"  board detections [{role:5s}]: A={board_hits[role]['A']}/{len(records)}, B={board_hits[role]['B']}/{len(records)}")
    if check_res is not None:
        print(f"  check_dataset: chain_accepted={check_res['chain_accepted']}, errors={len(check_res['errors'])}")
    return dict(total_s=total_s, detect_s=t_det, write_s=t_write, records=len(records), board_hits=board_hits, check=check_res)


def main():
    parser = argparse.ArgumentParser(description='Parallel offline ChArUco detection and dataset finalization')
    parser.add_argument('--capture-dir', required=True, help='Capture output directory containing snapshots/*/record_raw.json')
    parser.add_argument('--workers', type=int, default=8, help='Worker processes (default: 8)')
    parser.add_argument('--plan', default=None, help='Optional plan.json path (default: <capture-dir>/plan.json)')
    parser.add_argument('--overwrite', action='store_true', help='Re-detect from snapshots/*/record.json if record_raw.json is absent')
    parser.add_argument('--skip-check', action='store_true', help='Skip final check_dataset verification')
    args = parser.parse_args()
    enrich_capture_dir(
        args.capture_dir,
        workers=args.workers,
        plan_path=args.plan,
        overwrite=args.overwrite,
        skip_check=args.skip_check,
    )


if __name__ == '__main__':
    main()
