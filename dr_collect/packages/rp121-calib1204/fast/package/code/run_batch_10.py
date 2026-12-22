"""Orchestrate 10-episode 0001-hayfung-aligned collection on RAS-Scene r6.

Optimizations keeping all 0001-hayfung RoboRAS & 111data-threeview/v1 gates intact:
1. Preserves completed episodes that already have dataset/.../COMPLETE.json (never re-runs them).
2. Parallel CPU compose (ThreadPoolExecutor launching compose_r6_case.py workers across waves).
3. Batched --physics-only screening across multi-GPU lanes (chunks of 2 candidates per Kit launch
   so startup overhead is amortized while multiple lanes screen candidates in parallel).
4. Pristine fresh isolated single-pass synchronized physics + render + export + audit on winning seed.
5. Dedicated per-lane RP_HAYFUNG_RUNTIME directories with pre-warmed RTX shader caches.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time

CODE_DIR = Path(__file__).resolve().parent
RECIPES = {
    'H001': ('train', [0, 1]),
    'H002': ('train', [8, 16]),
    'H003': ('train', [16, 1]),
    'H004': ('train', [12, 0]),
    'H005': ('evaluation', [12, 8]),
    'H006': ('train', [0, 1, 8]),
    'H007': ('train', [1, 16, 8]),
    'H008': ('train', [16, 0, 8]),
    'H009': ('train', [1, 0, 16]),
    'H010': ('evaluation', [0, 16, 8]),
}
SEED_BASE = 627_400_000


def seed_for(slot: str, attempt: int) -> int:
    return SEED_BASE + int(slot[1:]) * 1000 + attempt


def gpu_uuids() -> dict:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        text=True,
    )
    res = {}
    for line in out.strip().splitlines():
        idx, u = [x.strip() for x in line.split(',')]
        res[int(idx)] = u
    return res


def active_gpu_readback(text: str, uuid: str, renderer: int) -> dict:
    marker = text.rfind('| Driver Version:')
    table = text[marker:] if marker >= 0 else ''
    devices = []
    current = None
    for line in table.splitlines():
        cells = [c.strip() for c in line.split('|')]
        if len(cells) < 8:
            continue
        if cells[1].isdigit() and 'NVIDIA' in cells[2]:
            current = {'renderer_gpu': int(cells[1]), 'name': cells[2], 'active': 'Yes' in cells[3]}
        elif current is not None:
            token = cells[7].replace('.', '').lower()
            if re.fullmatch(r'[0-9a-f]{8,32}', token):
                current['uuid_prefix'] = token
                devices.append(current)
                current = None
    active = [d for d in devices if d['active']]
    compact = uuid.removeprefix('GPU-').replace('-', '').lower()
    if len(active) != 1 or active[0]['renderer_gpu'] != int(renderer) or not compact.startswith(active[0]['uuid_prefix']):
        raise ValueError(f'Active GPU mismatch for renderer {renderer} uuid {uuid}: {devices}')
    return {
        'schema': 'handover-standard-active-gpu/1',
        'verified': True,
        'requested_uuid': uuid,
        'requested_renderer_gpu': int(renderer),
        'active': active[0],
        'devices': devices,
        'source': 'collector.log final Vulkan device table',
    }


def compose_one(slot: str, split: str, skus: list, attempt: int, attempt_dir: Path):
    seed = seed_for(slot, attempt)
    comp = subprocess.run(
        [sys.executable, str(CODE_DIR / 'compose_r6_case.py'),
         '--case', str(attempt_dir), '--slot', slot,
         '--skus', *map(str, skus), '--seed', str(seed), '--split', split],
        capture_output=True, text=True, timeout=180,
    )
    if comp.returncode != 0:
        msg = (comp.stderr or comp.stdout).strip().splitlines()[-1:] or ['compose failed']
        return attempt, seed, None, msg[0]
    return attempt, seed, attempt_dir, None


def run_screen_chunk_on_lane(candidate_dirs: list, lane: tuple, log_path: Path, timeout_s: int):
    lane_id, gpu = lane
    env = dict(os.environ)
    env.pop('CUDA_VISIBLE_DEVICES', None)
    env['RP_VK_GPU'] = str(gpu)
    env['VK_ICD_FILENAMES'] = '/etc/vulkan/icd.d/nvidia_icd.json'
    env['RP_HAYFUNG_RUNTIME'] = f'/tmp/ras-hayfung-r6-lane{lane_id}'
    cmd = [sys.executable, '-u', str(CODE_DIR / 'run_r6_episode.py'),
           '--physics-only', '--case', *[str(d) for d in candidate_dirs]]
    t0 = time.monotonic()
    with log_path.open('w', encoding='utf-8') as logf:
        proc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=timeout_s)
    return proc.returncode, log_path, time.monotonic() - t0


def run_render_on_lane(attempt_dir: Path, lane: tuple, rt_subframes: int, timeout_s: int):
    lane_id, gpu = lane
    env = dict(os.environ)
    env.pop('CUDA_VISIBLE_DEVICES', None)
    env['RP_VK_GPU'] = str(gpu)
    env['VK_ICD_FILENAMES'] = '/etc/vulkan/icd.d/nvidia_icd.json'
    env['RP_HAYFUNG_RUNTIME'] = f'/tmp/ras-hayfung-r6-lane{lane_id}'
    cmd = [sys.executable, '-u', str(CODE_DIR / 'run_r6_episode.py'),
           '--case', str(attempt_dir), '--rt-subframes', str(rt_subframes)]
    log_path = attempt_dir / 'collector.log'
    t0 = time.monotonic()
    with log_path.open('w', encoding='utf-8') as logf:
        proc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=timeout_s)
    return proc.returncode, log_path, time.monotonic() - t0


def run_slot(slot: str, staging_root: Path, dataset_root: Path, lane_q: queue.Queue,
             uuids: dict, max_attempts: int, compose_batch: int, compose_workers: int,
             screen_chunk: int, rt_subframes: int, skip_physics_screen: bool):
    split, skus = RECIPES[slot]
    from export_and_audit_111data import export_episode, sha

    release_meta = {
        'release_id': 'ras-r6-continuous-withdrawal-20261129',
        'source_manifest_sha256': sha(CODE_DIR / 'export_and_audit_111data.py'),
    }
    dest = dataset_root / 'RoboRAS/bottle_in_basket' / split / f'{slot}_{"_".join(map(str, skus))}'
    if (dest / 'COMPLETE.json').is_file():
        print('SLOT_ALREADY_DONE', slot, dest, flush=True)
        return {'slot': slot, 'status': 'already_done', 'dest': str(dest)}

    slot_t0 = time.monotonic()
    for wave_start in range(1, max_attempts + 1, compose_batch):
        attempts = list(range(wave_start, min(max_attempts + 1, wave_start + compose_batch)))
        composed = []
        rejected_n = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=compose_workers) as cpool:
            futs = [
                cpool.submit(
                    compose_one, slot, split, skus, att,
                    staging_root / 'RoboRAS' / split / f'{slot}_screen_{att:03d}_seed{seed_for(slot, att)}',
                )
                for att in attempts
            ]
            for f in concurrent.futures.as_completed(futs):
                att, seed, adir, err = f.result()
                if adir is not None:
                    composed.append((att, seed, adir))
                else:
                    rejected_n += 1
        composed.sort(key=lambda x: x[0])
        print(f'COMPOSE_WAVE {slot} [{attempts[0]}..{attempts[-1]}] feasible={len(composed)}/{len(attempts)} rejected={rejected_n}', flush=True)
        if not composed:
            continue

        passing_candidates = []
        if skip_physics_screen:
            passing_candidates = [(att, seed) for att, seed, _ in composed]
        else:
            chunks = [composed[i:i + screen_chunk] for i in range(0, len(composed), screen_chunk)]
            stop_ev = threading.Event()
            win_lock = threading.Lock()

            def screen_chunk_worker(chunk):
                lane = None
                while not stop_ev.is_set():
                    try:
                        lane = lane_q.get(timeout=0.5)
                        break
                    except queue.Empty:
                        continue
                if lane is None:
                    return
                c_tag = f'{chunk[0][0]:03d}_{chunk[-1][0]:03d}'
                wave_log = staging_root / 'RoboRAS' / split / f'{slot}_chunk_{c_tag}.log'
                try:
                    if stop_ev.is_set():
                        return
                    rc, log_p, dt_s = run_screen_chunk_on_lane(
                        [c[2] for c in chunk], lane, wave_log, timeout_s=1800,
                    )
                    txt = log_p.read_text(errors='replace')
                    m = re.search(r'R6_SCREEN_WINNER\s+(\S+)', txt)
                    if rc == 0 and m:
                        win_name = m.group(1)
                        matched = [(att, seed) for att, seed, adir in chunk if adir.name == win_name]
                        if matched:
                            with win_lock:
                                passing_candidates.extend(matched)
                                stop_ev.set()
                            print(f'SCREEN_PASS {slot} att={matched[0][0]} seed={matched[0][1]} dt={dt_s:.1f}s lane={lane[0]}(gpu{lane[1]})', flush=True)
                            return
                    lines = [l for l in txt.splitlines() if any(k in l for k in ('R6_PHYSICS_ONLY_DONE', 'RuntimeError', 'SCREEN_CASE_ERROR'))]
                    print(f'SCREEN_CHUNK_NONE {slot} [{c_tag}] rc={rc} dt={dt_s:.1f}s lane={lane[0]}(gpu{lane[1]}) summary={lines[-3:]}', flush=True)
                except Exception as exc:
                    print(f'SCREEN_CHUNK_ERR {slot} [{c_tag}] {exc!r} lane={lane[0]}(gpu{lane[1]})', flush=True)
                finally:
                    lane_q.put(lane)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as spool:
                list(spool.map(screen_chunk_worker, chunks))
            passing_candidates.sort(key=lambda x: x[0])

        for att, seed in passing_candidates:
            final_dir = staging_root / 'RoboRAS' / split / f'{slot}_final_att{att:03d}_seed{seed}'
            _, _, adir, err = compose_one(slot, split, skus, att, final_dir)
            if adir is None:
                print(f'FINAL_COMPOSE_FAIL {slot} att={att} {err}', flush=True)
                continue
            lane = lane_q.get()
            try:
                rc, log_path, dt_s = run_render_on_lane(final_dir, lane, rt_subframes=rt_subframes, timeout_s=900)
                if rc != 0:
                    tail = log_path.read_text(errors='replace')[-400:].replace('\n', ' | ')
                    print(f'FINAL_EPISODE_FAIL {slot} att={att} seed={seed} rc={rc} dt={dt_s:.1f}s lane={lane[0]}(gpu{lane[1]}) {tail}', flush=True)
                    continue
                gpu_rb = active_gpu_readback(log_path.read_text(errors='replace'), uuids[lane[1]], lane[1])
                (final_dir / 'gpu_binding_readback.json').write_text(json.dumps(gpu_rb, indent=2) + '\n', encoding='utf-8')
                item = export_episode(final_dir, dest, split, release_meta)
                print(f'SLOT_PASSED {slot} att={att} seed={seed} N={item["actions"]} render={dt_s:.1f}s total={time.monotonic()-slot_t0:.1f}s lane={lane[0]}(gpu{lane[1]})', flush=True)
                return {'slot': slot, 'attempt': att, 'seed': seed, 'status': 'passed', 'dest': str(dest), 'actions': item['actions']}
            except Exception as exc:
                print('EXPORT_AUDIT_REJECTED', slot, att, repr(exc), flush=True)
                continue
            finally:
                lane_q.put(lane)

    raise RuntimeError(f'Slot {slot} failed all {max_attempts} attempts')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'runs')
    p.add_argument('--slots', nargs='+', choices=list(RECIPES), default=list(RECIPES))
    p.add_argument('--lanes', type=int, nargs='+', default=None, help='GPU indices per concurrent lane, e.g. 1 2 3 4 5 1 2 3')
    p.add_argument('--gpus', type=int, nargs='+', default=[1, 2, 3, 4, 5], help='Fallback if --lanes not passed')
    p.add_argument('--max-attempts', type=int, default=144)
    p.add_argument('--compose-batch', type=int, default=24)
    p.add_argument('--compose-workers', type=int, default=24)
    p.add_argument('--screen-chunk', type=int, default=2, help='Candidates per batched physics-only Kit invocation')
    p.add_argument('--rt-subframes', type=int, default=2)
    p.add_argument('--skip-physics-screen', action='store_true')
    args = p.parse_args()

    lanes_gpus = args.lanes if args.lanes is not None else args.gpus
    staging = args.root / 'staging'
    dataset = args.root / 'dataset'
    staging.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)

    uuids = gpu_uuids()
    lane_q = queue.Queue()
    for lane_id, gpu in enumerate(lanes_gpus):
        lane_q.put((lane_id, gpu))

    print(f'LAUNCH_BATCH slots={args.slots} lanes={[(i, g) for i, g in enumerate(lanes_gpus)]} compose_batch={args.compose_batch} screen_chunk={args.screen_chunk} rt_subframes={args.rt_subframes}', flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.slots)) as pool:
        futs = [
            pool.submit(
                run_slot, s, staging, dataset, lane_q, uuids,
                args.max_attempts, args.compose_batch, args.compose_workers,
                args.screen_chunk, args.rt_subframes, args.skip_physics_screen,
            )
            for s in args.slots
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    if set(args.slots) == set(RECIPES):
        from export_and_audit_111data import publish_dataset
        pub = publish_dataset(dataset)
        print('PUBLISH_DONE', 'total=', len(pub), 'all_passed=', all(r['audit']['passed'] for r in pub), flush=True)
    else:
        print('BATCH_SLOTS_DONE', json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
