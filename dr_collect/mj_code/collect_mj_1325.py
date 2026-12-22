"""Unified MuJoCo + Isaac Sim 6.1 collector for 1325 (fast/mid, 11-27 calib) + 1557 (G1-G5 16D+6D DR).

Supports single-slot or batch collection:
  1. Compose USD case via frozen `compose_r6_case.py` with `R6_CALIB_DR_GROUP=G1..G5`.
  2. Run pure-CPU MuJoCo 250 Hz RoboRAS A/B/C physics (`run_r6_mujoco.py`, multi-process on CPU).
  3. Render 3-view RGB + calibrated perturbed wrist cameras in ONE persistent Isaac Sim 6.1 process
     (`render_isaac_r6_61.py`, optional `--verify-serve`).
  4. Export & audit `111data-threeview/v1` HDF5 via frozen `export_and_audit_111data.py` (including
     `calibration_audit.py`, `finger_lock`, `camera_sync`, `replay_bundle`).
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/data/roboras/ras_mj_isaac61_1325')
MJ_CODE = Path(__file__).resolve().parent


def pkg_root(tier: str) -> Path:
    if tier not in ('fast', 'mid'):
        raise ValueError(f'Unknown tier {tier!r}; expected fast or mid')
    return ROOT / 'packages/rp121-calib1127-v2' / tier / 'package'


def compose_one(tier: str, group: str, slot: str, skus: tuple[int, int], seed: int,
                work_root: Path, split: str = 'train') -> tuple[str, Path, bool, str]:
    key = f'{tier}-{group}-{slot}'
    pkg = pkg_root(tier)
    case_dir = work_root / key / 'case'
    if (case_dir / 'scene.usda').exists() and (case_dir / 'plan.json').exists():
        return key, case_dir, True, 'cached'
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['R6_CALIB_DR_GROUP'] = group
    env['R6_CALIB_DR_CONFIG'] = str(pkg / 'config/dr_main5_config.json')
    cmd = [
        sys.executable, str(pkg / 'code/compose_r6_case.py'),
        '--case', str(case_dir),
        '--slot', slot,
        '--skus', str(skus[0]), str(skus[1]),
        '--seed', str(seed),
        '--split', split,
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return key, case_dir, False, (r.stderr or r.stdout)[-1000:]
    return key, case_dir, True, 'composed'


def run_mj_one(tier: str, case_dir: Path, cache_dir: Path) -> tuple[str, bool, dict]:
    key = case_dir.parent.name
    pkg = pkg_root(tier)
    cmd = [
        sys.executable, str(MJ_CODE / 'run_r6_mujoco.py'),
        '--pkg', str(pkg),
        '--cache', str(cache_dir),
        '--case', str(case_dir),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in (r.stdout or '').splitlines() if ln.strip().startswith('{')]
    if lines:
        info = json.loads(lines[-1])
        return key, bool(info.get('physics_ok')) and r.returncode == 0, info
    return key, False, {'error': (r.stderr or r.stdout)[-1000:], 'rc': r.returncode}


def export_one(tier: str, group: str, slot: str, case_dir: Path, review_root: Path, split: str = 'train'):
    key = case_dir.parent.name
    pkg = pkg_root(tier)
    dest = review_root / f'{tier}-{group}' / 'dataset' / split / slot
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(pkg / 'code/export_and_audit_111data.py'),
        'export',
        '--attempt', str(case_dir),
        '--dest', str(dest),
        '--split', split,
        '--release-manifest', str(pkg / 'release-manifest.json'),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return key, False, (r.stderr or r.stdout)[-1000:]
    return key, True, str(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['fast', 'mid', 'both'], default='both')
    ap.add_argument('--groups', nargs='+', default=['G1', 'G2', 'G3', 'G4', 'G5'])
    ap.add_argument('--slots', nargs='+', default=['H021', 'H173'])
    ap.add_argument('--work-root', type=Path, default=ROOT / 'work')
    ap.add_argument('--review-root', type=Path, default=ROOT / 'review_out')
    ap.add_argument('--cache', type=Path, default=ROOT / 'mjcf_cache')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--physics-only', action='store_true')
    ap.add_argument('--render-keys', nargs='*', default=None,
                    help='Subset of <tier>-<group>-<slot> keys to render/export (default: all passed)')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--subframes', type=int, default=4)
    ap.add_argument('--verify-serve', action='store_true')
    args = ap.parse_args()

    slot_specs = {
        'H021': ((0, 1), 638421002),
        'H173': ((16, 1), 638573001),
    }
    tiers = ['fast', 'mid'] if args.tier == 'both' else [args.tier]
    jobs = []
    for t in tiers:
        for g in args.groups:
            for sl in args.slots:
                skus, seed = slot_specs[sl]
                jobs.append((t, g, sl, skus, seed))

    # 0. Ensure shared MJCF cache exists (11-27 calib, reusing exact baskets)
    subprocess.run([
        sys.executable, str(MJ_CODE / 'usd_to_mjcf.py'),
        '--pkg', str(pkg_root('fast')),
        '--cache', str(args.cache),
        '--reuse-baskets', '/data/roboras/ras_mj_isaac61_1325/mjcf_cache/baskets',
    ], check=True)

    # 1. Compose cases in parallel
    t0 = time.time()
    composed = []
    compose_failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        futs = [ex.submit(compose_one, t, g, sl, skus, seed, args.work_root) for t, g, sl, skus, seed in jobs]
        for (t, g, sl, skus, seed), fut in zip(jobs, futs):
            key, cdir, ok, msg = fut.result()
            if ok:
                composed.append((t, g, sl, cdir))
                print(f'COMPOSE_OK {key} ({msg})', flush=True)
            else:
                compose_failed.append((key, msg))
                print(f'COMPOSE_FAIL {key}: {msg.splitlines()[-1] if msg else ""}', flush=True)
    print(f'Compose done in {time.time() - t0:.1f}s: {len(composed)}/{len(jobs)} succeeded', flush=True)

    # 2. Run MuJoCo physics in parallel across CPU workers
    t1 = time.time()
    mj_passed = []
    mj_failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(len(composed), 1))) as ex:
        futs = [(t, g, sl, cdir, ex.submit(run_mj_one, t, cdir, args.cache)) for t, g, sl, cdir in composed]
        for t, g, sl, cdir, fut in futs:
            key, ok, info = fut.result()
            print(f'MJ_{"OK" if ok else "FAIL"} {key} {json.dumps(info)}', flush=True)
            if ok:
                mj_passed.append((t, g, sl, cdir, info))
            else:
                mj_failed.append((key, info))
    print(f'MuJoCo done in {time.time() - t1:.1f}s: {len(mj_passed)}/{len(composed)} passed', flush=True)

    if args.physics_only or not mj_passed:
        summary = {
            'composed': len(composed), 'compose_failed': [k for k, _ in compose_failed],
            'mj_passed': len(mj_passed), 'mj_failed': [k for k, _ in mj_failed],
        }
        print('SUMMARY', json.dumps(summary, indent=2), flush=True)
        return 0 if not mj_failed else 1

    # 3. Render in ONE persistent Isaac Sim 6.1 process
    to_render = mj_passed
    if args.render_keys:
        want = set(args.render_keys)
        to_render = [row for row in mj_passed if row[3].parent.name in want]
    case_args = [str(row[3]) for row in to_render]
    cmd_r = [
        sys.executable, str(MJ_CODE / 'render_isaac_r6_61.py'),
        '--pkg', str(pkg_root('fast')),
        '--gpu', str(args.gpu),
        '--subframes', str(args.subframes),
        '--case', *case_args,
    ]
    if args.verify_serve:
        cmd_r.append('--verify-serve')
    subprocess.run(cmd_r, check=True)

    # 4. Export & official audit via frozen export_and_audit_111data.py
    exported = []
    for t, g, sl, cdir, _ in to_render:
        key, ok, msg = export_one(t, g, sl, cdir, args.review_root)
        print(f'EXPORT_{"OK" if ok else "FAIL"} {key}: {msg}', flush=True)
        if not ok:
            raise RuntimeError(f'Export failed for {key}: {msg}')
        exported.append((t, g, sl, msg))
    print(f'ALL DONE! Exported & audited {len(exported)} episodes.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
