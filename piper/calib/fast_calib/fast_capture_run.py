#!/usr/bin/env python3
"""Drop-in fast replacement for `ras robot capture-run`.

Eliminates synchronous online ChArUco detection, unused 16-bit depth PNG
writes, and O(N^2) 37 MB capture.json rewrites inside the robot control loop:
  - Keeps 100% of native RoboRAS safety interlocks (`session`, `ESTOP`, CAN locks,
    non-teach/MIT check, upfront target limit checks, safe auto-home).
  - Writes lossless RGB PNGs + tiny per-pose `snapshots/{cid}/record_raw.json`.
  - After the robot safely parks at Home and closes CAN/cameras, immediately runs
    `offline_enrich_capture.py` in parallel across CPU cores to generate
    bit-exact native `record.json`, `capture.json`, `head_pnp.json`, and `evaluation.json`.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_KIT_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
for _p in (_REPO_ROOT, _KIT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np

from offline_enrich_capture import enrich_capture_dir
from ras.align.robot.capture.autoplan import joint_bounds
from ras.align.robot.capture.dataset import readback_contract
from ras.align.robot.io import read, write
from ras.robots.piper.runtime import config_from, plan_cases, session
from ras.robots.spec import load_spec


def fast_snapshot(cameras, output_dir, *, save_depth=False, png_compression=1):
    """Thread-safe snapshot from RealSenseSet skipping depth PNG writes & extra imread verify."""
    cameras.check()
    with cameras.lock:
        frames = dict(cameras.frames)
    if len(frames) != 3:
        raise RuntimeError('Missing camera')

    png_params = [int(cv2.IMWRITE_PNG_COMPRESSION), int(png_compression)]
    result = []
    for role, source in frames.items():
        row = dict(source)
        if time.monotonic() - row['monotonic_s'] > 2:
            raise RuntimeError('相机帧过期: ' + role)
        image, depth = row.pop('image'), row.pop('depth')
        row['image'] = role + '.png'
        rgb_path = output_dir / row['image']
        if not cv2.imwrite(str(rgb_path), image, png_params):
            raise OSError('RGB 保存失败: ' + str(rgb_path))
        if save_depth and depth is not None:
            row['depth'] = role + '_depth.png'
            depth_path = output_dir / row['depth']
            if not cv2.imwrite(str(depth_path), depth):
                raise OSError('Depth 保存失败: ' + str(depth_path))
        result.append(row)
    return result


def resolve_cfg(config_arg, plan, robot_spec):
    raw_cfg = read(config_arg) if config_arg else plan.get('hardware')
    cfg = config_from(raw_cfg)
    for name, camera in robot_spec.cameras.items():
        if camera.config.get('intrinsics_file') and name in cfg.get('cameras', {}):
            file_path = Path(camera.config['intrinsics_file'])
            if not file_path.is_absolute():
                file_path = robot_spec.source.parent / file_path
            cfg['cameras'][name] = {**cfg['cameras'][name], 'intrinsics_file': str(file_path.resolve())}
    return cfg


def dry_run_check(plan_path, plan, cases, cfg, robot_spec, args):
    inputs = robot_spec.validate_inputs()
    cams = cfg.get('cameras', {})
    if set(cams) != {'head', 'left', 'right'} or len({v['serial'] for v in cams.values()}) != 3:
        raise ValueError('cameras config must specify 3 distinct serials for head/left/right')
    bounds = {arm: joint_bounds(robot_spec, arm) for arm in ('left', 'right')}
    for case in cases:
        side = case['side']
        q = np.asarray(case['q_rad'], float)
        lo, hi = bounds[side]
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            raise ValueError(f"Dry-run joint limit violation on {case['id']} ({side})")
        if not np.isfinite(q).all():
            raise ValueError(f"Non-finite q_rad on {case['id']}")
    summary = dict(
        mode='dry_run',
        hardware_touched=False,
        plan=str(Path(plan_path).resolve()),
        plan_sha256=hashlib.sha256(Path(plan_path).read_bytes()).hexdigest(),
        total_cases=len(cases),
        left_cases=sum(1 for c in cases if c['side'] == 'left'),
        right_cases=sum(1 for c in cases if c['side'] == 'right'),
        buses=cfg['buses'],
        camera_serials={k: v['serial'] for k, v in cams.items()},
        save_depth_png=bool(args.save_depth),
        png_compression=int(args.png_compression),
        workers=int(args.workers),
        spec_inputs_ok=bool(inputs),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_fast_capture(args):
    plan_path = Path(args.plan).resolve()
    plan = read(plan_path)
    cases = plan_cases(plan)
    robot_spec = load_spec()
    cfg = resolve_cfg(args.config, plan, robot_spec)

    if args.dry_run:
        return dry_run_check(plan_path, plan, cases, cfg, robot_spec, args)

    t_live0 = time.monotonic()
    plan_sha256 = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    inputs = robot_spec.validate_inputs()
    out_dir = Path(args.out).resolve()

    with session(out_dir, cfg, cameras=True, cases=cases, source_plan=plan) as s:
        s.result['input_validation'] = inputs
        s.result['cases'] = [dict(row, status='not_started') for row in cases]
        s.result['plan_rejected_or_unselected'] = plan.get('rejected', [])
        s.result['plan_sha256'] = plan_sha256
        write(s.out / 'plan.json', plan)
        s.save()

        # Validate every target before first motion
        for case in cases:
            s.arms[case['side']].validate(case['q_rad'])

        s.home()
        previous_side = None
        for idx, (case, ledger) in enumerate(zip(cases, s.result['cases']), start=1):
            side, cid = case['side'], str(case['id'])
            if previous_side is not None and previous_side != side:
                s.move(previous_side, np.zeros(6), cid + '_other_home', home=True)
            ledger['status'] = 'running'
            s.save()
            try:
                samples = s.move(side, case['q_rad'], cid)
                s.wait(0.1)
                folder = s.out / 'snapshots' / cid
                folder.mkdir(parents=True)
                frames = fast_snapshot(
                    s.cameras,
                    folder,
                    save_depth=args.save_depth,
                    png_compression=args.png_compression,
                )
                after = s.feedback[side].read()
                if after['monotonic_s'] > samples[-1]['monotonic_s']:
                    samples.append(after)
                record = dict(
                    case_id=cid,
                    pose_id=case['pose_id'],
                    split=case['split'],
                    directory=f'snapshots/{cid}',
                    session_id=s.out.name,
                    board_B_session=plan.get('board_B_session', s.out.name),
                    side=side,
                    requested_q_rad=case['q_rad'],
                    feedback=[readback_contract(r) for r in samples],
                    raw_feedback=samples,
                    frames=frames,
                    independent_final_readback=readback_contract(after),
                    required_targets=plan.get('required_targets', {'head': ['A'], 'left': ['A'], 'right': ['A']}),
                    clock_note='monotonic_s is host arrival; native camera timestamps and exposure metadata are separate, not synchronized',
                    hardware_executed=True,
                )
                write(folder / 'record_raw.json', record)
                ledger.update(status='captured', raw_record=f'snapshots/{cid}/record_raw.json', record=f'snapshots/{cid}/record.json')
                print(
                    json.dumps(dict(idx=idx, total=len(cases), case_id=cid, side=side, status='captured'), ensure_ascii=False),
                    flush=True,
                )
            except BaseException as exc:
                ledger.update(status='failed', error=repr(exc))
                raise
            finally:
                s.save()
            previous_side = side

        s.home()
        for ledger in s.result['cases']:
            if ledger.get('status') == 'captured':
                ledger['status'] = 'completed'
        s.save()

    t_live = time.monotonic() - t_live0
    print(f'=== Live Capture Finished ({t_live:.2f} s for {len(cases)} poses, {t_live/len(cases):.2f} s/pose); arm parked at Home ===', flush=True)

    if not args.skip_offline_enrich:
        enrich_capture_dir(out_dir, workers=args.workers, plan_path=out_dir / 'plan.json')
    return out_dir


def main():
    parser = argparse.ArgumentParser(description='Fast decoupled capture-run (live RGB+CAN only, offline parallel detect)')
    parser.add_argument('--plan', required=True, help='Path to plan.json or plan_tsp.json')
    parser.add_argument('--out', required=True, help='Output capture directory (must not exist yet)')
    parser.add_argument('--config', default=None, help='Optional hardware.json override')
    parser.add_argument('--workers', type=int, default=8, help='Offline enrichment worker processes (default: 8)')
    parser.add_argument('--save-depth', action='store_true', help='Also write unused 16-bit depth PNGs (default: skip)')
    parser.add_argument('--png-compression', type=int, default=1, help='Lossless PNG compression level 0..9 (default: 1)')
    parser.add_argument('--skip-offline-enrich', action='store_true', help='Stop after raw capture without running offline detection')
    parser.add_argument('--dry-run', action='store_true', help='Validate plan, config, limits, and imports without opening hardware')
    args = parser.parse_args()
    run_fast_capture(args)


if __name__ == '__main__':
    main()
