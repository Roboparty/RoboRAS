"""Seal accepted native exports for ablation_20261205 into contiguous train/eval/val directories."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np
from pxr import Sdf
from collect_spec import manifests
from spec_physics import PKG, dump
from export_and_audit_111data import audit_episode, release_metadata_from_manifest, sha

# group -> (folder_name, visual_dr, table_height_dr, space_preset, bounds)
GROUPS_1205 = {
    '01': (
        '01_1b_default', 'on', 'off', 'default',
        dict(bx=0.055, by=(-0.225, -0.16), byaw=15.0, jy=5.0),
    ),
    '02': (
        '02_1b_table_height', 'on', 'on', 'default',
        dict(bx=0.055, by=(-0.225, -0.16), byaw=15.0, jy=5.0),
    ),
    '03': (
        '03_1b_boxxy_half_byaw25', 'on', 'off', '2b_boxxy_half',
        dict(bx=0.0675, by=(-0.2425, -0.14), byaw=15.0, jy=25.0),
    ),
    '04': (
        '04_1b_boxxy_full_byaw45', 'on', 'off', '2b_boxxy_full',
        dict(bx=0.08, by=(-0.26, -0.12), byaw=15.0, jy=45.0),
    ),
    '05': (
        '05_1b_boxyaw30', 'on', 'off', '2b_boxyaw_only',
        dict(bx=0.055, by=(-0.225, -0.16), byaw=30.0, jy=5.0),
    ),
    '06': (
        '06_2b_wide', 'on', 'off', '2b_wide',
        dict(bx=0.08, by=(-0.26, -0.12), byaw=30.0, jy=45.0),
    ),
}
NATIVE = {'train': 'train', 'evaluation': 'eval', 'validation': 'val'}
TARGET = {'train': 500, 'eval': 100, 'val': 50}


def read(p):
    return json.loads(Path(p).read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(ep, group, row, release, speed):
    meta = read(ep / 'COMPLETE.json')
    case = read(ep / 'case.json')
    raw = ep / 'raw'
    scene = read(raw / 'scene.json')
    applied = read(raw / 'episode/domain_randomization.json')
    c = applied['changes']
    _, vis, th_dr, preset, bnd = GROUPS_1205[group]
    seed = case['seed']

    for obj in (case, scene):
        check((obj['visual_dr'], obj['space_preset'], obj['table_height_dr']) == (vis, preset, th_dr), ep)
    check(row['seed'] == meta['scene_seed'] == scene['seed'] == seed and row['split'] == case['split'] == meta['split'], ep)
    check(
        row['passed']
        and row['kind'] != 'recovery'
        and row['speed_profile'] == speed
        and case['calibration_dr']['group'] == read(raw / 'episode/calibration_dr16.json')['group'] == 'G5',
        ep,
    )
    check(meta['replay_verified'] and meta['physical_execution_verified'] and meta['goal']['recorded_success'], ep)

    dz = float(case['table_height_delta_m'])
    check(len(c['table_height_readback']) == 2, ep)
    check(
        abs(dz - float(c['table_height_delta_m'])) < 1e-7
        and abs(dz - float(applied['plan']['table_height_delta_m'])) < 1e-7,
        ep,
    )
    if th_dr == 'off':
        check(dz == 0.0, ep)
        for rb in c['table_height_readback'].values():
            check(rb['translation_z_after_m'] == rb['translation_z_before_m'], ep)
    else:
        check(-0.03 - 1e-7 <= dz <= 1e-7, ep)
        for rb in c['table_height_readback'].values():
            check(abs((float(rb['translation_z_after_m']) - float(rb['translation_z_before_m'])) - dz) < 1e-5, ep)

    check(applied['plan']['lighting']['enabled'] and ('lighting' in c), ep)

    layer = Sdf.Layer.FindOrOpen(str(raw / 'scene.usda'))

    def pose(prim):
        t = layer.GetAttributeAtPath(prim + '.xformOp:translate').default
        return [float(t[0]), float(t[1])], float(layer.GetAttributeAtPath(prim + '.xformOp:rotateZ').default)

    box, byaw = pose(scene['bin_prim'])
    np.testing.assert_allclose(box, scene['bin_xy'], rtol=0, atol=1e-7)
    check(abs(byaw - scene['bin_yaw_deg']) < 1e-4, ep)
    check(
        abs(box[0]) <= bnd['bx'] + 1e-6
        and bnd['by'][0] - 1e-6 <= box[1] <= bnd['by'][1] + 1e-6
        and abs(byaw) <= bnd['byaw'] + 1e-4,
        (ep, preset, box, byaw, bnd),
    )

    bottles = []
    for o in scene['objects']:
        xy, yaw = pose(o['prim'])
        np.testing.assert_allclose(xy, o['initial_xy'], rtol=0, atol=1e-7)
        check(abs(yaw - o['yaw']) < 1e-4 and abs(o['yaw_jitter_deg']) <= bnd['jy'] + 1e-4, (ep, preset, o['yaw_jitter_deg'], bnd))
        check(0.15 - 1e-6 <= abs(xy[0]) <= 0.365 + 1e-6 and -0.195 - 1e-6 <= xy[1] <= 0.055 + 1e-6, ep)
        bottles.append(dict(xy_m=xy, yaw_world_deg=yaw, yaw_jitter_deg=o['yaw_jitter_deg']))

    check((ep / 'review.mp4').stat().st_size > 0, ep)
    audit = audit_episode(ep, expected_release=release)
    check(audit['passed'], ep)
    with h5py.File(ep / 'episode.hdf5') as f:
        check(f.attrs['scene_seed'] == seed and f['signals/label'].shape == (meta['actions'], 14), ep)

    return dict(
        seed=seed,
        slot=row['index'],
        visual_dr=vis,
        table_height_dr=th_dr,
        space_preset=preset,
        calibration_dr16='G5',
        table_height_delta_m=dz,
        table_height_readback=c['table_height_readback'],
        basket_xy_m=box,
        basket_yaw_deg=byaw,
        bottles=bottles,
        clutter=c['clutter']['actual'],
        table_texture=c['table_texture'] is not None,
        background_texture=c['background_texture'] is not None,
        random_lighting='lighting' in c,
        observations=meta['observations'],
        complete=True,
        hdf5=True,
        relative=meta['relative'],
    )


def _check_distribution(evs, group):
    _, _, th_dr, preset, _ = GROUPS_1205[group]
    if th_dr == 'on':
        dzs = [e['table_height_delta_m'] for e in evs]
        check(min(dzs) < -0.02 and max(dzs) > -0.01, f'table_height_dr distribution unexpected: min={min(dzs)}, max={max(dzs)}')
    if preset in ('2b_boxxy_half', '2b_boxxy_full', '2b_wide'):
        check(any(abs(e['basket_xy_m'][0]) > 0.055 + 1e-4 for e in evs), f'{preset}: no basket_x beyond default 0.055')
        check(any(e['basket_xy_m'][1] < -0.225 - 1e-4 or e['basket_xy_m'][1] > -0.16 + 1e-4 for e in evs), f'{preset}: no basket_y beyond default')
        check(any(abs(b['yaw_jitter_deg']) > 5.0 + 1e-4 for e in evs for b in e['bottles']), f'{preset}: no bottle_yaw_jitter beyond 5 deg')
    if preset in ('2b_boxyaw_only', '2b_wide'):
        check(any(abs(e['basket_yaw_deg']) > 15.0 + 1e-4 for e in evs), f'{preset}: no basket_yaw beyond 15 deg')


def seal(group, sources, out, smoke=False, speed='medium'):
    release = release_metadata_from_manifest(PKG / 'release-manifest.json')
    _, vis, th_dr, preset, _ = GROUPS_1205[group]
    work = []
    counters = Counter()
    for src in sources:
        rows = read(src / 'physics.json')
        check(read(src / 'render/render_result.json')['episodes'] == len(rows), src)
        for row in rows:
            split = NATIVE[row['split']]
            src_ep = src / row['split'] / Path(row['case']).parent.name
            idx = counters[split]
            counters[split] += 1
            work.append((src_ep, row, split, idx))
    check((sum(counters.values()) == 1 if smoke else counters == TARGET), str(counters))
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)

    def one(item):
        src_ep, row, split, i = item
        ep = src_ep
        if not smoke:
            ep = out / split / f'{i:06d}'
            ep.parent.mkdir(exist_ok=True)
            if not ep.exists():
                tmp = ep.with_name('.' + ep.name + '.assembling')
                check(not tmp.exists(), f'incomplete transfer: {tmp}')
                linker = os.link if src_ep.stat().st_dev == ep.parent.stat().st_dev else shutil.copy2
                shutil.copytree(src_ep, tmp, copy_function=linker)
                m = read(tmp / 'COMPLETE.json')
                rel = str(ep.relative_to(out))
                m.update(id=ep.name, relative=rel, storage_split=split, dataset_slot=i,
                         visual_dr=vis, space_preset=preset, table_height_dr=th_dr)
                dump(tmp / 'metadata.json', {k: v for k, v in m.items() if k != 'artifact_sha256'})
                m['artifact_sha256']['metadata.json'] = sha(tmp / 'metadata.json')
                domain = read(tmp / 'raw/episode/domain_randomization.json')
                domain.update(visual_dr_enabled=(vis == 'on'), table_height_dr_enabled=(th_dr == 'on'),
                              layout_preset=preset)
                dump(tmp / 'domain_randomization.json', domain)
                os.link(tmp / 'raw/episode/task_success.json', tmp / 'task_success.json')
                for name in ('domain_randomization.json', 'task_success.json'):
                    m['artifact_sha256'][name] = sha(tmp / name)
                for sidecar in (tmp / 'raw').glob('*.json'):
                    if sidecar.name != 'inventory.json':
                        os.link(sidecar, tmp / 'replay' / sidecar.name)
                dump(tmp / 'COMPLETE.json', m)
                tmp.rename(ep)
        ev = evidence(ep, group, row, release, speed)
        if not smoke:
            ev['slot'] = i
            if split != 'train':
                case_dir = out / f'{split}_cases_{TARGET[split]}'
                case_dir.mkdir(exist_ok=True)
                dump(case_dir / f'slot_{i:03d}_seed_{ev["seed"]}.json',
                     dict(read(ep / 'case.json'), **{'dataset_slot': i, 'episode': ev['relative'], 'placement': ev}))
        m = read(ep / 'COMPLETE.json')
        return ev, dict(
            row,
            source_case=row['case'],
            case_rel=m['relative'] + '/replay',
            slot=m['slot'],
            scene_usda_sha256=m['replay_scene_sha256'],
            relative=m['relative'],
            train_start_index=0,
            actions=m['actions'],
            physical_episode_id=m['physical_episode_id'],
            initial_state_sha256=m['initial_state_sha256'],
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, work))
    if smoke:
        dump(sources[0] / 'SMOKE_AUDIT.json', dict(group=group, speed_profile=speed, passed=True, **results[0][0]))
        print(json.dumps(results[0][0]), flush=True)
        return

    evs, rows = map(list, zip(*results))
    _check_distribution(evs, group)
    manifests(out, rows)
    summary = dict(
        group=group,
        folder=GROUPS_1205[group][0],
        visual_dr=vis,
        table_height_dr=th_dr,
        space_preset=preset,
        speed_profile=speed,
        total=len(rows),
        passed=len(rows),
        pass_rate=1.0,
        splits={},
        cross_split={},
        errors=[],
    )
    sets = {}
    for split, n in TARGET.items():
        entries = [r for r in evs if Path(r['relative']).parts[0] == split]
        check({p.name for p in (out / split).iterdir()} == {f'{i:06d}' for i in range(n)}, split)
        sets[split] = {r['seed'] for r in entries}
        check(len(sets[split]) == n, split)
        summary['splits'][split] = dict(episode_count=len(entries), unique_seeds=n, audit_files_ok=n, hdf5_ok=n, slots_exact_match=True)
        if split != 'train':
            files = list((out / f'{split}_cases_{n}').iterdir())
            check(len(files) == n and all(read(out / f'{split}_cases_{n}' / f'slot_{e["slot"]:03d}_seed_{e["seed"]}.json')['seed'] == e['seed'] for e in entries), split)
            summary['cross_split'][f'{split}_cases_{n}_count'] = len(files)
    for a, b in itertools.combinations(TARGET, 2):
        overlap = len(sets[a] & sets[b])
        check(not overlap, (a, b, overlap))
        summary['cross_split'][f'{a}_{b}_seed_overlap'] = overlap
    dump(out / 'episode_audits.json', evs)
    summary['episode_audits_sha256'] = sha(out / 'episode_audits.json')
    dump(out / 'AUDIT_SUMMARY.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=sorted(GROUPS_1205))
    p.add_argument('out', type=Path)
    p.add_argument('sources', nargs='+', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--speed-profile', choices=['medium', 'fast'], default='medium')
    a = p.parse_args()
    seal(a.group, a.sources, a.out, a.smoke, a.speed_profile)
