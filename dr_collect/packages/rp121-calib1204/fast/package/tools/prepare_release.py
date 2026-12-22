"""Prepare and freeze a new dense collection package on a collection host."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


RELEASE_ID = 'ras-bottle-camera-sync1518-v3-ctxend-20261130'
IDENTITY = 'ras_bottle_smooth_ik_dense250_ab_v1'
POLICY = {
    'physics_hz': 250,
    'command_period_s': 0.004,
    'a_internal_period_s': 0.005,
    'rt_subframes': 4,
    'control_limits': {'velocity_rad_s': 3.0, 'acceleration_rad_s2': 15.0, 'jerk_rad_s3': 500.0},
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def check_inherited(source, expected):
    files = {relative: digest for relative, digest in expected.items()
             if relative.startswith(('scene/', 'domain_assets/'))}
    if not files:
        raise ValueError('No inherited asset hashes')
    for relative, digest in files.items():
        if sha(source / relative) != digest:
            raise ValueError(f'Inherited asset byte mismatch: {relative}')
    return files


def prepare_assets(package, source, acceptance):
    expected = check_inherited(source, read(acceptance)['asset_hashes'])
    for part in ('scene', 'domain_assets'):
        shutil.copytree(source / part, package / part, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    assets = package / 'domain_assets'
    cat_path = assets / 'catalog.json'
    source_catalog_sha = sha(cat_path)
    catalog = read(cat_path)
    seen_hashes = set()
    removed = []
    seen_paths = set()
    for label in ('seen', 'unseen'):
        retained = []
        for row in catalog['textures'][label]:
            relative = Path(row['path'])
            path = (assets / relative).resolve(strict=True)
            if relative.is_absolute() or not path.is_relative_to(assets.resolve()):
                raise ValueError(f'Texture path outside domain assets: {relative}')
            digest = sha(path)
            if label == 'seen':
                seen_hashes.add(digest)
                seen_paths.add(path)
            elif digest in seen_hashes:
                if path in seen_paths:
                    raise ValueError(f'Texture split aliases one file: {relative}')
                removed.append(dict(path=relative.as_posix(), sha256=digest))
                continue
            retained.append(dict(row, sha256=digest, bytes=path.stat().st_size))
        catalog['textures'][label] = retained
    if not catalog['textures']['seen'] or not catalog['textures']['unseen']:
        raise ValueError('A texture split is empty')
    for row in removed:
        (assets / row['path']).unlink()
    cat_path.unlink()
    write(cat_path, catalog)

    control_path = package / 'scene/control.json'
    inherited_control_sha = sha(control_path)
    control = read(control_path)
    for key in ('execution', 'movej_period_s', 'A_model', 'collector_contract', 'source_control_sha256'):
        control.setdefault('inherited_control_metadata', {})[key] = control.pop(key, None)
    control.update(
        release_id=RELEASE_ID, collection_identity=IDENTITY, physics_hz=250, movej_period_s=0.004,
        image_period_s=0.060, A_model={'left': 'calibration/left_100.json', 'right': 'calibration/right_100.json'},
        execution='Dense joint commands at each 4 ms physics tick; frozen A model integration grid 5 ms.',
        collector_contract=dict(POLICY, collection_identity=IDENTITY, image_period_s=0.060),
        inherited_control_sha256=inherited_control_sha,
    )
    control_path.unlink()
    write(control_path, control)
    unchanged = {r: h for r, h in expected.items()
                 if r not in {'scene/control.json', 'domain_assets/catalog.json',
                              *('domain_assets/' + row['path'] for row in removed)}}
    check_inherited(package, unchanged)
    write(package / 'assets-provenance.json', {
        'schema': 'ras-release-assets/1',
        'source_catalog_sha256': source_catalog_sha,
        'catalog_sha256': sha(cat_path),
        'counts': {label: len(rows) for label, rows in catalog['textures'].items()},
        'cross_split_content_overlap': 0,
        'removed_unseen': removed,
        'inherited_files_verified': len(unchanged),
        'inherited_control_sha256': inherited_control_sha,
    })


def align_calibration_manifest(package):
    """Bind current control metadata and the original geometric calibration separately."""
    scene = package / 'scene'
    source = scene / 'calibration/source-manifest.json'
    upstream = scene / 'calibration/source-manifest.upstream.json'
    original_sha = '1fb90d53e2efaffeaf63c6b6dd8803b42dfc31f8ab422a2581954338d0101bca'
    if not upstream.exists():
        if sha(source) != original_sha:
            raise ValueError('Missing verified original calibration manifest')
        shutil.copyfile(source, upstream)
    if sha(upstream) != original_sha:
        raise ValueError('Upstream calibration manifest mismatch')
    document = read(upstream)
    document['upstream_calibration_manifest_sha256'] = original_sha
    document['parameters']['control'].update(
        planner_limits=POLICY['control_limits'], physics_hz=POLICY['physics_hz'],
        control_period_s=POLICY['command_period_s'], image_period_s=0.060)
    source.write_text(json.dumps(document, indent=2, ensure_ascii=False) + '\n')
    current_sha = sha(source)
    index = read(scene / 'manifest.json')
    index['source_manifest_sha256'] = current_sha
    index['calibration_files'].update({'calibration/source-manifest.json': current_sha,
                                       'calibration/source-manifest.upstream.json': original_sha})
    (scene / 'manifest.json').write_text(json.dumps(index, indent=2) + '\n')
    runtime_path = scene / 'package_runtime.py'
    runtime = runtime_path.read_text()
    old_check = "hashlib.sha256((self.root/'calibration/source-manifest.json').read_bytes()).hexdigest()!=PIN"
    new_check = old_check[:-3] + repr(current_sha)
    if old_check in runtime:
        runtime_path.write_text(runtime.replace(old_check, new_check))
    elif new_check not in runtime:
        raise ValueError('Unexpected calibration pin in runtime')
    correction = read(scene / 'calibration/correction.json')
    if correction['source_manifest_sha256'] != original_sha:
        raise ValueError('Unexpected geometric calibration parent')
    sums = scene / 'SHA256SUMS'
    names = [line.split('  ', 1)[1] for line in sums.read_text().splitlines() if line]
    names = sorted(set(names) | {'calibration/source-manifest.upstream.json'})
    sums.write_text(''.join(f'{sha(scene/name)}  {name}\n' for name in names))


def freeze(package):
    align_calibration_manifest(package)
    paths = [package / 'assets-provenance.json']
    for part in ('code', 'tools', 'scene', 'domain_assets'):
        paths.extend(p for p in (package / part).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix != '.pyc')
    files = {p.relative_to(package).as_posix(): sha(p) for p in sorted(paths)}
    manifest = package / 'release-manifest.json'
    write(manifest, {'schema': 'ras-standard-release/1', 'release_id': RELEASE_ID,
                     'identity': IDENTITY, 'policy': POLICY, 'files': files})
    print(json.dumps({'path': str(manifest), 'sha256': sha(manifest), 'files': len(files)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--old-acceptance', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-assets', action='store_true')
    mode.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.prepare_assets:
        if args.source is None or args.old_acceptance is None:
            parser.error('Asset preparation requires source and existing acceptance')
        prepare_assets(args.package, args.source, args.old_acceptance)
        print(json.dumps(read(args.package / 'assets-provenance.json'), sort_keys=True))
    else:
        freeze(args.package)


if __name__ == '__main__':
    main()
