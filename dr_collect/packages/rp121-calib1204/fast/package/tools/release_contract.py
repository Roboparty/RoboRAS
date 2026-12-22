"""Bind collection, acceptance and sealing to the frozen dense release."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


IDENTITY = dict(collection_identity='ras_bottle_smooth_ik_dense250_ab_v1',
                physics_hz=250, command_period_s=.004, a_internal_period_s=.005,
                rt_subframes=4, control_limits=dict(velocity_rad_s=3.,
                    acceleration_rad_s2=15., jerk_rad_s3=500.))
REQUIRED_PATHS = {
    'code/compose_r6_case.py', 'code/run_r6_episode.py', 'code/run_batch_10.py',
    'code/export_and_audit_111data.py', 'code/dense_motion.py',
    'tools/collect_500.py', 'tools/collection_recovery.py', 'tools/seal_500.py',
    'tools/release_contract.py', 'scene/scene.usdc', 'domain_assets/catalog.json',
}
EPISODE_DIGESTS = ('episode_sha256', 'raw_episode_sha256', 'initial_state_sha256',
                   'replay_scene_sha256', 'replay_manifest_sha256')
SAMPLE_IDENTITY = ('scene_seed', 'physical_episode_id', *EPISODE_DIGESTS[:3])
SEED_BASE = 638_400_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def production_slot(value):
    return isinstance(value, str) and re.fullmatch(r'H\d{3}', value) is not None


def _domain_textures(root, files):
    catalog_path = (root / 'domain_assets/catalog.json').resolve()
    catalog = json.loads(catalog_path.read_bytes())
    require(catalog.get('schema') == 'piper-domain-assets/1', 'Invalid domain asset catalog')
    mapped = {(root / path).resolve(): digest for path, digest in files.items()}

    def check_asset(row, parent):
        asset = (parent / row['path']).resolve()
        actual = mapped.get(asset)
        require(actual is not None, 'Manifest has an unbound domain asset: ' + str(asset))
        require(row.get('sha256') in (None, actual), 'Domain catalog digest differs: ' + str(asset))
        for dep in row.get('dependencies', []):
            check_asset(dep, asset.parent)
        return actual

    result = {}
    for domain, split in [('seen', 'train'), ('unseen', 'evaluation')]:
        rows = catalog['textures'][domain]
        require(rows, 'Empty texture pool: ' + domain)
        result[split] = sorted({check_asset(row, catalog_path.parent) for row in rows})
    for row in catalog.get('clutter', []):
        if 'bottle' not in str(row.get('category', '')).lower():
            check_asset(row, catalog_path.parent)
    require(not set(result['train']) & set(result['evaluation']), 'Domain texture pools overlap')
    return result


def load_release(root):
    root = Path(root).resolve()
    raw = (root / 'release-manifest.json').read_bytes()
    manifest = json.loads(raw)
    release_id = manifest.get('release_id')
    require(manifest.get('schema') == 'ras-standard-release/1' and isinstance(release_id, str)
            and bool(release_id.strip()), 'Invalid dense release manifest')
    identity = manifest.get('identity')
    policy = identity if isinstance(identity, dict) else dict(manifest.get('policy', {}), collection_identity=identity)
    require(all(policy.get(key) == value for key, value in IDENTITY.items()), 'Dense manifest identity/clocks/limits differ')
    files = manifest.get('files')
    require(isinstance(files, dict) and REQUIRED_PATHS <= files.keys(), 'Required release files are absent from the manifest')
    for rel, digest in files.items():
        parsed = PurePosixPath(rel)
        require(not parsed.is_absolute() and '..' not in parsed.parts and str(parsed) == rel
                and (rel in {'assets-provenance.json', 'config/dr_main5_config.json'}
                     or rel.startswith(('code/', 'tools/', 'scene/', 'domain_assets/')))
                and is_sha256(digest), 'Invalid release manifest path/digest: ' + rel)
        require((root / rel).is_file() and sha(root / rel) == digest,
                'Deployed release file differs from manifest: ' + rel)
    for dirname in ('code', 'tools'):
        present = {path.relative_to(root).as_posix() for path in (root / dirname).rglob('*')
                   if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'}
        require(present <= files.keys(), 'Unlisted release source: ' + ', '.join(sorted(present - files.keys())))
    return dict(release_id=release_id, source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                exporter_sha256=files['code/export_and_audit_111data.py'],
                texture_sha256_by_split=_domain_textures(root, files))


def release_metadata(release):
    return {key: release[key] for key in ('release_id', 'source_manifest_sha256')}


def assert_episode_contract(export, audit, release):
    identity = dict(release_metadata(release), exporter_sha256=release['exporter_sha256'])
    require(isinstance(export, dict) and all(export.get(key) == value for key, value in identity.items()),
            'Export provenance differs from frozen release')
    require(isinstance(audit, dict) and audit.get('passed') is True and audit.get('replay_verified') is True
            and audit.get('physical_execution_verified') is True,
            'Independent audit, physical execution and replay verification required')
    require(all(audit.get(key) == value for key, value in release_metadata(release).items()),
            'Audit provenance differs from frozen release')
    require(type(export.get('actions')) is int and export['actions'] > 0
            and export.get('observations') == export['actions'] + 1,
            'Export actions and observations mismatch')
    require(all(is_sha256(export.get(key)) for key in EPISODE_DIGESTS), 'Missing episode artifact digest')
    shared = ('actions', 'observations', 'scene_seed', 'physical_episode_id', *EPISODE_DIGESTS)
    require(all(audit.get(key) == export[key] for key in shared), 'Audit identity differs from COMPLETE')
    require(bool(isinstance(export.get('physical_episode_id'), str) and export['physical_episode_id'].strip()),
            'Missing physical episode identity')


def audited_textures(path, audit, split, release):
    dr_path = path / 'raw/episode/domain_randomization.json'
    require(sha(dr_path) == audit.get('domain_randomization_sha256'), 'DR textures lack audited readback')
    dr = json.loads(dr_path.read_bytes())
    replay = json.loads((path / 'replay/manifest.json').read_bytes())
    closure = {row['sha256'] for row in replay['dependencies']}
    pool = set(release['texture_sha256_by_split'][split])
    used = set()
    for label in ('table', 'background'):
        actual = dr['changes'][label + '_texture']
        require(actual == dr['plan']['textures'][label], 'Applied texture differs from DR plan: ' + label)
        if actual is not None:
            digest = actual['sha256']
            require(digest in pool and digest in closure, 'Applied texture outside split pool/replay closure: ' + label)
            used.add(digest)
    return sorted(used)


def validate_acceptance(receipt, release):
    require(isinstance(receipt, dict) and receipt.get('schema') == 'ras-dense-release-acceptance/1'
            and receipt.get('accepted') is True
            and receipt.get('release_manifest_sha256') == release['source_manifest_sha256'],
            'Accepted sample receipt for this frozen release required')
    sample = receipt.get('sample')
    require(isinstance(sample, dict) and sample.get('excluded_from_500') is True,
            'One independent sample with explicit exclusion required')
    export, audit = sample.get('export'), sample.get('audit')
    assert_episode_contract(export, audit, release)
    require(isinstance(sample.get('dataset_host'), str) and bool(sample['dataset_host'].strip())
            and all(isinstance(sample.get(key), str) and Path(sample[key]).is_absolute()
                    for key in ('dataset_path', 'attempt_path')),
            'Sample requires its actual storage host and absolute paths')
    require(export.get('id') == export.get('slot') == Path(sample['dataset_path']).name
            and not production_slot(export['id']) and sample['attempt_path'] == export.get('original_archive')
            and export.get('split') in ('train', 'evaluation') and type(export.get('scene_seed')) is int
            and not SEED_BASE + 1001 <= export['scene_seed'] <= SEED_BASE + 500999,
            'Sample path, source, slot or seed conflicts with production identity')
    require(sample.get('audit_receipt_sha256') == json_sha(audit)
            and all(is_sha256(sample.get(key)) for key in ('raw_inventory_sha256', 'complete_sha256')),
            'Sample audit or artifact receipt digest is invalid')
    require(export.get('artifact_sha256', {}).get('raw/inventory.json') == sample['raw_inventory_sha256'],
            'Sample inventory differs from independently audited COMPLETE')
    return {key: export[key] for key in SAMPLE_IDENTITY}


def accept_sample(root, dataset_path, dataset_host):
    root = Path(root).resolve()
    release = load_release(root)
    code = root / 'code'
    sys.path.insert(0, str(code))
    import export_and_audit_111data as exporter
    require(Path(exporter.__file__).resolve() == code / 'export_and_audit_111data.py', 'Unexpected sample auditor import')
    path = Path(dataset_path).resolve(strict=True)
    audit = exporter.audit_episode(path, expected_release=release_metadata(release))
    complete_path = path / 'COMPLETE.json'
    export = json.loads(complete_path.read_bytes())
    textures = audited_textures(path, audit, export['split'], release)
    sample = dict(audit=audit, export=export, excluded_from_500=True,
                  dataset_host=dataset_host, dataset_path=str(path),
                  attempt_path=export['original_archive'], audit_receipt_sha256=json_sha(audit),
                  raw_inventory_sha256=sha(path / 'raw/inventory.json'), complete_sha256=sha(complete_path),
                  used_texture_sha256=textures)
    receipt = dict(schema='ras-dense-release-acceptance/1', accepted=True,
                   release_manifest_sha256=release['source_manifest_sha256'], sample=sample)
    validate_acceptance(receipt, release)
    return receipt
