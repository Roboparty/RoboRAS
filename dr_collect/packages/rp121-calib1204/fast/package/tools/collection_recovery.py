"""Recover audited exports without publishing multiple attempts for one slot.

The caller owns the node's collection lock. Export into export_staging_path(),
then call promote_audited(). Both successful entry points return the driver's
job/destination/export/audit result; recovery returns None for incomplete work
or a canonical export belonging to another attempt. Evidence is never deleted.
"""
import hashlib
import json
import os
from pathlib import Path

from release_contract import IDENTITY, assert_episode_contract, audited_textures, release_metadata


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(job, cfg):
    root = Path(cfg['root'])
    _require(root.is_absolute(), 'Collection root must be absolute')
    slot = job['slot']
    _require(isinstance(slot, str) and len(slot) == 4 and slot[0] == 'H'
             and slot[1:].isdigit() and 1 <= int(slot[1:]) <= 500,
             'Invalid collection slot')
    attempt = job['attempt']
    _require(type(attempt) is int and 1 <= attempt <= 999, 'Invalid collection attempt')
    _require(job['split'] in ('train', 'evaluation'), 'Invalid collection split')
    _require(type(job['seed']) is int and job['seed'] > 0, 'Invalid collection seed')
    _require(isinstance(job['skus'], list) and len(job['skus']) in (2, 3)
             and all(type(sku) is int for sku in job['skus']), 'Invalid collection SKUs')
    directory = root / 'attempts' / slot / f'attempt-{attempt:03d}'
    _require(Path(job['directory']) == directory, 'Attempt directory differs from job identity')
    return root, slot, attempt


def export_staging_path(job, cfg):
    """Keep the exporter ID/relative fields valid while staging outside dataset."""
    root, slot, attempt = _identity(job, cfg)
    return root / 'exports' / slot / f'attempt-{attempt:03d}' / job['split'] / slot


def canonical_destination(job, cfg):
    """There is exactly one published directory for each collection slot."""
    root, slot, _ = _identity(job, cfg)
    return root / 'dataset/RoboRAS/bottle_in_basket' / job['split'] / slot


def _safe_path(path, cfg):
    root = Path(cfg['root'])
    _require(not root.is_symlink(), 'Collection root symlink forbidden')
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        _require(not current.is_symlink(), 'Export path symlink forbidden: ' + str(current))


def _read(path):
    _require(path.is_file() and not path.is_symlink(), 'Missing/unsafe export receipt: ' + str(path))
    result = json.loads(path.read_text())
    _require(isinstance(result, dict), 'Export receipt must be an object: ' + str(path))
    return result


def _stamp(path):
    stamp = _read(path / 'raw/collection_stamp.json')
    _require(stamp.get('schema') == 'ras500-dense-attempt/1', 'Missing dense collection stamp schema')
    _require(type(stamp.get('attempt')) is int and 1 <= stamp['attempt'] <= 999,
             'Invalid collection stamp attempt')
    return stamp


def _audited_result(path, job, cfg, audit_fn):
    """Bind actual exported identities before invoking the full physical auditor."""
    _safe_path(path, cfg)
    _safe_path(path / 'raw', cfg)
    complete = _read(path / 'COMPLETE.json')
    for case in (_read(path / 'case.json'), _read(path / 'raw/case.json')):
        _require(all(case.get(key) == job[key] for key in ('slot', 'seed', 'split', 'skus')),
                 'Export case identity differs from reserved job')
    _require(all(complete.get(key) == expected for key, expected in {
        'slot': job['slot'], 'scene_seed': job['seed'], 'split': job['split'],
        'skus': job['skus'], 'id': job['slot'],
        'relative': f"{job['split']}/{job['slot']}",
    }.items()), 'Completed export identity differs from reserved job')

    stamp_path = path / 'raw/collection_stamp.json'
    stamp = _stamp(path)
    release = cfg['_release']
    _require(all(stamp.get(key) == expected for key, expected in {
        'slot': job['slot'], 'attempt': job['attempt'], 'seed': job['seed'],
        'acceptance_sha256': release['acceptance_sha256'], 'grasp_depth_m': 0.,
        'placement_tcp_offset_m': 0., 'common_command_limits': [3., 15., 500.],
        **release_metadata(release),
        **{key: IDENTITY[key] for key in ('collection_identity', 'physics_hz', 'command_period_s',
                                         'a_internal_period_s', 'rt_subframes')},
    }.items()), 'Collection stamp differs from job/accepted dense release')

    source = str(Path(job['directory']) / 'case')
    inventory = _read(path / 'raw/inventory.json')
    _require(inventory.get('source_attempt') == source and complete.get('original_archive') == source,
             'Completed export source differs from reserved attempt')
    files = inventory.get('files')
    _require(isinstance(files, list), 'Missing export raw inventory')
    records = [item for item in files if isinstance(item, dict)
               and item.get('path') == 'raw/collection_stamp.json']
    stamp_bytes = stamp_path.read_bytes()
    _require(len(records) == 1 and records[0].get('bytes') == len(stamp_bytes)
             and records[0].get('sha256') == hashlib.sha256(stamp_bytes).hexdigest(),
             'Collection stamp is not bound to audited raw inventory')

    actions = complete.get('actions')
    _require(type(actions) is int and actions > 0
             and complete.get('observations') == actions + 1, 'Invalid completed export action count')
    digest = complete.get('episode_sha256')
    _require(isinstance(digest, str) and len(digest) == 64
             and all(c in '0123456789abcdef' for c in digest), 'Invalid completed episode digest')
    if audit_fn is None:
        from export_and_audit_111data import audit_episode
        audit_fn = audit_episode
    audit = audit_fn(path, expected_release=release_metadata(release))
    assert_episode_contract(complete, audit, release)
    _require(all(complete[key] != expected for key, expected in release['sample_identity'].items()),
             'Acceptance sample reused as production evidence')
    textures = audited_textures(path, audit, job['split'], release)
    return dict(job, destination=str(path), export=complete, audit=audit, used_texture_sha256=textures)


def _canonical_result(job, cfg, audit_fn):
    path = canonical_destination(job, cfg)
    _safe_path(path, cfg)
    if not path.exists():
        return False, None
    _require(path.is_dir() and (path / 'COMPLETE.json').is_file(),
             'Existing canonical export is incomplete; retaining evidence')
    _safe_path(path / 'raw', cfg)
    stamp = _stamp(path)
    _require(stamp.get('slot') == job['slot'], 'Canonical stamp belongs to another slot')
    if stamp['attempt'] != job['attempt']:
        return True, None
    return True, _audited_result(path, job, cfg, audit_fn)


def promote_audited(job, cfg, audit_fn=None):
    """Audit staging and atomically publish; never replace another attempt.

    A canonical export of this same attempt is re-audited and returned, making
    a retry after rename safe. Another attempt's canonical export raises.
    """
    exists, result = _canonical_result(job, cfg, audit_fn)
    if exists:
        if result is None:
            raise FileExistsError('Canonical slot already belongs to another attempt: '
                                  + str(canonical_destination(job, cfg)))
        return result
    staged = export_staging_path(job, cfg)
    result = _audited_result(staged, job, cfg, audit_fn)
    canonical = canonical_destination(job, cfg)
    canonical.parent.mkdir(parents=True, exist_ok=True)
    # The caller holds the node lock; no other collector may publish this slot.
    # A successfully promoted directory is nonempty, so rename cannot overwrite
    # another completed attempt even if a competing caller ignores that lock.
    if canonical.exists() or canonical.is_symlink():
        raise FileExistsError('Canonical export appeared during audit: ' + str(canonical))
    os.rename(staged, canonical)
    result['destination'] = str(canonical)
    return result


def recover_completed_export(job, cfg, audit_fn=None):
    """Reclaim a completed staging/canonical export before scheduling a retry.

    Missing or incomplete staging is left untouched and returns None. Failed
    identity/full-audit checks raise and preserve all evidence outside dataset.
    A canonical export of another attempt returns None for this historical job.
    """
    exists, result = _canonical_result(job, cfg, audit_fn)
    if exists:
        return result
    staged = export_staging_path(job, cfg)
    _safe_path(staged, cfg)
    if not staged.exists() or not (staged / 'COMPLETE.json').exists():
        return None
    return promote_audited(job, cfg, audit_fn)
