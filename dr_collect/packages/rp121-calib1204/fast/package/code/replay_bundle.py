"""Localize the authored USD scene and verify the portable dependency closure."""

import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid


SCHEMA = 'ras-episode-replay/v1'
SCENE = 'scene.usda'
MANIFEST = 'manifest.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def closure(scene):
    from pxr import Sdf, UsdUtils

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    if unresolved:
        raise ValueError(f'Unresolved replay dependencies for {scene}: {sorted(map(str, unresolved))}')
    files = {Path(str(layer.realPath)).resolve() for layer in layers}
    files.update(Path(str(asset)).resolve() for asset in assets)
    if scene.resolve() not in files:
        raise ValueError(f'Replay scene missing from USD closure: {scene}')
    return files - {scene.resolve()}


def stage_prims(scene):
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene), load=Usd.Stage.LoadAll)
    if not stage:
        raise ValueError(f'Cannot open replay stage: {scene}')
    if stage.GetCompositionErrors():
        raise ValueError(f'USD composition errors for {scene}: {stage.GetCompositionErrors()}')
    prims = [(str(prim.GetPath()), prim.GetTypeName()) for prim in stage.TraverseAll()]
    if not prims:
        raise ValueError(f'Empty USD replay stage: {scene}')
    return prims


def share_dependency(path, pool, digest):
    """Store identical localized files once on filesystems with hardlink support."""
    pool.mkdir(parents=True, exist_ok=True)
    cached = pool / digest
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.link')
    try:
        try:
            os.link(path, cached)
        except FileExistsError:
            if not cached.is_file() or cached.is_symlink() or sha(cached) != digest:
                raise ValueError(f'Invalid replay asset in shared pool: {cached}')
            os.link(cached, temp)
            os.replace(temp, path)
        path.chmod(0o444)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
            raise
    finally:
        temp.unlink(missing_ok=True)


def local_files(root, scene):
    files = {}
    for dependency in closure(scene):
        if not dependency.is_relative_to(root) or not dependency.is_file():
            raise ValueError(f'Replay dependency outside portable file closure: {dependency}')
        files[dependency.relative_to(root).as_posix()] = dependency
    return files


def replay_proof(root, manifest):
    return {
        'replay_verified': True,
        'raw_scene_sha256': manifest['raw_scene_sha256'],
        'replay_scene_sha256': manifest['scene_sha256'],
        'replay_manifest_sha256': sha(root / MANIFEST),
        'replay_dependencies': len(manifest['dependencies']),
        'replay_dependency_bytes': sum(row['bytes'] for row in manifest['dependencies']),
        'replay_prims': manifest['stage_prims'],
    }


def create_replay(source_scene, root, release_metadata, pool=None):
    from pxr import Ar, Sdf, UsdUtils

    source_scene, root = Path(source_scene).resolve(), Path(root).resolve()
    source_sha = sha(source_scene)
    source_dependencies = closure(source_scene)
    source_prims = stage_prims(source_scene)
    root.mkdir(parents=True)
    common = Path(os.path.commonpath([source_scene.parent, *source_dependencies]))
    mirrored = {source: root / 'source' / source.relative_to(common) for source in source_dependencies}
    for source, target in mirrored.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    # Preserve stage metadata and prim opinions while moving only the root layer's asset paths.
    # The directory tree under source/ preserves the relative paths between all copied assets.
    scene = root / SCENE
    original = Sdf.Layer.FindOrOpen(str(source_scene))
    local = Sdf.Layer.CreateNew(str(scene))
    local.TransferContent(original)
    resolver = Ar.GetResolver()

    def relocate(authored):
        if not authored:
            return authored
        resolved = str(resolver.Resolve(original.ComputeAbsolutePath(authored)))
        asset = Path(resolved).resolve()
        if asset not in mirrored:
            raise ValueError(f'Authored root asset missing from replay closure: {authored}')
        return './' + mirrored[asset].relative_to(root).as_posix()

    UsdUtils.ModifyAssetPaths(local, relocate)
    if not local.Save():
        raise ValueError(f'Cannot save replay USD scene: {scene}')
    if stage_prims(scene) != source_prims:
        raise ValueError('Localized replay scene composition differs from authored source')
    files = local_files(root, scene)
    if set(files.values()) != set(mirrored.values()):
        raise ValueError('Localized replay scene dependency count differs from authored source')
    rows = []
    for name, path in sorted(files.items()):
        digest = sha(path)
        rows.append({'path': name, 'bytes': path.stat().st_size, 'sha256': digest})
        if pool is not None:
            share_dependency(path, Path(pool), digest)
    manifest = {
        'schema': SCHEMA,
        'release_id': release_metadata['release_id'],
        'source_manifest_sha256': release_metadata['source_manifest_sha256'],
        'entrypoint': SCENE,
        'raw_scene_sha256': source_sha,
        'scene_sha256': sha(scene),
        'stage_prims': len(source_prims),
        'dependencies': rows,
    }
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return replay_proof(root, manifest)


def audit_replay(root, raw_scene_sha, release_metadata):
    root = Path(root).resolve()
    manifest = json.loads((root / MANIFEST).read_text(encoding='utf-8'))
    if (manifest.get('schema') != SCHEMA or manifest.get('entrypoint') != SCENE
            or manifest.get('raw_scene_sha256') != raw_scene_sha
            or any(manifest.get(key) != release_metadata[key] for key in ('release_id', 'source_manifest_sha256'))):
        raise ValueError('Replay provenance mismatch')
    scene = root / SCENE
    if sha(scene) != manifest['scene_sha256']:
        raise ValueError('Replay scene hash mismatch')
    records = {row['path']: row for row in manifest['dependencies']}
    if len(records) != len(manifest['dependencies']):
        raise ValueError('Duplicate replay dependencies in manifest')
    for name, row in records.items():
        path = root / name
        if (not path.resolve().is_relative_to(root) or not path.is_file() or path.is_symlink()
                or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']):
            raise ValueError(f'Replay dependency hash mismatch: {name}')
    if records.keys() != local_files(root, scene).keys():
        raise ValueError('Replay manifest does not match the USD dependency closure')
    if len(stage_prims(scene)) != manifest['stage_prims']:
        raise ValueError('Replay stage prim count mismatch')
    return replay_proof(root, manifest)
