"""Installed code and separately downloaded, checksum-pinned assets."""
import os
from pathlib import Path


def repository():
    """Python import root, including wheel installations (not an asset root)."""
    return Path(__file__).resolve().parent.parent


def asset(name):
    """Resolve a manifest-relative asset under RAS_ASSETS without downloading."""
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Asset name must be a safe relative path')
    return Path(os.environ.get('RAS_ASSETS', Path.home() / '.cache/ras/assets')).expanduser() / relative


def bundled(name):
    """Resolve small, wheel-distributed default inputs."""
    return Path(__file__).resolve().parent / 'data' / name
