"""Small UTF-8 contracts; no transport or device access."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np
import yaml


def read(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    return yaml.safe_load(text) if path.suffix in {".yaml", ".yml"} else json.loads(text)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def write(path, value, *, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reject NaN rather than turning absent evidence into a numeric result.
    text = json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False, default=_json_default)
    # A full disk must never truncate the last readable checkpoint.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         prefix="." + path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
