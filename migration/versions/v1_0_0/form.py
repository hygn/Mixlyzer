"""Library version 1.0.0's files (the format v0.2.0 released): 0.7.0's (migration/versions/v0_7_0/form.py), the
stored analyses' schema the release's (1, 0):

- VERSION: ``1.0.0``;
- library.db: as 0.7.0's (``tracks`` keyed by its uid; the other tables made by the app when it opens the library);
- {uid}.npz: 0.7.0's keys and layout, ``schema_stable`` / ``schema_dev`` (1, 0).
"""
from __future__ import annotations

import os
import tempfile
import zipfile

import numpy as np

from migration.versions.v0_7_0 import form as v0_7_0

VERSION_FILENAME = "VERSION"
DB_FILENAME = "library.db"
SCHEMA = (1, 0)
MAX_STORED_BYTES = 512 * 1024 * 1024        # a file's arrays at most, unpacked (a track's are a few MB)


def schema_of(path: str) -> tuple[int, int] | None:
    """The schema the {uid}.npz at ``path`` carries; None when it carries none or does not read."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            if "schema_stable" not in npz.files or "schema_dev" not in npz.files:
                return None
            return int(npz["schema_stable"]), int(npz["schema_dev"])
    except (OSError, ValueError, EOFError):
        return None


def is_written(path: str) -> bool:
    """Whether the {uid}.npz at ``path`` is this version's (it carries its schema)."""
    return schema_of(path) == SCHEMA


def read_arrays(path: str) -> dict[str, np.ndarray]:
    """A 0.7.0 {uid}.npz's arrays, its sizes checked before NumPy makes any; ValueError when it is not 0.7.0's."""
    with zipfile.ZipFile(path) as zf:
        if sum(info.file_size for info in zf.infolist()) > MAX_STORED_BYTES:
            raise ValueError(f"stored analysis over {MAX_STORED_BYTES} bytes")
    with np.load(path, allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    found = (int(arrays.get("schema_stable", -1)), int(arrays.get("schema_dev", -1)))
    if found != v0_7_0.SCHEMA:
        raise ValueError(f"stored analysis schema {found}, not 0.7.0's {v0_7_0.SCHEMA}")
    return arrays


def stamped(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """0.7.0's arrays as this version's: the same, its schema (1, 0)."""
    out = dict(arrays)
    out["schema_stable"], out["schema_dev"] = np.int32(SCHEMA[0]), np.int32(SCHEMA[1])
    return out


def analysis_file(folder: str, uid: str) -> str:
    return os.path.join(folder, f"{uid}.npz")


def write_analysis(path: str, arrays: dict[str, np.ndarray]) -> None:
    """Written whole or not at all (a file beside it, then put in its place)."""
    fd, partial = tempfile.mkstemp(prefix=".migrating-", suffix=".npz", dir=os.path.dirname(path))
    os.close(fd)
    try:
        np.savez_compressed(partial, **arrays)
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
