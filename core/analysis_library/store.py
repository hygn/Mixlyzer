"""{libpath}/{uid}.npz: each track's stored analysis (`FeatureNPZStore`), the file format alone. Used by the jobs
(core.analysis_library.jobs, core.library.jobs) on the library's owner's thread, nowhere else."""
from __future__ import annotations
import os
import zipfile
from typing import Any, Dict, Optional
import numpy as np

from system.ids import canonical_uuid4 as _canonical_uuid4
from system.atomic_io import atomic_output_path

MAX_STORED_BYTES = 512 * 1024 * 1024     # a track's stored arrays at most, unpacked (one holds a few megabytes)


def _checked(path: str, read=None) -> str:
    """``path`` once its arrays' sizes are known to be what the file holds (ValueError otherwise): NumPy makes each
    array at the size its header says before it reads it, and a compressed member unpacks to any size, so a file
    from elsewhere (a restored backup) is measured before it is loaded. ``read``: whether an array (its name) is
    read (None: all of them); only those are measured, the others never unpacked (the members' total is the
    directory's, unpacked by none)."""
    total = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            total += info.file_size
            if total > MAX_STORED_BYTES:
                raise ValueError(f"stored analysis over {MAX_STORED_BYTES} bytes: {os.path.basename(path)}")
            if not info.filename.endswith(".npy") or (read is not None and not read(info.filename[:-4])):
                continue
            with zf.open(info) as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, _order, dtype = np.lib.format.read_array_header_1_0(member)
                elif version == (2, 0):
                    shape, _order, dtype = np.lib.format.read_array_header_2_0(member)
                else:
                    raise ValueError(f"stored array of format {version}: {info.filename}")
            count = 1
            for n in shape:
                count *= int(n)
            if dtype.hasobject:
                continue                      # never read: NumPy refuses it when it is asked for (allow_pickle off)
            if count * dtype.itemsize > info.file_size:
                raise ValueError(f"stored array larger than its data: {info.filename}")
    return path


def _ensure_dir(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    return d


def _validated_uid(uid: str) -> str:
    return _canonical_uuid4(uid)

def _sanitize_key(k: str) -> str:
    """
    Normalize to an np.savez-safe key.
    (allow alnum/underscore/dot; replace others with '_')
    """
    out = []
    for ch in str(k):
        if ch.isalnum() or ch in ("_", "."):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out)
    return s if s else "k"

def _flatten_dict(d: Dict[str, Any], parent: str = "", sep: str = ".") -> Dict[str, Any]:
    """
    Flatten nested dict → single-level dict with 'a.b.c' keys.
    Lists/tuples/ndarrays/scalars stay as values.
    """
    flat: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{parent}{sep}{k}" if parent else f"{k}"
        items = _flatten_dict(v, key, sep=sep) if isinstance(v, dict) else {key: v}
        for name, value in items.items():
            if name in flat:
                raise ValueError(f"two feature keys flattened as one: {name!r}")   # one value would be lost
            flat[name] = value
    return flat

def _as_np_compatible(value: Any) -> Optional[np.ndarray]:
    """
    Convert to an np.savez-friendly type.
    - np.ndarray → passthrough
    - scalars (numeric/bool) → 0-d array
    - list/tuple (numeric/bool/ndarray-friendly) → np.asarray
    - otherwise None (skip storing)
    """
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (int, float, bool, np.number)):
        return np.asarray(value)
    if isinstance(value, (list, tuple)):
        # Quick check whether elements form a numeric/bool/ndarray-compatible array
        try:
            arr = np.asarray(value)
            # Skip object dtype
            if arr.dtype == object:
                return None
            return arr
        except Exception:
            return None
    # Do not store strings/binary/other objects as features (put in JSON)
    return None

# ==============================
# Feature (NPZ) Store
# ==============================

class FeatureNPZStore:
    """
    UID-based feature NPZ store/loader.
    - Path pattern: {base_dir}/{uid}.npz
    - Stores only NumPy-compatible values (numeric scalars/arrays/lists/tuples)
    - Flattens nested dicts into 'a.b.c' keys
    """
    def __init__(self, base_dir: str, compressed: bool = True, sep: str = "."):
        self.base_dir = _ensure_dir(base_dir)
        self.compressed = compressed
        self.sep = sep

    def path(self, uid: str) -> str:
        return os.path.join(self.base_dir, f"{_validated_uid(uid)}.npz")

    def save(self, uid: str, features: Dict[str, Any]) -> str:
        """
        Save features(dict) to NPZ, filtering to storable values.
        Returns storage path.
        """
        if not isinstance(features, dict):
            raise TypeError("features must be a dict")
        safe_uid = _validated_uid(uid)

        # 1) Flatten & sanitize keys
        flat = _flatten_dict(features, sep=self.sep)
        kv: Dict[str, np.ndarray] = {}
        skipped: Dict[str, Any] = {}

        for k, v in flat.items():
            k2 = _sanitize_key(k)
            if k2 in kv or k2 in skipped:
                raise ValueError(f"two feature keys stored as one: {k2!r}")   # one value would be lost
            arr = _as_np_compatible(v)
            if arr is None:
                skipped[k2] = v  # keep for potential logging
                continue
            kv[k2] = arr

        if not kv:
            raise ValueError(
                "No storable feature values "
                "(only numeric/bool arrays/lists/scalars are supported)."
            )

        # 2) Serialize directly to a sibling temporary file, then replace.
        final = self.path(safe_uid)
        with atomic_output_path(final) as temporary:
            if self.compressed:
                np.savez_compressed(temporary, **kv)
            else:
                np.savez(temporary, **kv)
        return final

    def load(self, uid: str) -> Dict[str, np.ndarray]:
        """
        Load NPZ → dict (returns flattened keys as-is).
        """
        p = self.path(uid)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        with np.load(_checked(p), allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files}

    def load_keys(self, uid: str, keys: tuple, prefixes: tuple = ()) -> Optional[Dict[str, np.ndarray]]:
        """Only the stored arrays named in ``keys`` or starting with one of ``prefixes`` (the others are not
        decompressed); None when the track has no stored features."""
        p = self.path(uid)
        if not os.path.exists(p):
            return None
        wanted = lambda k: k in keys or k.startswith(prefixes)
        with np.load(_checked(p, wanted), allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files if wanted(k)}

    def exists(self, uid: str) -> bool:
        try:
            return os.path.exists(self.path(uid))
        except ValueError:
            return False

    def delete(self, uid: str) -> None:
        try:
            os.remove(self.path(uid))
        except (FileNotFoundError, ValueError):
            pass

    def uids(self) -> set[str]:
        """The tracks with a stored analysis here: the files named as one ({uid}.npz, the uid in its one spelling)."""
        out = set()
        with os.scandir(self.base_dir) as entries:
            for entry in entries:
                name = entry.name
                if not (name.endswith(".npz") and entry.is_file()):
                    continue
                try:
                    if _validated_uid(name[:-4]) == name[:-4]:
                        out.add(name[:-4])
                except ValueError:
                    pass
        return out

    def set_aside(self, uid: str, folder: str) -> str:
        """The track's stored analysis moved into ``folder`` beside the others (kept, never read again by the app);
        where it went."""
        os.makedirs(os.path.join(self.base_dir, folder), exist_ok=True)
        target = os.path.join(self.base_dir, folder, os.path.basename(self.path(uid)))
        os.replace(self.path(uid), target)
        return target
