"""Every operation on the analysis library ({libpath}/{uid}.npz: each track's stored analysis), by name. As the
library's jobs (core.library.jobs), a job is ``job(lib, *args)`` run on the library's owner's thread
(core.library.service: one owner for every file of the library), and the app asks the owner for it:

    library.read(analysis_jobs.analysis, uid, done=show)        # a track's stored analysis (StoredAnalysis)

Below it, core.analysis_library.store is how the files are kept, which nothing outside the library touches, and
core.analysis_library.stored what their arrays hold. The jobs that write library.db and these files together are
the library's (core.library.jobs: store_analysis, save_edits, remove_tracks): this package imports nothing of
core.library (tests/test_library_boundary.py).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from core.analysis_library.stored import ANNOTATION_BLOCKS, ANNOTATION_KEYS, FINGERPRINT_KEYS, INDEX_BLOCKS, \
    INDEX_KEYS, LOUDNESS, Annotation, StoredAnalysis, annotation_of, index_marks, stored_loudness


def analysis(lib, uid: str) -> Optional[StoredAnalysis]:
    """A track's stored analysis, None when there is none to read."""
    try:
        return StoredAnalysis.from_arrays(lib.features.load(uid)) if uid else None
    except (OSError, ValueError):
        return None


def fingerprint_source(lib, uid: str) -> StoredAnalysis:
    """What the Variants' fingerprint reads of a track's stored analysis: its beats, length and overview (the rest
    is not decompressed). Raises what the read raised; FileNotFoundError when the track has none stored."""
    arrays = lib.features.load_keys(uid, FINGERPRINT_KEYS)
    if arrays is None:
        raise FileNotFoundError(lib.features.path(uid))
    return StoredAnalysis.from_arrays(arrays)


def analysis_parts(lib, uid: str, keys: tuple, blocks: tuple = ()) -> Optional[StoredAnalysis]:
    """A track's stored analysis of only the arrays ``keys`` names and the blocks ``blocks`` (prefixes; the rest is
    not decompressed, empty in it): what a batch over many tracks reads of each (stored.SERATO_KEYS, PHRASE_KEYS).
    None when there is none to read."""
    try:
        arrays = lib.features.load_keys(uid, keys, blocks) if uid else None
        return StoredAnalysis.from_arrays(arrays) if arrays is not None else None
    except (OSError, ValueError):
        return None


def stored_marks(lib, uid: str):
    """The marks library.db's rows of a track are made from (stored.index_marks: the tempo and key rows, the
    phrases; the rest is not decompressed). None when the track has none stored; raises what the read raised."""
    arrays = lib.features.load_keys(uid, INDEX_KEYS, INDEX_BLOCKS)
    return index_marks(arrays) if arrays is not None else None


def loudness_of(lib, uids: list[str]) -> dict[str, float]:
    """uid -> the loudness each track's stored analysis holds (stored.stored_loudness: LUFS, -inf silent); a track
    with none stored, or none read, left out. Only the loudness is decompressed."""
    out = {}
    for uid in uids:
        try:
            arrays = lib.features.load_keys(uid, (LOUDNESS,))
        except (OSError, ValueError) as exc:
            print(f"[Library] loudness not read: {exc}")
            continue
        value = stored_loudness(arrays) if arrays is not None else None
        if value is not None:
            out[uid] = value
    return out


def features_stamp(lib, uid: str) -> Optional[tuple[int, int]]:
    """When and how large a track's stored analysis was written (the Rekordbox XML's change check)."""
    path = lib.features.path(uid)
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    return st.st_mtime_ns, st.st_size


# ---- the training (training/, the developers' CLI: the models trained on the library's edits) ----

# tracks read a job (training_annotations): 3 - 14 ms a track measured, so another client's jobs (a running app's
# GUI) wait at most about a second between two
TRAINING_BATCH = 50


def training_tracks(lib) -> list[dict]:
    """The library's tracks as the optimizers read them, in uid order: uid, title, artist, audio_path, added_ts (when
    it was added, epoch seconds); their stored annotations are read in batches after (training_annotations). Handed to
    the run (training.library_tracks), which reads the audio from its path and never opens the library's files."""
    return [{"uid": row.uid, "title": row.title or "", "artist": row.artist or "",
             "audio_path": Path(row.path) if row.path else Path(), "added_ts": int(row.added_ts or 0)}
            for row in lib.db.list_all(order_by="uid ASC") if row.uid]


def training_annotations(lib, uids: list[str]) -> list[tuple[Optional[Annotation], str]]:
    """Each track's annotation (core.analysis_library.stored.annotation_of: only what the optimizers read is
    decompressed; None when it has no stored analysis) and why it could not be read ("" when it was)."""
    out = []
    for uid in uids:
        try:
            arrays = lib.features.load_keys(uid, ANNOTATION_KEYS, ANNOTATION_BLOCKS)
            out.append((annotation_of(arrays) if arrays is not None else None, ""))
        except (OSError, ValueError) as exc:
            out.append((None, str(exc)))
    return out
