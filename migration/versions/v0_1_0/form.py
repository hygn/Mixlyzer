"""Library version 0.1.0's files (the tag v0.1.0-beta: core/library_handler.py, core/analysis_lib_handler.py,
analyzer_core/global_analyzer.py), as they are read. v0.1.0 wrote:

- no VERSION file: a folder holding a library.db without one is this version's;
- library.db: one table, ``tracks``, keyed by its path (TRACK_COLUMNS), every track given a uid (uuid4);
- {uid}.npz, one per track (np.savez_compressed, flattened keys):
    beats_time_sec    the beats (s)
    tempo_segments    rows [start, end, bpm, inizio (a downbeat)], steady, float32
    timesignature     the beats per bar, one for the track
    key_segments      rows [pitch (C = 0), minor (0 / 1), start, end]
    duration_sec, sr  the track's length, the analysis's rate
    jump_cues_np.{forward,backward}_{label,start,end,point}   the JumpCUE pairs, a cue each side
  and what no later version reads (the chroma, the waveform images, the hops, the pairs' scores and lags).
"""
from __future__ import annotations

import os
import sqlite3
import zipfile
from dataclasses import dataclass

import numpy as np

DB_FILENAME = "library.db"
TRACK_COLUMNS = ("path", "uid", "title", "artist", "album", "bpm", "key", "duration", "rating", "added_ts", "comment",
                 "file_mtime", "file_size")
MAX_STORED_BYTES = 512 * 1024 * 1024        # a file's arrays at most, unpacked (one held ~30 MB: its images)


def tracks_keyed_by_path(con: sqlite3.Connection) -> bool:
    """Whether ``tracks`` is this version's (keyed by the path)."""
    info = con.execute('PRAGMA table_info("tracks");').fetchall()
    return [row[1] for row in info if row[5]] == ["path"]


@dataclass(frozen=True)
class Cue:
    label: str
    start: float
    end: float
    point: float


@dataclass(frozen=True)
class Analysis:
    """A {uid}.npz as this version stored it."""
    beats: np.ndarray            # (N,) float64
    tempo_rows: np.ndarray       # (R, 4) float64
    meter: int
    key_rows: np.ndarray         # (K, 4) float64
    duration: float
    sample_rate: int
    jump_pairs: tuple[tuple[Cue, Cue], ...]     # (forward, backward)


def _arrays(path: str) -> dict:
    """The file's arrays, its sizes checked before NumPy makes any (ValueError: larger than a track's)."""
    with zipfile.ZipFile(path) as zf:
        if sum(info.file_size for info in zf.infolist()) > MAX_STORED_BYTES:
            raise ValueError(f"stored analysis over {MAX_STORED_BYTES} bytes")
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _pairs(a: dict) -> tuple[tuple[Cue, Cue], ...]:
    sides = {}
    for side in ("forward", "backward"):
        for name in ("label", "start", "end", "point"):
            key = f"jump_cues_np.{side}_{name}"
            if key not in a:
                return ()
            sides[side, name] = np.asarray(a[key]).reshape(-1)
    count = min(len(v) for v in sides.values())

    def cue(side: str, i: int) -> Cue:
        return Cue(str(sides[side, "label"][i]).strip().upper(), float(sides[side, "start"][i]),
                   float(sides[side, "end"][i]), float(sides[side, "point"][i]))
    return tuple((cue("forward", i), cue("backward", i)) for i in range(count))


def read_analysis(path: str) -> Analysis:
    """The {uid}.npz at ``path``; ValueError when it is not this version's (or its numbers are no track's)."""
    a = _arrays(path)
    if "schema_stable" in a or "beats_time_sec" not in a or "duration_sec" not in a:
        raise ValueError("not a v0.1.0 stored analysis")
    tempo = np.asarray(a.get("tempo_segments", np.empty((0, 4))), dtype=np.float64)
    if tempo.size == 0:
        tempo = np.empty((0, 4))
    if tempo.ndim != 2 or tempo.shape[1] < 4:
        raise ValueError(f"v0.1.0 tempo rows: {tempo.shape}")
    keys = np.asarray(a.get("key_segments", np.empty((0, 4))), dtype=np.float64)
    keys = keys.reshape(-1, 4) if keys.size else np.empty((0, 4))
    beats = np.asarray(a["beats_time_sec"], dtype=np.float64).reshape(-1)
    duration = float(np.asarray(a["duration_sec"]).item())
    for name, values in (("beats", beats), ("tempo rows", tempo[:, :4]), ("key rows", keys)):
        if not np.isfinite(values).all():
            raise ValueError(f"v0.1.0 {name}: a value that is no number")
    if not (np.isfinite(duration) and 0.0 < duration <= 24 * 3600.0):
        raise ValueError(f"v0.1.0 length: {duration}")
    meter = int(np.asarray(a.get("timesignature", 4)).item())
    return Analysis(beats=beats, tempo_rows=tempo[:, :4].copy(), meter=meter if meter >= 1 else 4, key_rows=keys,
                    duration=duration, sample_rate=int(np.asarray(a.get("sr", 0)).item()), jump_pairs=_pairs(a))


def analysis_file(folder: str, uid: str) -> str:
    return os.path.join(folder, f"{uid}.npz")
