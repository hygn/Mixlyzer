"""Library version 0.7.0's files (the development toward v0.2.0, from commit d000767), as a step writes them:

- VERSION: ``0.7.0``;
- library.db: ``tracks`` keyed by its uid (TRACKS_SQL); the other tables are made by the app when it opens the
  library (its schema only grows within a version);
- {uid}.npz (np.savez_compressed, flattened keys ``block.field``), stored-analysis schema (0, 3) (``schema_stable`` /
  ``schema_dev``):
    duration_sec, sr, beats_time_sec, tempo_global
    tempo_segments          rows [start, end, bpm, inizio, ts (beats per bar), bpm_end (= bpm: steady)]
    key_segments            rows [pitch (C = 0), minor, start, end]
    phrase_segments_np.*    start, end (float32), label
    cue_points_np.*         cue_id, cue_time_sec, cue_label, cue_comment, cue_color_idx
    jump_cues_np.*          the JumpCUE graph: the cues (cue_id, cue_label, cue_comment, cue_start, cue_end,
                            cue_point; numbered by point) and their groups (graph_cue_id -> graph_idx; graph_id,
                            graph_color_idx: one of COLOR_PRESETS)
  and, where measured, the overview (wave_minmax_np, wave_minmax_ref, wave_bands_np, wave_bands_ref) and the
  loudness (loudness_lufs, sample_peak): made from the audio by migration.finish, not by a step.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np

VERSION_FILENAME = "VERSION"
DB_FILENAME = "library.db"
SCHEMA = (0, 3)
COLOR_PRESETS = 6           # the JumpCUE groups' colour presets
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

TRACKS_SQL = """
CREATE TABLE tracks (
    uid         TEXT PRIMARY KEY,
    path        TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL DEFAULT '',
    artist      TEXT DEFAULT '',
    album       TEXT DEFAULT '',
    bpm         REAL,
    key         INTEGER,
    duration    REAL,
    total_samples INTEGER,
    rating      INTEGER DEFAULT 0,
    added_ts    INTEGER NOT NULL,
    comment     TEXT DEFAULT '',
    file_mtime  REAL DEFAULT 0,
    file_size   INTEGER DEFAULT 0,
    album_artist TEXT,
    track_no    INTEGER,
    track_total INTEGER,
    disc_no     INTEGER,
    disc_total  INTEGER,
    date        TEXT,
    genre       TEXT,
    composer    TEXT,
    grouping    TEXT,
    label       TEXT,
    remixer     TEXT,
    description TEXT,
    isrc        TEXT
);
"""
TRACK_COLUMNS = ("uid", "path", "title", "artist", "album", "bpm", "key", "duration", "total_samples", "rating",
                 "added_ts", "comment", "file_mtime", "file_size", "album_artist", "track_no", "track_total",
                 "disc_no", "disc_total", "date", "genre", "composer", "grouping", "label", "remixer", "description",
                 "isrc")


@dataclass(frozen=True)
class Cue:
    label: str           # its slot, A - Z
    comment: str
    start: float
    end: float
    point: float


@dataclass(frozen=True)
class Group:
    cues: tuple[Cue, ...]
    color_idx: int


def tempo_rows(rows: np.ndarray, meter: int) -> np.ndarray:
    """Steady rows [start, end, bpm, inizio] with the track's ``meter`` as this version's six columns."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    out = np.empty((len(rows), 6))
    out[:, :4] = rows
    out[:, 4] = float(meter)
    out[:, 5] = rows[:, 2]
    return out


def main_tempo(rows: np.ndarray) -> float:
    """The track's tempo: the one (within 1 %) covering the most time (a ramp at its mean)."""
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[0] == 0:
        return 0.0
    tempo = 0.5 * (rows[:, 2] + rows[:, 5])
    weight = np.maximum(rows[:, 1] - rows[:, 0], 0.0)
    groups: list[tuple[list, list]] = []
    for i in np.argsort(tempo):
        if groups and abs(tempo[i] / groups[-1][0][-1] - 1.0) <= 0.01:
            groups[-1][0].append(tempo[i])
            groups[-1][1].append(weight[i])
        else:
            groups.append(([tempo[i]], [weight[i]]))
    t, w = max(groups, key=lambda g: sum(g[1]))
    return float(np.average(t, weights=np.asarray(w) + 1e-9))


def _text(values: list[str]) -> np.ndarray:
    return np.asarray(values, dtype=f"U{max([1, *(len(v) for v in values)])}")


def jump_block(groups: list[Group]) -> dict[str, np.ndarray]:
    """The JumpCUE graph's arrays (``jump_cues_np.`` keys' fields): the groups by their first cue's point, the cues
    by point. ValueError when a letter is not one of A - Z or two are alike."""
    groups = sorted((g for g in groups if g.cues), key=lambda g: min(c.point for c in g.cues))
    cues = sorted(((c, gi) for gi, g in enumerate(groups) for c in g.cues), key=lambda item: item[0].point)
    labels = [c.label for c, _gi in cues]
    if any(label not in LETTERS or len(label) != 1 for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"JumpCUE letters: {labels}")
    return {
        "cue_id": np.arange(len(cues), dtype=np.int32),
        "cue_label": _text(labels),
        "cue_comment": _text([c.comment or c.label for c, _gi in cues]),
        "cue_start": np.asarray([c.start for c, _gi in cues], dtype=np.float32),
        "cue_end": np.asarray([c.end for c, _gi in cues], dtype=np.float32),
        "cue_point": np.asarray([c.point for c, _gi in cues], dtype=np.float32),
        "graph_cue_id": np.arange(len(cues), dtype=np.int32),
        "graph_idx": np.asarray([gi for _c, gi in cues], dtype=np.int32),
        "graph_id": np.arange(len(groups), dtype=np.int32),
        "graph_color_idx": np.asarray([int(g.color_idx) for g in groups], dtype=np.int32),
    }


def _block(name: str, fields: dict) -> dict:
    return {f"{name}.{field}": value for field, value in fields.items()}


def analysis_arrays(*, duration: float, sample_rate: int, beats: np.ndarray, tempo: np.ndarray,
                    key_rows: np.ndarray, jump_groups: list[Group]) -> dict[str, np.ndarray]:
    """A stored analysis of this version (no phrases, no CUE points: none were made)."""
    return {
        "schema_stable": np.int32(SCHEMA[0]),
        "schema_dev": np.int32(SCHEMA[1]),
        "duration_sec": np.float64(duration),
        "sr": np.int64(sample_rate),
        "beats_time_sec": np.asarray(beats, dtype=np.float64).reshape(-1),
        "tempo_segments": np.asarray(tempo, dtype=np.float64).reshape(-1, 6),
        "tempo_global": np.float64(main_tempo(tempo)),
        "key_segments": np.asarray(key_rows, dtype=np.float64).reshape(-1, 4),
        **_block("phrase_segments_np", {"start": np.asarray([], np.float32), "end": np.asarray([], np.float32),
                                        "label": _text([])}),
        **_block("cue_points_np", {"cue_id": np.asarray([], np.int32), "cue_time_sec": np.asarray([], np.float32),
                                   "cue_label": _text([]), "cue_comment": _text([]),
                                   "cue_color_idx": np.asarray([], np.int32)}),
        **_block("jump_cues_np", jump_block(jump_groups)),
    }


def analysis_file(folder: str, uid: str) -> str:
    return os.path.join(folder, f"{uid}.npz")


def is_written(path: str) -> bool:
    """Whether the {uid}.npz at ``path`` is this version's (it carries its schema)."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            return ("schema_stable" in npz.files and "schema_dev" in npz.files
                    and (int(npz["schema_stable"]), int(npz["schema_dev"])) == SCHEMA)
    except (OSError, ValueError, EOFError):
        return False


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
