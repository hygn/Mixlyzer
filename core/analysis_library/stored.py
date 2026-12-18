"""A track's stored analysis as the app holds it: `StoredAnalysis`, read from its {uid}.npz's arrays, and the other
ways those arrays are made or read. With store.py (the file format) the one place that knows the stored keys and
blocks; the rest of the app reads the fields.

    StoredAnalysis.from_arrays(arrays)   the file's arrays as the app reads them
    arrays_of(result)                     an analysis's results (analyzer.pipeline.track.TrackAnalysis) as stored
    TrackEdits / apply_edits(arrays, e)   the editor's save, the blocks it replaces
    Annotation / annotation_of(arrays)    a track's annotation as the training reads it (training/, the developers'
                                          CLI: training.library_tracks)
    Schema / SCHEMA / schema_of / migratable   the format's version every file carries (stable, dev), written by
                                               arrays_of and apply_edits
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

from analyzer.audio.loudness import replaygain_db
from analyzer.audio.wave_overview import WaveOverview
from analyzer.beat.general.tracker import dominant_tempo
from analyzer.music.marks import CuePoint, JumpCueGroup, Phrase
from core.analysis_library.cue_points import build_cue_points_np, extract_cue_points
from core.analysis_library.jump_cues import build_jump_cue_block, build_jump_cues_np, extract_jump_cue_groups, \
    jump_cue_point_groups
from core.analysis_library.phrases import build_phrase_segments_np, extract_phrase_segments, stored_phrase_rows
from core.marks.jump_cues import check_slot_letters
from core.marks.phrases import assigned_phrases

# the stored keys: scalars and arrays, then the blocks (a block's fields stored flattened, ``block.field``)
DURATION, SAMPLE_RATE, TEMPO, BEATS, TEMPO_ROWS = "duration_sec", "sr", "tempo_global", "beats_time_sec", "tempo_segments"
KEYS, KEYS_AUTO = "key_segments", "key_segments_auto"
WAVE = ("wave_minmax_np", "wave_minmax_ref", "wave_bands_np", "wave_bands_ref")
LOUDNESS, PEAK = "loudness_lufs", "sample_peak"     # ReplayGain's (analyzer.audio.loudness); NaN loudness: silent
PHRASES, CUE_POINTS, JUMP_CUES, JUMP_CUES_AUTO = "phrase_segments_np", "cue_points_np", "jump_cues_np", "jump_cues_auto_np"
SCHEMA_STABLE_KEY, SCHEMA_DEV_KEY = "schema_stable", "schema_dev"


@dataclass(frozen=True, order=True)
class Schema:
    """The stored format's version, two numbers every {uid}.npz carries (ordered: (stable, dev)).

    ``stable``: the released format it is, or, while ``dev`` > 0, the last released one it builds on (0: v0.1.0's,
    whose files carry no version). A release's format is migrated to every later release's.
    ``dev``: 0 for a release's format (production); 1 and up for the formats of its development since, each format
    change a step. Such a format is migrated only where a migration for it is written (DEV_MIGRATIONS): the
    development's formats are not kept up with otherwise."""
    stable: int
    dev: int

    @property
    def production(self) -> bool:
        return self.dev == 0


# the format this app writes: v0.2.0's release (1, 0) (library version 1.0.0, migration/versions/v1_0_0: the
# development's last, (0, 3) of library version 0.7.0, migrated to it); a development's format after it is (1, n), its
# release (2, 0)
SCHEMA = Schema(1, 0)
# the development formats a migration is written for (none: the development's formats are not kept up with)
DEV_MIGRATIONS: frozenset[Schema] = frozenset()


def schema_of(arrays: Mapping) -> Optional[Schema]:
    """The format a stored analysis's arrays are in; None when they carry no version (written before versions were:
    v0.1.0's, or this development's before the fields)."""
    stable, dev = arrays.get(SCHEMA_STABLE_KEY), arrays.get(SCHEMA_DEV_KEY)
    if stable is None or dev is None:
        return None
    return Schema(int(np.asarray(stable).item()), int(np.asarray(dev).item()))


def migratable(schema: Schema) -> bool:
    """Whether a stored analysis in ``schema`` can be brought to SCHEMA: its own format, a release's that is not
    newer, or a development format a migration is written for (DEV_MIGRATIONS); never a newer one (an earlier app's
    can't read what a later one wrote)."""
    if schema == SCHEMA:
        return True
    if schema > SCHEMA:
        return False
    return schema.production or schema in DEV_MIGRATIONS


def _stamp(arrays: dict) -> None:
    """The arrays marked as written in SCHEMA."""
    arrays[SCHEMA_STABLE_KEY] = np.int32(SCHEMA.stable)
    arrays[SCHEMA_DEV_KEY] = np.int32(SCHEMA.dev)


def _scalar(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    """A stored scalar (a 0-d or 1-element array), ``default`` when it is not one."""
    if value is None:
        return default
    arr = np.asarray(value)
    try:
        return float(arr.item())
    except Exception:
        try:
            return float(arr.astype(float).flatten()[0])
        except Exception:
            return default


# what a stored analysis holds at most: a file read may be damaged or another's (a restored backup's), and the views
# and the player take its numbers as they are
MAX_DURATION_SEC = 24 * 3600.0
MAX_BEATS = 400_000
MAX_ROWS = 100_000            # tempo and key rows, a block's marks
MAX_WAVE_FRAMES = 4_000_000
_TIME_SLACK_SEC = 60.0        # a mark's time before the start or past the end


def _number(name: str, value: float, most: float) -> float:
    if not (math.isfinite(value) and 0.0 <= value <= most):
        raise ValueError(f"{name}: {value}")
    return value


def _times(name: str, array: np.ndarray, most: int) -> None:
    """``array`` holds times: numbers, each one a time of a track (not NaN, within a day), ``most`` at most."""
    if array.dtype.kind not in "fiu" or array.size > most * max(1, array.shape[-1] if array.ndim == 2 else 1):
        raise ValueError(f"{name}: {array.dtype}, {array.shape}")
    if array.size and not (np.isfinite(array).all() and float(np.abs(array).max()) <= MAX_DURATION_SEC + _TIME_SLACK_SEC):
        raise ValueError(f"{name}: a time that is none")


def _rows(name: str, array: np.ndarray, columns: int, times: tuple[int, ...], whole: bool = False) -> np.ndarray:
    """Rows of ``columns`` numbers at least, their ``times`` columns times; ``whole``: no value that is no number
    (a key's pitch and mode are read as integers)."""
    if array.size == 0:
        return array
    if array.ndim != 2 or array.shape[1] < columns or array.dtype.kind not in "fiu" or len(array) > MAX_ROWS:
        raise ValueError(f"{name}: {array.dtype}, {array.shape}")
    _times(name, array[:, list(times)], MAX_ROWS)
    if whole and not np.isfinite(array).all():
        raise ValueError(f"{name}: a value that is no number")
    return array


def _beats(array: np.ndarray) -> np.ndarray:
    if array.ndim != 1:
        raise ValueError(f"{BEATS}: {array.shape}")
    _times(BEATS, array, MAX_BEATS)
    return array


def _wave(a: Mapping) -> Optional[WaveOverview]:
    """The overview waveform stored, None when it is not one the views draw (not stored, or of another form)."""
    if not all(k in a for k in WAVE):
        return None
    minmax, minmax_ref, bands, bands_ref = (np.asarray(a[k]) for k in WAVE)
    if (minmax.ndim != 2 or minmax.shape[1] != 2 or not 0 < len(minmax) <= MAX_WAVE_FRAMES or minmax.dtype.kind not in "iu"
            or bands.ndim != 2 or not 0 < len(bands) <= MAX_WAVE_FRAMES or bands.dtype.kind not in "iu"
            or minmax_ref.ndim != 1 or minmax_ref.size < 1 or minmax_ref.dtype.kind != "f"
            or bands_ref.ndim != 1 or bands_ref.size != bands.shape[1] or bands_ref.dtype.kind != "f"
            or not np.isfinite(minmax_ref).all() or not np.isfinite(bands_ref).all()):
        return None
    return WaveOverview(minmax, minmax_ref, bands, bands_ref)


def _has_block(arrays: Mapping, name: str) -> bool:
    return isinstance(arrays.get(name), dict) or any(isinstance(k, str) and k.startswith(name + ".") for k in arrays)


@dataclass(frozen=True)
class StoredAnalysis:
    """A track's stored analysis (the user's marks as last saved, the automatic results beside them, the overview
    waveform). The arrays are as stored; the marks as their stored forms read them (core.track.marks makes the
    editor's forms of them)."""
    duration_sec: float = 0.0
    sample_rate: int = 0                     # the analysis's (0: not stored)
    main_tempo: float = 0.0
    beats: np.ndarray = field(default_factory=lambda: np.empty(0))
    tempo_segments: np.ndarray = field(default_factory=lambda: np.empty((0, 6)))   # rows [start, end, bpm, inizio, ts, bpm_end]
    key_segments: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))     # rows [pitch, minor, start, end]
    key_segments_auto: Optional[np.ndarray] = None     # the automatic key result (None: not kept)
    phrases: tuple[Phrase, ...] = ()                   # as stored (no UNASSIGNED: where no phrase is)
    cue_points: tuple[CuePoint, ...] = ()              # by time
    jump_cues: tuple[JumpCueGroup, ...] = ()           # the user's, their letters as stored
    jump_cues_auto: Optional[tuple[JumpCueGroup, ...]] = None   # the automatic result (None: not kept)
    wave: Optional[WaveOverview] = None
    loudness_lufs: Optional[float] = None              # integrated loudness, BS.1770 (None: silent or not measured)
    peak: Optional[float] = None                       # the sample peak, 1.0 full scale (None: not measured)
    schema: Optional[Schema] = None                    # the format it was stored in (None: unversioned)

    @property
    def replaygain_db(self) -> Optional[float]:
        """ReplayGain 2.0's track gain (dB to its -18 LUFS reference; None: no loudness)."""
        return replaygain_db(self.loudness_lufs)

    @classmethod
    def from_arrays(cls, arrays: Optional[Mapping]) -> "StoredAnalysis":
        """The stored analysis of a {uid}.npz's arrays (flattened keys, or blocks as dicts); a part not stored is
        empty (or None where it says so). ValueError: its numbers are not a track's (a length or a time that is no
        number or past a day, arrays of another form): not read, as a file that cannot be opened."""
        a = dict(arrays or {})
        for name, value in a.items():      # the blocks' times (phrases, CUE points, JumpCUEs)
            if isinstance(name, str) and "." in name and isinstance(value, np.ndarray) and value.dtype.kind == "f":
                _times(name, value, MAX_ROWS)
        return cls(
            duration_sec=_number(DURATION, _scalar(a.get(DURATION)), MAX_DURATION_SEC),
            sample_rate=int(_number(SAMPLE_RATE, _scalar(a.get(SAMPLE_RATE)), 768000.0)),
            main_tempo=_number(TEMPO, _scalar(a.get(TEMPO)), 100000.0),
            beats=_beats(np.asarray(a[BEATS])) if BEATS in a else np.empty(0),
            tempo_segments=_rows(TEMPO_ROWS, np.asarray(a[TEMPO_ROWS]), 5, (0, 1)) if TEMPO_ROWS in a else np.empty((0, 6)),
            key_segments=_rows(KEYS, np.asarray(a[KEYS]), 4, (2, 3), whole=True) if KEYS in a else np.empty((0, 4)),
            key_segments_auto=_rows(KEYS_AUTO, np.asarray(a[KEYS_AUTO]), 4, (2, 3), whole=True) if KEYS_AUTO in a else None,
            phrases=tuple(stored_phrase_rows(a)),
            cue_points=tuple(extract_cue_points(a)),
            jump_cues=tuple(extract_jump_cue_groups(a, JUMP_CUES)),
            jump_cues_auto=tuple(extract_jump_cue_groups(a, JUMP_CUES_AUTO)) if _has_block(a, JUMP_CUES_AUTO) else None,
            wave=_wave(a),
            loudness_lufs=_scalar(a.get(LOUDNESS), None) if LOUDNESS in a and np.isfinite(_scalar(a[LOUDNESS])) else None,
            peak=_scalar(a.get(PEAK), None) if PEAK in a else None,
            schema=schema_of(a),
        )


def arrays_of(result) -> dict[str, Any]:
    """An analysis's results (analyzer.pipeline.track.TrackAnalysis) as the library stores them; the automatic results
    kept beside the user's marks (which edits replace): the optimizers learn from where the two differ."""
    wave = result.wave_overview
    jump_cues = build_jump_cues_np(result.jump_pairs, canonicalize_labels=True, merge_coincident=True)
    return {
        **loudness_arrays(result.loudness),
        SCHEMA_STABLE_KEY: np.int32(SCHEMA.stable),
        SCHEMA_DEV_KEY: np.int32(SCHEMA.dev),
        **dict(zip(WAVE, (wave.minmax, wave.minmax_ref, wave.bands, wave.bands_ref))),
        DURATION: result.duration_sec,
        TEMPO_ROWS: result.tempo_segments,
        BEATS: result.beats,
        TEMPO: result.main_tempo,
        PHRASES: build_phrase_segments_np(result.phrases),
        CUE_POINTS: build_cue_points_np(result.cue_points),
        JUMP_CUES: jump_cues,
        JUMP_CUES_AUTO: {k: np.array(v, copy=True) for k, v in jump_cues.items()},
        KEYS: result.key_segments,
        KEYS_AUTO: np.array(result.key_segments, dtype=float, copy=True),
        SAMPLE_RATE: result.sample_rate,
    }


def stored_loudness(arrays) -> Optional[float]:
    """The loudness ``arrays`` hold (LUFS; -inf a silent track's NaN; None: not stored)."""
    if LOUDNESS not in arrays:
        return None
    value = _scalar(arrays[LOUDNESS], None)
    if value is None:
        return None
    return float(value) if np.isfinite(value) else float("-inf")


def loudness_arrays(loudness) -> dict[str, Any]:
    """The loudness and peak as stored (analyzer.audio.loudness.Loudness; None: not measured, nothing stored); a
    silent track's loudness NaN."""
    if loudness is None:
        return {}
    lufs = np.nan if loudness.lufs is None else float(loudness.lufs)
    return {LOUDNESS: np.float64(lufs), PEAK: np.float64(loudness.peak)}


@dataclass(frozen=True)
class TrackEdits:
    """The editor's save: the marks as edited (each replaces its stored block whole) and a reanalysis's new automatic
    results (None: as stored). ValueError when a JumpCUE's letter is not a slot's (A-Z, no two alike)."""
    beats: np.ndarray
    tempo_segments: np.ndarray
    key_segments: np.ndarray
    phrases: tuple[Phrase, ...]          # UNASSIGNED left out (it is where no phrase is)
    jump_cues: Optional[tuple[JumpCueGroup, ...]]   # None: the stored block as it is (DataModel.jump_cues_left_out)
    cue_points: tuple[CuePoint, ...]
    key_segments_auto: Optional[np.ndarray] = None
    jump_cues_auto: Optional[tuple[JumpCueGroup, ...]] = None

    def __post_init__(self) -> None:
        if self.jump_cues is not None:
            check_slot_letters([group for group in self.jump_cues if group.cues])

    def main_tempo(self) -> float:
        """The track's tempo as the analysis gives it, of the rows as edited (the library's BPM, the NPZ's)."""
        return dominant_tempo(self.tempo_segments)


def _replace_block(arrays: dict, name: str, block: dict) -> None:
    """Replace a stored block (flattened as ``name.<field>``) as a whole, so no field of the previous block is left
    behind."""
    for key in [k for k in arrays if k.startswith(name + ".")]:
        del arrays[key]
    arrays[name] = block


def apply_edits(arrays: dict, edits: TrackEdits) -> None:
    """``edits`` into a track's stored arrays (in place); the main tempo made from the rows as edited; the arrays then
    in SCHEMA. ValueError (nothing changed) when they are in a newer format than SCHEMA: this app would write its
    own over a later one's."""
    schema = schema_of(arrays)
    if schema is not None and schema > SCHEMA:
        raise ValueError(f"the stored analysis is in a newer format ({schema.stable}.{schema.dev}) than this "
                         f"Mixlyzer's ({SCHEMA.stable}.{SCHEMA.dev})")
    _stamp(arrays)
    arrays[BEATS] = np.array(edits.beats, dtype=float)
    arrays[TEMPO_ROWS] = np.array(edits.tempo_segments, dtype=float)
    arrays[TEMPO] = edits.main_tempo()
    arrays[KEYS] = np.array(edits.key_segments, dtype=float)
    if edits.key_segments_auto is not None:
        arrays[KEYS_AUTO] = np.array(edits.key_segments_auto, dtype=float)
    if edits.jump_cues is not None:
        _replace_block(arrays, JUMP_CUES, build_jump_cue_block(list(edits.jump_cues)))
    if edits.jump_cues_auto is not None:
        _replace_block(arrays, JUMP_CUES_AUTO, build_jump_cue_block(list(edits.jump_cues_auto)))
    _replace_block(arrays, PHRASES, build_phrase_segments_np(edits.phrases))
    _replace_block(arrays, CUE_POINTS, build_cue_points_np(list(edits.cue_points)))


# what the training reads of a track's stored arrays: the grids, keys, phrases and JumpCUEs the user annotated (a few kB
# a track; the overview and the rest are not decompressed)
ANNOTATION_KEYS = (BEATS, SAMPLE_RATE, DURATION, TEMPO_ROWS, KEYS, KEYS_AUTO)
ANNOTATION_BLOCKS = (PHRASES + ".", JUMP_CUES + ".", JUMP_CUES_AUTO + ".")
# what the Variants' fingerprint reads (analyzer.search.variants): the beats, the length and the overview
FINGERPRINT_KEYS = (BEATS, DURATION, *WAVE)
# what library.db's rows of a track are made from (core.library.segments.track_index): the tempo and key rows and the
# phrases
INDEX_KEYS = (DURATION, TEMPO_ROWS, KEYS)
INDEX_BLOCKS = (PHRASES + ".",)
# what the Sync tab writes of a track's marks into other programs' files: Serato's beatgrid and hot cues (the beats,
# the tempo rows, the JumpCUEs, the CUE points), rekordbox's phrases (the phrases, the length)
SERATO_KEYS, SERATO_BLOCKS = (BEATS, TEMPO_ROWS), (JUMP_CUES + ".", CUE_POINTS + ".")
PHRASE_KEYS, PHRASE_BLOCKS = (DURATION,), (PHRASES + ".",)


def index_marks(arrays: Mapping) -> tuple[np.ndarray, np.ndarray, list[Phrase]]:
    """The marks library.db's rows of a track are made from (its arrays as stored, or as an edit left them):
    (tempo rows, key rows, the phrases stored)."""
    a = dict(arrays)

    def rows(key, width):
        return np.asarray(a[key], dtype=float) if key in a else np.empty((0, width))
    return rows(TEMPO_ROWS, 6), rows(KEYS, 4), assigned_phrases(extract_phrase_segments(a))


@dataclass(frozen=True)
class Annotation:
    """What the training reads of a track's stored analysis: the user's annotation and the automatic results kept
    beside it. None where the track has none stored."""
    beats: np.ndarray | None = None
    sample_rate: int | None = None
    duration_sec: float | None = None
    tempo_segments: np.ndarray | None = None       # the rows as stored
    key_segments: np.ndarray | None = None
    key_segments_auto: np.ndarray | None = None    # the automatic key result (the user's keys compared with it)
    phrase_starts: np.ndarray | None = None        # the phrases as stored (UNASSIGNED stretches are gaps)
    phrase_ends: np.ndarray | None = None
    phrase_labels: np.ndarray | None = None
    jump_cue_groups: list = field(default_factory=list)        # each JumpCUE group's cue points, the user's
    jump_cue_auto_groups: list = field(default_factory=list)   # and the automatic result's


def annotation_of(arrays: Mapping) -> Annotation:
    """A track's annotation (ANNOTATION_KEYS / ANNOTATION_BLOCKS of its stored arrays), the JumpCUEs as each group's
    cue points (an unreadable block: none)."""
    a = dict(arrays)

    def array(key):
        return np.asarray(a[key]) if key in a else None

    def scalar(key, kind):
        value = _scalar(a.get(key), None)
        return kind(value) if value is not None and math.isfinite(value) else None

    def points(block):
        try:
            return jump_cue_point_groups(a, block)
        except Exception:
            return []

    phrase = {f: array(f"{PHRASES}.{f}") for f in ("start", "end", "label")}
    return Annotation(beats=array(BEATS), sample_rate=scalar(SAMPLE_RATE, int), duration_sec=scalar(DURATION, float),
                      tempo_segments=array(TEMPO_ROWS), key_segments=array(KEYS), key_segments_auto=array(KEYS_AUTO),
                      phrase_starts=phrase["start"], phrase_ends=phrase["end"], phrase_labels=phrase["label"],
                      jump_cue_groups=points(JUMP_CUES), jump_cue_auto_groups=points(JUMP_CUES_AUTO))
