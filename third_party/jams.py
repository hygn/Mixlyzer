"""A track's marks as a JAMS file (JSON Annotated Music Specification, 0.3: https://github.com/marl/jams), for the
Export tab: the music analysis tools' format, in the extension JAMS-mxl-sbx1 (FORMAT) Mixlyzer writes. A JAMS reader
reads it as any JAMS file; what JAMS has no namespace for is in its own sandboxes and ``blob`` annotations. Its
reference reader, the standard library's alone for other programs to take: examples/jams_mxl_sbx1.py.

- ``file_metadata``: the track's title, artist, album (``release``) and length.
- ``annotations``, each with ``annotation_metadata.annotation_tools`` "Mixlyzer VERSION":
  - ``beat``: each beat of the grid, its value its place in the bar (1: a downbeat; the bars as the editor shows
    them, analyzer.music.beat_geometry; the beats before the first downbeat counted back from it in bars of the
    first bar's length);
  - ``tempo``: each tempo row, its BPM at its start (confidence 1.0); the annotation's sandbox
    ``mixlyzer``, row by row: ``bpm_end``, its BPM at its end (a ramp's; a steady row's its BPM), ``inizio``, a
    downbeat of the row's grid (the beats and bars counted from it; it may lie outside the row), and
    ``beats_per_bar``, its bars' beats (an integer, 1 or more);
  - ``key_mode``: each key row ("A:minor"; an enharmonic key spelled as its signature, the one with fewer
    accidentals: Db, Eb, Ab, Bb, F# major, C#, D#, G#, Bb minor);
  - ``segment_open``: each phrase, its label as stored (INTRO, VERSE, CHORUS ...);
  - ``blob``, its sandbox ``mixlyzer.kind`` "cue_points": each CUE point at its time, its value
    {"name", "comment", "color": "#rrggbb"};
  - ``blob``, ``mixlyzer.kind`` "jump_cues": each JumpCUE at its point, its value {"slot": "A", "name",
    "group": the group's index (the cues of a group jump between each other), "color", "passage": [start, end]}.
  Every observation's duration is 0 but a tempo row's, a key row's and a phrase's; confidence null but a tempo's.
- ``sandbox.mixlyzer``: ``format`` (FORMAT), ``app_version``, ``uid`` (the track in the library; left out when
  not asked for), and ``file``, the audio file itself: ``path`` (left out when not asked for), ``size`` (bytes)
  and ``audio``, its audio as encoded
  (analyzer.audio.decoder.AudioPacketHash: ``packets_sha256``, the SHA-256 of its first audio stream's packets as
  FFmpeg's demuxer gives them, which tags written do not change; ``packets_bytes``; ``codec``, ``sample_rate``,
  ``channels`` as FFmpeg names them; ``samples``, its length in samples as the library has it, null when unknown;
  ``ffmpeg``, the version that read it).

Times in seconds exactly as the library stores them: the beats, the tempo rows and the key rows float64, the
phrases, the CUE points and the JumpCUEs float32, each written as its value exactly (a float32 widened: 88.96031188964844;
a deck's unsaved edit as saving would store it). A row or a mark with a time that is not a number is left out. The
text is ASCII (jams_text).

Read back by `read_jams` (for an import: nothing is applied here): the marks in the forms the loaded track takes
(JamsMarks), the tempo rows as they were written; the beats' places in their bars must be the bars the rows give;
what the file does not hold not there (an annotation left out: no marks of it) but the beatgrid, required; another file, or a value the
format does not allow, a JamsFormatError, never a guess. Another program's JAMS (no Mixlyzer sandbox) is made a
JAMS-mxl-sbx1 document first (`plain_document`: its beats, bars, keys and segments; `read_any_jams` reads either).
A made-up track's
file: examples/example.jams (tests/unit/core_tests/test_jams.py writes it)."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from analyzer.audio.decoder import AudioPacketHash
from analyzer.music.beat_geometry import downbeat_beat_indices, segment_time_signature
from analyzer.music.key_names import key_accidentals
from analyzer.music.marks import CuePoint, JumpCue, JumpCueGroup, Phrase
from analyzer.music.tempo_rows import segment_end_bpm
from core.marks.colors import CUE_POINT_COLORS, JUMPCUE_PAIR_COLORS, get_cue_point_color, get_jumpcue_pair_color
from core.marks.jump_cues import has_slot_letters
from core.marks.phrases import PHRASE_LABELS, UNASSIGNED, assigned_phrases, normalize_phrase_segments

FORMAT = "JAMS-mxl-sbx1"
JAMS_VERSION = "0.3.5"       # the JAMS schema version written
SANDBOX = "mixlyzer"         # the sandboxes' key

_SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLATS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def key_mode_value(pitch: int, minor: bool) -> str:
    """A key as JAMS's key_mode namespace writes it ("Eb:major", "C#:minor")."""
    pc = int(pitch) % 12
    names = _FLATS if key_accidentals(pc + 12 * int(bool(minor))) < 0 else _SHARPS
    return f"{names[pc]}:{'minor' if minor else 'major'}"


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _finite(*values) -> bool:
    return all(np.isfinite(float(v)) for v in values)


def _f32(value: float) -> float:
    """A time the library stores in float32 (the phrases, the CUE points, the JumpCUEs: core.analysis_library) as
    that float32 exactly, widened (88.96031188964844): a reader takes it as the very value stored, equal to a beat
    it sits on where the beat has that value. Its shortest decimal (88.96031) is that float32 only to a float32
    reader: a JSON reader's float64 of it is another time."""
    return float(np.float32(value))


def beat_positions(beats: np.ndarray, tempo_segments) -> np.ndarray:
    """Each beat's place in its bar (1: a downbeat); the beats before the first downbeat counted back from it in
    bars of the first bar's length."""
    out = np.zeros(beats.size, dtype=np.int64)
    downs = np.asarray(downbeat_beat_indices(beats, tempo_segments), dtype=np.int64)
    if beats.size == 0:
        return out
    if downs.size == 0:
        return np.arange(beats.size, dtype=np.int64) % 4 + 1
    first = int(downs[1] - downs[0]) if downs.size > 1 else 4
    for i in range(int(downs[0])):
        out[i] = first - (int(downs[0]) - i - 1) % first
    for k, d in enumerate(downs):
        stop = int(downs[k + 1]) if k + 1 < downs.size else beats.size
        out[int(d):stop] = np.arange(1, stop - int(d) + 1)
    return out


def _observation(time: float, duration: float, value, confidence=None) -> dict:
    return {"time": float(time), "duration": max(0.0, float(duration)), "value": value, "confidence": confidence}


def _annotation(namespace: str, data: list[dict], tools: str, sandbox: Optional[dict] = None) -> dict:
    out = {"namespace": namespace, "annotation_metadata": {"annotation_tools": tools}, "data": data}
    if sandbox is not None:
        out["sandbox"] = {SANDBOX: sandbox}
    return out


def marks_of(held, duration_sec: float = 0.0) -> dict:
    """The marks `jams_document` takes, of what holds a track's marks (a StoredAnalysis; the deck's DataModel, as
    edited); its length, else ``duration_sec``."""
    return dict(beats=held.beats, tempo_segments=held.tempo_segments, key_segments=held.key_segments,
                phrases=list(held.phrases), cue_points=list(held.cue_points), jump_cues=list(held.jump_cues),
                duration_sec=float(held.duration_sec or duration_sec or 0.0))


def jams_document(*, beats, tempo_segments, key_segments, phrases: Iterable[Phrase],
                  cue_points: Iterable[CuePoint], jump_cues: Iterable[JumpCueGroup], duration_sec: float,
                  title: str, artist: str, album: str, path: Optional[str], file_size: int, uid: Optional[str],
                  audio: AudioPacketHash, total_samples: Optional[int], app_version: str) -> dict:
    """The JAMS document (FORMAT) of a track's marks (beats; tempo rows [start, end, bpm, inizio, ts, bpm_end]; key
    rows [pitch, minor, start, end]; phrases, UNASSIGNED left out; CUE points; JumpCUE groups) and its file;
    ``path`` / ``uid`` None: left out."""
    tools = f"Mixlyzer {app_version}"
    grid = np.asarray(beats, dtype=float).ravel()
    grid = np.sort(grid[np.isfinite(grid)])
    rows = np.asarray(tempo_segments, dtype=float).reshape(-1, np.shape(tempo_segments)[-1]) \
        if np.size(tempo_segments) else np.empty((0, 6))
    positions = beat_positions(grid, rows)
    beat_data = [_observation(t, 0.0, int(p)) for t, p in zip(grid, positions)]

    tempo_rows = sorted((r for r in rows if r.size >= 3 and _finite(r[0], r[1], r[2])), key=lambda r: r[0])
    tempo_data = [_observation(r[0], r[1] - r[0], float(r[2]), 1.0) for r in tempo_rows]
    bpm_end = [segment_end_bpm(r) for r in tempo_rows]
    inizio = [float(r[3]) if r.size > 3 and _finite(r[3]) else float(r[0]) for r in tempo_rows]
    beats_per_bar = [segment_time_signature(r) for r in tempo_rows]

    keys = np.asarray(key_segments, dtype=float).reshape(-1, 4) if np.size(key_segments) else np.empty((0, 4))
    keys = keys[np.all(np.isfinite(keys), axis=1)]
    key_data = [_observation(start, end - start, key_mode_value(int(pitch), bool(minor)))
                for pitch, minor, start, end in keys[np.argsort(keys[:, 2], kind="stable")]]

    phrase_data = [_observation(_f32(p.start), _f32(p.end) - _f32(p.start), p.label)
                   for p in sorted(phrases, key=lambda p: p.start)
                   if p.label and p.label != UNASSIGNED and _finite(p.start, p.end)]

    cue_data = [_observation(_f32(c.time_sec), 0.0, {"name": c.label, "comment": c.comment,
                                                     "color": _hex(get_cue_point_color(c.color_idx))})
                for c in sorted(cue_points, key=lambda c: c.time_sec) if _finite(c.time_sec)]

    jumps = []
    for gi, group in enumerate(jump_cues):
        for cue in group.cues:
            if _finite(cue.point, cue.start, cue.end):
                jumps.append(_observation(_f32(cue.point), 0.0, {
                    "slot": cue.label, "name": cue.comment, "group": gi,
                    "color": _hex(get_jumpcue_pair_color(group.color_idx)),
                    "passage": [_f32(cue.start), _f32(cue.end)]}))
    jumps.sort(key=lambda o: o["time"])

    file = {
        **({"path": path} if path is not None else {}),
        "size": int(file_size),
        "audio": {
            "packets_sha256": audio.sha256,
            "packets_bytes": int(audio.size),
            "codec": audio.codec,
            "sample_rate": int(audio.sample_rate),
            "channels": audio.channels,
            "samples": int(total_samples) if total_samples else None,
            "ffmpeg": audio.ffmpeg,
        },
    }
    return {
        "file_metadata": {"title": title or "", "artist": artist or "", "release": album or "",
                          "duration": max(0.0, float(duration_sec or 0.0)), "jams_version": JAMS_VERSION,
                          "identifiers": {}},
        "annotations": [
            _annotation("beat", beat_data, tools),
            _annotation("tempo", tempo_data, tools, {"bpm_end": bpm_end, "inizio": inizio, "beats_per_bar": beats_per_bar}),
            _annotation("key_mode", key_data, tools),
            _annotation("segment_open", phrase_data, tools),
            _annotation("blob", cue_data, tools, {"kind": "cue_points"}),
            _annotation("blob", jumps, tools, {"kind": "jump_cues"}),
        ],
        "sandbox": {SANDBOX: {
            "format": FORMAT,
            "app_version": app_version,
            **({"uid": uid} if uid is not None else {}),
            "file": file,
        }},
    }


def jams_text(document: dict) -> str:
    """The document as the file's text, indented; ASCII, every other character escaped (\\uXXXX) as the jams
    package writes it: it reads a file in the system's code page, which UTF-8 text breaks (cp949, cp932)."""
    return json.dumps(document, ensure_ascii=True, indent=2) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# Reading: a JAMS-mxl-sbx1 file's marks, in the forms the loaded track takes (core.track.model's setters)

MAX_TEXT_BYTES = 64 << 20          # a file's text read at most (a long track's is a few MB)
MAX_OBSERVATIONS = 200_000         # an annotation's observations at most (an hour at 300 BPM: 18,000 beats)
_TONICS = {name: pc for names in (_SHARPS, _FLATS) for pc, name in enumerate(names)}
_SNAP_SEC = 1e-9                   # a row's end within this of the next row's start: that start (start + duration)


class JamsFormatError(ValueError):
    """The text is not a JAMS-mxl-sbx1 file, or holds a value the format does not allow."""


@dataclass(frozen=True)
class JamsAudio:
    """The audio the marks were made on (the sandbox's ``file.audio``)."""
    packets_sha256: str
    packets_bytes: int
    codec: str
    sample_rate: int
    channels: str
    samples: Optional[int]
    ffmpeg: str


@dataclass(frozen=True)
class JamsMarks:
    """A JAMS-mxl-sbx1 file's marks as the loaded track keeps them: ``beats`` and ``tempo_segments`` (rows [start,
    end, bpm, inizio, ts, bpm_end]) for
    DataModel.set_beatgrid, ``key_segments`` ([pitch, minor, start, end]) for set_key_segments, ``phrases`` (without
    UNASSIGNED) for set_phrases, ``cue_points``, ``jump_cues`` (each colour the preset it was written from, else the
    first); the track's tags, length, uid and file as the file states them. What the file does not hold is not
    there: a mark's annotation left out, no marks of it (empty); a tag left out, ""; the length, 0; the uid, the
    file's path, its size and its audio, None. The beatgrid is required: the beats and the tempo rows."""
    beats: np.ndarray
    tempo_segments: np.ndarray
    key_segments: np.ndarray
    phrases: tuple[Phrase, ...]
    cue_points: tuple[CuePoint, ...]
    jump_cues: tuple[JumpCueGroup, ...]
    duration_sec: float
    title: str
    artist: str
    album: str
    app_version: str
    uid: Optional[str]
    path: Optional[str]
    size: Optional[int]
    audio: Optional[JamsAudio]


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise JamsFormatError(what)


def _obj(value, what: str) -> dict:
    _need(isinstance(value, dict), f"{what}: not an object")
    return value


def _list(value, what: str) -> list:
    _need(isinstance(value, list), f"{what}: not a list")
    return value


def _num(value, what: str) -> float:
    _need(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
          f"{what}: not a number")
    return float(value)


def _time(value, what: str) -> float:
    t = _num(value, what)
    _need(t >= 0.0, f"{what}: negative")
    return t


def _int(value, what: str) -> int:
    _need(isinstance(value, int) and not isinstance(value, bool), f"{what}: not an integer")
    return int(value)


def _str(value, what: str) -> str:
    _need(isinstance(value, str), f"{what}: not a string")
    return value


def _at(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _ours(annotation) -> bool:
    tools = _at(annotation, "annotation_metadata", "annotation_tools")
    return isinstance(tools, str) and (tools == "Mixlyzer" or tools.startswith("Mixlyzer "))


def _one(annotations: list, namespace: str, kind: Optional[str] = None) -> Optional[dict]:
    """Mixlyzer's annotation of ``namespace`` (a blob: of ``kind``), None where there is none; another program's are
    left alone."""
    found = [a for a in annotations if isinstance(a, dict) and a.get("namespace") == namespace and _ours(a)
             and (kind is None or _at(a, "sandbox", SANDBOX, "kind") == kind)]
    _need(len(found) <= 1, f"{namespace}{f' ({kind})' if kind else ''}: {len(found)} annotations of Mixlyzer's")
    return found[0] if found else None


def _observations(annotation: Optional[dict], what: str) -> list[tuple[float, float, object]]:
    """(time, duration, value) of each observation; none of an annotation left out."""
    if annotation is None:
        return []
    data = _list(annotation.get("data"), f"{what} data")
    _need(len(data) <= MAX_OBSERVATIONS, f"{what}: more than {MAX_OBSERVATIONS} observations")
    out = []
    for i, o in enumerate(data):
        o = _obj(o, f"{what}[{i}]")
        _need({"time", "duration", "value"} <= set(o), f"{what}[{i}]: not an observation")
        out.append((_time(o["time"], f"{what}[{i}].time"), _time(o["duration"], f"{what}[{i}].duration"), o["value"]))
    return out


def _ends(spans: list[tuple[float, float]], track_end: float) -> list[float]:
    """Each span's end (start + duration): the next span's start, or the track's end, where it is that but for
    float error."""
    out = []
    for i, (start, duration) in enumerate(spans):
        end = start + duration
        if i + 1 < len(spans) and abs(end - spans[i + 1][0]) <= _SNAP_SEC:
            end = spans[i + 1][0]
        elif abs(end - track_end) <= _SNAP_SEC:
            end = track_end
        out.append(end)
    return out


def _color_index(value, colors: list[tuple[int, int, int]], what: str) -> Optional[int]:
    """The preset a colour was written from (None: none is that colour)."""
    text = _str(value, what)
    _need(len(text) == 7 and text[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in text[1:]),
          f"{what}: not #rrggbb")
    rgb = tuple(int(text[k:k + 2], 16) for k in (1, 3, 5))
    return colors.index(rgb) if rgb in colors else None


def _key_row(value, start: float, end: float) -> list[float]:
    text = _str(value, "key_mode value")
    tonic, _, mode = text.partition(":")
    _need(tonic in _TONICS and mode in ("major", "minor"), f"key_mode value {text!r}: not Tonic:major|minor")
    return [float(_TONICS[tonic]), 1.0 if mode == "minor" else 0.0, start, end]


def read_jams(text) -> JamsMarks:
    """The marks of a JAMS-mxl-sbx1 file's text (str or UTF-8 bytes); JamsFormatError for another file or a value
    the format does not allow (never a guess). The beats' places in their bars must be the bars the tempo rows
    give (analyzer.music.beat_geometry), as the writer writes them."""
    return marks_from_document(_parse(text))


def _parse(text, strict: bool = True) -> dict:
    """The JSON document of a file's text (str or UTF-8 bytes), its size bounded; JamsFormatError for one that is
    not. ``strict``: NaN and Infinity refused (JSON has none; the JAMS library writes NaN for a confidence not
    given, so another program's file is read with them)."""
    if isinstance(text, (bytes, bytearray)):
        _need(len(text) <= MAX_TEXT_BYTES, "the file: too large")
        try:
            text = bytes(text).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JamsFormatError(f"the file: not UTF-8 ({exc})") from exc
    _need(isinstance(text, str), "the file: not text")
    _need(len(text) <= MAX_TEXT_BYTES, "the file: too large")

    def refuse(name):
        raise JamsFormatError(f"the file: {name} in it")
    try:
        return json.loads(text, parse_constant=refuse) if strict else json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise JamsFormatError(f"the file: not JSON ({exc})") from exc


def marks_from_document(document) -> JamsMarks:
    """The marks of a JAMS-mxl-sbx1 document (as json.loads gives it); read_jams."""
    document = _obj(document, "the file")
    mx = _obj(_at(document, "sandbox", SANDBOX), f"sandbox.{SANDBOX}")
    _need(mx.get("format") == FORMAT, f"not {FORMAT}: format {mx.get('format')!r}")
    meta = _obj(document.get("file_metadata", {}), "file_metadata")
    annotations = _list(document.get("annotations", []), "annotations")
    duration = _time(meta.get("duration", 0.0), "duration")

    # beats, each with its place in its bar
    beat_obs = _observations(_one(annotations, "beat"), "beat")
    beats = np.asarray([t for t, _d, _v in beat_obs], dtype=np.float64)
    positions = np.asarray([_int(v, "beat value") for _t, _d, v in beat_obs], dtype=np.int64)
    _need(bool(np.all(np.diff(beats) > 0.0)), "beat: not in time order, or two at one time")
    _need(bool(np.all(positions >= 1)), "beat value: below 1")

    # tempo rows, their end BPM beside them
    tempo = _one(annotations, "tempo")
    tempo_obs = _observations(tempo, "tempo")
    columns = {}
    for name in ("bpm_end", "inizio", "beats_per_bar"):
        columns[name] = [] if tempo is None else _list(_at(tempo, "sandbox", SANDBOX, name), f"tempo {name}")
        _need(len(columns[name]) == len(tempo_obs), f"tempo {name}: not one a row")
    _need(all(d > 0.0 for _t, d, _v in tempo_obs), "tempo: a row without length")
    _need(all(tempo_obs[i][0] < tempo_obs[i + 1][0] for i in range(len(tempo_obs) - 1)), "tempo: not in time order")
    tempo_ends = _ends([(t, d) for t, d, _v in tempo_obs], duration)
    rows = []
    for (t, _d, v), end, e, inz, ts in zip(tempo_obs, tempo_ends, columns["bpm_end"], columns["inizio"],
                                           columns["beats_per_bar"]):
        bpm, bpm_e = _num(v, "tempo value"), _num(e, "tempo bpm_end")
        _need(bpm > 0.0 and bpm_e > 0.0, "tempo: a BPM not above 0")
        ts = _int(ts, "tempo beats_per_bar")
        _need(1 <= ts <= 64, "tempo beats_per_bar: not 1 - 64")
        rows.append([t, end, bpm, _num(inz, "tempo inizio"), float(ts), bpm_e])
    _need(beats.size > 0 and bool(rows), "beat, tempo: no beatgrid (the beats and the tempo rows are required)")
    tempo_segments = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    written = np.flatnonzero(positions == 1)
    rebuilt = downbeat_beat_indices(beats, tempo_segments)
    _need(np.array_equal(written[written >= rebuilt[0]] if rebuilt.size else written, rebuilt),
          "beat: the bars are not the tempo rows' bars")

    # keys
    key_obs = _observations(_one(annotations, "key_mode"), "key_mode")
    _need(all(key_obs[i][0] <= key_obs[i + 1][0] for i in range(len(key_obs) - 1)), "key_mode: not in time order")
    key_ends = _ends([(t, d) for t, d, _v in key_obs], duration)
    keys = np.asarray([_key_row(v, t, end) for (t, _d, v), end in zip(key_obs, key_ends)],
                      dtype=np.float64).reshape(-1, 4)

    # phrases
    phrase_obs = _observations(_one(annotations, "segment_open"), "segment_open")
    phrase_ends = _ends([(t, d) for t, d, _v in phrase_obs], duration)
    phrases = []
    for (t, _d, v), end in zip(phrase_obs, phrase_ends):
        label = _str(v, "segment_open value")
        _need(label in PHRASE_LABELS, f"segment_open value {label!r}: not a phrase label")
        phrases.append(Phrase(t, end, label))

    # CUE points
    cues = []
    for t, _d, v in _observations(_one(annotations, "blob", "cue_points"), "cue_points"):
        v = _obj(v, "cue point")
        color = _color_index(v.get("color"), CUE_POINT_COLORS, "cue color")
        cues.append(CuePoint(t, _str(v.get("name"), "cue name"), _str(v.get("comment"), "cue comment"),
                             0 if color is None else color))

    # JumpCUEs, by group (the groups in the order of their numbers)
    groups: dict[int, list[JumpCue]] = {}
    colors: dict[int, Optional[int]] = {}
    for t, _d, v in _observations(_one(annotations, "blob", "jump_cues"), "jump_cues"):
        v = _obj(v, "JumpCUE")
        passage = _list(v.get("passage"), "JumpCUE passage")
        _need(len(passage) == 2, "JumpCUE passage: not [start, end]")
        start, end = _time(passage[0], "JumpCUE passage"), _time(passage[1], "JumpCUE passage")
        _need(start <= end, "JumpCUE passage: its end before its start")
        group = _int(v.get("group"), "JumpCUE group")
        _need(group >= 0, "JumpCUE group: negative")
        color = _color_index(v.get("color"), JUMPCUE_PAIR_COLORS, "JumpCUE color")
        _need(colors.setdefault(group, color) == color, "JumpCUE color: two in one group")
        groups.setdefault(group, []).append(JumpCue(_str(v.get("slot"), "JumpCUE slot"),
                                                    _str(v.get("name"), "JumpCUE name"), start, end, t))
    jump_cues = tuple(JumpCueGroup(tuple(sorted(cues_, key=lambda c: c.point)),
                                   0 if colors[g] is None else colors[g])
                      for g, cues_ in sorted(groups.items()))
    _need(has_slot_letters(list(jump_cues)), "JumpCUE slot: not single letters A-Z, each once")

    file = _obj(mx.get("file", {}), "sandbox file")
    audio = None
    if file.get("audio") is not None:
        held = _obj(file["audio"], "sandbox file audio")
        digest = _str(held.get("packets_sha256"), "packets_sha256")
        _need(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "packets_sha256: not a SHA-256")
        samples = held.get("samples")
        audio = JamsAudio(digest, _int(held.get("packets_bytes"), "packets_bytes"), _str(held.get("codec"), "codec"),
                          _int(held.get("sample_rate"), "sample_rate"), _str(held.get("channels"), "channels"),
                          None if samples is None else _int(samples, "samples"), _str(held.get("ffmpeg"), "ffmpeg"))
    uid, path, size = mx.get("uid"), file.get("path"), file.get("size")
    return JamsMarks(
        beats=beats, tempo_segments=tempo_segments, key_segments=keys, phrases=tuple(phrases),
        cue_points=tuple(sorted(cues, key=lambda c: c.time_sec)),
        jump_cues=tuple(sorted(jump_cues, key=lambda g: g.cues[0].point)),
        duration_sec=duration,
        title=_str(meta.get("title", ""), "title"), artist=_str(meta.get("artist", ""), "artist"),
        album=_str(meta.get("release", ""), "release"), app_version=_str(mx.get("app_version", ""), "app_version"),
        uid=None if uid is None else _str(uid, "uid"), path=None if path is None else _str(path, "path"),
        size=None if size is None else _int(size, "size"), audio=audio)


# ---------------------------------------------------------------------------------------------------------------------
# Another program's JAMS (no Mixlyzer sandbox): made a JAMS-mxl-sbx1 document (plain_document), read as one from there

# JAMS's mode names -> (semitones from the mode's tonic to its key signature's major tonic, a minor key): the key
# named by its signature and the tonic chord's quality, as Mixlyzer's keys are (F mixolydian: B-flat major)
_MODES = {"": (0, False), "major": (0, False), "ionian": (0, False), "lydian": (7, False), "mixolydian": (5, False),
          "minor": (0, True), "aeolian": (0, True), "dorian": (10, True), "phrygian": (8, True),
          "locrian": (1, True)}
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# a segment label's words (its case, digits, primes and separators aside) -> the phrase label; others none (a gap)
_SEGMENT_LABELS = {"intro": "INTRO", "introduction": "INTRO", "verse": "VERSE", "prechorus": "VERSE",
                   "build": "VERSE", "buildup": "VERSE", "breakdown": "VERSE", "chorus": "CHORUS",
                   "refrain": "CHORUS", "drop": "CHORUS", "bridge": "BRIDGE", "interlude": "INTERLUDE",
                   "instrumental": "INTERLUDE", "inst": "INTERLUDE", "outro": "OUTRO", "coda": "OUTRO", "silence": "SILENCE",
                   "end": "SILENCE"}
# the segment namespaces looked in, in this order (the first that has an annotation)
_SEGMENT_NAMESPACES = ("segment_open", "segment_salami_function", "segment_salami_upper", "segment_salami_lower",
                       "segment_tut", "segment_multi")


def is_mixlyzer_document(document) -> bool:
    """Whether a JAMS document carries Mixlyzer's sandbox (JAMS-mxl, read strictly), else it is another
    program's."""
    return isinstance(_at(document, "sandbox", SANDBOX), dict)


def _plain_key(value) -> Optional[tuple[int, bool]]:
    """A key_mode value ("Eb:major", "D:dorian", "F#") as (pitch, minor); None for no key ("N")."""
    text = _str(value, "key_mode value").strip()
    if text == "N":
        return None
    tonic, _, mode = text.partition(":")
    _need(1 <= len(tonic) <= 2 and tonic[0] in _LETTERS and tonic[1:] in ("", "b", "#")
          and mode.lower() in _MODES, f"key_mode value {text!r}: not a key")
    to_major, minor = _MODES[mode.lower()]
    pitch = (_LETTERS[tonic[0]] + {"": 0, "b": -1, "#": 1}[tonic[1:]] + to_major) % 12
    if minor and mode.lower() not in ("minor", "aeolian"):
        pitch = (pitch + 9) % 12             # the signature's minor key (D dorian: A minor)
    return pitch, minor


def _place(value, what: str) -> Optional[float]:
    """A beat's place in its bar; None where it is not given (null, NaN)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return _num(value, what)


def _segment_label(value) -> Optional[str]:
    """The phrase label of a segment's label: its words (the letters between digits, primes and separators), what
    is in parentheses and a letter alone at the end left out ("Chorus A", "verse2", "pre-chorus", "chorus'",
    "verse_(instrumental)", "VerseB"); another label of words, none ("intro/verse")."""
    text = re.sub(r"\([^)]*\)", " ", str(value).lower())
    words = re.findall(r"[a-z]+", text)
    while len(words) > 1 and len(words[-1]) == 1:
        words.pop()
    joined = "".join(words)
    if joined not in _SEGMENT_LABELS and len(joined) > 1 and joined[:-1] in _SEGMENT_LABELS:
        joined = joined[:-1]              # a letter written onto the word ("versea")
    return _SEGMENT_LABELS.get(joined)


def _plain_rows(beats: np.ndarray, downs: np.ndarray, duration: float) -> np.ndarray:
    """Tempo rows of beats and their downbeats' indices: one a run of bars of one length (a last bar shorter than
    the one before as long), from its first downbeat (the first row from the start, its pickup) to the next run's,
    the last to ``duration``; its BPM its beats' median interval's (a pause in the beats, an ending's held chord,
    does not slow it)."""
    lengths = np.diff(np.r_[downs, beats.size]).astype(int)
    if lengths.size > 1 and lengths[-1] < lengths[-2]:
        lengths[-1] = lengths[-2]
    runs = [0] + [k for k in range(1, lengths.size) if lengths[k] != lengths[k - 1]]
    rows = []
    for r, k in enumerate(runs):
        start = 0.0 if r == 0 else float(beats[downs[k]])
        end = float(beats[downs[runs[r + 1]]]) if r + 1 < len(runs) else duration
        _need(1 <= lengths[k] <= 64, "beat: a bar of more than 64 beats")
        inside = beats[(beats >= start) & (beats < end)]
        rows.append([start, end, 0.0, float(beats[downs[k]]), float(lengths[k]), 0.0])
        if inside.size >= 2:
            rows[-1][2] = rows[-1][5] = 60.0 / float(np.median(np.diff(inside)))
    known = [row[2] for row in rows if row[2] > 0.0]
    for row in rows:                 # a run of one beat: the tempo of the others
        if row[2] <= 0.0:
            row[2] = row[5] = known[0] if known else 120.0
    return np.asarray(rows, dtype=np.float64)


def plain_document(document, app_version: str = "") -> dict:
    """The JAMS-mxl-sbx1 document of another program's JAMS document (no Mixlyzer sandbox): the beats of its first
    ``beat`` annotation (its values the places in the bar: 1 a downbeat; none: 4/4 from the first beat, as the
    app reads a grid without bars), else of its ``beat_position``; tempo rows made of them, one a run of bars of one
    length, each its beats' BPM; the keys of its first ``key_mode`` (a mode as its key signature's major or minor
    key by its tonic chord, D dorian A minor; "N" no key); the phrases of its first segment annotation
    (_SEGMENT_NAMESPACES), the labels Mixlyzer has a phrase for (intro, verse, chorus ...; _SEGMENT_LABELS), the
    others left a gap; no CUE points or JumpCUEs; no audio named. JamsFormatError where it has no beats, or a
    value JAMS does not allow."""
    document = _obj(document, "the file")
    meta = _obj(document.get("file_metadata", {}), "file_metadata")
    annotations = [a for a in _list(document.get("annotations", []), "annotations") if isinstance(a, dict)]

    def first(*namespaces) -> Optional[dict]:
        for namespace in namespaces:
            for a in annotations:
                if a.get("namespace") == namespace:
                    return a
        return None

    # the beats and their downbeats
    beat = first("beat")
    if beat is not None:
        obs = _observations(beat, "beat")
        places = [_place(v, "beat value") for _t, _d, v in obs]
    else:
        beat = first("beat_position")
        obs = _observations(beat, "beat_position")
        places = [_place(_obj(v, "beat_position value").get("position"), "beat_position position")
                  for _t, _d, v in obs]
    order = sorted(range(len(obs)), key=lambda i: obs[i][0])
    beats = np.asarray([obs[i][0] for i in order], dtype=np.float64)
    places = [places[i] for i in order]
    _need(beats.size >= 2, "beat: fewer than two beats (the beatgrid is required)")
    _need(bool(np.all(np.diff(beats) > 0.0)), "beat: two at one time")
    # bars where the places count beats in them (a place past 1); all 1 or none (a beat tracker's file): none told
    downs = np.asarray([i for i, p in enumerate(places) if p == 1], dtype=np.int64)
    if downs.size == 0 or not any(p is not None and p > 1 for p in places):
        downs = np.arange(0, beats.size, 4, dtype=np.int64)
    duration = _time(meta.get("duration", 0.0) or 0.0, "duration")
    if duration <= float(beats[-1]):
        duration = float(beats[-1] + (beats[-1] - beats[-2]))
    rows = _plain_rows(beats, downs, duration)

    # the keys, each to the next one's start (or the track's end) where its own length says nothing
    key_obs = sorted(_observations(first("key_mode"), "key_mode"), key=lambda o: o[0])
    keys = []
    for i, (t, d, v) in enumerate(key_obs):
        key = _plain_key(v)
        end = t + d if d > 0.0 else (key_obs[i + 1][0] if i + 1 < len(key_obs) else duration)
        if key is not None and end > t:
            keys.append([float(key[0]), 1.0 if key[1] else 0.0, t, min(end, duration)])

    # the phrases
    segments = first(*_SEGMENT_NAMESPACES)
    phrases = [Phrase(t, t + d, label) for t, d, v in _observations(segments, "segment")
               if d > 0.0 and (label := _segment_label(v)) is not None]
    phrases = assigned_phrases(normalize_phrase_segments(phrases, min_time=0.0, max_time=duration))

    out = jams_document(
        beats=beats, tempo_segments=rows, key_segments=np.asarray(keys, dtype=np.float64).reshape(-1, 4),
        phrases=phrases, cue_points=[], jump_cues=[], duration_sec=duration,
        title=str(meta.get("title") or ""), artist=str(meta.get("artist") or ""),
        album=str(meta.get("release") or ""), path=None, file_size=0, uid=None,
        audio=AudioPacketHash("0" * 64, 0, "", 0, "", ""), total_samples=None, app_version=app_version)
    out["sandbox"][SANDBOX].pop("file")      # no audio named: the file's is not known
    return out


def read_any_jams(text) -> JamsMarks:
    """The marks of a JAMS file's text: a JAMS-mxl-sbx1 one's (read_jams, strictly), another program's through
    plain_document."""
    document = _parse(text, strict=False)
    if is_mixlyzer_document(document):
        return read_jams(text)                # read strictly
    return marks_from_document(plain_document(document))
