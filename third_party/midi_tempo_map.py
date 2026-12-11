"""A track's beatgrid as a DAW reads it: a Standard MIDI File (format 0, one track, no notes) holding the tempo map,
the time signatures and the keys, for the Export tab's DAW Tempo Map. The audio dropped at the DAW's start (bar 1)
lines up with it.

- Each beat is a quarter note. The beats are the stored ones (the editor's grid): a tempo event wherever the tempo
  so far would put the next beat more than TOLERANCE_SEC away from it, so a steady stretch is one event, a ramp one
  a beat, and no beat ends up further than that from its place (each new tempo measured from where the file has
  the beat, not from where it should be: the error never adds up).
- Before the first beat, beats of the first beat's length are counted back to the audio's start; what is left at
  the start joins the beat after it (one beat 0.5 to 1.5 of the first's long), or is a beat of its own when it is
  half a beat or more. A first beat closer to the start than half a beat is a short beat: its tempo is fast.
- A bar starts at each downbeat (analyzer.music.beat_geometry.downbeat_beat_indices: the tempo rows' time
  signatures, the bars as the editor shows them): a time signature event wherever the bar's length in beats
  changes (a bar of 3 at a junction, a 7/4 row); the beats before the first downbeat whole bars of the first bar's
  length, a shorter one first (a pickup).
- Each key change (the key rows, moved by the audio's key shift) a key signature event (sharps or flats, major or
  minor; an enharmonic key the one with fewer accidentals, F# major as 6 sharps) and a marker naming it as the main
  screen does ("Am (8A)").
- The beats counted back to the start and the ones after the last are the file's only (MIDI's grid starts at its
  start and goes on to its end): a text event at the grid's first beat and one at its last (FIRST_BEAT_TEXT,
  LAST_BEAT_TEXT; a DAW shows no text event) say where the track's beats are, so midi_document reads back the
  track's beats alone.
- Texts in UTF-8 (the track's name, the markers)."""
from __future__ import annotations

import struct
from typing import Optional

import numpy as np

from analyzer.music.beat_geometry import downbeat_beat_indices
from analyzer.music.key_names import KEY_DISPLAY_LABELS, key_accidentals

PPQ = 960                    # ticks per quarter note (per beat)
TOLERANCE_SEC = 0.0001       # how far the file's beat may be from the grid's before a new tempo event
_MAX_TEMPO_US = 0xFFFFFF     # a tempo event's 24 bits (a beat of 16.8 s)
FIRST_BEAT_TEXT = b"Mixlyzer: first beat"
LAST_BEAT_TEXT = b"Mixlyzer: last beat"
# events at one tick in this order: the name, the bar, the tempo, the key, its marker, the beats' bounds
_ORDER = {0x03: 0, 0x58: 1, 0x51: 2, 0x59: 3, 0x06: 4, 0x01: 5}


class TempoMapError(ValueError):
    """The track has no beatgrid to write (fewer than two beats)."""


def _vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes((0xFF, kind)) + _vlq(len(data)) + data


def beat_points(beats) -> tuple[np.ndarray, int]:
    """The file's beats in seconds (the beats counted back to the audio's start, then the grid's) and the index of
    the grid's first beat among them."""
    grid = np.sort(np.asarray(beats, dtype=float).ravel())
    grid = grid[np.isfinite(grid)]
    if grid.size < 2:
        raise TempoMapError("fewer than two beats")
    first, period = float(grid[0]), float(grid[1] - grid[0])
    if period <= 0:
        raise TempoMapError("the first two beats at one time")
    before = int(np.floor(first / period + 1e-9)) if first > 0 else 0
    pre = [first - k * period for k in range(before, 0, -1)]
    pre = [p for p in pre if p > 0]
    if pre and pre[0] < 0.5 * period:
        pre = pre[1:]              # the sliver at the start joins the next beat
    points = np.concatenate(([0.0] if first > 0 else [], pre, grid))
    return points, len(points) - grid.size


def tempo_events(points: np.ndarray) -> list[tuple[int, int]]:
    """(tick, microseconds a beat) where the tempo changes, so each beat is within TOLERANCE_SEC of its point."""
    events: list[tuple[int, int]] = []
    at, tempo = 0.0, None             # where the file has beat i, the tempo in force
    for i in range(points.size - 1):
        nxt = float(points[i + 1])
        if tempo is None or abs(at + tempo / 1e6 - nxt) > TOLERANCE_SEC:
            tempo = int(min(_MAX_TEMPO_US, max(1, round((nxt - at) * 1e6))))
            events.append((i * PPQ, tempo))
        at += tempo / 1e6
    return events


def bar_events(grid_first: int, beats, tempo_segments) -> list[tuple[int, int]]:
    """(tick, beats in the bar) where the bar's length changes: a bar from each downbeat (the last as long as the one
    before it), the beats before the first downbeat whole bars of the first bar's length, a shorter one first."""
    downs = sorted(int(d) + grid_first for d in downbeat_beat_indices(beats, tempo_segments))
    if not downs:
        return [(0, 4)]
    bars = [(a, b - a) for a, b in zip(downs, downs[1:])]
    bars.append((downs[-1], bars[-1][1] if bars else 4))
    first = bars[0][1]
    short = downs[0] % first
    lead = ([(0, short)] if short else []) + [(short + k * first, first) for k in range(downs[0] // first)]
    events: list[tuple[int, int]] = []
    for start, length in lead + bars:
        length = max(1, min(255, int(length)))
        if not events or events[-1][1] != length:
            events.append((start * PPQ, length))
    return events


def _tick_of(seconds: float, points: np.ndarray) -> int:
    """The tick at ``seconds`` (between beats in proportion; past the last at its tempo)."""
    if seconds >= points[-1]:
        last = float(points[-1] - points[-2])
        beat = (points.size - 1) + (seconds - points[-1]) / last
    else:
        beat = float(np.interp(seconds, points, np.arange(points.size)))
    return int(round(beat * PPQ))


def key_events(key_segments, points: np.ndarray) -> list[tuple[int, int]]:
    """(tick, key: pitch + 12 * minor) at each key change."""
    rows = np.asarray(key_segments, dtype=float).reshape(-1, 4) if np.size(key_segments) else np.empty((0, 4))
    rows = rows[np.all(np.isfinite(rows[:, :3]), axis=1)]
    events: list[tuple[int, int]] = []
    for pitch, minor, start, _end in rows[np.argsort(rows[:, 2], kind="stable")]:
        key = int(pitch) % 12 + 12 * int(bool(minor))
        if not events or events[-1][1] != key:
            events.append((_tick_of(max(0.0, float(start)), points), key))
    return events


def midi_tempo_map(beats, tempo_segments, key_segments, title: str = "", duration_sec: float = 0.0,
                   speed: float = 1.0, semitones: int = 0) -> bytes:
    """The Standard MIDI File of a track's beats, tempo rows ([start, end, bpm, inizio, ts_num, bpm_end]) and key
    rows ([pitch, minor, start, end]); ``duration_sec`` (0: unknown) ends its track after the audio's end.
    ``speed``: the audio played that many times as fast (time-stretched, the Export tab's rendering): every time
    divided by it, every tempo multiplied (the bars, counted in beats, as they are). ``semitones``: the audio's key
    shifted by that many (the Export tab's rendering): every key moved by them, its mode kept. TempoMapError
    without a beatgrid."""
    if not speed > 0:
        raise ValueError("speed must be positive")
    points, grid_first = beat_points(np.asarray(beats, dtype=float) / speed)
    if np.size(key_segments):
        key_segments = np.asarray(key_segments, dtype=float).reshape(-1, 4) * (1.0, 1.0, 1.0 / speed, 1.0 / speed)
        key_segments[:, 0] += int(semitones)       # key_events takes the pitch class (mod 12)
    duration_sec = float(duration_sec) / speed
    events: list[tuple[int, bytes]] = []
    if title:
        events.append((0, _meta(0x03, title.encode("utf-8"))))
    for tick, length in bar_events(grid_first, beats, tempo_segments):
        events.append((tick, _meta(0x58, bytes((length, 2, 24, 8)))))
    for tick, tempo in tempo_events(points):
        events.append((tick, _meta(0x51, tempo.to_bytes(3, "big"))))
    for tick, key in key_events(key_segments, points):
        events.append((tick, _meta(0x59, struct.pack(">bB", key_accidentals(key), int(key >= 12)))))
        events.append((tick, _meta(0x06, KEY_DISPLAY_LABELS[key].encode("utf-8"))))
    events.append((grid_first * PPQ, _meta(0x01, FIRST_BEAT_TEXT)))
    events.append(((points.size - 1) * PPQ, _meta(0x01, LAST_BEAT_TEXT)))
    events.sort(key=lambda e: (e[0], _ORDER[e[1][1]]))
    end = max([(points.size - 1) * PPQ] + [t for t, _ in events]
              + ([_tick_of(duration_sec, points)] if duration_sec > 0 else []))
    body, previous = bytearray(), 0
    for tick, data in events:
        body += _vlq(tick - previous) + data
        previous = tick
    body += _vlq(end - previous) + _meta(0x2F, b"")
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, PPQ)
    return header + b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


# ---------------------------------------------------------------------------------------------------------------------
# Reading: a Standard MIDI File's tempo map (a DAW's, or the one above) as a JAMS-mxl-sbx1 document, which
# third_party.jams.read_jams' path takes from there (the import of an analysis)

MAX_FILE_BYTES = 16 << 20      # a tempo map is a few kB; a song's notes a few MB
MAX_BEATS = 200_000            # as JAMS-mxl's observations (third_party.jams.MAX_OBSERVATIONS)
_RAMP_EVENTS = 3               # tempo events a beat apart, this many or more in a row: one ramp (as the writer writes it)
_SAME_TEMPO = 1e-3             # steady rows this close in tempo, under one meter: one row (the writer's corrections)


class MidiFormatError(ValueError):
    """The bytes are not a Standard MIDI File this reads, or hold no tempo map to take."""


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise MidiFormatError(what)


def _read_vlq(data: bytes, at: int, end: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        _need(at < end, "a variable-length number past its chunk")
        byte = data[at]
        at += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, at
    raise MidiFormatError("a variable-length number over 4 bytes")


def _meta_events(data: bytes) -> tuple[int, list[tuple[int, int, bytes]], int]:
    """(ticks per quarter note, every meta event (tick, kind, data) of every track by tick, the last track's end
    tick). Notes, controllers and SysEx are read past."""
    _need(len(data) <= MAX_FILE_BYTES, "the file: too large")
    _need(data[:4] == b"MThd" and len(data) >= 14, "not a Standard MIDI File")
    length, fmt, ntracks, division = struct.unpack(">IHHH", data[4:14])
    _need(length >= 6 and fmt in (0, 1) and ntracks >= 1, "not a format 0 or 1 Standard MIDI File")
    _need(not division & 0x8000 and division > 0, "time in SMPTE frames: not read")
    at, events, end_tick = 8 + length, [], 0
    for _ in range(ntracks):
        _need(at + 8 <= len(data), "a track missing")
        kind, size = data[at:at + 4], struct.unpack(">I", data[at + 4:at + 8])[0]
        at += 8
        stop = at + size
        _need(stop <= len(data), "a track past the file's end")
        if kind != b"MTrk":          # another chunk: read past, as the standard says
            at = stop
            continue
        tick, status = 0, 0
        while at < stop:
            delta, at = _read_vlq(data, at, stop)
            tick += delta
            _need(at < stop, "an event past its track")
            byte = data[at]
            if byte == 0xFF:
                _need(at + 2 <= stop, "a meta event past its track")
                meta = data[at + 1]
                size_, at = _read_vlq(data, at + 2, stop)
                _need(at + size_ <= stop, "a meta event past its track")
                events.append((tick, meta, data[at:at + size_]))
                at += size_
                status = 0
                if meta == 0x2F:
                    break
            elif byte in (0xF0, 0xF7):
                size_, at = _read_vlq(data, at + 1, stop)
                _need(at + size_ <= stop, "a SysEx event past its track")
                at += size_
                status = 0
            else:
                if byte & 0x80:
                    status = byte
                    at += 1
                _need(status & 0x80 and status < 0xF0, "a data byte without a status")
                at += 1 if status & 0xF0 in (0xC0, 0xD0) else 2
                _need(at <= stop, "a channel event past its track")
        end_tick = max(end_tick, tick)
        at = stop
    events.sort(key=lambda e: e[0])
    return division, events, end_tick


def midi_document(data: bytes, app_version: str = "") -> dict:
    """The JAMS-mxl-sbx1 document (third_party.jams) of a Standard MIDI File's tempo map: a beat at each beat of
    its time signatures (a quarter note under 4/4, an eighth under 6/8) from its start to its end, the bars as they
    say, the tempo rows made from its tempo events (a run of them a beat apart, a ramp), the keys of its key
    signatures; no phrases, CUE points or JumpCUEs; no audio named. Without a tempo event, 120 BPM; without a time
    signature, 4/4 (the standard's). The beats between the writer's first and last beat texts alone where it has
    them (the ones before and after are the file's, not the track's). MidiFormatError for another file, or one of fewer than two beats."""
    from third_party.jams import jams_document      # imported here: third_party.jams imports nothing of this
    ppq, events, end_tick = _meta_events(bytes(data))
    tempos = [(t, int.from_bytes(d, "big")) for t, k, d in events if k == 0x51 and len(d) == 3]
    if not tempos:
        tempos = [(0, 500_000)]          # none: 120 BPM, as the standard says
    _need(all(us > 0 for _t, us in tempos), "a tempo of 0 microseconds a quarter note")
    meters = [(t, d[0], 2 ** d[1]) for t, k, d in events if k == 0x58 and len(d) >= 2 and d[0] >= 1 and d[1] <= 6]
    keys = [(t, struct.unpack(">b", d[:1])[0], d[1]) for t, k, d in events if k == 0x59 and len(d) == 2]
    name = next((d for t, k, d in events if k == 0x03), b"").decode("utf-8", "replace")
    first_tick = next((t for t, k, d in events if k == 0x01 and d == FIRST_BEAT_TEXT), None)
    last_tick = next((t for t, k, d in events if k == 0x01 and d == LAST_BEAT_TEXT), None)

    # the time of each tick: the tempo events integrated (one before the first: its tempo from the start)
    if tempos[0][0] > 0:
        tempos.insert(0, (0, tempos[0][1]))
    tempos = [e for i, e in enumerate(tempos) if i + 1 == len(tempos) or tempos[i + 1][0] != e[0]]   # the last at a tick
    starts = [0.0]
    for (t0, us0), (t1, _us1) in zip(tempos, tempos[1:]):
        starts.append(starts[-1] + (t1 - t0) * us0 / (ppq * 1e6))
    ticks_at = np.asarray([t for t, _us in tempos], dtype=np.int64)

    def seconds(tick: int) -> float:
        i = int(np.searchsorted(ticks_at, tick, side="right")) - 1
        return starts[i] + (tick - tempos[i][0]) * tempos[i][1] / (ppq * 1e6)

    # the beats and the bars: each meter from its event (4/4 before the first), its beats its denominator's notes
    if not meters or meters[0][0] > 0:
        meters.insert(0, (0, 4, 4))
    meters = [e for i, e in enumerate(meters) if i + 1 == len(meters) or meters[i + 1][0] != e[0]]
    # a first bar shorter than the next ones, alone under its meter: a pickup (as the writer writes one), its beats
    # the last of a bar of the next meter
    pickup = (len(meters) >= 2 and meters[0][2] == meters[1][2] and meters[0][1] < meters[1][1]
              and meters[1][0] - meters[0][0] == meters[0][1] * (ppq * 4 // meters[0][2]))
    beat_ticks, positions = [], []
    for i, (t0, num, den) in enumerate(meters):
        stop = meters[i + 1][0] if i + 1 < len(meters) else max(end_tick, t0 + 1)
        step = ppq * 4 // den
        _need(step > 0 and (ppq * 4) % den == 0, "a beat not a whole number of ticks")
        _need(len(beat_ticks) + (stop - t0) // step <= MAX_BEATS, f"more than {MAX_BEATS} beats")
        for k, tick in enumerate(range(t0, stop, step)):
            beat_ticks.append(tick)
            positions.append(meters[1][1] - num + k + 1 if pickup and i == 0 else k % num + 1)
    if pickup:
        meters = [(0, meters[1][1], meters[1][2])] + meters[2:]
    if first_tick is not None or last_tick is not None:     # the track's beats alone (the writer's texts)
        kept = [k for k, t in enumerate(beat_ticks) if (first_tick is None or t >= first_tick)
                and (last_tick is None or t <= last_tick)]
        beat_ticks, positions = [beat_ticks[k] for k in kept], [positions[k] for k in kept]
    _need(len(beat_ticks) >= 2, "fewer than two beats")
    beats = np.asarray([seconds(t) for t in beat_ticks], dtype=np.float64)
    duration = seconds(max(end_tick, beat_ticks[-1]))

    # the tempo rows: split where the meter or the tempo changes, a run of tempo events a beat apart one ramp
    meter_ticks = [t for t, _num, _den in meters]

    def meter_at(tick: int) -> tuple[int, int, int]:
        return meters[int(np.searchsorted(meter_ticks, tick, side="right")) - 1]

    def bpm(us: int, den: int) -> float:
        return 60e6 / us * den / 4.0
    cuts: list[tuple[int, Optional[tuple[int, int]]]] = []   # (tick, (first, last) tempo event of a ramp, or None)
    i = 0
    while i < len(tempos):
        j = i
        while j + 1 < len(tempos) and tempos[j + 1][0] - tempos[j][0] == ppq * 4 // meter_at(tempos[j][0])[2]:
            j += 1
        if j - i + 1 >= _RAMP_EVENTS:
            cuts.append((tempos[i][0], (i, j)))
            i = j + 1
        else:
            cuts.append((tempos[i][0], None))
            i += 1
    cuts += [(t, None) for t, _num, _den in meters]
    # the rows from the first beat (the first from the file's start: the beats' tempo before them) to the last
    cut_ticks = sorted({t for t, _r in cuts if beat_ticks[0] < t <= beat_ticks[-1]} | {beat_ticks[0]})
    ramps = {t: r for t, r in cuts if r is not None}
    down_idx = [k for k, p in enumerate(positions) if p == 1]
    rows = []
    for c, tick in enumerate(cut_ticks):
        end = cut_ticks[c + 1] if c + 1 < len(cut_ticks) else None
        _t0, num, den = meter_at(tick)
        ti = int(np.searchsorted(ticks_at, tick, side="right")) - 1
        start_s = seconds(tick) if c else 0.0
        end_s = seconds(end) if end is not None else duration
        if end_s <= start_s:
            continue
        ramp = ramps.get(tick)
        if ramp is not None:
            first_bpm, last_bpm = bpm(tempos[ramp[0]][1], den), bpm(tempos[ramp[1]][1], den)
        else:
            first_bpm = last_bpm = bpm(tempos[ti][1], den)
        # inizio: the row's first downbeat, else the last before it, else the first after it
        lo = int(np.searchsorted(beats, start_s, side="left"))
        after = [k for k in down_idx if k >= lo]
        before = [k for k in down_idx if k < lo]
        ref = after[0] if after and beats[after[0]] < end_s else before[-1] if before else after[0] if after else lo
        row = [start_s, end_s, first_bpm, float(beats[min(ref, beats.size - 1)]), float(num), last_bpm]
        last = rows[-1] if rows else None
        if (last is not None and ramp is None and last[2] == last[5] and last[4] == row[4]
                and abs(row[2] / last[2] - 1.0) <= _SAME_TEMPO):
            # one steady row: its tempo the beats' over it
            inside = beats[(beats >= last[0]) & (beats < end_s)]
            if inside.size >= 2:
                last[2] = last[5] = 60.0 * (inside.size - 1) / float(inside[-1] - inside[0])
            last[1] = end_s
            continue
        rows.append(row)
    rows = np.asarray(rows, dtype=np.float64)
    written = np.flatnonzero(np.asarray(positions) == 1)
    rebuilt = downbeat_beat_indices(beats, rows)
    _need(np.array_equal(written[written >= rebuilt[0]] if rebuilt.size else written, rebuilt),
          "its bars do not fit its tempo rows (a time signature event inside a bar)")
    key_rows = []
    for i, (tick, sf, minor) in enumerate(keys):
        _need(-7 <= sf <= 7 and minor in (0, 1), "a key signature out of range")
        pitch = (7 * sf + (9 if minor else 0)) % 12
        start = seconds(tick)
        stop = seconds(keys[i + 1][0]) if i + 1 < len(keys) else duration
        if stop > start:
            key_rows.append([float(pitch), float(minor), start, stop])
    from analyzer.audio.decoder import AudioPacketHash     # the document's type; no file is read
    document = jams_document(
        beats=beats, tempo_segments=rows, key_segments=np.asarray(key_rows, dtype=np.float64).reshape(-1, 4),
        phrases=[], cue_points=[], jump_cues=[], duration_sec=duration, title=name, artist="", album="",
        path=None, file_size=0, uid=None, audio=AudioPacketHash("0" * 64, 0, "", 0, "", ""), total_samples=None,
        app_version=app_version)
    document["sandbox"]["mixlyzer"].pop("file")      # no audio named: the file's is not known
    return document
