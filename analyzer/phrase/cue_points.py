"""The CUE points the analysis sets: at phrase starts / ends by each label's rule, and AutoCUE's (where the LEAD_IN
ends, an early first downbeat, or 0:00), as analyzer.music.marks.CuePoint."""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from analyzer.music.beat_geometry import downbeat_times
from analyzer.music.marks import CuePoint, Phrase
from analyzer.settings import CueRule, CuePointRules

_DEDUP_TIME_EPSILON_SEC = 1e-3
AUTOCUE_LABELS = ("AUTOCUE", "LEAD_IN_OUT")    # AutoCUE's point (add_autocue_cue_point)


def phrase_cue_points(phrases: list[Phrase] | None, beat_times: Any, tempo_segments: Any,
                      rules: CuePointRules, autocue: str) -> list[CuePoint]:
    """The CUE points of the phrases: each label's rule, and with AutoCUE on CUE points (``autocue`` "cue_point") its
    start, then the track's limits (``limit_cue_points``)."""
    points = build_phrase_cue_points(phrases, rules.by_label)
    if autocue == "cue_point":
        points = add_autocue_cue_point(points, autocue_time_sec(phrases, beat_times, tempo_segments),
                                       lead_in_end=lead_in_end_sec(phrases) is not None)
    return limit_cue_points(points, rules, beat_times, tempo_segments)


def _append_unique(parts: list[str], value: object) -> None:
    text = str(value or "").strip()
    if text and text not in parts:
        parts.append(text)


def merge_coincident(points: list[CuePoint]) -> list[CuePoint]:
    """The points in time order (``id`` orders points at one time; None: their place in ``points``), those within a
    millisecond of each other one (their labels and comments joined, the first one's colour), renumbered."""
    if not points:
        return []
    rows = sorted(enumerate(points), key=lambda item: (float(item[1].time_sec),
                                                       item[0] if item[1].id is None else int(item[1].id)))
    merged: list[tuple[float, list[str], list[str], int]] = []
    for _index, point in rows:
        time_sec = float(point.time_sec)
        if merged and abs(merged[-1][0] - time_sec) <= _DEDUP_TIME_EPSILON_SEC:
            _append_unique(merged[-1][1], point.label)
            _append_unique(merged[-1][2], point.comment)
            continue
        labels: list[str] = []
        comments: list[str] = []
        _append_unique(labels, point.label)
        _append_unique(comments, point.comment)
        merged.append((time_sec, labels, comments, int(point.color_idx or 0)))
    return [CuePoint(time_sec=time_sec, label="/".join(labels), comment=" / ".join(comments), color_idx=color,
                     id=index)
            for index, (time_sec, labels, comments, color) in enumerate(merged)]


def build_phrase_cue_points(phrases: list[Phrase] | None, rules: Mapping[str, CueRule]) -> list[CuePoint]:
    """CUE points at phrase starts / ends by the rule of each phrase's label
    (``rules``: uppercase label -> analyzer.settings.CueRule). In a run of phrases of
    one label, a boundary between two of them gets its start / end only when it is
    one of the rule's ``same_label_first`` from the run's start or ``same_label_last``
    from its end. Named after the label (the end: ``<LABEL>_OUT``)."""
    rows: list[Phrase] = []
    for phrase in phrases or []:
        try:
            start = float(phrase.start)
            end = float(phrase.end)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            continue
        rows.append(Phrase(start, end, str(phrase.label or "").strip().upper()))
    rows.sort(key=lambda phrase: phrase.start)

    # each phrase's place in its run of one label, and the run's length
    place = [0] * len(rows)
    length = [1] * len(rows)
    for i in range(1, len(rows)):
        if rows[i].label == rows[i - 1].label:
            place[i] = place[i - 1] + 1
    for i in range(len(rows) - 2, -1, -1):
        if rows[i].label == rows[i + 1].label:
            length[i] = length[i + 1]
        else:
            length[i] = place[i] + 1

    def kept(rule: CueRule, boundary: int, run: int) -> bool:
        """Boundary ``boundary`` of a run of ``run`` phrases (0 its start, ``run`` its end, between them the
        boundaries inside it)."""
        if boundary in (0, run):
            return True
        return boundary <= int(rule.same_label_first) or boundary >= run - int(rule.same_label_last)

    points: list[CuePoint] = []
    for i, phrase in enumerate(rows):
        label = phrase.label
        rule = rules.get(label)
        if rule is None:
            continue
        if rule.at_start and kept(rule, place[i], length[i]):
            points.append(CuePoint(id=len(points), time_sec=phrase.start, label=label,
                                   comment=f"{label.title()} start"))
        if rule.at_end and kept(rule, place[i] + 1, length[i]):
            points.append(CuePoint(id=len(points), time_sec=phrase.end, label=f"{label}_OUT",
                                   comment=f"{label.title()} end"))
    return merge_coincident(points)


def _bar_positions(times: list[float], beat_times: Any, tempo_segments: Any) -> list[float] | None:
    """Each time's place in bars on the grid's downbeats (past either end at the nearest bar's length); None without
    two downbeats."""
    try:
        beats = np.asarray(beat_times, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    beats = np.sort(beats[np.isfinite(beats)])
    downbeats = downbeat_times(beats, tempo_segments) if beats.size else None
    if downbeats is None:
        return None
    downbeats = np.asarray(downbeats, dtype=float).reshape(-1)
    downbeats = np.unique(downbeats[np.isfinite(downbeats)])
    if downbeats.size < 2:
        return None
    first, last = downbeats[1] - downbeats[0], downbeats[-1] - downbeats[-2]
    positions = []
    for t in times:
        if t < downbeats[0]:
            positions.append(float((t - downbeats[0]) / first))
        elif t > downbeats[-1]:
            positions.append(float(downbeats.size - 1 + (t - downbeats[-1]) / last))
        else:
            positions.append(float(np.interp(t, downbeats, np.arange(downbeats.size, dtype=float))))
    return positions


def limit_cue_points(points: list[CuePoint], rules: CuePointRules, beat_times: Any = None,
                     tempo_segments: Any = None) -> list[CuePoint]:
    """``points`` within the track's limits (analyzer.settings.CuePointRules): at most ``max_points``, none closer
    than ``min_gap_bars`` on the grid's bars (no grid: no gap kept). AutoCUE's point is kept first; the others are
    taken by ``priority`` (a point at several labels' boundaries by its first), of one priority the earlier first
    (``drop_from`` "later") or the later, each only while it fits. Renumbered in time order."""
    max_points, min_gap = int(rules.max_points), int(rules.min_gap_bars)
    if not points or (max_points <= 0 and min_gap <= 0):
        return points
    order = {label: rank for rank, label in enumerate(rules.priority)}

    def rank(point: CuePoint) -> int:
        parts = str(point.label or "").split("/")
        if any(part in AUTOCUE_LABELS for part in parts):
            return -1
        return min(order.get(part.removesuffix("_OUT"), len(order)) for part in parts)

    times = [float(point.time_sec) for point in points]
    bars = _bar_positions(times, beat_times, tempo_segments) if min_gap > 0 else None
    later_first = rules.drop_from == "earlier"
    taken: list[int] = []
    for i in sorted(range(len(points)), key=lambda i: (rank(points[i]), -times[i] if later_first else times[i])):
        if rank(points[i]) >= 0:
            if 0 < max_points <= len(taken):
                continue
            if bars is not None and any(abs(bars[i] - bars[j]) < min_gap - 1e-6 for j in taken):
                continue
        taken.append(i)
    return merge_coincident([points[i] for i in sorted(taken)])


def lead_in_end_sec(phrases: list[Phrase] | None) -> float | None:
    """Where the song's LEAD_IN (its first phrase, when labelled so) ends."""
    rows = []
    for phrase in phrases or []:
        try:
            rows.append((float(phrase.start), float(phrase.end), str(phrase.label or "").strip().upper()))
        except (TypeError, ValueError):
            continue
    if not rows:
        return None
    start, end, label = min(rows)
    if label != "LEAD_IN" or not (math.isfinite(end) and end > start):
        return None
    return end


def autocue_time_sec(
    phrases: list[Phrase] | None,
    beat_times: Any = None,
    tempo_segments: Any = None,
) -> float:
    """Choose the automatic start cue, even when there is no ``LEAD_IN``.

    A detected lead-in still wins.  Without one, a downbeat less than one beat
    from the start is treated as a short pre-roll and used as the cue.  If the
    first available downbeat is later (or cannot be found), the track has
    effectively started before the grid's first bar and 0:00 is the safest cue.
    """
    lead_in_end = lead_in_end_sec(phrases)
    if lead_in_end is not None:
        return float(lead_in_end)

    try:
        beats = np.asarray(beat_times, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        beats = np.empty(0, dtype=float)
    beats = np.sort(beats[np.isfinite(beats) & (beats >= 0.0)])

    downbeats = downbeat_times(beats, tempo_segments)
    if downbeats is None:
        return 0.0
    downbeats = np.asarray(downbeats, dtype=float).reshape(-1)
    downbeats = np.sort(downbeats[np.isfinite(downbeats) & (downbeats >= 0.0)])
    if downbeats.size == 0:
        return 0.0
    first_downbeat = float(downbeats[0])
    if first_downbeat <= _DEDUP_TIME_EPSILON_SEC:
        return first_downbeat

    # The early grid is the most faithful measure for a possible start pre-roll.
    # Fall back to the tempo segment when too few beat marks are available.
    positive_diffs = np.diff(beats[:9])
    positive_diffs = positive_diffs[np.isfinite(positive_diffs) & (positive_diffs > 0.0)]
    beat_duration = float(np.median(positive_diffs)) if positive_diffs.size else math.nan
    if not math.isfinite(beat_duration):
        try:
            segments = np.asarray(tempo_segments, dtype=float)
            if segments.ndim == 1:
                segments = segments.reshape(1, -1)
            candidates = [
                row for row in segments
                if row.size >= 3 and row[0] <= first_downbeat < row[1]
                and math.isfinite(float(row[2])) and float(row[2]) > 0.0
            ]
            if candidates:
                beat_duration = 60.0 / float(candidates[0][2])
        except (TypeError, ValueError):
            pass

    if math.isfinite(beat_duration) and first_downbeat < beat_duration:
        return first_downbeat
    return 0.0


def add_autocue_cue_point(points: list[CuePoint], time_sec: float, *, lead_in_end: bool = False) -> list[CuePoint]:
    """Add the selected AutoCUE position, merging a coincident phrase cue."""
    point = CuePoint(id=len(points), time_sec=float(time_sec), label="LEAD_IN_OUT" if lead_in_end else "AUTOCUE",
                     comment="Lead-in end" if lead_in_end else "AutoCUE")
    return merge_coincident([*points, point])
