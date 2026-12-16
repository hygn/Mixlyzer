"""Library version 0.1.0 made 0.7.0's: its tracks table keyed by the uid, each {uid}.npz written in 0.7.0's form.

Each track's marks are kept as the user's: the beats, the tempo rows (given the track's meter), the keys, the JumpCUEs
(a cue two pairs share made one; the letters the user saw kept, given again by time where they are no slots').
v0.1.0 kept no automatic copy beside them, so none is made (the optimizers learn only where the two differ, and a
copy of the marks would say they agree). The phrases and CUE points, which v0.1.0 had not, are empty (Reanalyze makes
them); the overview and the loudness are migration.finish's (from the audio).
"""
from __future__ import annotations

import os
import sqlite3

import numpy as np

from migration.step import StepContext, StepReport
from migration.versions.v0_1_0 import form as v0_1_0
from migration.versions.v0_7_0 import form

OLD_TRACKS = "tracks_v0_1_0"        # v0.1.0's table while its rows are copied


def _tracks(db_path: str) -> list[tuple[str, str]]:
    """``tracks`` made 0.7.0's, its rows kept: v0.1.0's renamed, 0.7.0's made, the rows copied, the old one dropped,
    in one transaction (v0.1.0's library.db holds no other table that could refer to it). (uid, path) of each."""
    con = sqlite3.connect(db_path, isolation_level=None)
    try:
        if v0_1_0.tracks_keyed_by_path(con):
            con.execute("BEGIN;")
            try:
                con.execute(f'ALTER TABLE tracks RENAME TO "{OLD_TRACKS}";')
                con.execute(form.TRACKS_SQL)
                old = [row[1] for row in con.execute(f'PRAGMA table_info("{OLD_TRACKS}");')]
                columns = ", ".join(c for c in form.TRACK_COLUMNS if c in old)
                con.execute(f'INSERT INTO tracks ({columns}) SELECT {columns} FROM "{OLD_TRACKS}" '
                            "WHERE uid IS NOT NULL AND uid != '';")
                con.execute(f'DROP TABLE "{OLD_TRACKS}";')
                con.execute("COMMIT;")
            except BaseException:
                con.execute("ROLLBACK;")
                raise
        return [(str(uid), str(path)) for uid, path in con.execute("SELECT uid, path FROM tracks ORDER BY uid;")]
    finally:
        con.close()


def _groups(pairs) -> list[form.Group]:
    """The JumpCUE pairs as the graph's groups: the cues at one point made one (its letter the earliest letter
    given there), the groups the cues the pairs join; the letters kept where they are one slot each, else given by
    time."""
    by_point: dict[float, v0_1_0.Cue] = {}
    for pair in pairs:
        for cue in pair:
            point = float(np.float32(cue.point))
            kept = by_point.get(point)
            if kept is None or (cue.label and (not kept.label or cue.label < kept.label)):
                by_point[point] = cue
    points = sorted(by_point)
    parent = {p: p for p in points}

    def root(p: float) -> float:
        while parent[p] != p:
            p = parent[p]
        return p
    for a, b in pairs:
        ra, rb = root(float(np.float32(a.point))), root(float(np.float32(b.point)))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    labels = [by_point[p].label for p in points]
    if any(len(x) != 1 or x not in form.LETTERS for x in labels) or len(set(labels)) != len(labels):
        labels = list(form.LETTERS[:len(points)])
    members: dict[float, list[form.Cue]] = {}
    for p, label in zip(points, labels):
        cue = by_point[p]
        members.setdefault(root(p), []).append(form.Cue(label, label, cue.start, cue.end, cue.point))
    return [form.Group(tuple(cues), i % form.COLOR_PRESETS) for i, (_r, cues) in enumerate(sorted(members.items()))]


def _convert(old: v0_1_0.Analysis) -> dict:
    return form.analysis_arrays(duration=old.duration, sample_rate=old.sample_rate, beats=old.beats,
                                tempo=form.tempo_rows(old.tempo_rows, old.meter), key_rows=old.key_rows,
                                jump_groups=_groups(old.jump_pairs))


def run(ctx: StepContext) -> StepReport:
    ctx.report(0.0, "library.db")
    tracks = _tracks(os.path.join(ctx.folder, form.DB_FILENAME))
    converted, notes = 0, []
    for i, (uid, _path) in enumerate(tracks):
        if i % 10 == 0:
            ctx.report(i / max(1, len(tracks)), f"{i} / {len(tracks)}")
        target = form.analysis_file(ctx.folder, uid)
        if form.is_written(target):
            converted += 1
            continue
        kept = ctx.set_aside(os.path.basename(target))       # the v0.1.0 file kept in the backup
        if kept is None:
            notes.append(f"{uid}: no stored analysis")
            continue
        try:
            form.write_analysis(target, _convert(v0_1_0.read_analysis(kept)))
        except (OSError, ValueError, KeyError) as exc:
            notes.append(f"{uid}: not converted, kept in the backup ({exc})")
            continue
        converted += 1
    return StepReport(tracks=len(tracks), converted=converted, not_converted=len(tracks) - converted,
                      notes=tuple(notes))
