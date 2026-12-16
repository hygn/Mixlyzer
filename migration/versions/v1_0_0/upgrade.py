"""Library version 0.7.0 made 1.0.0's: library.db as it is, each {uid}.npz written again with the release's schema
(1, 0), its arrays unchanged; the 0.7.0 file kept in the backup.
"""
from __future__ import annotations

import os
import sqlite3

from migration.step import StepContext, StepReport
from migration.versions.v1_0_0 import form


def _uids(db_path: str) -> list[str]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return [str(uid) for (uid,) in con.execute("SELECT uid FROM tracks ORDER BY uid;")]
    finally:
        con.close()


def run(ctx: StepContext) -> StepReport:
    ctx.report(0.0, "library.db")
    uids = _uids(os.path.join(ctx.folder, form.DB_FILENAME))
    converted, notes = 0, []
    for i, uid in enumerate(uids):
        if i % 10 == 0:
            ctx.report(i / max(1, len(uids)), f"{i} / {len(uids)}")
        target = form.analysis_file(ctx.folder, uid)
        if form.is_written(target):
            converted += 1
            continue
        kept = ctx.set_aside(os.path.basename(target))       # the 0.7.0 file kept in the backup
        if kept is None:
            notes.append(f"{uid}: no stored analysis")
            continue
        try:
            form.write_analysis(target, form.stamped(form.read_arrays(kept)))
        except (OSError, ValueError, KeyError) as exc:
            notes.append(f"{uid}: not converted, kept in the backup ({exc})")
            continue
        converted += 1
    return StepReport(tracks=len(uids), converted=converted, not_converted=len(uids) - converted,
                      notes=tuple(notes))
