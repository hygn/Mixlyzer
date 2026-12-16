"""After the chain (migration.chain): what the app makes again from the audio or from its own rules, made with the
app's code as it is, for every track of a migrated library. Not a version's step: it writes this app's form only
(core.library, core.analysis_library), so it changes with the app and is never fixed.

- library.db: every table of this app's; each track's readings and the search keys (core.search.reading), and its
  rows made from its stored marks (core.library.segments.track_index: the BPM, the key, the segment tables);
- {uid}.npz: the overview and the loudness, where a track has none, measured from its audio file
  (analyzer.audio.wave_overview.measure_file, as the full analysis does); a file not found leaves it without;
- the thumbnails: where a track has none, from the cover its file holds.

It can run again after it was cut short (the chain runs it until it is done): what is there is kept.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from PySide6 import QtGui

from analyzer.audio.wave_overview import measure_file
from core.analysis_library.store import FeatureNPZStore
from core.analysis_library.stored import INDEX_BLOCKS, INDEX_KEYS, WAVE, index_marks, loudness_arrays
from core.library import thumbnails
from core.library.db import LibraryDB
from core.library.segments import track_index
from core.library.version import DB_FILENAME
from core.tags.reader import cover_data
from migration.chain import Reading
from migration.step import Report
from system.i18n import tr

# tracks whose audio is read at once (a stereo decode at 48 kHz and its STFT: about 0.5 GB for four 5-minute tracks)
AUDIO_THREADS = 4


@dataclass(frozen=True)
class FinishReport:
    tracks: int = 0
    overviews: int = 0            # measured now
    without_overview: int = 0     # left without (the audio file not found or not read)
    thumbnails: int = 0           # made now


def _audio(path: str, overview: bool, cover: bool):
    """What the track's file gives: (overview, loudness, cover), None for each not asked or not given."""
    wave = loudness = picture = None
    if not os.path.isfile(path):
        return wave, loudness, picture
    if overview:
        try:
            wave, loudness = measure_file(path)
        except Exception as exc:
            print(f"[Migration] overview not measured: {exc}")
    if cover:
        try:
            picture = cover_data(path)
        except Exception:
            picture = None
    return wave, loudness, picture


def run(folder: str, report: Report, reading: Reading = Reading()) -> FinishReport:
    db = LibraryDB(os.path.join(folder, DB_FILENAME))
    if reading.languages is not None:
        db.reading_languages = list(reading.languages)
    if reading.han_run is not None:
        db.han_run = int(reading.han_run)
    db.connect()         # every table of this app's
    features = FeatureNPZStore(folder)
    try:
        tracks = [(row.uid, row.path) for row in db.list_all(order_by="uid ASC") if row.uid]
        have_thumb = thumbnails.thumbnail_uids(folder)
        todo = []
        for uid, path in tracks:
            stored = features.load_keys(uid, WAVE) if features.exists(uid) else None
            todo.append((uid, path, stored is not None and not all(k in stored for k in WAVE),
                         uid not in have_thumb))
        overviews = without = made = 0
        with ThreadPoolExecutor(AUDIO_THREADS, thread_name_prefix="migration-audio") as pool:
            jobs = [pool.submit(_audio, path, overview, thumb) if overview or thumb else None
                    for _uid, path, overview, thumb in todo]
            for i, ((uid, _path, overview, _thumb), job) in enumerate(zip(todo, jobs)):
                report(i / max(1, len(todo)), tr("Tracks: {done} / {total}").format(
                    done=f"{i:,}", total=f"{len(todo):,}"))
                wave, loudness, picture = job.result() if job is not None else (None, None, None)
                jobs[i] = None          # its arrays let go
                with db.tx():
                    db.refresh_readings(uid)
                    if features.exists(uid):
                        arrays = features.load(uid) if overview and wave is not None else None
                        if arrays is not None:
                            arrays.update(zip(WAVE, (wave.minmax, wave.minmax_ref, wave.bands, wave.bands_ref)))
                            arrays.update(loudness_arrays(loudness))
                            features.save(uid, arrays)
                            overviews += 1
                        marks = index_marks(features.load_keys(uid, INDEX_KEYS, INDEX_BLOCKS))
                        db.write_track_index(uid, track_index(*marks))
                without += overview and wave is None
                if picture is not None and thumbnails.save_thumbnail(folder, uid, QtGui.QImage.fromData(*picture)):
                    made += 1
        db.refresh_name_keys()
        db.conn.commit()
    finally:
        db.close()
    report(1.0, "")
    return FinishReport(len(tracks), overviews, without, made)
