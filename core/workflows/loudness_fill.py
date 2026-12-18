"""The library's Loudness column for the tracks analyzed before library.db held it: each track's loudness read from its
stored analysis (only that value decompressed) and written into library.db, once, after the start. A few tracks a job,
so the library's other jobs never wait long behind it; written every so many tracks, so a run cut short (the app
closed) keeps what it read, the rest read at the next start."""
from __future__ import annotations

from PySide6 import QtCore

from core.analysis_library import jobs as analysis_jobs
from core.library import jobs

READ_TRACKS = 32        # a job's tracks (each some 1 - 13 ms, the file's headers read)
WRITE_TRACKS = 512      # read, then written (the snapshot read again once for them)


class LoudnessFill(QtCore.QObject):
    """One run, started once (``start``): the tracks without a loudness listed, read a few a job, written."""

    def __init__(self, library, parent=None) -> None:
        """``library``: the library's owner (core.library.service)."""
        super().__init__(parent)
        self._library = library
        self._started = False
        self._left: list[str] = []
        self._read: dict[str, float] = {}

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._library.read(jobs.tracks_without_loudness, done=self._listed, failed=self._failed)

    def _listed(self, uids) -> None:
        self._left = list(uids or ())
        if self._left:
            print(f"[Library] loudness to read from {len(self._left)} stored analyses")
        self._next()

    def _next(self) -> None:
        if len(self._read) >= WRITE_TRACKS or (self._read and not self._left):
            values, self._read = self._read, {}
            self._library.write(jobs.set_loudness, values, done=lambda _snapshot: self._next(), failed=self._failed)
            return
        if not self._left:
            return
        batch, self._left = self._left[:READ_TRACKS], self._left[READ_TRACKS:]
        self._library.read(analysis_jobs.loudness_of, batch, done=self._got, failed=self._failed)

    def _got(self, values) -> None:
        self._read.update(values or {})
        self._next()

    def _failed(self, exc: Exception) -> None:
        """The run ends (the rest read at the next start)."""
        self._left, self._read = [], {}
        print(f"[Library] loudness not filled: {exc}")
