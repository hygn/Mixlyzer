"""An image a view draws on a thread (the global thread pool), handed back to the GUI thread with what it was drawn
from: the main view's detail preview, the overview's waveform (each some 20 - 70 ms of NumPy a track, which the GUI
would otherwise wait for at every track load and every phrase edit). The view keeps the source it asked for last and
drops an answer for another."""
from __future__ import annotations

import traceback
from typing import Callable

import numpy as np
from PySide6 import QtCore

# RGB Phrase's colours (the main view's chunks and preview, the overview) drawn again once the phrases' edits pause
# this long: edits in a row (a nudge's key held) draw only the last, the phrase strip following each at once
PHRASE_EDIT_SETTLE_MS = 150


class ImageAnswer(QtCore.QObject):
    """A view's: ``drawn(source, image)``, ``image`` None when the drawing failed."""
    drawn = QtCore.Signal(object, object)


class _ImageJob(QtCore.QRunnable):
    def __init__(self, answer: ImageAnswer, source, draw: Callable[[], np.ndarray]) -> None:
        super().__init__()
        self.answer = answer
        self.source = source
        self.draw = draw

    def run(self) -> None:
        image = None
        try:
            image = self.draw()
        except Exception:
            traceback.print_exc()
        try:
            self.answer.drawn.emit(self.source, image)
        except RuntimeError:    # the view is gone (the app quitting)
            pass


def draw_on_thread(answer: ImageAnswer, source, draw: Callable[[], np.ndarray]) -> None:
    """``draw()`` on a thread of the pool, its image to ``answer.drawn`` with ``source``. ``draw`` reads only what it
    was given (no model, no settings: they may change meanwhile)."""
    QtCore.QThreadPool.globalInstance().start(_ImageJob(answer, source, draw))
