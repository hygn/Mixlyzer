"""Library tracks whose files are gone (AppWindow._on_track_files_missing): each asked about in turn, more coming
meanwhile joining them, the new paths written at once and only then asked again as they were."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.window import AppWindow
from core.workflows.analysis import MissingFile

APP = QApplication.instance() or QApplication([])


def _gone(uid, *, reanalyze=False, analysis=None, listener=None):
    return MissingFile(SimpleNamespace(uid=uid, path=f"old/{uid}.wav", title=uid), reanalyze, analysis, listener)


class MissingFilesTests(unittest.TestCase):
    def setUp(self):
        self.written, self.asked = [], []
        self.window = SimpleNamespace(_missing_files=[], _locating=False, written=self.written)
        self.window._write_new_paths = self.written.append

    def ask(self, answers):
        """The user's answers in turn ("" skip, None skip the rest, a path); each answer's call recorded."""
        answers = list(answers)

        def ask(track, *, more):
            self.asked.append((track.uid, more))
            return answers.pop(0)

        self.window._ask_new_path = ask

    def test_each_asked_then_written_at_once(self):
        self.ask(["new/a.wav", "", "new/c.wav"])
        AppWindow._on_track_files_missing(self.window, [_gone("a"), _gone("b"), _gone("c")])
        self.assertEqual(self.asked, [("a", 2), ("b", 1), ("c", 0)])
        (located,) = self.written
        self.assertEqual([(item.track.uid, path) for item, path in located], [("a", "new/a.wav"), ("c", "new/c.wav")])
        self.assertEqual((self.window._missing_files, self.window._locating), ([], False))

    def test_more_while_asked_join_and_skip_all_ends_the_wait(self):
        def ask(track, *, more):
            self.asked.append(track.uid)
            if track.uid == "a":       # another request's gone files told while the box is open
                AppWindow._on_track_files_missing(self.window, [_gone("x"), _gone("y")])
                return "new/a.wav"
            return None                # skip the rest

        self.window._ask_new_path = ask
        AppWindow._on_track_files_missing(self.window, [_gone("a"), _gone("b")])
        self.assertEqual(self.asked, ["a", "b"])
        self.assertEqual(len(self.written), 1)                         # one write, the second request's joined
        self.assertEqual((self.window._missing_files, self.window._locating), ([], False))

    def test_asked_again_as_they_were_once_written(self):
        calls = []
        deck = lambda r: None   # noqa: E731
        window = SimpleNamespace(
            library=SimpleNamespace(write=lambda job, moves, done, failed: done({"r": "refused"})),
            bus=SimpleNamespace(sig_rekordbox_sync_requested=SimpleNamespace(emit=lambda full: calls.append(("xml",)))),
            _sync_rekordbox_track=lambda uid: calls.append(("xml", uid)),
            _load=lambda path: calls.append(("load", path)),
            reanalyze_files=lambda paths, analysis: calls.append(("reanalyze", paths, analysis)),
            analyze_files=lambda paths: calls.append(("analyze", paths)))
        located = [(_gone("a", reanalyze=True, analysis={"bpm_min": 90}), "A"), (_gone("b", reanalyze=True), "B"),
                   (_gone("c", reanalyze=True, analysis={"bpm_min": 90}), "C"), (_gone("d", listener=deck), "D"),
                   (_gone("e"), "E"), (_gone("r"), "R")]
        with mock.patch("app.window.QtWidgets.QMessageBox.warning") as warned:
            AppWindow._write_new_paths(window, located)
        warned.assert_called_once()                                    # the refused one said, not asked again
        self.assertEqual(calls, [("xml",), ("load", "D"), ("reanalyze", ["A", "C"], {"bpm_min": 90}),
                                 ("reanalyze", ["B"], None), ("analyze", ["E"])])


if __name__ == "__main__":
    unittest.main()
