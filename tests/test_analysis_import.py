"""Import Analysis to a file (core.workflows.analysis_import): the file through the analysis queue, the marks written
once it is in the library (its uid), said and dropped when it is not analyzed."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from core.workflows.analysis_import import AnalysisImport

APP = QApplication.instance() or QApplication([])


class AnalysisImportTests(unittest.TestCase):
    def setUp(self):
        self.asked, self.writes, self.said = [], [], []
        workflow = SimpleNamespace(analyze_files=lambda paths, then: self.asked.append((paths, then)))
        library = SimpleNamespace(write=lambda job, *args, done, failed: self.writes.append(args))
        bus = SimpleNamespace(sig_rekordbox_sync_track_requested=None, sig_track_analysis_replaced=None)
        patcher = mock.patch("core.workflows.analysis_import.settings_store.current",
                             return_value=SimpleNamespace(libconfig=SimpleNamespace(sync_stored_analysis=False)))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.importer = AnalysisImport(workflow=workflow, library=library, bus=bus, status_callback=self.said.append)

    def test_written_once_in_the_library(self):
        marks = {"beats": "the file's"}
        self.importer.request("song.wav", marks)
        self.assertEqual(self.writes, [])                       # nothing before the queue answers
        (paths, then), = self.asked
        self.assertEqual(paths, ["song.wav"])
        then("u1")
        self.assertEqual(self.writes, [("u1", marks, False)])

    def test_not_analyzed_said_nothing_written(self):
        self.importer.request("song.wav", {})
        self.asked[0][1](None)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.said, ["Not imported: song.wav could not be analyzed."])


if __name__ == "__main__":
    unittest.main()
