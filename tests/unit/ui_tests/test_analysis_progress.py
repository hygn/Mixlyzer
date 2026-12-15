"""The status bar's analysis progress: counted in tracks over a batch, the other tasks' kinds left out, hidden when
the batch ends."""
import unittest

from unit.ui_tests.qt_env import APP, isolated  # noqa: F401  (the QApplication)

from core.workflows.event_bus import EventBus
from core.workflows.taskmanager import TIEUP_LOOKUP, taskmanager
from ui.widgets.analysis_progress import AnalysisProgress


def setUpModule():
    global _ISOLATION
    _ISOLATION = isolated()


def tearDownModule():
    _ISOLATION.close()


class AnalysisProgressTests(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        self.tasks = taskmanager(self.bus)
        self.w = AnalysisProgress(self.bus)

    def tearDown(self):
        self.w.deleteLater()

    def test_a_batch_counted_in_tracks(self):
        self.assertTrue(self.w.isHidden())
        a = self.tasks.addtask("a", "", 0.0)
        b = self.tasks.addtask("b", "", 0.0)
        self.assertFalse(self.w.isHidden())
        self.assertEqual(self.w.label.text(), "2 of 2 tracks left")
        self.tasks.updatetask(a.taskid, "", 0.5)
        self.assertEqual(self.w.bar.value(), AnalysisProgress.STEPS // 4)
        self.tasks.rmtask(a.taskid)
        self.assertEqual(self.w.label.text(), "1 of 2 tracks left")
        self.assertEqual(self.w.bar.value(), AnalysisProgress.STEPS // 2)
        c = self.tasks.addtask("c", "", 0.0)     # added while the batch runs: one more of it
        self.assertEqual(self.w.label.text(), "2 of 3 tracks left")
        self.tasks.rmtask(b.taskid, "failed")    # a failed one is finished too
        self.tasks.rmtask(c.taskid)
        self.assertTrue(self.w.isHidden())
        self.tasks.addtask("d", "", 0.0)         # the next batch starts from none
        self.assertEqual(self.w.label.text(), "1 of 1 track left")
        self.assertEqual(self.w.bar.value(), 0)

    def test_other_kinds_left_out(self):
        lookup = self.tasks.addtask("x", "", 0.0, kind=TIEUP_LOOKUP)
        self.tasks.updatetask(lookup.taskid, "", 0.5)
        self.assertTrue(self.w.isHidden())
        self.tasks.rmtask(lookup.taskid)
        self.assertTrue(self.w.isHidden())


if __name__ == "__main__":
    unittest.main()
