"""The deck's header (key, time, BPM, phrase) drawn for a track as it loads, the deck stopped: no playhead report
comes then to draw it, so the last one, drawn with the track before, stayed (its key and time left)."""
import unittest
from unittest import mock

from unit.ui_tests.qt_env import APP  # noqa: F401  (the QApplication)

import numpy as np

from ui.pane import MainPane


class HeaderOnLoadTests(unittest.TestCase):
    def test_a_track_loaded_draws_the_header_at_the_playhead(self):
        pane = mock.MagicMock()
        pane.current_time = 12.5
        pane._key_segments = np.array([[0.0, 100.0, 3.0]])
        MainPane._on_features(pane)
        pane._on_time.assert_called_once_with(12.5)


if __name__ == "__main__":
    unittest.main()
