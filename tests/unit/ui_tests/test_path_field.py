"""A path setting's Browse…: a pick inside the app's resources or folder written relative to them, any other absolute;
the dialog started where the field points."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from unit.ui_tests.qt_env import APP  # noqa: F401  (the QApplication)

from PySide6 import QtWidgets

from system.resource_paths import project_root
from ui.config import path_field
from ui.config.path_field import PathKind, path_row, setting_text


class PathFieldTests(unittest.TestCase):
    def test_a_pick_inside_the_app_written_relative(self):
        inside = project_root() / "assets" / "sound" / "click.wav"
        self.assertEqual(setting_text(str(inside)), "assets/sound/click.wav")

    def test_a_pick_elsewhere_written_absolute(self):
        with tempfile.TemporaryDirectory() as folder:
            picked = os.path.join(folder, "my.xml")
            self.assertEqual(setting_text(picked), str(Path(picked).resolve()))

    def test_the_dialog_starts_where_the_field_points(self):
        # relative: from the app's resources; a file not there yet: its nearest folder that is
        self.assertEqual(path_field._start("assets/sound/click.wav"), str(project_root() / "assets" / "sound" /
                                                                          "click.wav"))
        self.assertEqual(path_field._start("assets/weights/not_there.npz"), str(project_root() / "assets" /
                                                                                "weights"))

    def test_browse_fills_the_field_and_typing_stays(self):
        edit = QtWidgets.QLineEdit("typed/by/hand.wav")
        row = path_row(edit, PathKind.OPEN, "WAV path", "WAV files (*.wav)")
        self.assertIn(edit, row.findChildren(QtWidgets.QLineEdit))
        button = row.findChild(QtWidgets.QPushButton)
        picked = str(project_root() / "assets" / "sound" / "click.wav")
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(picked, "")):
            button.click()
        self.assertEqual(edit.text(), "assets/sound/click.wav")
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=("", "")):
            button.click()                      # cancelled: the field as it was
        self.assertEqual(edit.text(), "assets/sound/click.wav")


if __name__ == "__main__":
    unittest.main()
