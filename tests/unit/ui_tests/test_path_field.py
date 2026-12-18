"""A path setting's Browse…: a pick inside the app's resources or folder written relative to them, any other absolute;
the dialog started where the field points."""
import os
import tempfile
import unittest
from unittest import mock

from unit.ui_tests.qt_env import APP  # noqa: F401  (the QApplication)

from PySide6 import QtWidgets

from system import os_support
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
            self.assertEqual(setting_text(picked), os.path.abspath(picked))

    def test_a_pick_elsewhere_kept_as_spelled(self):
        # a mapped drive, a subst drive or a link leading elsewhere (realpath's answer): the picked spelling is
        # written, never where it leads (no link made: the system's answer is stood in for)
        with tempfile.TemporaryDirectory() as folder:
            picked = os.path.join(folder, "rekordbox.xml")
            real = os.path.realpath
            leads = os.path.join(folder, "share", "rekordbox.xml")
            with mock.patch.object(path_field.os.path, "realpath",
                                   side_effect=lambda p: leads if p == os.path.abspath(picked) else real(p)):
                self.assertEqual(setting_text(picked), os.path.abspath(picked))

    def test_a_pick_leading_into_the_app_written_relative(self):
        # the app run from a subst drive: its root is resolved, the picked path is not; where it leads decides
        with tempfile.TemporaryDirectory() as folder:
            picked = os.path.join(folder, "assets", "sound", "click.wav")
            real = os.path.realpath
            inside = str(project_root() / "assets" / "sound" / "click.wav")
            with mock.patch.object(path_field.os.path, "realpath",
                                   side_effect=lambda p: inside if p == os.path.abspath(picked) else real(p)):
                self.assertEqual(setting_text(picked), "assets/sound/click.wav")

    @unittest.skipUnless(os_support.IS_WINDOWS, "Windows' paths take any case")
    def test_inside_in_another_case(self):
        picked = str(project_root() / "assets" / "sound" / "click.wav").upper()
        self.assertEqual(setting_text(picked).lower(), "assets/sound/click.wav")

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
