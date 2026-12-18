"""Help > About: its version line, and Enter in the notices' find field finding, not closing the window."""
import unittest

from unit.ui_tests.qt_env import APP

from PySide6 import QtCore, QtTest, QtWidgets

from system.version import version_text
from ui.windows.about_dialog import AboutDialog


class AboutDialogTests(unittest.TestCase):
    def setUp(self):
        self.dialog = AboutDialog()
        self.dialog.show()
        APP.processEvents()

    def tearDown(self):
        self.dialog.close()
        self.dialog.deleteLater()
        APP.processEvents()

    def test_the_version_shown(self):
        texts = [label.text() for label in self.dialog.findChildren(QtWidgets.QLabel)]
        self.assertTrue(any(version_text() in text for text in texts))

    def test_enter_in_the_find_field_finds_and_keeps_the_window(self):
        self.dialog.tabs.setCurrentIndex(1)
        APP.processEvents()
        field = self.dialog.find_edit
        field.setFocus()
        field.setText("License")
        QtTest.QTest.keyClick(field, QtCore.Qt.Key_Return)
        APP.processEvents()
        self.assertTrue(self.dialog.isVisible())
        self.assertTrue(self.dialog.notices_box.textCursor().hasSelection())


if __name__ == "__main__":
    unittest.main()
