"""The questions' buttons (ui.widgets.ask): each labelled with what it does, the value of the one pressed returned,
Cancel / Esc None, Enter the default; without Cancel, Esc the action named for it; the input dialogs' OK labelled
with its action. And the rule kept: no Yes / No box, no QMessageBox.question, no unlabelled QInputDialog in the
interface's code."""
import pathlib
import re
import unittest

from unit.ui_tests.qt_env import APP  # noqa: F401  (offscreen Qt, one QApplication)

from PySide6 import QtCore, QtWidgets

from ui.widgets import ask

ROOT = pathlib.Path(__file__).resolve().parents[3]


def answer(press):
    """``press(box)`` run on the dialog once it is shown (the next event loop turn)."""
    def run():
        box = QtWidgets.QApplication.activeModalWidget()
        press(box)
    QtCore.QTimer.singleShot(0, run)


def button(box, text):
    return next(b for b in box.buttons() if b.text() == text)


class AskTests(unittest.TestCase):
    def test_the_buttons_say_what_they_do(self):
        seen = []

        def press(box):
            seen.extend(b.text() for b in box.buttons())
            button(box, "Skip Existing Files").click()
        answer(press)
        value = ask.choose(None, "Export", "There already", [("Overwrite", "o"), ("Skip Existing Files", "s")])
        self.assertEqual(value, "s")
        self.assertEqual(sorted(seen), sorted(["Overwrite", "Skip Existing Files", "Cancel"]))
        self.assertFalse(any(t in ("Yes", "No", "&Yes", "&No") for t in seen))

    def test_cancel_and_the_default(self):
        answer(lambda box: box.escapeButton().click())
        self.assertFalse(ask.confirm(None, "Delete", "Delete it?", "Delete"))
        answer(lambda box: self.assertEqual(box.defaultButton().text(), "Cancel") or box.defaultButton().click())
        self.assertFalse(ask.confirm(None, "Delete", "Delete it?", "Delete"))
        answer(lambda box: box.defaultButton().click())
        self.assertTrue(ask.confirm(None, "Sync", "Sync now?", "Sync", default=True))

    def test_without_cancel_esc_takes_the_named_action(self):
        answer(lambda box: box.escapeButton().click())
        value = ask.choose(None, "Unsaved", "Save?", [("Save", True), ("Don't Save", False)], default=0,
                           cancel=False, escape=1)
        self.assertIs(value, False)

    def test_the_input_dialogs_ok_says_what_it_does(self):
        def press(dialog):
            self.assertIn("Rename", [b.text() for b in dialog.findChildren(QtWidgets.QPushButton)])
            dialog.setTextValue("New name")
            dialog.accept()
        answer(press)
        self.assertEqual(ask.text(None, "Rename Playlist", "Name:", "Rename", "Old"), "New name")
        answer(lambda dialog: dialog.reject())
        self.assertIsNone(ask.item(None, "Restore", "Backup:", ["a", "b"], "Restore…"))


class NoYesNoBoxesTests(unittest.TestCase):
    """A button names its action (Delete, Overwrite, Don't Save), never Yes / No: no box of standard Yes / No buttons
    and no input dialog with a bare OK in the interface's code (the questions go through ui.widgets.ask)."""

    FORBIDDEN = re.compile(r"QMessageBox\.(question\b|Yes\b|No\b|YesToAll\b|NoToAll\b)|StandardButton\.(Yes|No)\b"
                           r"|QDialogButtonBox\.(Yes|No)\b|QInputDialog\.get\w+\(")

    def test_none_left(self):
        found = []
        for folder in ("app", "ui", "views", "core"):
            for path in (ROOT / folder).rglob("*.py"):
                for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if self.FORBIDDEN.search(line.split("#", 1)[0]):
                        found.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
