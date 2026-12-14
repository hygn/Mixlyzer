"""Labels show their text as it is (ui.widgets.plain_text): a text holding a tag is not read as rich text by a label,
a message box, the title and path labels; a label written as rich text stays so; a tooltip of data is escaped
(ui.widgets.tooltips.plain). The image the texts name is a file of the test's own."""
import os
import shutil
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from ui.deck.track_info_panel import MarqueeLabel  # noqa: E402
from ui.widgets import plain_text, tooltips  # noqa: E402
from ui.widgets.elided_label import ElidedLabel  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
IMAGE_HEIGHT = 200


class PlainTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plain_text.install()
        cls.folder = tempfile.mkdtemp(prefix="plain-text-test-")
        image = QtGui.QImage(360, IMAGE_HEIGHT, QtGui.QImage.Format_RGB32)
        image.fill(0xFF0000)
        path = os.path.join(cls.folder, "image.png")
        image.save(path)
        cls.text = f'<img src="{path}">'

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def _plain(self, label) -> None:
        self.assertLess(label.sizeHint().height(), IMAGE_HEIGHT // 2)      # the tag's letters, not its image
        self.assertEqual(label.textFormat(), QtCore.Qt.PlainText)           # one not shown yet: from its size on

    def test_the_text_would_be_read_as_rich_text(self):
        self.assertTrue(QtGui.Qt.mightBeRichText(self.text))

    def test_a_label_shows_a_tag_as_text(self):
        parent = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(parent)
        made, later, child = QtWidgets.QLabel(self.text), QtWidgets.QLabel(), QtWidgets.QLabel(self.text, parent)
        layout.addWidget(made)
        layout.addWidget(later)
        self.assertEqual(made.textFormat(), QtCore.Qt.PlainText)           # from its place in the window on
        parent.show()
        app.processEvents()
        later.setText(self.text)
        for label in (made, later, child, QtWidgets.QLabel(self.text)):
            self._plain(label)
        parent.close()

    def test_a_message_box_shows_a_tag_as_text(self):
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Title", self.text)
        box.setInformativeText(self.text)
        box.show()
        app.processEvents()
        labels = [label for label in box.findChildren(QtWidgets.QLabel) if label.text()]
        self.assertEqual(len(labels), 2)
        for label in labels:
            self._plain(label)
        box.close()

    def test_the_title_and_path_labels(self):
        self._plain(MarqueeLabel(self.text))
        self.assertEqual(ElidedLabel(self.text).textFormat(), QtCore.Qt.PlainText)

    def test_a_label_written_as_rich_text_stays(self):
        label = QtWidgets.QLabel()
        label.setTextFormat(QtCore.Qt.RichText)
        label.setText("<b>bold</b>")
        label.show()
        app.processEvents()
        self.assertEqual(label.textFormat(), QtCore.Qt.RichText)
        label.close()

    def test_a_tooltip_of_data_is_escaped(self):
        tip = tooltips.plain(self.text + "\nsecond line")
        self.assertNotIn("<img", tip)
        self.assertIn("&lt;img", tip)
        self.assertIn("<br>", tip)
        self.assertTrue(QtGui.Qt.mightBeRichText(tip))                    # read as rich text: the escapes shown
        self.assertEqual(tooltips.plain(""), "")


if __name__ == "__main__":
    unittest.main()
