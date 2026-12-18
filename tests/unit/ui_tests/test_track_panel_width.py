"""The track panel's tabs fit its least width (LibraryWidget.TRACK_PANEL_MIN_WIDTH) in every language, on the app's
own fonts and theme, with the vertical scroll bar shown: their fields scroll down, never sideways (a field, a button
or a note wider than the panel is cut)."""
import unittest

from unit.ui_tests.qt_env import APP, isolated
from unit.ui_tests.test_export_tempo_map import _Library

from PySide6 import QtWidgets

from core.analysis_library.stored import StoredAnalysis
from core.settings.config import default_cfg
from core.workflows.event_bus import EventBus
from system import i18n
from ui.fonts import load_fonts_and_set_global
from ui.theme import apply_theme

_ISOLATION = None
_APP_LOOK = None


def setUpModule():
    global _ISOLATION, _APP_LOOK
    _ISOLATION = isolated()
    _APP_LOOK = (APP.font(), APP.styleSheet(), APP.palette(), APP.style().objectName(), i18n.language())
    load_fonts_and_set_global(APP)
    apply_theme(APP)


def tearDownModule():
    font, sheet, palette, style, language = _APP_LOOK
    i18n.install(language)
    APP.setStyleSheet(sheet)
    APP.setStyle(style)
    APP.setPalette(palette)
    APP.setFont(font)
    _ISOLATION.close()


def panels():
    from ui.library.tabs.edit_song import EditTrackPanel
    from ui.library.tabs.export import ExportTrackPanel
    from ui.library.tabs.sync import SyncTrackPanel
    from ui.library.tabs.tieup_editor import TieupPanel
    from ui.library.tabs.track_search_index import SearchIndexPanel
    bus, library, cfg = EventBus(), _Library(StoredAnalysis(duration_sec=8.0)), default_cfg()
    return {
        "Edit": EditTrackPanel(bus=bus, library=library),
        "Index": SearchIndexPanel(bus=bus, library=library, search_settings=lambda: cfg.searchconfig),
        "Tie-ups": TieupPanel(bus=bus, library=library, settings=lambda: cfg.searchconfig, to_versions=lambda: False),
        "Export": ExportTrackPanel(library),
        "Sync": SyncTrackPanel(library, model=None, bus=bus, tieup_language=lambda: "",
                               unapplied_edits=lambda _uid: False),
    }


class TrackPanelWidthTests(unittest.TestCase):
    def test_every_tab_fits_the_least_width_in_every_language(self):
        from ui.library.widget import LibraryWidget
        for language in i18n.LANGUAGES:
            i18n.install(language)
            for name, panel in panels().items():
                with self.subTest(language=language, tab=name):
                    area = panel.findChild(QtWidgets.QScrollArea)
                    room = LibraryWidget.TRACK_PANEL_MIN_WIDTH - area.verticalScrollBar().sizeHint().width()
                    self.assertLessEqual(area.widget().minimumSizeHint().width(), room)
                panel.deleteLater()


if __name__ == "__main__":
    unittest.main()
