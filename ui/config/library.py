import os
import threading

from PySide6 import QtCore, QtWidgets
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QFileDialog,
    QListWidget,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QWidget,
)

from core.tieups import web as tieup_web
from core.tieups.domain import EXPORT_PARTS, TITLE_LANGUAGES
from third_party import rekordbox_phrases
from ui.config.backups import build_backups_group
from ui.config.dialogs import LibrarySyncProgressDialog, RekordboxSyncProgressDialog
from ui.config.local_api import build_local_apps_page
from ui.config.path_field import PathKind, path_row
from ui.config.scroll import groups_page
from ui.widgets import ask, tooltips
from system.i18n import tr, tr_n
from system.os_support import path_key


def phrase_mood(dialog) -> int:
    return rekordbox_phrases.MOODS.get(str(dialog.cmb_rekordbox_phrase_mood.currentData() or "mid"),
                                       rekordbox_phrases.MOOD_MID)


def phrase_choices(dialog) -> dict[str, str]:
    """Each label's phrase as the combo boxes hold it (a combo not filled yet left out)."""
    return {label: str(combo.currentData() or "") for label, combo in dialog.rekordbox_phrase_combos.items()
            if combo.count()}


def set_phrase_choices(dialog, choices: dict[str, str]) -> None:
    """The label combo boxes filled with the mood's phrases, each set to ``choices``' where the mood has it, else the
    mood's default (rekordbox_phrases.phrase_map)."""
    mood = phrase_mood(dialog)
    mapping = rekordbox_phrases.phrase_map(mood, rekordbox_phrases.map_text(
        {**rekordbox_phrases.DEFAULT_MAP[mood], **choices}))
    for label, combo in dialog.rekordbox_phrase_combos.items():
        combo.blockSignals(True)
        combo.clear()
        for choice in rekordbox_phrases.CHOICES[mood]:
            name = rekordbox_phrases.choice_name(mood, choice)
            if choice == rekordbox_phrases.BY_RUN:
                name = tr("{verses}, the next one each run of verses").format(verses=name)
            combo.addItem(name, choice)
        combo.addItem(tr("Go on with the phrase before"), "")
        combo.setCurrentIndex(max(0, combo.findData(mapping[label])))
        combo.blockSignals(False)


def _tieup_language_combo(first: str) -> QtWidgets.QComboBox:
    """A choice of the language works' titles are written in: ``first`` (its value "") and TITLE_LANGUAGES, each by
    its name in itself."""
    combo = QtWidgets.QComboBox()
    combo.addItem(first, "")
    for tag, name in TITLE_LANGUAGES:
        combo.addItem(name, tag)
    return combo


def build_library_tab(dialog) -> None:
    """Settings > Library: its pages (General, Database, Backups, Rekordbox, Serato, Local Apps, Advanced)."""
    dialog.tab_lib = QWidget()
    dialog.ed_libpath = QtWidgets.QLineEdit()
    dialog.list_local_music_directories = QListWidget()
    dialog.list_local_music_directories.setSelectionMode(
        QtWidgets.QAbstractItemView.ExtendedSelection
    )
    dialog.list_local_music_directories.setMinimumHeight(100)
    dialog.btn_add_local_music_directory = QPushButton(tr("Add Folder…"))
    dialog.btn_remove_local_music_directory = QPushButton(tr("Remove"))
    dialog.lbl_local_music_directory_note = QLabel(
        tr("When this list is empty, the operating system's default Music folder is used.")
    )
    dialog.lbl_local_music_directory_note.setWordWrap(True)
    dialog.cb_write_log = QCheckBox(tr("Write log to file"))
    dialog.ed_logpath = QLineEdit()
    dialog.cb_rekordbox_sync = QCheckBox(tr("Sync with Rekordbox XML"))
    dialog.ed_rekordbox_xml_path = QLineEdit()
    dialog.sp_rekordbox_ramp_tolerance_ms = QDoubleSpinBox()
    dialog.sp_rekordbox_ramp_tolerance_ms.setRange(0.0, 20.0)
    dialog.sp_rekordbox_ramp_tolerance_ms.setDecimals(1)
    dialog.sp_rekordbox_ramp_tolerance_ms.setSingleStep(0.5)
    dialog.sp_rekordbox_ramp_tolerance_ms.setSuffix(" ms")
    dialog.sp_rekordbox_ramp_tolerance_ms.setToolTip(tr(
        "<p>Rekordbox has no tempo ramps: a ramp is written as steps of steady tempo. Smaller makes the steps "
        "finer.</p>"
    ))
    dialog.cb_rekordbox_comment_tieups = QCheckBox(tr("Tie-ups after the comment"))
    dialog.cb_rekordbox_comment_tieups.setToolTip(tr(
        "<p>Writes each track's comment in the XML with its song's tie-ups after it. The library's comment stays as "
        "it is.</p>"))
    dialog.btn_rekordbox_sync_now = QPushButton(tr("Sync Now"))
    dialog.lbl_log_note = QLabel(tr("Logging settings apply on next app launch."))
    dialog.lbl_log_note.setWordWrap(True)
    dialog.ed_libpath.setToolTip(
        tr("Choose the folder that holds the library's database and each track's stored analysis.")
    )
    dialog.list_local_music_directories.setToolTip(
        tr("Lists the root folders shown under Local Folders in the library browser.")
    )
    dialog.btn_add_local_music_directory.setToolTip(tr("Add a local music root folder."))
    dialog.btn_remove_local_music_directory.setToolTip(tr("Remove the selected root folders."))
    dialog.cb_write_log.setToolTip(tr("Write console output to a log file."))
    dialog.ed_logpath.setToolTip(tr("Choose the log file written when 'Write log to file' is on."))
    dialog.cb_rekordbox_sync.setToolTip(
        tr("Keep a Rekordbox XML file updated with the library's beat grids, keys and cues.")
    )
    dialog.ed_rekordbox_xml_path.setToolTip(
        tr("Choose the Rekordbox XML file to write. Import it in Rekordbox to use the analysis.")
    )
    dialog.btn_rekordbox_sync_now.setToolTip(
        tr("Save these settings and rebuild the whole XML from the library now.")
    )

    grp_library = QGroupBox(tr("Library"))
    f_library = QFormLayout(grp_library)
    f_library.addRow(tr("Library path"), path_row(dialog.ed_libpath, PathKind.FOLDER, tr("Library path")))
    local_box = QWidget()
    local_layout = QtWidgets.QVBoxLayout(local_box)
    local_layout.setContentsMargins(0, 0, 0, 0)
    local_layout.addWidget(dialog.list_local_music_directories)
    local_buttons = QtWidgets.QHBoxLayout()
    local_buttons.addWidget(dialog.btn_add_local_music_directory)
    local_buttons.addWidget(dialog.btn_remove_local_music_directory)
    local_buttons.addStretch(1)
    local_layout.addLayout(local_buttons)
    local_layout.addWidget(dialog.lbl_local_music_directory_note)
    f_library.addRow(tr("Local music folders"), local_box)
    dialog.cb_tieup_to_versions = QCheckBox(tr("Add a tie-up to the track's versions too"))
    dialog.cb_tieup_to_versions.setToolTip(tr(
        "<p>Adds a tie-up added in the Tie-ups tab to the track's other versions as well.</p>"))
    f_library.addRow(dialog.cb_tieup_to_versions)
    dialog.cb_tieup_lookup = QCheckBox(tr("Look up a new track's tie-ups"))
    dialog.cb_tieup_lookup.setToolTip(tr(
        "<p>After a new track's analysis, its tie-up is looked up in the theme song list made from Japanese "
        "Wikipedia that comes with the app, and the one found for certain is added. Nothing is sent.</p>"))
    f_library.addRow(dialog.cb_tieup_lookup)
    dialog.cb_tieup_web_search = QCheckBox(tr("Also look it up on Wikipedia"))
    dialog.cb_tieup_web_search.setToolTip(tr(
        "<p>A track the list has no tie-up for is looked up on Japanese Wikipedia and Wikidata. Its title and artist "
        "are sent there.</p>"))
    dialog.cb_tieup_work_names = QCheckBox(tr("Also look up the work's titles in other languages"))
    dialog.cb_tieup_work_names.setToolTip(tr(
        "<p>The list has only a work's Japanese title, so its titles in other languages are looked up on Wikidata. "
        "The work's Wikipedia page title is sent there.</p>"))
    for box in (dialog.cb_tieup_web_search, dialog.cb_tieup_work_names):
        row = QtWidgets.QHBoxLayout()
        row.addSpacing(24)
        row.addWidget(box)
        row.addStretch(1)
        f_library.addRow(row)
        dialog.cb_tieup_lookup.toggled.connect(box.setEnabled)
    dialog.btn_clear_tieup_cache = QPushButton(tr("Clear Web Lookup Cache"))
    dialog.btn_clear_tieup_cache.setToolTip(tr(
        "<p>Deletes the answers Wikipedia and Wikidata gave, kept for 30 days. Each track is looked up again the "
        "next time. The tie-ups already added stay.</p>"))
    dialog.lbl_tieup_cache = QLabel()
    cache_row = QtWidgets.QHBoxLayout()
    cache_row.addWidget(dialog.btn_clear_tieup_cache)
    cache_row.addWidget(dialog.lbl_tieup_cache, 1)
    f_library.addRow("", cache_row)
    dialog.cmb_tieup_language = _tieup_language_combo(tr("The interface's language"))
    dialog.cmb_tieup_language.setToolTip(tr(
        "<p>Choose the language a tie-up's work is shown in. The work's title in that language is shown where it "
        "has one, else another of its titles.</p>"))
    f_library.addRow(tr("Tie-up titles"), dialog.cmb_tieup_language)
    dialog.cmb_export_tieup_language = _tieup_language_combo(tr("As the tie-up titles"))
    dialog.cmb_export_tieup_language.setToolTip(tr(
        "<p>Choose the language of the tie-ups written after the comment, in the tags and the Rekordbox XML "
        "alike.</p>"))
    f_library.addRow(tr("Exported tie-ups"), dialog.cmb_export_tieup_language)
    # what else it writes of each tie-up (the work's title always): libconfig.export_tieup_parts, EXPORT_PARTS' order
    dialog.cb_export_tieup_parts = {}
    parts_row = QtWidgets.QHBoxLayout()
    for part, label in zip(EXPORT_PARTS, (tr("Start date"), tr("Role"), tr("Category"), tr("Detail"))):
        box = QCheckBox(label)
        box.setToolTip(tr("<p>Writes these after each tie-up's work title, in the tags and the Rekordbox XML alike. "
                          "Example: [Title (Anime, 2022) OP2, TV size]</p>") if part != "date" else
                       tr("<p>Writes the year the work began after its title, in the tags and the Rekordbox XML "
                          "alike. Example: [Title (2022) OP]</p>"))
        dialog.cb_export_tieup_parts[part] = box
        parts_row.addWidget(box)
    parts_row.addStretch(1)
    f_library.addRow("", parts_row)

    # library.db and the stored analyses ({uid}.npz) kept in agreement (core.library.jobs.save_edits / sync_index)
    dialog.cb_sync_stored_analysis = QCheckBox(tr("Update the library database when the editor saves"))
    dialog.cb_sync_stored_analysis.setToolTip(tr(
        "<p>When the editor saves, also writes the track's BPM, key and search tables into the library database.</p>"))
    dialog.btn_library_sync_now = QPushButton(tr("Sync Now"))
    dialog.btn_library_sync_now.setToolTip(tr(
        "<p>Rebuilds every track's BPM, key and search tables in the library database from its stored analysis. A "
        "BPM or key typed in the Edit Track tab is replaced too. Titles, artists, ratings and comments are not "
        "changed.</p>"))
    grp_database = QGroupBox(tr("Library database"))
    f_database = QFormLayout(grp_database)
    f_database.addRow(dialog.cb_sync_stored_analysis)
    f_database.addRow("", dialog.btn_library_sync_now)

    # the library packed into one file and restored from one (core.workflows.library_backup)
    dialog.btn_backup_library = QPushButton(tr("Back Up Library…"))
    dialog.btn_backup_library.setToolTip(tr(
        "<p>Packs the library into one file: its database, every track's stored analysis, the thumbnails, the "
        "search indexes, the settings, your shortcuts, MIDI mapping and retrained models. The music files "
        "themselves are not included.</p>"))
    dialog.btn_restore_library = QPushButton(tr("Restore Library…"))
    dialog.btn_restore_library.setToolTip(tr(
        "<p>Unpacks a backup into a new library folder and restarts Mixlyzer on it. The library in use now is kept "
        "as it is.</p>"))
    backup_buttons = QWidget()
    backup_row = QtWidgets.QHBoxLayout(backup_buttons)
    backup_row.setContentsMargins(0, 0, 0, 0)
    backup_row.addWidget(dialog.btn_backup_library)
    backup_row.addWidget(dialog.btn_restore_library)
    backup_row.addStretch(1)
    grp_backup = QGroupBox(tr("Backup"))
    f_backup = QFormLayout(grp_backup)
    f_backup.addRow(backup_buttons)

    grp_rekordbox = QGroupBox(tr("Rekordbox XML"))
    f_rekordbox = QFormLayout(grp_rekordbox)
    f_rekordbox.addRow(dialog.cb_rekordbox_sync)
    f_rekordbox.addRow(tr("XML path"), path_row(dialog.ed_rekordbox_xml_path, PathKind.SAVE, tr("XML path"),
                                                tr("Rekordbox XML (*.xml)")))
    f_rekordbox.addRow(tr("Tempo ramp tolerance"), dialog.sp_rekordbox_ramp_tolerance_ms)
    f_rekordbox.addRow(dialog.cb_rekordbox_comment_tieups)
    f_rekordbox.addRow("", dialog.btn_rekordbox_sync_now)

    grp_phrases = QGroupBox(tr("Rekordbox phrases"))
    grp_phrases.setToolTip(tr(
        "<p>Sets how the Sync tab writes the phrases into rekordbox's analysis: rekordbox's mood, and the phrase "
        "each label becomes.</p>"))
    f_phrases = QFormLayout(grp_phrases)
    dialog.cmb_rekordbox_phrase_mood = QtWidgets.QComboBox()
    for value, text in (("high", tr("High (Intro, Up, Down, Chorus, Outro)")),
                        ("mid", tr("Mid (Intro, Verse 1-6, Bridge, Chorus, Outro)")),
                        ("low", tr("Low (Intro, Verse 1-2, Bridge, Chorus, Outro)"))):
        dialog.cmb_rekordbox_phrase_mood.addItem(text, value)
    f_phrases.addRow(tr("Mood"), dialog.cmb_rekordbox_phrase_mood)
    dialog.rekordbox_phrase_combos = {}
    for label in rekordbox_phrases.LABELS:
        combo = QtWidgets.QComboBox()
        dialog.rekordbox_phrase_combos[label] = combo
        f_phrases.addRow(label, combo)      # stored data: the labels as they are
    dialog.cmb_rekordbox_phrase_mood.currentIndexChanged.connect(
        lambda _i: set_phrase_choices(dialog, phrase_choices(dialog)))

    grp_serato = QGroupBox(tr("Serato"))
    f_serato = QFormLayout(grp_serato)
    dialog.cmb_serato_hot_cues = QtWidgets.QComboBox()
    for value, text in (("jumpcues", tr("JumpCUEs (A-H in their slots)")),
                        ("cue_points", tr("CUE points (in time order)")),
                        ("both", tr("JumpCUEs, then CUE points in the slots left"))):
        dialog.cmb_serato_hot_cues.addItem(text, value)
    dialog.cmb_serato_hot_cues.setToolTip(tr(
        "<p>Sets what the Sync tab's Write Tags puts in Serato's 8 hot cues. Serato has no memory cues, so CUE "
        "points written there become hot cues.</p>"))
    dialog.cb_serato_keep_cues = QCheckBox(tr("Keep the file's Serato hot cues in the slots left"))
    dialog.cb_serato_keep_cues.setToolTip(tr(
        "<p>Keeps the hot cues set in Serato, and those written before, in the slots the written ones leave. Off: "
        "every hot cue is replaced.</p>"))
    dialog.cb_serato_bpm_lock = QCheckBox(tr("Lock the beatgrid"))
    dialog.cb_serato_bpm_lock.setToolTip(tr(
        "<p>Sets Serato's BPM lock, so Serato's analysis leaves the written beatgrid as it is.</p>"))
    f_serato.addRow(tr("Hot cues"), dialog.cmb_serato_hot_cues)
    f_serato.addRow(dialog.cb_serato_keep_cues)
    f_serato.addRow(dialog.cb_serato_bpm_lock)

    grp_advanced = QGroupBox(tr("Advanced"))
    f_advanced = QFormLayout(grp_advanced)
    f_advanced.addRow(dialog.cb_write_log)
    f_advanced.addRow(tr("Log path"), path_row(dialog.ed_logpath, PathKind.SAVE, tr("Log path"),
                                               tr("Log files (*.log *.txt)")))
    f_advanced.addRow(dialog.lbl_log_note)

    dialog.library_tabs = QTabWidget(dialog.tab_lib)
    dialog.library_tabs.addTab(groups_page(grp_library), tr("General"))
    dialog.library_tabs.addTab(groups_page(grp_database, grp_backup), tr("Database"))
    backups_page = groups_page(build_backups_group(dialog))
    dialog.library_tabs.addTab(backups_page, tr("Backups"))
    # read when shown (the files change while the dialog is closed)
    dialog.library_tabs.currentChanged.connect(
        lambda i: dialog.refresh_file_backups() if dialog.library_tabs.widget(i) is backups_page else None)
    dialog.library_tabs.addTab(groups_page(grp_rekordbox, grp_phrases), "Rekordbox")
    dialog.library_tabs.addTab(groups_page(grp_serato), tr("Serato"))
    dialog.library_tabs.addTab(groups_page(build_local_apps_page(dialog)), tr("Local Apps"))
    dialog.library_tabs.addTab(groups_page(grp_advanced), tr("Advanced"))
    root = QtWidgets.QVBoxLayout(dialog.tab_lib)
    root.addWidget(dialog.library_tabs)

    dialog.btn_rekordbox_sync_now.clicked.connect(dialog._sync_rekordbox_now)
    dialog.btn_library_sync_now.clicked.connect(dialog._sync_library_now)
    dialog._tieup_cache_cleared = _Cleared(dialog)
    dialog._tieup_cache_cleared.done.connect(dialog._on_tieup_cache_cleared)
    dialog.btn_clear_tieup_cache.clicked.connect(dialog._clear_tieup_cache)
    dialog.btn_backup_library.clicked.connect(dialog._backup_library)
    dialog.btn_restore_library.clicked.connect(dialog._restore_library)
    dialog.btn_add_local_music_directory.clicked.connect(dialog._browse_local_music_directory)
    dialog.btn_remove_local_music_directory.clicked.connect(
        dialog._remove_local_music_directories
    )
    dialog.tabs.addTab(dialog.tab_lib, tr("Library"))


class _Cleared(QtCore.QObject):
    """The web lookup's cache cleared on a thread of its own: how many answers, or the error."""
    done = QtCore.Signal(int, str)


class LibrarySettingsMixin:
    def _clear_tieup_cache(self) -> None:
        """Clear Web Lookup Cache: the answers kept deleted on a thread (a lookup may be writing the file)."""
        self.btn_clear_tieup_cache.setEnabled(False)
        self.lbl_tieup_cache.setText("")
        signal = self._tieup_cache_cleared.done

        def clear() -> None:
            try:
                signal.emit(tieup_web.clear_cache(), "")
            except Exception as exc:
                signal.emit(0, str(exc))

        threading.Thread(target=clear, name="TieupCacheClear", daemon=True).start()

    @QtCore.Slot(int, str)
    def _on_tieup_cache_cleared(self, count: int, error: str) -> None:
        self.btn_clear_tieup_cache.setEnabled(True)
        self.lbl_tieup_cache.setText(
            tr("The cache could not be cleared: {error}").format(error=error) if error
            else tr_n("{count} answer deleted.", "{count} answers deleted.", count).format(count=count))

    def _browse_local_music_directory(self) -> None:
        current = self.list_local_music_directories.currentItem()
        if current is not None:
            initial = current.text()
        else:
            initial = QtCore.QStandardPaths.writableLocation(
                QtCore.QStandardPaths.MusicLocation
            ) or str(os.path.join(os.path.expanduser("~"), "Music"))
        directory = QFileDialog.getExistingDirectory(
            self, tr("Add Local Music Folder"), os.path.expanduser(initial)
        )
        if directory:
            identity = path_key(os.path.realpath(os.path.abspath(directory)))
            existing = {
                path_key(os.path.realpath(os.path.abspath(
                    self.list_local_music_directories.item(row).text()
                )))
                for row in range(self.list_local_music_directories.count())
            }
            if identity not in existing:
                item = QtWidgets.QListWidgetItem(directory)
                item.setToolTip(tooltips.plain(directory))
                self.list_local_music_directories.addItem(item)

    def _remove_local_music_directories(self) -> None:
        for item in self.list_local_music_directories.selectedItems():
            self.list_local_music_directories.takeItem(
                self.list_local_music_directories.row(item)
            )

    def _set_local_music_directories(self, directories) -> None:
        self.list_local_music_directories.clear()
        for directory in directories or []:
            text = str(directory).strip()
            if not text:
                continue
            item = QtWidgets.QListWidgetItem(text)
            item.setToolTip(tooltips.plain(text))
            self.list_local_music_directories.addItem(item)

    def _get_local_music_directories(self) -> list[str]:
        return [
            self.list_local_music_directories.item(row).text().strip()
            for row in range(self.list_local_music_directories.count())
            if self.list_local_music_directories.item(row).text().strip()
        ]

    def _initialize_library_settings(self, bus) -> None:
        self._rekordbox_sync_dialog: RekordboxSyncProgressDialog | None = None
        self._rekordbox_progress_request = None   # the sync whose progress the dialog shows
        self._accept_next_library_sync = False    # Sync Now's save being made: a whole sync starting is its
        self._library_sync_dialog: LibrarySyncProgressDialog | None = None
        if bus is None:
            self.btn_library_sync_now.setEnabled(False)
            self.btn_backup_library.setEnabled(False)
            self.btn_restore_library.setEnabled(False)
            return
        bus.sig_library_sync_progress.connect(self._on_library_sync_progress)
        bus.sig_library_sync_finished.connect(self._on_library_sync_finished)
        bus.sig_library_sync_failed.connect(self._on_library_sync_failed)
        bus.sig_rekordbox_sync_started.connect(self._on_rekordbox_sync_started)
        bus.sig_rekordbox_sync_progress.connect(self._on_rekordbox_sync_progress)
        bus.sig_rekordbox_sync_finished.connect(self._on_rekordbox_sync_finished)
        bus.sig_rekordbox_sync_failed.connect(self._on_rekordbox_sync_failed)

    def _sync_library_now(self) -> None:
        """Sync Now: library.db made to agree with the stored analyses (core.workflows.library_sync), shown as it
        runs; the settings on the page play no part in it, so nothing is saved first. Asked first (Cancel by
        default): it replaces every BPM and key typed in the Edit Track tab too."""
        if self._bus is None:
            return
        if not ask.confirm(
                self, tr("Sync Library Database"),
                tr("Every track's BPM, key and search tables are rebuilt from its stored analysis, those typed in the "
                   "Edit Track tab included. This cannot be undone.\n\nSync now?"),
                tr("Sync"), icon=QMessageBox.Warning):
            return
        if self._library_sync_dialog is not None:
            self._library_sync_dialog.deleteLater()
        self._library_sync_dialog = LibrarySyncProgressDialog(self)
        self._library_sync_dialog.show()
        self.btn_library_sync_now.setEnabled(False)
        self._bus.sig_library_sync_requested.emit()

    def _backup_library(self) -> None:
        """Back Up Library…: the window asks where and writes it."""
        if self._bus is not None:
            self._bus.sig_library_backup_requested.emit()

    def _restore_library(self) -> None:
        if self._bus is not None:
            self._bus.sig_library_restore_requested.emit()

    @QtCore.Slot(int, int)
    def _on_library_sync_progress(self, done: int, total: int) -> None:
        if self._library_sync_dialog is not None:
            self._library_sync_dialog.set_progress(done, total)

    @QtCore.Slot(object)
    def _on_library_sync_finished(self, result) -> None:
        self.btn_library_sync_now.setEnabled(True)
        if self._library_sync_dialog is not None:
            self._library_sync_dialog.set_finished(result)

    @QtCore.Slot(str)
    def _on_library_sync_failed(self, message: str) -> None:
        self.btn_library_sync_now.setEnabled(True)
        if self._library_sync_dialog is not None:
            self._library_sync_dialog.set_failed(message)

    def _sync_rekordbox_now(self) -> None:
        if self._bus is None:
            return
        cfg = self.get_config()
        if not cfg.libconfig.rekordbox_sync_enabled:
            QMessageBox.warning(
                self, tr("Sync Rekordbox XML"), tr("Enable Sync with Rekordbox XML first.")
            )
            return
        if not cfg.libconfig.rekordbox_xml_path.strip():
            QMessageBox.warning(
                self, tr("Sync Rekordbox XML"), tr("Rekordbox XML Path is empty.")
            )
            return
        if self._rekordbox_sync_dialog is not None:
            self._rekordbox_sync_dialog.deleteLater()
        self._rekordbox_sync_dialog = RekordboxSyncProgressDialog(self)
        self._rekordbox_sync_dialog.show()
        self.btn_rekordbox_sync_now.setEnabled(False)
        self._rekordbox_progress_request = None
        # the page's settings saved first: a whole sync the save starts (the window decides:
        # libconfig.rekordbox_xml_resync) is the one shown; else this one asked (one waiting merged with it)
        self._accept_next_library_sync = True
        try:
            self.saveJsonRequested.emit(cfg)
        finally:
            self._accept_next_library_sync = False
        if self._rekordbox_progress_request is None:
            self._bus.sig_rekordbox_sync_requested.emit(
                {"full_rebuild": True, "show_progress": True}
            )

    @QtCore.Slot(object)
    def _on_rekordbox_sync_started(self, request) -> None:
        show_progress = bool(getattr(request, "show_progress", False))
        started_by_the_save = (       # while Sync Now's save is being made
            self._accept_next_library_sync
            and getattr(request, "mode", "") == "library"
        )
        if not show_progress and not started_by_the_save:
            return
        self._accept_next_library_sync = False
        self._rekordbox_progress_request = request
        dialog = self._rekordbox_sync_dialog
        if dialog is not None:
            dialog.set_progress(0, tr("Writing the Rekordbox XML…"))
            dialog.show()
            dialog.raise_()

    @QtCore.Slot(object, int, str)
    def _on_rekordbox_sync_progress(
        self, request, value: int, message: str
    ) -> None:
        if request is not self._rekordbox_progress_request:
            return
        dialog = self._rekordbox_sync_dialog
        if dialog is not None:
            dialog.set_progress(value, message)

    @QtCore.Slot(object, object)
    def _on_rekordbox_sync_finished(self, request, result) -> None:
        if request is not self._rekordbox_progress_request:
            return
        self.btn_rekordbox_sync_now.setEnabled(True)
        dialog = self._rekordbox_sync_dialog
        if dialog is not None:
            dialog.set_finished(result)
        self._rekordbox_progress_request = None

    @QtCore.Slot(object, str)
    def _on_rekordbox_sync_failed(self, request, message: str) -> None:
        if request is not self._rekordbox_progress_request:
            return
        self.btn_rekordbox_sync_now.setEnabled(True)
        dialog = self._rekordbox_sync_dialog
        if dialog is not None:
            dialog.set_failed(message)
        self._rekordbox_progress_request = None
