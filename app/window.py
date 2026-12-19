import os

from PySide6 import QtCore, QtGui, QtWidgets
import copy
import enum
import sys
import time

from app import diagnostics
from app.audio_report import print_audio_setup
from app.print_hook import install_print_hook, log_environment_info
from audioengine.controls import (
    ACT_JUMP_A, EQ_MODES, FADER_CURVES, MIDI_EVENT_GUI, MIDI_EVENT_HOTCUE_SET, MIDI_EVENT_RELATIVE,
)
from core.controls import midi
from core.controls import shortcuts
from system import os_support
from system.os_support import path_key
from app.library_check import check_new_path
from core.workflows.event_bus import EventBus
from core.track.model import DataModel
from views.timeline import TimelineCoordinator
from core.playback.player import PlayerController
from core.analysis_library.stored import StoredAnalysis
from core.library import jobs
from core.library.service import LibraryService
from core.tieups import domain as tieup_domain
from core.tags.reader import extract_tags
from core.workflows.analysis import AnalysisWorkflow
from core.workflows.analysis_import import AnalysisImport
from core.local_api.service import LocalApi
from core.workflows.taskmanager import TIEUP_LOOKUP, taskmanager
from core.deck_monitor.controller import DeckMonitorController
from core.workflows.rekordbox_sync import RekordboxXmlSync
from core.workflows.reading_refresh import LibraryReadingRefresh
from core.workflows.loudness_fill import LoudnessFill
from core.workflows.library_sync import LibraryIndexSync
from core.workflows.library_backup import LibraryBackup, package_suffix
from ui.windows.library_backup import BackupDialog, RestoreDialog, reason_text
from core.workflows.music_index import LibraryMusicIndex
from core.workflows.tieup_web import TieupWebLookup
from .metronome import MetronomeController
from ui.window_visibility import is_window_fully_hidden
from ui.widgets import ask, tooltips
from ui.widgets.analysis_progress import AnalysisProgress
from audioengine.volume import slider_percent_to_linear, trim_dbfs_to_linear, trim_knob_to_db
from core.marks.phrases import set_phrase_label_names

from ui.pane import MainPane
from ui.library.files import is_audio_name
from ui.deck.deck_controls import ROW_SPACING, Lamp, block, fill, row_title
from ui.deck.deck_switches import DeckSwitches, MasterLevels
from ui.deck.midi_toggle import MidiToggle
from ui.config.window import SettingsDialog
from ui.windows.workers import WorkersDialog
from ui.windows import deck_monitor as deck_monitor_window
from ui.windows.oss_support import SupportDialog
from ui.windows.about_dialog import AboutDialog
from ui.windows.diagnostics_dialog import DiagnosticsDialog
from ui.widgets.polish import polish_ahead
from ui.shortcuts import ShortcutManager

# a knob's steps acted on from one message at most (a fast turn)
MIDI_STEPS_MAX = 16


class _Edits(enum.Enum):
    """The question about edits not saved (AppWindow._with_edits_resolved); a save it started is the editor's
    (``EditPanel.saving``)."""
    IDLE = enum.auto()
    ASKING = enum.auto()        # the box is open
    CLOSING = enum.auto()       # the quit asked about and settled: the window closes, nothing more asked

from core.workflows.segment_reanalysis import SegmentReanalysisWorkflow
from core.settings.config import config, restored_settings, search_settings
from core.settings.store import SettingsStore
from analyzer.music.beat_geometry import downbeat_beat_indices
from system.i18n import tr, tr_n
from system.resource_paths import app_folder

class AppWindow(QtWidgets.QMainWindow):
    _sig_metronome_set_beats = QtCore.Signal(object, object, float)
    _WINDOW_VISIBILITY_POLL_MS = 33
    _HIDDEN_REFRESH_FPS = 1
    _HIDDEN_ENTER_POLLS = 5

    @property
    def cfg(self) -> config:
        """The settings now: their owner's (core.settings.store)."""
        return self.settings.current

    def __init__(self, settings: SettingsStore, progress=None, library: LibraryService | None = None):
        """``settings``: the settings' owner (core.settings.store; ``self.cfg`` its settings now); ``progress(fraction,
        part)``: how far the window is built (the startup splash); ``library``: the library's owner the startup started
        (else one is started here)."""
        super().__init__()
        step = progress or (lambda _fraction, _part: None)
        step(0.0, tr("Core objects and playback"))
        os_support.prepare_app_process()
        self.setWindowTitle("Mixlyzer")
        self.setAcceptDrops(True)

        self.settings = settings
        set_phrase_label_names(self.cfg.viewconfig.phrase_labels.by_label())
        if self.cfg.libconfig.write_log:
            install_print_hook(log_path=self.cfg.libconfig.logpath)
            log_environment_info(log_path=self.cfg.libconfig.logpath)

        # Core objects
        self.bus = EventBus()
        self.buffers = diagnostics.BufferRecord()      # each output's buffer since the start, for the diagnostics
        self.bus.sig_output_buffer.connect(self.buffers.add)
        self._start_library(library)
        self.model = DataModel()
        # edits not saved are asked about before they would be lost (_with_edits_resolved)
        self._edits = _Edits.IDLE
        # library tracks whose files are gone, to be asked about (_on_track_files_missing), and whether that runs
        self._missing_files: list = []
        self._locating = False
        self.tl = TimelineCoordinator(self.bus)
        self._start_player()
        self._start_deck_monitor()
        self._start_background_jobs()

        # Main UI pane
        step(0.03, tr("Main view, editor and library"))
        self.pane = MainPane(self.bus, self.model, self.tl, self.cfg, self.library)
        self.pane.track_info.set_eq_available(self.player.native)   # the Python engine has no mixer
        self.setCentralWidget(self.pane)
        self.pane.install_default()

        step(0.3, tr("Settings"))
        self._build_settings()
        step(0.6, tr("Dialogs, workflows and metronome"))
        self.workers = WorkersDialog()
        self.workers.set_bus(self.bus)
        self.support_dlg = SupportDialog(self)
        self.about_dialog = AboutDialog(self)
        self.diagnostics_dlg = DiagnosticsDialog(
            lambda: diagnostics.report(self.cfg, self.player, self.buffers), self)
        # their style and layout now, at the start: a first show doing it held the main view's frames
        for window in (self.cfgwin, self.workers, self.support_dlg, self.about_dialog, self.diagnostics_dlg):
            polish_ahead(window)

        self._build_menus()
        self._connect_transport()
        self._build_toolbar()
        self._install_shortcuts()
        self._connect_requests()

        # the smallest screen it is made for: FHD at 125 %, 1536 x 864 (tests/unit/ui_tests/test_smallest_screen.py);
        # opened no larger than the screen, the title bar's height left for
        room = self.screen().availableGeometry().size()
        self.resize(min(1600, room.width()), min(900, room.height() - 40))

        # status
        self._deck_path: str | None = None   # the file the deck holds
        self._effective_refresh_fps: int | None = None
        self._hidden_visibility_streak = 0
        self._visibility_refresh_enabled = False
        self._visibility_refresh_failed = False
        self._visibility_refresh_timer = QtCore.QTimer(self)
        self._visibility_refresh_timer.setInterval(self._WINDOW_VISIBILITY_POLL_MS)
        self._visibility_refresh_timer.timeout.connect(self._update_refresh_fps_for_visibility)

        self._start_workflows()
        self._start_metronome()
        self._apply_visibility_refresh_setting(force=True)
        QtCore.QTimer.singleShot(0, self.warn_cloud_sync)     # once the window is shown
        step(1.0, "")

    def warn_cloud_sync(self) -> None:
        """The library in a sync client's folder (system.os_support.cloud_sync_folder: OneDrive, Dropbox, iCloud
        Drive, Google Drive ...) said at each start, until the user turns it off for that folder
        (libconfig.cloud_sync_warning_off)."""
        libpath = self.cfg.libconfig.libpath
        service = os_support.cloud_sync_folder(libpath)
        if not service or self.cfg.libconfig.cloud_sync_warning_off == path_key(libpath):
            return
        box = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Warning, tr("Library in a Synced Folder"),
            tr("The library is in a folder {service} syncs:\n"
               "{path}\n"
               "\n"
               "A sync while Mixlyzer writes the library can damage its database, and a track kept online only is "
               "downloaded each time it is opened. Keep the library in a folder that is not synced (Settings > "
               "Library > Backup makes a copy you can restore elsewhere), or pause the sync while Mixlyzer runs."
            ).format(service=service, path=os.path.abspath(libpath)),
            QtWidgets.QMessageBox.Ok, self)
        again = QtWidgets.QCheckBox(tr("Don't show this again for this folder"))
        box.setCheckBox(again)
        box.exec()
        if again.isChecked():
            new_cfg = copy.deepcopy(self.cfg)
            new_cfg.libconfig.cloud_sync_warning_off = path_key(libpath)
            self.settings.save(new_cfg)
            self.cfgwin.set_config(new_cfg)

    def _start_library(self, library: LibraryService | None) -> None:
        """The library's one owner: the startup's (its snapshot read already), else started here."""
        # the library's one owner: its reads and writes on a thread of their own (core.library.service); the
        # startup's (its snapshot read already), else started here; its snapshot read before the library is shown
        if library is None or library.libpath != self.cfg.libconfig.libpath:
            if library is not None:
                library.close()
            library = LibraryService(self.cfg.libconfig.libpath)
            library.refresh()
            library.wait()
        self.library = library
        self.library.setParent(self)
        self.library.attach(bus=self.bus, settings=lambda: self.cfg.searchconfig)
        self.library.take_settings()    # the names' sort order (one started here has the default's)
        app = QtWidgets.QApplication.instance()
        if app is not None:     # its last jobs run, its connection closed
            app.aboutToQuit.connect(self.library.close)

    def _start_player(self) -> None:
        """The player and its audio engine, from the settings."""
        self.player = PlayerController(
            self.bus,
            model=self.model,
            volume_position=max(0.0, min(1.0, float(self.cfg.deckconfig.volume_position))),
            volume_trim_dbfs=float(self.cfg.deckconfig.volume_trim_dbfs),
            tempo_range=int(self.cfg.deckconfig.tempo_range),
            default_peak_meter_gain_linear=self._default_peak_meter_gain_linear_from_cfg(
                self.cfg
            ),
            engine=self.cfg.playbackconfig.audio_engine,
            native_buffer_ms=float(self.cfg.playbackconfig.native_buffer_ms),
            python_buffer_ms=float(self.cfg.playbackconfig.python_buffer_ms),
            output_device=self.cfg.playbackconfig.output_device,
            native_api=self.cfg.playbackconfig.native_audio_api,
            native_exclusive=self.cfg.playbackconfig.native_exclusive,
            native_exclusive_rate=self.cfg.playbackconfig.native_exclusive_rate,
        )
        self.player.set_refresh_fps(self.cfg.viewconfig.fps)

    def _start_deck_monitor(self) -> None:
        """Deck Monitor: another program's decks shown in a window running in a process of its own
        (ui.windows.deck_monitor.run), the app's own deck left alone."""
        self.deck_monitor = DeckMonitorController(
            target=deck_monitor_window.run,
            settings=lambda: self.settings.current,
            snapshot_provider=lambda: self.library.snapshot,
            library=self.library,
        )
        self.settings.changed.connect(self.deck_monitor.settings_changed)    # its window draws with them

    def _start_background_jobs(self) -> None:
        """The library's background jobs: the Rekordbox XML sync, Re-read Library, Index Now, the tie-up web lookup, their reports on the bus."""
        self.rekordbox_sync = RekordboxXmlSync(cfg_getter=lambda: self.cfg, library=self.library, parent=self)
        self.rekordbox_sync.started.connect(self.bus.sig_rekordbox_sync_started)
        self.rekordbox_sync.progress.connect(self.bus.sig_rekordbox_sync_progress)
        self.rekordbox_sync.finished.connect(self.bus.sig_rekordbox_sync_finished)
        self.rekordbox_sync.failed.connect(self.bus.sig_rekordbox_sync_failed)
        # library.db made to agree with the stored analyses (Settings > Library's Sync Now)
        self.library_sync = LibraryIndexSync(self.library, parent=self)
        self.bus.sig_library_sync_requested.connect(self.library_sync.sync_requested)
        self.library_sync.progress.connect(self.bus.sig_library_sync_progress)
        self.library_sync.finished.connect(self.bus.sig_library_sync_finished)
        self.library_sync.failed.connect(self.bus.sig_library_sync_failed)
        # the library packed into one file and restored from one (Settings > Library's Backup)
        self.library_backup = LibraryBackup(self.library, parent=self)
        self._library_holds = 0     # backup / restore windows open: nothing edits the library meanwhile
        self.bus.sig_library_backup_requested.connect(self._backup_library)
        self.bus.sig_library_restore_requested.connect(self._restore_library)
        # (the new readings written by the library's owner, which shows them to the search)
        self.reading_refresh = LibraryReadingRefresh(cfg_getter=lambda: self.cfg, library=self.library, parent=self)
        self.reading_refresh.started.connect(self.bus.sig_reading_refresh_started)
        self.reading_refresh.progress.connect(self.bus.sig_reading_refresh_progress)
        self.reading_refresh.finished.connect(self.bus.sig_reading_refresh_finished)
        self.reading_refresh.failed.connect(self.bus.sig_reading_refresh_failed)
        self.music_index = LibraryMusicIndex(library=self.library, parent=self)
        # the Loudness column of the tracks analyzed before library.db held it: read from their stored analyses once
        # the window is up
        self.loudness_fill = LoudnessFill(self.library, parent=self)
        QtCore.QTimer.singleShot(2000, self.loudness_fill.start)
        self.tieup_web = TieupWebLookup(library=self.library,
                                        enabled=lambda: bool(self.cfg.libconfig.tieup_lookup),
                                        web=lambda: bool(self.cfg.libconfig.tieup_lookup
                                                         and self.cfg.libconfig.tieup_web_search),
                                        names=lambda: bool(self.cfg.libconfig.tieup_lookup
                                                           and self.cfg.libconfig.tieup_work_names), parent=self)
        self.tieup_web.tagged.connect(self._on_tieups_tagged)
        # a track looked up in the background -> its task, whether it asks the web; Find Locally over several
        # tracks: its id -> its task
        self._tieup_tasks: dict[str, tuple[int, bool]] = {}
        self._tieup_batches: dict[int, int] = {}
        self.tieup_web.queued.connect(self._on_tieup_lookup_queued)
        self.tieup_web.started.connect(self._on_tieup_lookup_started)
        self.tieup_web.done.connect(self._on_tieup_lookup_done)
        self.tieup_web.batch_queued.connect(self._on_tieup_batch_queued)
        self.tieup_web.batch_progress.connect(self._on_tieup_batch_progress)
        self.tieup_web.batch_done.connect(self._on_tieup_batch_done)
        self.music_index.started.connect(self.bus.sig_music_index_started)
        self.music_index.progress.connect(self.bus.sig_music_index_progress)
        self.music_index.finished.connect(self.bus.sig_music_index_finished)
        self.music_index.failed.connect(self.bus.sig_music_index_failed)

    def _build_settings(self) -> None:
        """The settings dialog, given the library, the engine and Deck Monitor."""
        self.cfgwin = SettingsDialog(bus=self.bus)
        self.cfgwin.set_library(self.library)
        # the engine that plays (its buffer shown first) and its output devices
        self.cfgwin.set_audio_engine(self.player.native, self.player.output_devices, self.player.output_channels)
        # a MIDI controller: the native engine's alone
        self.cfgwin.set_midi_access(self.player.native, self.player.midi_ports, self.player.set_midi_learn)
        self.cfgwin.set_waveform_sources(self.player.native, self.player.set_spectrum, self.player.spectrum_frames,
                                         self.model)
        self.cfgwin.set_config(self.cfg)

    def _build_menus(self) -> None:
        """The menus' bar at the top (thin)."""
        a_cfg = QtGui.QAction(tr("Settings"), self);  a_cfg.triggered.connect(self.open_cfg)
        a_workers = QtGui.QAction(tr("Workers"), self); a_workers.triggered.connect(self.open_workers)
        a_works = QtGui.QAction(tr("Tie-up Works"), self); a_works.triggered.connect(lambda: self.pane.lib.open_works())
        a_support_tb = QtGui.QAction(tr("Open Source"), self); a_support_tb.triggered.connect(self._open_support)
        a_diagnostics = QtGui.QAction(tr("Diagnostics"), self); a_diagnostics.triggered.connect(self._open_diagnostics)
        a_about = QtGui.QAction(tr("About"), self); a_about.triggered.connect(self._open_about)
        menus = self.menuBar()
        menus.setNativeMenuBar(False)
        font = menus.font()   # a thin bar
        font.setPointSize(9)
        menus.setFont(font)
        menus.setStyleSheet("QMenuBar { padding: 0; } QMenuBar::item { padding: 2px 10px; }")
        for action in (a_cfg, a_works, a_workers, a_support_tb, a_diagnostics, a_about):
            menus.addAction(action)

    def _connect_transport(self) -> None:
        """The deck's transport requests to the player."""
        self.bus.sig_timestretch_toggle_requested.connect(self._on_timestretch_toggle)
        self.bus.sig_metronome_toggle_requested.connect(self._on_metronome_toggle)

    def _build_toolbar(self) -> None:
        """One toolbar row under the menus in the signal's order: CH 1 (the controller, the deck, its channel), then MASTER (the master's level)."""
        tb = self.addToolBar(tr("Mixer"))
        tb.setMovable(False)
        tb.setStyleSheet("QToolBar { padding: 0; spacing: 0; border: none; }")
        tb.layout().setContentsMargins(0, 0, 0, 0)
        rows = QtWidgets.QWidget()
        rows.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        rows_layout = QtWidgets.QVBoxLayout(rows)
        rows_layout.setContentsMargins(0, 2, 0, 2)
        rows_layout.setSpacing(2)

        def toolbar_part(lay: QtWidgets.QHBoxLayout, title: str, widgets: list) -> None:
            """A part of the row: its title, then its blocks, widened to the window's right edge with the others
            (deck_controls.fill)."""
            lay.addWidget(row_title(title), 0, QtCore.Qt.AlignVCenter)
            lay.addSpacing(2)
            fill(lay, widgets)

        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row)
        row_layout.setContentsMargins(4, 0, 4, 0)
        row_layout.setSpacing(ROW_SPACING)
        # CH 1: the MIDI controller's input on / off; the deck's and its channel's switches (jog mode, EQ, fader
        # curve, Sound Color FX, the key shift)
        self.midi_toggle = MidiToggle()
        self.midi_toggle.setEnabled(self.player.native)
        self.midi_toggle.toggled_by_hand.connect(self._toggle_midi)
        self.bus.sig_deck_state.connect(self._show_midi)
        self.deck_switches = DeckSwitches(self.bus)
        self.deck_switches.set_available(self.player.native)
        self.bus.sig_deck_state.connect(self.deck_switches.set_report)
        toolbar_part(row_layout, "CH 1", [block("CONTROLLER", [self.midi_toggle]), self.deck_switches])
        # MASTER: the master's level
        self.master_levels = MasterLevels(self.bus)
        self.master_levels.set_available(self.player.native)
        self.bus.sig_deck_state.connect(self.master_levels.set_report)
        row_layout.addSpacing(4)
        toolbar_part(row_layout, "MASTER", [self.master_levels])
        # DECKS: Deck Monitor's window (another program's decks), lit while it is open
        self.deck_monitor_button = Lamp("OPEN")
        self.deck_monitor_button.setCheckable(True)
        self.deck_monitor_button.setToolTip(tr("Deck Monitor: show another DJ program's decks beside Mixlyzer's "
                                               "analysis."))
        self.deck_monitor_button.clicked.connect(lambda: self.toggle_deck_monitor())
        self.deck_monitor_button.toggled.connect(self.deck_monitor_button.set_lit)
        self.deck_monitor.open_changed.connect(self.deck_monitor_button.setChecked)
        tooltips.tag(self.deck_monitor_button, "playback.deck_monitor")
        row_layout.addSpacing(4)
        toolbar_part(row_layout, "DECKS", [block("MONITOR", [self.deck_monitor_button])])
        rows_layout.addWidget(row)
        tb.addWidget(rows)

    def _install_shortcuts(self) -> None:
        """The keyboard shortcuts and a MIDI controller's actions run as them; what the deck keeps (deck.json)."""
        # keyboard shortcuts (assets/shortcuts; Settings > Shortcuts)
        handlers = {**self.pane.shortcut_handlers(), **self.deck_switches.shortcut_handlers(),
                    "playback.restart_engine": self._restart_engine,
                    "playback.midi_input": self._toggle_midi,
                    "playback.deck_monitor": self.toggle_deck_monitor}
        self.bus.sig_engine_restarted.connect(self._on_engine_restarted)
        self.shortcuts = ShortcutManager(self, handlers, self.statusBar().showMessage)
        self.shortcuts.apply(shortcuts.keymap())
        self.bus.sig_shortcuts_changed.connect(self.shortcuts.apply)
        tooltips.set_shortcut_keys(self.shortcuts.keys_of)   # a button's keys after its tooltip
        # a MIDI controller (assets/midi; Settings > MIDI): the native engine does the deck's and the mixer's actions
        # itself; the others it passes on (sig_midi_events) are run here as the shortcuts they name
        self._midi_handlers = handlers
        self.bus.sig_midi_events.connect(self._on_midi_events)
        self.bus.sig_midi_changed.connect(self._apply_midi)
        self.bus.sig_deck_state.connect(self._keep_tempo_range)
        self.bus.sig_deck_state.connect(self._keep_trim)
        self.bus.sig_deck_state.connect(self._keep_volume)
        self.bus.sig_deck_state.connect(self._keep_switches)
        # what the deck keeps (deck.json: the trim, the tempo range, the switches, the levels, the effects picked) is
        # written by the settings' owner a second after it last changed (settings.deck_changed)
        self._apply_midi()

    def _connect_requests(self) -> None:
        """The app's requests on the bus: loading and analyzing tracks, the settings saved, the background jobs asked for."""
        self.model.sig_loaded.connect(self._on_track_loaded)
        self.bus.sig_request_load_track.connect(self.load_track)
        self.bus.sig_request_analyze_files.connect(self.analyze_files)
        self.bus.sig_request_tieup_lookup.connect(self._find_tieups)
        self.bus.sig_request_tieup_local_batch.connect(self._find_tieups_locally)
        self.bus.sig_status_message.connect(lambda text: self.statusBar().showMessage(text, 8000))
        self.bus.sig_duration_changed.connect(self._on_duration)
        self.bus.sig_unload_track_requested.connect(self.unload_track)
        self.bus.sig_track_analysis_replaced.connect(self._on_analysis_replaced)
        self.bus.sig_setting_saveJsonRequested.connect(self._on_settings_save)
        self.bus.sig_rekordbox_sync_requested.connect(self.rekordbox_sync.sync_requested)
        self.bus.sig_rekordbox_sync_track_requested.connect(self.rekordbox_sync.sync_track_requested)
        self.bus.sig_reading_refresh_requested.connect(self.reading_refresh.refresh_requested)
        self.bus.sig_name_keys_rebuild_requested.connect(self._rebuild_name_keys)
        self.bus.sig_music_index_requested.connect(self.music_index.index_requested)
        self.bus.sig_reanalyze_requested.connect(self.reanalyze_files)

    def _start_workflows(self) -> None:
        """The task list and the workflows (the analysis, the segment reanalysis)."""
        self.taskmanager = taskmanager(self.bus)

        status_bar = self.statusBar()
        self.analysis_progress = AnalysisProgress(self.bus, status_bar)
        status_bar.addPermanentWidget(self.analysis_progress)
        self.segment_reanalysis_workflow = SegmentReanalysisWorkflow(
            bus=self.bus,
            model=self.model,
            taskmanager=self.taskmanager,
            get_current_path=lambda: self._deck_path,
            status_callback=status_bar.showMessage,
            parent=self,
            cfg_loader=lambda: self.cfg,
        )
        # the editor's resident reanalysis process started once the app has settled (its imports off the start),
        # so a reanalysis pays no process start (core.workers.segment_reanalysis.reanalysis_pool)
        from core.workers.segment_reanalysis import reanalysis_pool
        QtCore.QTimer.singleShot(10000, reanalysis_pool().prewarm)
        self.analysis_workflow = AnalysisWorkflow(
            library=self.library,
            taskmanager=self.taskmanager,
            result_callback=self._on_analysis_ready,
            reanalysis_result_callback=self._on_reanalysis_ready,
            status_callback=status_bar.showMessage,
            missing_file_callback=self._on_track_files_missing,
            parent=self,
            cfg_loader=lambda: self.cfg,
        )
        self.analysis_import = AnalysisImport(workflow=self.analysis_workflow, library=self.library, bus=self.bus,
                                              status_callback=status_bar.showMessage, parent=self)
        self.bus.sig_import_analysis_requested.connect(self.analysis_import.request)
        # more analyses allowed at once: the waiting ones started at once
        self.settings.changed.connect(self.analysis_workflow.settings_changed)
        # the local API (core.local_api): other programs' analyses over HTTP on 127.0.0.1, as Settings > Library >
        # Local Apps says; stopped when the app quits
        self.local_api = LocalApi(library=self.library, workflow=self.analysis_workflow, parent=self)
        self.local_api.apply(self.cfg)
        self.settings.changed.connect(self.local_api.settings_changed)
        self.cfgwin.set_local_api(self.local_api)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.local_api.shutdown)
            app.aboutToQuit.connect(self.tieup_web.shutdown)      # its worker process

    def _start_metronome(self) -> None:
        """The metronome on the audio thread, the time stretch and the Python engine's kernels."""
        self.metro = MetronomeController(
            click_wav_path=self.cfg.deckconfig.metronome_wav_path,
        )
        self.metro.set_downbeat_cycle(1)
        self.metro.set_offset(float(self.cfg.deckconfig.metronome_offset_msec))
        self._apply_click_settings(self.cfg)
        self.metro.moveToThread(self.player.audio_thread())
        self.metro.bind_mixer(self.player.click_mixer)
        self._sig_metronome_set_beats.connect(self.metro.set_beats, QtCore.Qt.QueuedConnection)
        QtCore.QMetaObject.invokeMethod(self.metro, "initialize_audio", QtCore.Qt.QueuedConnection)
        if self.cfg.deckconfig.enable_metronome:
            QtCore.QMetaObject.invokeMethod(self.metro, "start", QtCore.Qt.QueuedConnection)
        else:
            QtCore.QMetaObject.invokeMethod(self.metro, "stop", QtCore.Qt.QueuedConnection)
        self.model.sig_beatgrid_changed.connect(self._sync_metronome_beats)
        self._apply_timestretch(bool(self.cfg.deckconfig.use_timestretch))
        print_audio_setup(self.cfg, self.player.native)
        # The scratch reader's and cursor poller's numba code, loaded here on the main
        # thread once the window is up (~1 s from the disk cache), so the audio thread
        # never waits for it (already loaded when the app started with app.startup).
        if not self.player.native:
            from audioengine.python.cursor_poller import warm_cursor_poller
            from audioengine.python.dsp import warm_scratch_numba
            QtCore.QTimer.singleShot(0, lambda: (warm_scratch_numba(), warm_cursor_poller()))


    # DnD: a file dropped on the deck (the area above the library) loads there, shown by its drop zone while
    # dragged; the library's tracks take a file from elsewhere themselves (into the playlist shown, else analyzed; not
    # loaded); the loaded track dragged out of the track info is not loaded again. The deck takes one audio file: what
    # else is dropped there (several files, a folder, an analysis or other file) is refused with a message pointing
    # to the library below, which takes it
    def _dropped_files(self, e) -> list[str]:
        if e.source() is self.pane.track_info:
            return []
        return [url.toLocalFile() for url in e.mimeData().urls() if url.isLocalFile()]

    def _refusal(self, paths: list[str]) -> str:
        """Why the deck does not take ``paths``, "" when it does (one audio file)."""
        if len(paths) > 1 or os.path.isdir(paths[0]):
            return tr("The deck loads one track at a time. To add several files, drop them on the library below.")
        if not is_audio_name(os.path.basename(paths[0])):
            return tr("This is not an audio file the deck can load. To import an analysis file, drop it on a track "
                      "in the library below.")
        return ""

    def _over_deck(self, e) -> bool:
        return self.pane.drop_zone_at(self.pane.mapFrom(self, e.position().toPoint()))

    def dragEnterEvent(self, e: QtGui.QDragEnterEvent):
        self.dragMoveEvent(e)

    def dragMoveEvent(self, e: QtGui.QDragMoveEvent):
        if self._dropped_files(e) and self._over_deck(e):
            self.pane.show_drop_zone(True)
            e.acceptProposedAction()
        else:
            self.pane.hide_drop_zone()
            e.ignore()

    def dragLeaveEvent(self, e: QtGui.QDragLeaveEvent):
        self.pane.hide_drop_zone()

    def dropEvent(self, e: QtGui.QDropEvent):
        self.pane.hide_drop_zone()
        paths = self._dropped_files(e)
        if not paths or not self._over_deck(e):
            e.ignore()
            return
        refusal = self._refusal(paths)
        if refusal:
            # told after the drop has returned: a box during it would hold the file manager's drag until answered
            e.ignore()
            QtCore.QTimer.singleShot(0, lambda: QtWidgets.QMessageBox.warning(self, tr("Load to Deck"), refusal))
            return
        e.acceptProposedAction()
        self.load_track(paths[0])

    def _apply_midi(self) -> None:
        """The MIDI input, the mapping and the jog's resolution to the native engine."""
        pcfg = self.cfg.playbackconfig
        self.player.midi_configure(pcfg.midi_input, midi.bindings(midi.mapping()), int(pcfg.midi_jog_ticks),
                                   bool(self.cfg.deckconfig.midi_enabled))
        self._show_midi()

    def _toggle_midi(self) -> None:
        """The MIDI input switched on or off (the toolbar's button, its shortcut), kept in deck.json."""
        if not self.player.native:
            self.statusBar().showMessage(tr("MIDI needs the native audio engine (Settings > Audio > Engine)."))
            return
        deck = self.cfg.deckconfig
        deck.midi_enabled = not deck.midi_enabled
        self.player.set_midi_enabled(deck.midi_enabled)
        self.settings.deck_changed()
        self._show_midi()
        self.statusBar().showMessage(tr("MIDI input on.") if deck.midi_enabled else tr("MIDI input off."), 3000)

    def _show_midi(self, report=None) -> None:
        """The toolbar's MIDI button: the setting and, from the deck's report, the port's state."""
        if report is not None:
            self._midi_state = int(report.midi_state)
        self.midi_toggle.show_state(bool(self.cfg.deckconfig.midi_enabled),
                                    str(self.cfg.playbackconfig.midi_input or ""), getattr(self, "_midi_state", 0))

    def _on_midi_events(self, events) -> None:
        """The controller's messages passed on to the GUI: a JumpCUE pad on an empty slot (SET), a knob's turn
        (its steps, each a shortcut run), a button pressed (its shortcut run once). None while a backup or a restore
        runs (_hold_library)."""
        if self._library_holds:
            return
        for _status, _d1, d2, flags, code, steps in events:
            if flags & MIDI_EVENT_HOTCUE_SET:
                k = int(code) - ACT_JUMP_A
                if 0 <= k < len(midi.JUMPCUE_PADS):
                    self._run_midi_handler(f"cue.set.{midi.JUMPCUE_PADS[k]}")
                continue
            if not flags & MIDI_EVENT_GUI:
                continue
            action = midi.gui_action(code)
            if action is None:
                continue
            if action.kind == midi.KNOB:   # clockwise: its first shortcut, counterclockwise: its second
                handler_id = action.gui[0] if steps > 0 else action.gui[-1]
                for _ in range(min(abs(int(steps)), MIDI_STEPS_MAX)):
                    self._run_midi_handler(handler_id)
            elif flags & MIDI_EVENT_RELATIVE:   # a button bound to a knob's one direction: a step a press
                for _ in range(min(abs(int(steps)), MIDI_STEPS_MAX)):
                    self._run_midi_handler(action.gui[0])
            elif d2 > 0:   # pressed (let go: nothing)
                self._run_midi_handler(action.gui[0])

    def _run_midi_handler(self, handler_id: str) -> None:
        handler = self._midi_handlers.get(handler_id)
        message = handler() if handler is not None else None
        if message:
            self.statusBar().showMessage(message, 3000)

    def _keep_tempo_range(self, report) -> None:
        """The tempo range as the deck has it (its button, a key, a controller), kept for the next start."""
        tempo_range = int(report.tempo_range)
        if tempo_range != int(self.cfg.deckconfig.tempo_range):
            self.cfg.deckconfig.tempo_range = tempo_range
            self.settings.deck_changed()

    def _restart_engine(self) -> None:
        """The native audio engine started again by hand (the shortcut; Settings > Audio > Engine has its button)."""
        if not self.player.native:
            self.statusBar().showMessage(tr("The Python audio engine plays: there is no native engine to restart."))
            return
        self.statusBar().showMessage(tr("Restarting the audio engine..."))
        self.bus.sig_engine_restart_requested.emit()

    def _on_engine_restarted(self, ok: bool) -> None:
        self.statusBar().showMessage(tr("Audio engine restarted.") if ok else
                                     tr("The audio engine did not start; it is tried again every 2 seconds."), 5000)

    def _keep_trim(self, report) -> None:
        """The trim as the deck has it (its TRIM knob, a controller), kept in deck.json: the peak meter's gain follows
        it at once, the file a second after it last moved."""
        trim = round(trim_knob_to_db(report.knobs[0]), 2)
        if abs(trim - float(self.cfg.deckconfig.volume_trim_dbfs)) < 0.005:
            return
        self.cfg.deckconfig.volume_trim_dbfs = trim
        self.pane.apply_playback_config(self.cfg)
        self.settings.deck_changed()

    def _keep_volume(self, report) -> None:
        """The channel fader where the deck has it (its slider, a controller), kept in deck.json for the next start (a
        second after it last moved)."""
        volume = round(float(report.volume), 3)
        if abs(volume - float(self.cfg.deckconfig.volume_position)) < 0.0005:
            return
        self.cfg.deckconfig.volume_position = volume
        self.settings.deck_changed()

    def _keep_switches(self, report) -> None:
        """The jog's mode, the EQ, the fader curve, the levels and the effects picked as the deck has them (the
        toolbar, a controller), kept in deck.json (the native engine's: the Python engine has none of them)."""
        if not self.player.native or not report.mix:
            return
        deck = self.cfg.deckconfig
        v = report.mix_value
        kept = {
            "mixer_eq": EQ_MODES[min(1, max(0, int(v("eq_mode"))))],
            "fader_curve": FADER_CURVES[min(2, max(0, int(v("fader_curve"))))],
            "jog_mode": "vinyl" if report.vinyl else "cdj",
            "master_level": round(v("master_level", deck.master_level), 3),
            "color_type": int(v("color_type", deck.color_type)),
            "color_param": round(v("color_param", deck.color_param), 3),
        }
        changed = {k: value for k, value in kept.items() if getattr(deck, k) != value}
        if changed:
            for k, value in changed.items():
                setattr(deck, k, value)
            self.settings.deck_changed()

    def open_cfg(self):
        self.cfgwin.show()
        self.cfgwin.raise_()
        self.cfgwin.activateWindow()

    def open_workers(self):
        # Ensure current tasks are reflected; caller may choose to resend snapshot if needed
        self.workers.show()
        self.workers.raise_()
        self.workers.activateWindow()

    def _with_edits_resolved(self, then) -> None:
        """``then`` at once when the loaded track has no edits not saved; else the user picks: Save (``then`` once
        they are stored; a save that fails keeps them and does nothing), Discard (``then`` now) or Cancel
        (nothing)."""
        if not self.model.unsaved:
            then()
            return
        self._edits = _Edits.ASKING
        try:
            save = ask.choose(self, tr("Unsaved Edits"), tr("The loaded track has edits not saved."),
                              [(tr("Save"), True), (tr("Don't Save"), False)], default=0,
                              informative=tr("Save them?"), icon=QtWidgets.QMessageBox.Warning)
        finally:
            self._edits = _Edits.IDLE
        if save:
            if self.pane.track_edit.save_then(then):
                return
            self.statusBar().showMessage(tr("The edits could not be saved now: nothing was done."))
        elif save is False:
            then()

    def load_track(self, path: str) -> None:
        """The file onto the deck: it plays at once (decoded), its analysis comes when done (a library track's
        stored one at once); the analysis's results alone are applied then, the playback goes on. Edits not saved
        are asked about first."""
        self._with_edits_resolved(lambda: self._load(path))

    def _load(self, path: str) -> None:
        if not os.path.isfile(path) and self.analysis_workflow.library_track(path) is None:
            return
        track = self.analysis_workflow.library_track(path)
        if track is not None and not os.path.isfile(track.path):
            # a library track whose file is gone: the analysis asks for its new place (loaded here then); the
            # deck keeps its track meanwhile
            self.analysis_workflow.analyze(track.path, listener=self._on_deck_analysis)
            return
        self.segment_reanalysis_workflow.cancel_all(tr("Segment reanalysis canceled (track changed)"))
        held = self._holds(track.path if track is not None else path)
        self._deck_path = track.path if track is not None else path
        if track is None:
            # a new file: its tags meanwhile, the analysis's results when it is done
            tags = extract_tags(path)
            self.model.load(StoredAnalysis(), {"path": path, "title": tags["title"], "artist": tags["artist"],
                                               "album": tags["album"]}, 0.0)
        elif not held:
            # another library track: its stored analysis comes before its audio is decoded, and is applied with the
            # audio kept (the same track's): the previous track's audio dropped now, never drawn under its marks
            self.model.drop_audio()
        self.player.stop()
        self.player.set_source(self._deck_path)
        self.analysis_workflow.analyze(self._deck_path, listener=self._on_deck_analysis)

    def analyze_files(self, paths: list, then=None) -> None:
        """A drop's files into the library (analyzed, not loaded), checked on a thread; ``then`` each one's uid once
        in the library (None: not analyzed)."""
        self.analysis_workflow.analyze_files(paths, then)

    def _holds(self, path: str | None) -> bool:
        """The deck's track is the file ``path``."""
        if not path or not self._deck_path:
            return False
        return path_key(path) == path_key(self._deck_path)

    def _on_deck_analysis(self, result: dict) -> None:
        """A track's analysis (stored or new) for the deck: applied when the deck still holds that track."""
        if self._holds(dict(result.get("properties") or {}).get("path")):
            self._apply_analysis(result)

    def _apply_analysis(self, result: dict) -> None:
        """The track's stored analysis (as the library's owner read it; a new analysis as it was stored) and
        properties into the model, the decoded audio kept (the playback goes on). None read: the track without its
        analysis (never the previous track's marks over this one's audio), and the status bar says so."""
        properties = dict(result.get("properties") or {})
        analysis = result.get("analysis")
        duration = float((analysis.duration_sec if analysis is not None else 0.0) or self.model.duration_sec or 0.0)
        self.model.load(analysis or StoredAnalysis(), properties, duration, album_art=result.get("album_art"),
                        keep_audio=True)
        name = os.path.basename(str(properties.get("path") or ""))
        if analysis is None:
            self.statusBar().showMessage(tr("The track's analysis could not be read: {file}").format(file=name))
        elif self.model.jump_cues_left_out:
            n = self.model.jump_cues_left_out
            self.statusBar().showMessage(tr_n(
                "{n} JumpCUE past slot Z is not shown ({file}); it stays stored until the JumpCUEs are edited.",
                "{n} JumpCUEs past slot Z are not shown ({file}); they stay stored until the JumpCUEs are edited.",
                n).format(n=n, file=name))

    def _on_duration(self, duration_sec: float) -> None:
        """The decoded track's length: the views' until the analysis gives its own."""
        if duration_sec > 0.0 and float(self.model.duration_sec or 0.0) <= 0.0 and self._deck_path:
            self.model.set_decoded_duration(duration_sec)

    def unload_track(self) -> None:
        """Empty the deck: no track in the player or the views (edits not saved asked about first)."""
        self._with_edits_resolved(self._unload)

    def _unload(self) -> None:
        self.player.unload()
        self.segment_reanalysis_workflow.cancel_all(tr("Segment reanalysis canceled (track changed)"))
        self._deck_path = None
        self.model.load(StoredAnalysis(), {}, 0.0)
        self.statusBar().showMessage(tr("Track unloaded."))

    def reanalyze_files(self, paths: list, analysis: dict | None = None) -> None:
        """The files analyzed again, checked on a thread; ``analysis``: analysis settings for this reanalysis only
        (the saved ones stay). The deck's track: its result replaces the editor's marks, so edits not saved are asked
        about first (the others queued meanwhile)."""
        held = [path for path in paths if self._holds(path)]
        others = [path for path in paths if not self._holds(path)]
        if others:
            self.analysis_workflow.analyze_files(others, reanalyze=True, analysis=analysis)
        if held:
            self._with_edits_resolved(
                lambda: self.analysis_workflow.analyze_files(held, reanalyze=True, analysis=analysis))

    def _on_track_files_missing(self, gone: list) -> None:
        """Library tracks asked for whose files are gone (core.workflows.analysis.MissingFile, told once a request's
        files are all queued: nothing waits in the queue meanwhile): the user sets each one's new path, then the new
        paths are written at once (their files' size and time read from them) and only then asked again, as they
        were (a reanalysis with its settings for this run, the deck's load, into the library): asked before, the
        queue would take a new path for a new track. Kept in ``_missing_files`` alone; more coming while asked about
        join them."""
        self._missing_files.extend(gone)
        if self._locating:
            return
        self._locating = True
        located: list = []         # (MissingFile, its new path)
        try:
            while self._missing_files:
                item = self._missing_files.pop(0)
                new_path = self._ask_new_path(item.track, more=len(self._missing_files))
                if new_path is None:           # none for the rest
                    self._missing_files.clear()
                elif new_path:
                    located.append((item, new_path))
        finally:
            self._locating = False
        if located:
            self._write_new_paths(located)

    def _ask_new_path(self, track, *, more: int) -> str | None:
        """The track's file's new path as the user picks it ("" skipped, None skip the rest too)."""
        name = track.title or os.path.basename(track.path)
        actions = [(tr("Locate…"), "locate"), (tr("Skip"), "skip")]
        if more:
            actions.append((tr("Skip All"), "skip_all"))
        answer = ask.choose(
            self, tr("Track File Not Found"),
            tr('File not found: "{name}"\n{path}\n\nLocate it?').format(name=name, path=track.path),
            actions, default=0, cancel=False, escape=1,
            informative=tr_n("{n} more track's file is missing.", "{n} more tracks' files are missing.",
                             more).format(n=more) if more else "")
        if answer == "skip_all":
            return None
        if answer != "locate":
            return ""
        folder = os.path.dirname(track.path)
        new_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, tr("Locate {name}").format(name=name), folder if os.path.isdir(folder) else "")
        return os.path.normpath(new_path) if new_path else ""

    def _write_new_paths(self, located: list) -> None:
        """The new paths written in one job; once written (the snapshot holds them), the Rekordbox XML synced and
        each request asked again as it was, the reanalyses together by their settings."""
        moves = {item.track.uid: path for item, path in located}

        def written(refused: dict) -> None:
            if refused:
                QtWidgets.QMessageBox.warning(self, tr("Track File Not Found"), "\n".join(refused.values()))
            done = [(item, path) for item, path in located if item.track.uid not in refused]
            if len(done) == 1:
                self._sync_rekordbox_track(done[0][0].track.uid)
            elif done:
                self.bus.sig_rekordbox_sync_requested.emit(False)
            again: dict = {}       # a reanalysis's settings -> (them, the paths)
            into_library = []
            for item, path in done:
                if item.reanalyze:
                    key = repr(sorted((item.analysis or {}).items()))
                    again.setdefault(key, (item.analysis, []))[1].append(path)
                elif item.listener is not None:
                    self._load(path)
                else:
                    into_library.append(path)
            for analysis, paths in again.values():
                self.reanalyze_files(paths, analysis)
            if into_library:
                self.analyze_files(into_library)

        self.library.write(jobs.set_track_paths, moves, done=written,
                           failed=lambda exc: QtWidgets.QMessageBox.warning(self, tr("Track File Not Found"),
                                                                            str(exc)))

    @QtCore.Slot(dict)
    def _on_analysis_ready(self, result: dict):
        """A track's analysis (a new one, or a library track's stored one): the library; the deck takes it itself
        when it asked (its listener)."""
        properties = dict(result["properties"])
        if result.get("update_db", False):     # stored by the library's owner, which showed it
            self._sync_rekordbox_track(properties.get("uid"))
            self.statusBar().showMessage(tr("Analysis saved to library."))
            if result.get("new_track") and not result.get("tieups"):   # a new track its versions gave none: the web
                self.tieup_web.new_track(str(properties.get("uid") or ""), str(properties.get("title") or ""))
        self.taskmanager.updatetask(result["taskid"], tr("Finished"), 1)
        self.taskmanager.rmtask(result["taskid"])

    def _on_reanalysis_ready(self, result: dict):
        """A full reanalysis: the library, and the deck when it holds the track (its playback goes on)."""
        properties = dict(result["properties"])
        if result.get("update_db", False):
            self._sync_rekordbox_track(properties.get("uid"))
        self.taskmanager.rmtask(result["taskid"])
        if self._holds(properties.get("path")):
            if self.model.unsaved:     # edited while it ran: the editor keeps the edits, the library has the result
                self.statusBar().showMessage(tr("Analysis saved to library. The editor keeps your edits not saved: "
                                                "load the track again to see the new analysis."))
                return
            self._apply_analysis(result)
        self.statusBar().showMessage(tr("Analysis saved to library."))

    def _on_analysis_replaced(self, uid: str, analysis) -> None:
        """A track's stored marks replaced outside the editor (Import Analysis): the deck's, when it holds the track
        (its playback goes on); its edits not saved kept, said."""
        if not uid or str(self.model.properties.get("uid") or "") != uid:
            return
        if self.model.unsaved:
            self.statusBar().showMessage(tr("Analysis imported to library. The editor keeps your edits not saved: "
                                            "load the track again to see the imported analysis."))
            return
        self.model.load(analysis, dict(self.model.properties), float(analysis.duration_sec or self.model.duration_sec
                                                                     or 0.0),
                        album_art=self.model.album_art, keep_audio=True)
        self.statusBar().showMessage(tr("Analysis imported to library."))

    def _on_tieups_tagged(self, uids: list) -> None:
        """Tracks given a tie-up by a lookup (written by the library's owner, which shows them): the Rekordbox XML's
        comments (several: one sync of the library, as Reload Tags')."""
        if len(uids) == 1:
            self._sync_rekordbox_track(uids[0])
        elif uids:
            self.bus.sig_rekordbox_sync_requested.emit(False)

    def _find_tieups(self, uid: str, then, web: bool = True) -> None:
        """A track's "Find Locally" / "Find on the Web", its title the Workers window's."""
        row = self.library.snapshot.track(uid)
        self.tieup_web.find(uid, then, title=row.title if row is not None else "", web=web)

    def _find_tieups_locally(self, uids: list, then) -> None:
        """Find Locally over several tracks, their versions too where Settings > Library says so."""
        pairs = self.library.snapshot.variant_pairs if self.cfg.libconfig.tieup_to_versions else ()
        self.tieup_web.tag_locally(list(uids), then, pairs)

    # each lookup as a task of the Workers window's Tie-up Lookup tab
    def _on_tieup_lookup_queued(self, uid: str, title: str, web: bool) -> None:
        if uid not in self._tieup_tasks:
            task = self.taskmanager.addtask(title or uid, tr("Waiting to be looked up on Wikipedia") if web else
                                            tr("Waiting to be looked up in the theme song list"), 0.0,
                                            kind=TIEUP_LOOKUP)
            self._tieup_tasks[uid] = (task.taskid, web)

    def _on_tieup_lookup_started(self, uid: str) -> None:
        if uid in self._tieup_tasks:
            tid, web = self._tieup_tasks[uid]
            self.taskmanager.updatetask(tid, tr("Looking up on Wikipedia and Wikidata…") if web else
                                        tr("Looking up in the theme song list…"), 0.5)

    def _on_tieup_lookup_done(self, uid: str, outcome: str) -> None:
        tid, _web = self._tieup_tasks.pop(uid, (None, False))
        if tid is not None:
            self.taskmanager.rmtask(tid, tr("The lookup failed.") if outcome == "failed" else None)

    def _on_tieup_batch_queued(self, batch: int, count: int) -> None:
        name = tr_n("Find Locally: {n} track", "Find Locally: {n} tracks", count).format(n=count)
        self._tieup_batches[batch] = self.taskmanager.addtask(
            name, tr("Waiting to be looked up in the theme song list"), 0.0, kind=TIEUP_LOOKUP).taskid

    def _on_tieup_batch_progress(self, batch: int, percent: int) -> None:
        if batch in self._tieup_batches:
            self.taskmanager.updatetask(self._tieup_batches[batch], tr("Looking up in the theme song list…"),
                                        percent / 100.0)

    def _on_tieup_batch_done(self, batch: int) -> None:
        tid = self._tieup_batches.pop(batch, None)
        if tid is not None:
            self.taskmanager.rmtask(tid)

    def _sync_rekordbox_track(self, uid: object) -> None:
        track_uid = str(uid or "").strip()
        if track_uid:
            self.bus.sig_rekordbox_sync_track_requested.emit(track_uid)

    def _on_track_loaded(self):
        self.bus.sig_window_changed.emit(self.tl.window_sec)
        self.bus.sig_center_changed.emit(self.tl.center_t)
        self._sync_metronome_beats()

    def _sync_metronome_beats(self):
        beats = self.model.beats if self.model.beats.size else None
        downbeats = downbeat_beat_indices(beats, self.model.tempo_segments) if beats is not None else None
        self._sig_metronome_set_beats.emit(beats, downbeats, float(self.tl.current_time))

    def toggle_deck_monitor(self) -> None:
        """Deck Monitor's window opened (its process started), or closed when it is open; the button shows which
        (DeckMonitorController.open_changed)."""
        self.deck_monitor.toggle()
        self.deck_monitor_button.setChecked(self.deck_monitor.is_open)

    def closeEvent(self, event) -> None:
        """Quitting with edits not saved asks first (Save: quit once they are stored; Cancel: stay). The app ends with
        this window: Deck Monitor's and every other window it opened (the settings, ...) close with it."""
        if self._edits is _Edits.CLOSING or not self.model.unsaved:
            self.deck_monitor.close()
            super().closeEvent(event)
            QtWidgets.QApplication.quit()   # another window left open (the settings: no parent) kept the app running
            return
        event.ignore()

        def close_now() -> None:
            self._edits = _Edits.CLOSING
            self.close()

        self._with_edits_resolved(close_now)

    def _rebuild_name_keys(self) -> None:
        """Settings > Search's Rebuild Sort Index: every name's 초성 and sort keys made again on the library's owner,
        the library shown again with them."""
        self.statusBar().showMessage(tr("Rebuilding the sort index..."))
        self.library.write(jobs.rebuild_name_keys, done=lambda made: self.statusBar().showMessage(
            tr("Sort index rebuilt: {count} names.").format(count=f"{made:,}"), 5000))

    # ---- the library's backup (core.workflows.library_backup) ----
    def _backup_library(self) -> None:
        """Back Up Library…: where asked each time, the package written by the library's owner meanwhile shown."""
        parent = self.cfgwin if self.cfgwin.isVisible() else self
        name = f"Mixlyzer-library-{time.strftime('%Y%m%d-%H%M')}{package_suffix()}"
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            parent, tr("Back Up Library"), os.path.join(os.path.expanduser("~"), name),
            tr("Mixlyzer library backup (*{suffix})").format(suffix=package_suffix()))
        if not path:
            return
        if not path.lower().endswith(package_suffix()):
            path += package_suffix()
        self._hold_library(BackupDialog(self.library_backup, path, parent))

    def _restore_library(self) -> None:
        """Restore Library…: a backup picked, read and checked, then the restore's window."""
        parent = self.cfgwin if self.cfgwin.isVisible() else self
        unsaved = tr("The editor has edits not saved. Save or undo them first: Mixlyzer restarts after a restore.")
        if self.model.unsaved:
            QtWidgets.QMessageBox.warning(parent, tr("Restore Library"), unsaved)
            return
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            parent, tr("Restore Library"), os.path.expanduser("~"),
            tr("Mixlyzer library backup (*{suffix})").format(suffix=package_suffix()))
        if not path:
            return

        def opened(info) -> None:
            if self.model.unsaved:      # edited while the backup was read
                QtWidgets.QMessageBox.warning(parent, tr("Restore Library"), unsaved)
                return
            dialog = RestoreDialog(self.library_backup, info, self.cfg.libconfig.libpath, parent)
            dialog.finished_restore.connect(self._on_library_restored)
            self._hold_library(dialog)

        def refused(exc) -> None:
            QtWidgets.QMessageBox.warning(parent, tr("Restore Library"), reason_text(exc))
        self.library_backup.read(path, opened, refused)

    def _hold_library(self, dialog: QtWidgets.QDialog) -> None:
        """A backup's or a restore's window shown, until it ends: application modal (no other window takes input, so
        nothing edits the library, the settings or the loaded track meanwhile; shown, not open(), which makes it
        window modal), and the controller's actions the GUI runs (the library's, the editor's) dropped; the deck
        plays on."""
        dialog.setWindowModality(QtCore.Qt.ApplicationModal)
        self._library_holds += 1
        dialog.finished.connect(self._release_library)
        dialog.show()

    def _release_library(self) -> None:
        self._library_holds = max(0, self._library_holds - 1)

    def _on_library_restored(self, result) -> None:
        """A backup unpacked: the settings made the package's on this device (config.restored_settings), saved, and
        the app started again on the new library."""
        new = restored_settings(self.cfg, result.settings, result.deck, libpath=result.unpacked.folder,
                                local_music_directories=result.music_folders)
        self.settings.save(new)
        unpacked = result.unpacked
        text = tr_n("Restored {n} track into:\n{folder}", "Restored {n} tracks into:\n{folder}",
                    unpacked.tracks).format(n=f"{unpacked.tracks:,}", folder=unpacked.folder)
        if unpacked.moved:
            text += "\n\n" + tr_n("{n} track's file path was joined to this device's folders.",
                                  "{n} tracks' file paths were joined to this device's folders.",
                                  unpacked.moved).format(n=f"{unpacked.moved:,}")
        if unpacked.clashes:
            text += "\n" + tr_n("{n} path was left as it was: another track already had the new one.",
                                "{n} paths were left as they were: other tracks already had the new ones.",
                                unpacked.clashes).format(n=f"{unpacked.clashes:,}")
        if unpacked.without_analysis:
            text += "\n" + tr_n("{n} track had no stored analysis in the backup.",
                                "{n} tracks had no stored analysis in the backup.",
                                unpacked.without_analysis).format(n=f"{unpacked.without_analysis:,}")
        if result.kept_aside:
            text += "\n\n" + tr("Files replaced by the backup's were kept beside them:") + "\n" + \
                "\n".join(result.kept_aside)
        text += "\n\n" + tr("Mixlyzer now restarts to open the restored library.")
        QtWidgets.QMessageBox.information(self.cfgwin if self.cfgwin.isVisible() else self,
                                          tr("Restore Library"), text)
        restart_app()

    def _on_settings_save(self, _config: config):
        prev_cfg = self.cfg.to_dict()
        prev_deck = self.cfg.deck_dict()
        rewrite_xml = _config.libconfig.rekordbox_xml_resync(self.cfg.libconfig)
        restart = False
        if path_key(_config.libconfig.libpath or ".") != path_key(self.cfg.libconfig.libpath or "."):
            # another library folder: a new one made a library, an earlier release's migrated by a restart, one this
            # app cannot open not taken
            taken, restart = check_new_path(_config.libconfig.libpath or ".",
                                            self.cfgwin if self.cfgwin.isVisible() else self)
            if not taken:
                _config.libconfig.libpath = self.cfg.libconfig.libpath
        self.settings.save(_config)
        if restart:
            restart_app()
            return
        self.library.set_libpath(_config.libconfig.libpath)
        self.cfgwin.set_config(_config)
        prev_lcfg = prev_cfg.get("libconfig", {})
        new_lcfg = _config.to_dict().get("libconfig", {})
        if any(
            prev_lcfg.get(key) != new_lcfg.get(key)
            for key in ("libpath", "local_music_directories")
        ):
            self.pane.lib.set_config(_config)
        if rewrite_xml:     # the XML's settings changed: written again whole
            self.bus.sig_rekordbox_sync_requested.emit(True)
        # the tie-ups' works shown in another language: the library's tie-up texts made again
        if prev_cfg.get("libconfig", {}).get("tieup_language", "") != _config.libconfig.tieup_language:
            tieup_domain.set_display_language(_config.libconfig.tieup_language)
            self.library.refresh()
        # search: the query's settings at once; the stored readings' (languages, Japanese text's Han
        # runs): the library read again
        prev_search = search_settings(prev_cfg.get("searchconfig"))
        if prev_search != _config.searchconfig:
            self.pane.lib.set_search_config(_config)
        if prev_search.stored_readings() != _config.searchconfig.stored_readings():
            self.bus.sig_reading_refresh_requested.emit(None)
        if prev_search.name_sort != _config.searchconfig.name_sort:
            self.library.take_settings()     # the names sorted in the new order (the snapshot's sort keys)
        prev_vcfg = prev_cfg.get("viewconfig", {})
        new_vcfg = _config.to_dict()["viewconfig"]
        prev_pcfg = prev_cfg.get("playbackconfig", {})
        new_pcfg = _config.to_dict()["playbackconfig"]
        _VIEW_LAYOUT_KEYS = {"display_waveform", "display_beatgrid", "display_keystrip", "display_JumpCUE", "display_phrase"}
        layout_changed = any(prev_vcfg.get(k) != new_vcfg.get(k) for k in _VIEW_LAYOUT_KEYS)
        viewconfig_changed = prev_vcfg != new_vcfg
        playbackconfig_changed = prev_pcfg != new_pcfg or prev_deck != _config.deck_dict()
        peak_meter_config_changed = (
            prev_vcfg.get("use_output_volume_as_peak_meter_input", True)
            != new_vcfg.get("use_output_volume_as_peak_meter_input", True)
        )
        if viewconfig_changed:
            self._apply_visibility_refresh_setting(force=True)
        if prev_vcfg.get("played_tempo_key") != new_vcfg.get("played_tempo_key"):
            self.pane.send_played(force=True)   # the views' BPM and keys as heard, or the track's own
        _WAVE_STYLE_KEYS = ("waveform_style", "waveform_loudness", "mainview_wave_frame_ms_close", "mainview_wave_frame_ms_short",
                            "mainview_wave_frame_ms_long",
                            "mainview_wave_filter_order")
        # the waveform's low / mid / high ranges: the overview and the preview sum them from the stored bands
        bands_changed = any(
            [float(x) for x in (prev_vcfg.get(k) or ())] != [float(x) for x in new_vcfg[k]]
            for k in ("env_lo", "env_mid", "env_hi")
        )
        if bands_changed or any(prev_vcfg.get(k) != new_vcfg[k] for k in _WAVE_STYLE_KEYS):
            self.pane.ov.refresh_waveform()
            if not layout_changed:
                self.bus.sig_reload_UI.emit(_config)  # the waveform view takes the style when installed
        if prev_vcfg.get("library_columns") != new_vcfg["library_columns"]:
            self.pane.lib.set_columns(_config.viewconfig.library_columns)
        if prev_vcfg.get("phrase_labels") != new_vcfg["phrase_labels"]:
            set_phrase_label_names(_config.viewconfig.phrase_labels.by_label())
            self.bus.sig_phrase_labels_changed.emit()
        if playbackconfig_changed:
            if _config.deckconfig.enable_metronome:
                QtCore.QMetaObject.invokeMethod(self.metro, "start", QtCore.Qt.QueuedConnection)
            else:
                QtCore.QMetaObject.invokeMethod(self.metro, "stop", QtCore.Qt.QueuedConnection)
            QtCore.QMetaObject.invokeMethod(
                self.metro,
                "set_soundfile",
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(str, _config.deckconfig.metronome_wav_path),
            )
            QtCore.QMetaObject.invokeMethod(
                self.metro,
                "set_offset",
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(float, float(_config.deckconfig.metronome_offset_msec)),
            )
            self._apply_timestretch(bool(_config.deckconfig.use_timestretch))
            self._apply_click_settings(_config)
        if playbackconfig_changed or peak_meter_config_changed:
            self.pane.apply_playback_config(_config)
        if layout_changed:
            self.bus.sig_reload_UI.emit(_config)
        if any(prev_pcfg.get(k) != new_pcfg.get(k) for k in ("midi_input", "midi_jog_ticks")):
            self._apply_midi()

    def _open_support(self):
        # Non-modal dialog; reuse instance
        self.support_dlg.show()
        self.support_dlg.raise_()
        self.support_dlg.activateWindow()

    def _open_diagnostics(self):
        self.diagnostics_dlg.show()
        self.diagnostics_dlg.raise_()
        self.diagnostics_dlg.activateWindow()

    def _open_about(self):
        self.about_dialog.show()
        self.about_dialog.raise_()
        self.about_dialog.activateWindow()

    def is_fully_hidden_from_user(self) -> bool:
        return bool(is_window_fully_hidden(self))

    def _initialize_visibility_refresh(self) -> bool:
        try:
            self.is_fully_hidden_from_user()
        except Exception as exc:
            self._visibility_refresh_enabled = False
            self._visibility_refresh_failed = True
            print(f"[WindowVisibility] disabled: {exc}")
            return False
        self._visibility_refresh_enabled = True
        self._visibility_refresh_failed = False
        self._update_refresh_fps_for_visibility(force=True)
        return True

    def _apply_visibility_refresh_setting(self, *, force: bool = False) -> None:
        enabled_by_cfg = bool(getattr(self.cfg.viewconfig, "reduce_fps_when_occluded", True))
        if not enabled_by_cfg:
            self._visibility_refresh_timer.stop()
            self._visibility_refresh_enabled = False
            self._visibility_refresh_failed = False
            self._hidden_visibility_streak = 0
            self._apply_effective_refresh_fps(int(self.cfg.viewconfig.fps), force=True)
            return
        if self._visibility_refresh_enabled:
            self._update_refresh_fps_for_visibility(force=force)
            if not self._visibility_refresh_timer.isActive():
                self._visibility_refresh_timer.start()
            return
        if self._initialize_visibility_refresh():
            if not self._visibility_refresh_timer.isActive():
                self._visibility_refresh_timer.start()
        else:
            self._apply_effective_refresh_fps(int(self.cfg.viewconfig.fps), force=True)

    def _apply_effective_refresh_fps(self, fps: int, *, force: bool = False) -> None:
        fps = max(1, min(240, int(fps)))
        if (not force) and self._effective_refresh_fps == fps:
            return
        self._effective_refresh_fps = fps
        self.player.set_refresh_fps(fps)

    @QtCore.Slot()
    def _update_refresh_fps_for_visibility(self, *, force: bool = False) -> None:
        if not self._visibility_refresh_enabled:
            return
        target_fps = int(self.cfg.viewconfig.fps)
        try:
            is_hidden = self.is_fully_hidden_from_user()
        except Exception as exc:
            if not self._visibility_refresh_failed:
                print(f"[WindowVisibility] disabled during polling: {exc}")
            self._visibility_refresh_failed = True
            self._visibility_refresh_enabled = False
            self._visibility_refresh_timer.stop()
            self._hidden_visibility_streak = 0
            self._apply_effective_refresh_fps(int(self.cfg.viewconfig.fps), force=True)
            return
        if is_hidden:
            self._hidden_visibility_streak += 1
        else:
            self._hidden_visibility_streak = 0
        if self._hidden_visibility_streak >= self._HIDDEN_ENTER_POLLS:
            target_fps = self._HIDDEN_REFRESH_FPS
        self._apply_effective_refresh_fps(target_fps, force=force)

    def _apply_click_settings(self, cfg: config) -> None:
        """The metronome's clicks (volumes / pitches, ducking), each output's last stage and routing, and the deck as
        deck.json keeps it (trim, switches, levels, the effects picked)."""
        pcfg, deck = cfg.playbackconfig, cfg.deckconfig
        QtCore.QMetaObject.invokeMethod(
            self.metro,
            "set_click_levels",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(float, float(deck.metronome_downbeat_volume_percent) / 100.0),
            QtCore.Q_ARG(float, float(deck.metronome_downbeat_pitch_semitones)),
            QtCore.Q_ARG(float, float(deck.metronome_beat_volume_percent) / 100.0),
            QtCore.Q_ARG(float, float(deck.metronome_beat_pitch_semitones)),
        )
        QtCore.QMetaObject.invokeMethod(
            self.metro, "set_ducking", QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(bool, bool(deck.metronome_ducking)),
        )
        self.player.set_clip(pcfg.output_clip)
        self.player.set_volume_trim(float(deck.volume_trim_dbfs))
        # the switches as last left
        eq = EQ_MODES.index(deck.mixer_eq) if deck.mixer_eq in EQ_MODES else 0
        curve = FADER_CURVES.index(deck.fader_curve) if deck.fader_curve in FADER_CURVES else 0
        self.bus.sig_mixer_requested.emit("eq_mode", float(eq))
        self.bus.sig_mixer_requested.emit("fader_curve", float(curve))
        self.player.set_jog_mode(deck.jog_mode != "cdj")
        self.player.set_routing(pcfg.output_main)
        # the master's level and the effect picked as last left (the effect itself off)
        for key, value in (("master_level", deck.master_level), ("color_type", deck.color_type),
                           ("color_param", deck.color_param)):
            self.bus.sig_mixer_requested.emit(key, float(value))
        self.player.set_buffer_ms(float(pcfg.native_buffer_ms), float(pcfg.python_buffer_ms))
        self.player.set_output_device(pcfg.output_device)
        self.player.set_output_mode(pcfg.native_audio_api, bool(pcfg.native_exclusive))
        self.player.set_exclusive_rate(int(pcfg.native_exclusive_rate))
        self.player.set_process(pcfg.native_priority, bool(pcfg.native_power_throttling))
        self.player.set_stretch_profile(pcfg.native_stretch_profile)

    # The deck's MT and the editor's metronome buttons: what playing changes, applied alone and kept in deck.json a
    # second after (settings.deck_changed), not a whole settings save (that filled the settings window again and
    # pushed the click's sound again: the GUI and the audio worker held a moment, the waveform jerked)
    def _on_timestretch_toggle(self, enabled: bool) -> None:
        """The deck's MT button (the time stretch's one place)."""
        if bool(self.cfg.deckconfig.use_timestretch) == bool(enabled):
            return
        self.cfg.deckconfig.use_timestretch = bool(enabled)
        self.settings.deck_changed()
        self._apply_timestretch(bool(enabled))
        self.pane.apply_playback_config(self.cfg)

    def _on_metronome_toggle(self, enabled: bool) -> None:
        """The editor's metronome button (the metronome's on / off's one place)."""
        if bool(self.cfg.deckconfig.enable_metronome) == bool(enabled):
            return
        self.cfg.deckconfig.enable_metronome = bool(enabled)
        self.settings.deck_changed()
        QtCore.QMetaObject.invokeMethod(self.metro, "start" if enabled else "stop", QtCore.Qt.QueuedConnection)
        self.pane.apply_playback_config(self.cfg)

    def _apply_timestretch(self, enabled: bool) -> None:
        if enabled and not self.player.native:
            # Load the stretcher's numba kernels here, on the main thread, so the audio
            # thread never blocks on loading/compiling them (~0.5 s from the disk cache).
            from audioengine.python.timestretch import warm_timestretch_numba
            warm_timestretch_numba()
        self.player.set_timestretch(enabled)
    def _default_volume_linear_from_cfg(self, cfg: config) -> float:
        trim_dbfs = float(cfg.deckconfig.volume_trim_dbfs)
        percent = int(round(100.0 * max(0.0, min(1.0, float(cfg.deckconfig.volume_position)))))
        return slider_percent_to_linear(percent, trim_dbfs)

    def _default_peak_meter_gain_linear_from_cfg(self, cfg: config) -> float:
        trim_dbfs = float(cfg.deckconfig.volume_trim_dbfs)
        use_output_volume = bool(
            getattr(
                getattr(cfg, "viewconfig", None),
                "use_output_volume_as_peak_meter_input",
                True,
            )
        )
        if use_output_volume:
            return self._default_volume_linear_from_cfg(cfg)
        return trim_dbfs_to_linear(trim_dbfs)


def restart_app() -> None:
    """The app started again as a new process (from its folder, as it was started: the build's exe, else the
    module) and this one quit: a restored library is opened through the start's checks."""
    args = [] if getattr(sys, "frozen", False) else ["-m", "app.main"]
    QtCore.QProcess.startDetached(sys.executable, args, str(app_folder()))
    QtWidgets.QApplication.quit()
