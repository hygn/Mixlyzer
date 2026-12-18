from __future__ import annotations
import os
import threading
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from PySide6 import QtCore, QtWidgets
from analyzer.audio.decoder import audio_packet_hash
from audioengine.controls import KEY_SHIFT_MAX
from system import os_support
from system.os_support import path_key
from system.atomic_io import atomic_output_path
from system.version import APP_VERSION
from core.analysis_library import jobs as analysis_jobs
from core.analysis_library.stored import StoredAnalysis
from core.library.records import TrackRow
from core.library.service import LibraryService
from core.playback.player import native_engine_built
from core.settings import store as settings_store
from core.track.model import DataModel
from third_party.jams import jams_document, jams_text, marks_of
from third_party.midi_tempo_map import TempoMapError, midi_tempo_map
from third_party.rekordbox import sanitize_filename
from core.marks.colors import jump_cue_colors
from ui.config.scroll import scroll_page
from ui.edit_panel.key_picker import KeyPickButton
from ui.widgets.elided_label import ElidedLabel
from ui.widgets.jumpcue_picker import JumpCuePickButton
from analyzer.music.marks import JumpCue, JumpCueGroup
from ui.render.track_audio import MAX_SECONDS, render_track, write_wav
from views.render.keystrip import key_segment_label
from system.i18n import tr, tr_n

# the tempo change in +-% of the track's, the deck's tempo fader's WIDE range (the slider in 0.01 % steps); -100 %
# (a standstill, the fader's bottom) cannot be rendered: its least is a step above it
CHANGE_MAX = 100.0
CHANGE_MIN = -99.99
# the tempo's and the key's sliders never narrower (a handle to drag): a narrow panel puts the row under its label
SLIDER_MIN_WIDTH = 36


class _ChangeSpinBox(QtWidgets.QDoubleSpinBox):
    """A change shown signed (a tempo's +5.00 %, a key's +2.00), as the deck reads it."""

    def textFromValue(self, value: float) -> str:
        return f"{value:+.2f}"


def _number(value: float) -> str:
    """A file name's number: 150, 150.25, -1.5 (no trailing zeros)."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


class _NoteLabel(QtWidgets.QLabel):
    """A note beside a field (the track's BPM, its key): on one line where the row has room, wrapped where it has
    not (a narrow panel cuts nothing; a wrapped QLabel alone asks for less than a line and wraps with room left)."""

    def __init__(self) -> None:
        super().__init__("")
        self.setWordWrap(True)

    def sizeHint(self) -> QtCore.QSize:
        margins = self.contentsMargins()
        width = (self.fontMetrics().horizontalAdvance(self.text()) + margins.left() + margins.right()
                 + 2 * self.margin())
        return QtCore.QSize(width, super().sizeHint().height())

    def resizeEvent(self, event) -> None:
        # its row as tall as the lines it wraps into at the width it is given (a form row keeps its fields' height:
        # a third line was cut)
        super().resizeEvent(event)
        height = self.heightForWidth(self.width())
        if height > 0 and height != self.minimumHeight():
            self.setMinimumHeight(height)

    def setText(self, text: str) -> None:
        super().setText(text)
        height = self.heightForWidth(self.width())
        if height > 0 and self.width() > 0:
            self.setMinimumHeight(height)


class _ChecksAndButton(QtWidgets.QWidget):
    """A group's check boxes one under the other and its button: at their right, on the last one's line, where the
    group is wide enough for both, else under them at the right (a narrow panel cuts nothing)."""

    def __init__(self, checks, button: QtWidgets.QPushButton) -> None:
        super().__init__()
        self._column = QtWidgets.QVBoxLayout()
        self._column.setContentsMargins(0, 0, 0, 0)
        for check in checks:
            self._column.addWidget(check)
        self._button = button
        self._row = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight, self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.addLayout(self._column)
        self._row.addStretch(1)
        self._row.addWidget(button, 0, QtCore.Qt.AlignBottom | QtCore.Qt.AlignRight)

    def _side_by_side(self) -> int:
        """The width the checks and the button take on one line."""
        return self._column.minimumSize().width() + self._row.spacing() + self._button.sizeHint().width()

    def minimumSizeHint(self) -> QtCore.QSize:
        width = max(self._column.minimumSize().width(), self._button.sizeHint().width())
        return QtCore.QSize(width, self._row.minimumSize().height())

    def resizeEvent(self, event) -> None:
        direction = (QtWidgets.QBoxLayout.LeftToRight if event.size().width() >= self._side_by_side()
                     else QtWidgets.QBoxLayout.TopToBottom)
        if self._row.direction() != direction:
            self._row.setDirection(direction)
            self.updateGeometry()             # the height the other way takes
        super().resizeEvent(event)


class ExportTrackPanel(QtWidgets.QWidget):
    """The library panel's Export tab: the track's audio rendered (WAV) as it is, with a JumpCUE's jump baked in
    (the cue jumped from and the cue jumped to picked apart, each in a picker of the cues' colours as the key's) and
    / or at the tempo and / or the key changed; its beatgrid as a DAW's tempo map (a MIDI file:
    third_party.midi_tempo_map), at the track's tempo and keys or the changed ones. The tempo is changed by +-% (the
    deck's fader's WIDE range, -99.99 - +100 %) or as the BPM aimed at, from the track's BPM as the library stores
    it; the key by semitones (the deck's KEY: ±6, any fraction) or as the key aimed at in the track's mode, from the
    track's key as the library stores it (the nearest shift to it); both at once in one render (the native engine's
    time stretch and key shift). A file made at a changed tempo is named with its target BPM (150BPM; its change in
    % where the track has no BPM), at a changed key with its shift (key+2). Its marks and its audio file's identity
    as a JAMS file (third_party.jams: the track as it is, no change; its file's path and its uid each when checked).
    The marks are the deck's (as edited) when it
    holds the track, else the stored ones. The rendering and the files are made on a thread of their own, never the
    GUI's. Its file's tags are the Sync tab's (ui.library.tabs.sync)."""

    _sig_written = QtCore.Signal(str, str, str)    # what was made ("audio" / "midi" / "jams"), the file, the error
    # several tracks' files (export_of_tracks): what is made, then (the files planned, each (the track's uid, its
    # title, the file, whether it is there; or its error)); the files done of all; what was written (the files, the
    # failures (title, error))
    _sig_batch_planned = QtCore.Signal(str, object)
    _sig_batch_progress = QtCore.Signal(str, int, int)
    _sig_batch_done = QtCore.Signal(str, object, object)

    def __init__(self, library: LibraryService, parent: Optional[QtWidgets.QWidget] = None, *,
                 model: Optional[DataModel] = None) -> None:
        """``library``: the library's owner (core.library.service: the analysis)."""
        super().__init__(parent)
        self._library = library
        self._model: Optional[DataModel] = model
        self._track: Optional[TrackRow] = None      # the one track shown (None while several are)
        self._tracks: list[TrackRow] = []            # the tracks selected (set_tracks): one, or several
        self._source: Optional[Path] = None
        self._jump_cues: Optional[list[JumpCueGroup]] = None   # the track's JumpCUE groups (None: not read yet)
        self._analysis: Optional[StoredAnalysis] = None        # the track's stored analysis (None: not read yet)
        self._busy: set[str] = set()                           # what is being made ("audio", "midi")
        self._counts: dict[str, str] = {}                      # several tracks' progress, by what is made
        self._batch: dict[str, tuple] = {}                     # several tracks' export: (the folder, its options,
                                                               # the deck's marks by uid), by what is made
        self._batch_rows: dict[str, list] = {}                 # several tracks' export: the tracks, by what is made
        self._syncing = False                                  # the tempo's fields set from one another
        self._sig_written.connect(self._on_written)
        self._sig_batch_planned.connect(self._confirm_batch)
        self._sig_batch_progress.connect(self._on_batch_progress)
        self._sig_batch_done.connect(self._on_batch_done)

        self.lbl_title = ElidedLabel("-")
        self.lbl_artist = ElidedLabel("-")
        self.lbl_source = ElidedLabel("-", mode=QtCore.Qt.ElideMiddle)

        self.dest_edit = QtWidgets.QLineEdit()
        self.dest_browse = QtWidgets.QPushButton(tr("Browse..."))
        self.dest_browse.clicked.connect(self._on_browse)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #ff8080;")

        dest_layout = QtWidgets.QHBoxLayout()
        dest_layout.addWidget(self.dest_edit, 1)
        dest_layout.addWidget(self.dest_browse)

        track_form = QtWidgets.QFormLayout()
        track_form.addRow(tr("Title"), self.lbl_title)
        track_form.addRow(tr("Artist"), self.lbl_artist)
        track_form.addRow(tr("Source"), self.lbl_source)
        track_form.addRow(tr("Destination Folder"), dest_layout)

        # the tempo change: the rendering's and the tempo map's (each says whether it takes it)
        tempo = QtWidgets.QGroupBox(tr("Tempo Change"))
        tempo.setToolTip(tr("<p>Set the tempo for the rendered audio and the tempo map: up to ±100% from the "
                            "track's, or a target BPM.</p>"))
        self.sld_tempo = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_tempo.setMinimumWidth(SLIDER_MIN_WIDTH)
        self.sld_tempo.setRange(-int(round(CHANGE_MAX * 100)), int(round(CHANGE_MAX * 100)))
        self.sld_tempo.setValue(0)
        self.sld_tempo.setPageStep(100)
        self.spn_tempo = _ChangeSpinBox()
        self.spn_tempo.setDecimals(2)
        self.spn_tempo.setRange(CHANGE_MIN, CHANGE_MAX)
        self.spn_tempo.setSingleStep(0.01)
        self.spn_tempo.setSuffix(" %")
        self.spn_tempo.setValue(0.0)
        self.spn_bpm = QtWidgets.QDoubleSpinBox()
        self.spn_bpm.setDecimals(2)
        self.spn_bpm.setRange(0.01, 9999.99)
        self.spn_bpm.setSingleStep(0.1)
        self.spn_bpm.setSuffix(" BPM")
        self.lbl_source_bpm = _NoteLabel()
        self.sld_tempo.valueChanged.connect(lambda v: self._set_tempo(v / 100.0, self.sld_tempo))
        self.spn_tempo.valueChanged.connect(lambda v: self._set_tempo(v, self.spn_tempo))
        self.spn_bpm.valueChanged.connect(self._on_target_bpm)
        tempo_row = QtWidgets.QHBoxLayout()
        tempo_row.addWidget(self.sld_tempo, 1)
        tempo_row.addWidget(self.spn_tempo)
        bpm_row = QtWidgets.QHBoxLayout()
        bpm_row.addWidget(self.spn_bpm)
        bpm_row.addWidget(self.lbl_source_bpm, 1)
        tempo_form = QtWidgets.QFormLayout(tempo)
        tempo_form.addRow(tr("Tempo"), tempo_row)
        tempo_form.addRow(tr("Target BPM"), bpm_row)

        # the key change, with the tempo's or alone: the rendering's and the tempo map's keys (each says whether it
        # takes it)
        key = QtWidgets.QGroupBox(tr("Key Change"))
        key.setToolTip(tr("<p>Set the key for the rendered audio and the tempo map: up to ±{max} semitones from the "
                          "track's, or a target key.</p>").format(
                              max=KEY_SHIFT_MAX))
        self.sld_key = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_key.setMinimumWidth(SLIDER_MIN_WIDTH)
        self.sld_key.setRange(-KEY_SHIFT_MAX * 100, KEY_SHIFT_MAX * 100)      # in cents
        self.sld_key.setValue(0)
        self.sld_key.setPageStep(100)
        self.spn_key = _ChangeSpinBox()
        self.spn_key.setDecimals(2)
        self.spn_key.setRange(-float(KEY_SHIFT_MAX), float(KEY_SHIFT_MAX))
        self.spn_key.setSingleStep(1.0)                                       # a semitone, the fraction kept
        self.spn_key.setSuffix(tr(" semitones"))
        self.spn_key.setValue(0.0)
        self.btn_target_key = KeyPickButton()
        self.btn_target_key.setToolTip(tr("Pick the target key in the track's mode. The key shifts to it the "
                                          "nearest way."))
        self.lbl_source_key = _NoteLabel()
        self.sld_key.valueChanged.connect(lambda v: self._set_key_shift(v / 100.0, self.sld_key))
        self.spn_key.valueChanged.connect(lambda v: self._set_key_shift(v, self.spn_key))
        self.btn_target_key.keyChanged.connect(self._on_target_key)
        key_row = QtWidgets.QHBoxLayout()
        key_row.addWidget(self.sld_key, 1)
        key_row.addWidget(self.spn_key)
        target_key_row = QtWidgets.QHBoxLayout()
        target_key_row.addWidget(self.btn_target_key)
        target_key_row.addWidget(self.lbl_source_key, 1)
        key_form = QtWidgets.QFormLayout(key)
        key_form.addRow(tr("Key"), key_row)
        key_form.addRow(tr("Target Key"), target_key_row)

        # the track's audio rendered
        render = QtWidgets.QGroupBox(tr("Render Audio"))
        render.setToolTip(tr("<p>Writes the track as a WAV file: as it is, or with a JumpCUE's jump, the tempo or "
                             "the key changed.</p>"))
        self.btn_jump_from = JumpCuePickButton(none_text=tr("No jump"))
        self.btn_jump_to = JumpCuePickButton()
        self.btn_jump_from.setToolTip(tr("Pick the JumpCUE the audio jumps from. No jump: the whole track."))
        self.btn_jump_to.setToolTip(tr("Pick the JumpCUE the audio jumps to."))
        self.btn_jump_from.cueChanged.connect(self._update_jump_to)
        self.chk_render_tempo = QtWidgets.QCheckBox(tr("At the changed tempo"))
        self.chk_render_tempo.setChecked(True)
        self.chk_render_key = QtWidgets.QCheckBox(tr("At the changed key"))
        self.chk_render_key.setChecked(True)
        if not native_engine_built():     # the tempo and the key are changed by the native engine, as the deck plays
            for check in (self.chk_render_tempo, self.chk_render_key):
                check.setChecked(False)
                check.setEnabled(False)
            self.chk_render_tempo.setToolTip(tr("Changing the tempo needs the native audio engine, which is not "
                                                "built."))
            self.chk_render_key.setToolTip(tr("Changing the key needs the native audio engine, which is not built."))
        self.btn_render = QtWidgets.QPushButton(tr("Render"))
        self.btn_render.clicked.connect(self.render_audio)
        render_form = QtWidgets.QFormLayout()
        render_form.addRow(tr("Jump from"), self.btn_jump_from)
        render_form.addRow(tr("Jump to"), self.btn_jump_to)
        render_layout = QtWidgets.QVBoxLayout(render)
        render_layout.addLayout(render_form)
        render_layout.addWidget(_ChecksAndButton((self.chk_render_tempo, self.chk_render_key), self.btn_render))

        tempo_map = QtWidgets.QGroupBox(tr("DAW Tempo Map"))
        tempo_map.setToolTip(tr(
            "<p>Writes the track's tempo, bars and key changes as a MIDI file for a DAW. Put the audio at the "
            "project's start and import the file's tempo map there.</p>"))
        self.chk_map_tempo = QtWidgets.QCheckBox(tr("At the changed tempo"))
        self.chk_map_tempo.setChecked(True)
        self.chk_map_tempo.setToolTip(tr("<p>Writes the tempo map of the audio rendered at the changed tempo. Off: "
                                         "the track as it is.</p>"))
        self.chk_map_key = QtWidgets.QCheckBox(tr("At the changed key"))
        self.chk_map_key.setChecked(True)
        self.chk_map_key.setToolTip(tr("<p>Writes the keys of the audio rendered at the changed key (the nearest "
                                       "semitone). Off: the track's own keys.</p>"))
        self.btn_tempo_map = QtWidgets.QPushButton(tr("Export MIDI"))
        self.btn_tempo_map.clicked.connect(self.export_tempo_map)
        QtWidgets.QVBoxLayout(tempo_map).addWidget(
            _ChecksAndButton((self.chk_map_tempo, self.chk_map_key), self.btn_tempo_map))

        jams = QtWidgets.QGroupBox("JAMS")
        jams.setToolTip(tr("<p>Writes the track's beats, tempo, keys, phrases and cues as a JAMS file for music "
                           "analysis tools.</p>"))
        # what it holds as last checked (deck.json: deckconfig's export_jams_ values)
        deck = settings_store.current().deckconfig
        self.chk_jams_path = QtWidgets.QCheckBox(tr("Include file path"))
        self.chk_jams_path.setChecked(bool(getattr(deck, "export_jams_path", True)))
        self.chk_jams_path.setToolTip(tr("<p>Writes the audio file's path into the file. Off: the audio file is "
                                         "identified by its audio's hash alone.</p>"))
        self.chk_jams_uid = QtWidgets.QCheckBox(tr("Include track UID"))
        self.chk_jams_uid.setChecked(bool(getattr(deck, "export_jams_uid", True)))
        self.chk_jams_uid.setToolTip(tr("<p>Writes the track's ID in this library into the file.</p>"))
        for box, name in ((self.chk_jams_path, "export_jams_path"), (self.chk_jams_uid, "export_jams_uid")):
            box.toggled.connect(lambda on, name=name: self._keep_choice(name, on))
        self.btn_jams = QtWidgets.QPushButton(tr("Export JAMS"))
        self.btn_jams.clicked.connect(self.export_jams)
        QtWidgets.QVBoxLayout(jams).addWidget(
            _ChecksAndButton((self.chk_jams_path, self.chk_jams_uid), self.btn_jams))
        self._buttons = {"audio": self.btn_render, "midi": self.btn_tempo_map, "jams": self.btn_jams}

        self.lbl_progress = QtWidgets.QLabel("")
        self.lbl_progress.setWordWrap(True)

        # a field too wide for its label's line goes under the label (a narrow panel cuts nothing)
        for form in (track_form, tempo_form, key_form, render_form):
            form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)

        # the fields scroll (as the Edit tab's): the panel never holds the library taller than a small window
        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.addLayout(track_form)
        layout.addWidget(tempo)
        layout.addWidget(key)
        layout.addWidget(render)
        layout.addWidget(tempo_map)
        layout.addWidget(jams)
        layout.addWidget(self.lbl_progress)
        layout.addWidget(self.status_label)
        layout.addStretch(1)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scroll_page(body), 1)
        self._set_tempo(0.0, None)
        self._set_key_shift(0.0, None)
        self._populate_jump_cues()

    @staticmethod
    def _keep_choice(name: str, on: bool) -> None:
        setattr(settings_store.current().deckconfig, name, bool(on))
        settings_store.deck_changed()

    def track_uid(self) -> Optional[str]:
        return self._tracks[0].uid if self._tracks else None

    def track_uids(self) -> tuple:
        return tuple(t.uid for t in self._tracks)

    def _several(self) -> bool:
        return len(self._tracks) > 1

    # ---- the tempo change ----

    def _source_bpm(self) -> float:
        """The track's BPM as the library stores it (its main tempo); 0: none."""
        bpm = self._track.bpm if self._track is not None else None
        return float(bpm) if bpm and bpm > 0 else 0.0

    def _set_tempo(self, change: float, origin: Optional[QtWidgets.QWidget]) -> None:
        """The tempo set to ``change`` (+-% of the track's) from ``origin`` (the slider, the % field, the target BPM;
        None: the program): the other fields follow (the target BPM from the track's BPM)."""
        if self._syncing:
            return
        self._syncing = True
        try:
            change = min(CHANGE_MAX, max(CHANGE_MIN, float(change)))
            if origin is not self.sld_tempo:
                self.sld_tempo.setValue(int(round(change * 100)))
            if origin is not self.spn_tempo:
                self.spn_tempo.setValue(change)
            source = self._source_bpm()
            if origin is not self.spn_bpm and source:
                self.spn_bpm.setValue(source * (1.0 + change / 100.0))
        finally:
            self._syncing = False

    def _on_target_bpm(self, bpm: float) -> None:
        source = self._source_bpm()
        if source and not self._syncing:
            self._set_tempo(100.0 * (bpm / source - 1.0), self.spn_bpm)

    def _show_source_bpm(self) -> None:
        source = self._source_bpm()
        self.spn_bpm.setEnabled(bool(source))
        self._syncing = True          # a value clamped to the new range is no target typed
        self.spn_bpm.setRange(0.01, max(0.02, 2.0 * source) if source else 9999.99)
        self._syncing = False
        self.lbl_source_bpm.setText(tr("from {bpm} BPM").format(bpm=f"{source:.2f}") if source
                                    else tr("from each track's BPM") if self._several()
                                    else tr("The track has no BPM."))
        self._set_tempo(self.spn_tempo.value(), None)

    def speed(self) -> float:
        """The tempo changed, as times the track's speed (1: as it is): the target BPM over the track's (the BPM
        rendered to exactly as shown; the % field rounds to its 0.01 %), the % where the track has none."""
        source = self._source_bpm()
        if source and self.spn_tempo.value() != 0.0:
            return self.spn_bpm.value() / source
        return 1.0 + self.spn_tempo.value() / 100.0

    def _tempo_suffix(self, speed: float) -> str:
        """A file name's mark of the tempo changed ("" at the track's own): the target BPM (150BPM, 150.25BPM),
        or the change where the track has no BPM (+5.00%)."""
        if speed == 1.0:
            return ""
        if self._source_bpm():
            return "_" + _number(self.spn_bpm.value()) + "BPM"
        return f"_{100.0 * (speed - 1.0):+.2f}%"

    # ---- the key change ----

    def _source_key(self) -> Optional[int]:
        """The track's key as the library stores it (0 - 11 major, 12 - 23 minor); None: none."""
        key = self._track.key if self._track is not None else None
        return int(key) if isinstance(key, int) and 0 <= key <= 23 else None

    def _set_key_shift(self, shift: float, origin: Optional[QtWidgets.QWidget]) -> None:
        """The key shifted by ``shift`` semitones from ``origin`` (the slider, the field, the target key; None: the
        program): the other fields follow (the target key the nearest semitone's from the track's key)."""
        if self._syncing:
            return
        self._syncing = True
        try:
            shift = min(float(KEY_SHIFT_MAX), max(-float(KEY_SHIFT_MAX), float(shift)))
            if origin is not self.sld_key:
                self.sld_key.setValue(int(round(shift * 100)))
            if origin is not self.spn_key:
                self.spn_key.setValue(shift)
            source = self._source_key()
            if origin is not self.btn_target_key and source is not None:
                mode = source - source % 12
                self.btn_target_key.setKey(mode + (source + int(round(shift))) % 12)
        finally:
            self._syncing = False

    def _on_target_key(self, key: int) -> None:
        """The target key picked: the shift to it the nearest way (a tritone up, or down where the shift was)."""
        source = self._source_key()
        if source is None or self._syncing:
            return
        steps = (key - source) % 12
        if steps > 6 or (steps == 6 and self.spn_key.value() < 0):
            steps -= 12
        self._set_key_shift(float(steps), self.btn_target_key)

    def _show_source_key(self) -> None:
        source = self._source_key()
        self.btn_target_key.setEnabled(source is not None)
        self.btn_target_key.setMode(None if source is None else source >= 12)   # a shift keeps the mode
        self.lbl_source_key.setText(tr("from {key}").format(key=key_segment_label(source)) if source is not None
                                    else tr("from each track's key") if self._several()
                                    else tr("The track has no key."))
        self._set_key_shift(self.spn_key.value(), None)

    def key_shift(self) -> float:
        """The key changed, in semitones (0: as it is; any fraction, as the deck's KEY)."""
        return float(self.spn_key.value())

    @staticmethod
    def _key_suffix(semitones: float) -> str:
        """A file name's mark of the key changed ("" at the track's own): its shift (key+2, key-1.5)."""
        return "" if semitones == 0.0 else "_key" + ("+" if semitones > 0 else "") + _number(semitones)

    def set_tracks(self, tracks: list[TrackRow]) -> None:
        """The tracks selected: one shown as set_track does; several by the first one's title, artist and file and how many more, the tempo and the key
        changed by % and semitones for each, a file made per track (the tempo map), the audio's render (one
        track's) off."""
        if len(tracks) <= 1:
            if tracks:
                self.set_track(tracks[0])
            return
        self._tracks = list(tracks)
        self._track, self._source = None, None
        self._jump_cues, self._analysis = [], None
        self._show_source_bpm()
        self._show_source_key()
        show_first_of(self.lbl_title, self.lbl_artist, self.lbl_source, tracks)
        self.status_label.clear()
        # their folder when they share one, else the first one's (the paths as stored: nothing opened here)
        folders = {os.path.dirname(t.path or "") for t in tracks}
        self.dest_edit.setText(folders.pop() if len(folders) == 1 else os.path.dirname(tracks[0].path or ""))
        self._populate_jump_cues()
        self._update_buttons()

    def _update_buttons(self) -> None:
        """Each button usable unless its file is being made; the render, one track's, off while several are."""
        for kind, button in self._buttons.items():
            button.setEnabled(kind not in self._busy and not (kind == "audio" and self._several()))

    def set_track(self, track: TrackRow) -> None:
        self._track = track
        self._tracks = [track]
        self._jump_cues = None
        self._analysis = None
        self._show_source_bpm()
        self._show_source_key()
        self.lbl_title.setText(track.title or "-")
        self.lbl_artist.setText(track.artist or "-")

        resolved = track_source(track, self._model)
        self._source = resolved if resolved else None
        self.lbl_source.setText(str(resolved) if resolved else (track.path or "-"))
        self.status_label.clear()

        if resolved and resolved.exists():
            self.dest_edit.setText(str(resolved.parent))
        elif resolved:
            self.dest_edit.setText(str(resolved.parent))
            self.status_label.setText(tr("Source file not found at the specified path."))
        else:
            self.dest_edit.clear()
            self.status_label.setText(tr("Source path is invalid."))
        self._populate_jump_cues()
        self._read_jump_cues()
        self._update_buttons()

    def _on_browse(self) -> None:
        current = self.dest_edit.text().strip()
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            tr("Select Destination Folder"),
            current or (str(self._source.parent) if self._source else os.getcwd()),
        )
        if directory:
            self.dest_edit.setText(directory)

    def _destination(self) -> Optional[Path]:
        """The destination folder (made if need be), or None (said)."""
        if not self._tracks:
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr("No track is selected."))
            return None
        dest_text = self.dest_edit.text().strip()
        if not dest_text:
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr("Please select a destination folder."))
            return None
        dest_dir = Path(dest_text).expanduser()
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, tr("Export Track"), tr("Cannot create destination folder:\n{error}").format(error=exc))
            return None
        return dest_dir

    def _overwrite(self, path: Path) -> bool:
        """``path`` may be written: it does not exist, or the user said to overwrite it."""
        if not path.exists():
            return True
        reply = QtWidgets.QMessageBox.question(
            self,
            tr("Export Track"),
            tr("'{name}' already exists.\nOverwrite?").format(name=path.name),
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply == QtWidgets.QMessageBox.StandardButton.Yes

    def _marks(self, then):
        """What holds the track's marks (beats, tempo_segments, key_segments, phrases, cue_points, jump_cues,
        duration_sec): the deck (as edited) when it holds the track, else its stored analysis; None while that is
        read (``then()`` called when it comes)."""
        if self._model_holds_track():
            return self._model
        if self._analysis is not None:
            return self._analysis
        uid = self._track.uid

        def came(analysis) -> None:
            if self._track is None or self._track.uid != uid:
                return
            if analysis is None:
                QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr("The track's analysis could not be read."))
                return
            self._analysis = analysis
            then()

        self._library.read(analysis_jobs.analysis, uid, done=came)
        return None

    def export_tempo_map(self) -> None:
        """The track's beatgrid as a MIDI file (third_party.midi_tempo_map): the deck's marks when it holds the
        track (as edited), else the stored ones. Several tracks: export_of_tracks."""
        if self._several():
            self.export_of_tracks("midi")
            return
        dest_dir = self._destination()
        if dest_dir is None:
            return
        held = self._marks(self.export_tempo_map)
        if held is None:
            return
        marks = (held.beats, held.tempo_segments, held.key_segments, held.duration_sec)
        if "midi" in self._busy:
            return
        title = self._track.title or (self._source.stem if self._source else "")
        speed = self.speed() if self.chk_map_tempo.isChecked() else 1.0
        semitones = self.key_shift() if self.chk_map_key.isChecked() else 0.0
        out_path = dest_dir / (f"{sanitize_filename(title or 'track')}_tempo_map{self._tempo_suffix(speed)}"
                               f"{self._key_suffix(semitones)}.mid")
        if not self._overwrite(out_path):
            return
        self._start("midi", self._tempo_map_job, out_path, marks, title, speed, int(round(semitones)))

    def _tempo_map_job(self, out_path: Path, marks: tuple, title: str, speed: float, semitones: int) -> None:
        """(a thread of its own) The tempo map made and written."""
        error = _write_tempo_map(out_path, marks, title, speed, semitones)
        self._sig_written.emit("midi", "" if error else str(out_path), error)

    def export_jams(self) -> None:
        """The track's marks and its audio file's identity as a JAMS file (third_party.jams): the deck's marks when
        it holds the track (as edited), else the stored ones. Several tracks: export_of_tracks."""
        if "jams" in self._busy:
            return
        if self._several():
            self.export_of_tracks("jams")
            return
        dest_dir = self._destination()
        if dest_dir is None:
            return
        source = self._source
        if source is None or not source.is_file():
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr("Source file not found at the specified path."))
            return
        held = self._marks(self.export_jams)
        if held is None:
            return
        track = self._track
        marks = marks_of(held, track.duration or 0.0)
        about = dict(title=track.title or "", artist=track.artist or "", album=track.album or "",
                     path=str(source) if self.chk_jams_path.isChecked() else None,
                     uid=track.uid if self.chk_jams_uid.isChecked() else None, total_samples=track.total_samples)
        out_path = dest_dir / f"{sanitize_filename(track.title or source.stem)}.jams"
        if not self._overwrite(out_path):
            return
        self._start("jams", self._jams_job, out_path, source, marks, about)

    def _jams_job(self, out_path: Path, source: Path, marks: dict, about: dict) -> None:
        """(a thread of its own) The audio file's hash read, the JAMS file made and written."""
        error = _write_jams(out_path, source, marks, about)
        self._sig_written.emit("jams", "" if error else str(out_path), error)

    def render_audio(self) -> None:
        """The track's audio rendered to a WAV file in the destination folder: the jump picked baked in (none: the
        whole track), at the tempo and the key changed when asked (both at once in one render)."""
        if "audio" in self._busy:
            return
        dest_dir = self._destination()
        if dest_dir is None:
            return
        source = self._source
        if source is None or not source.is_file():
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr("Source file not found at the specified path."))
            return
        jump_from, jump_to = self.btn_jump_from.cue(), self.btn_jump_to.cue()
        jump = None
        if isinstance(jump_from, JumpCue):
            if not isinstance(jump_to, JumpCue) or jump_to == jump_from:
                QtWidgets.QMessageBox.warning(self, tr("Export Track"),
                                              tr("Pick the JumpCUE jumped to, another than the one jumped from."))
                return
            jump = (float(jump_from.point), float(jump_to.point))
        speed = self.speed() if self.chk_render_tempo.isChecked() and self.chk_render_tempo.isEnabled() else 1.0
        semitones = self.key_shift() if self.chk_render_key.isChecked() and self.chk_render_key.isEnabled() else 0.0
        duration = float(self._track.duration or 0.0)
        if duration / speed > MAX_SECONDS:
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr(
                "At this tempo the audio is longer than {minutes} minutes.").format(
                minutes=MAX_SECONDS // 60))
            return
        name = sanitize_filename(self._track.title or source.stem)
        if jump is not None:
            name += "_jump_" + sanitize_filename(f"{jump_from.label.strip()}_to_{jump_to.label.strip()}")
        name += (self._tempo_suffix(speed) + self._key_suffix(semitones)) or ("" if jump is not None else "_render")
        out_path = dest_dir / f"{name}.wav"
        if path_key(out_path) == path_key(source):     # never the track's own file
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), tr("The track's own file is not written over."))
            return
        if not self._overwrite(out_path):
            return
        self._start("audio", self._render_job, out_path, str(source), jump, speed, semitones)

    def _render_job(self, out_path: Path, source: str, jump: Optional[tuple[float, float]], speed: float,
                    semitones: float) -> None:
        """(a thread of its own) The audio rendered and written."""
        try:
            pcm, rate = render_track(source, jump, speed, semitones)
            write_wav(out_path, pcm, rate)
        except Exception as exc:          # a decode, the engine's render or the write: said, nothing left half
            self._sig_written.emit("audio", "", tr("The audio could not be rendered: {error}").format(error=exc))
        else:
            self._sig_written.emit("audio", str(out_path), "")

    def _start(self, kind: str, job, *args) -> None:
        """``job(*args)`` on a thread of its own, its button off and the panel saying so until it is done."""
        self._busy.add(kind)
        self._update_buttons()
        self._show_progress()
        threading.Thread(target=job, args=args, daemon=True).start()

    def _show_progress(self) -> None:
        texts = {"audio": tr("Rendering the audio..."), "midi": tr("Writing the tempo map..."),
                 "jams": tr("Writing the JAMS file...")}
        self.lbl_progress.setText(" ".join(self._counts.get(kind, text) for kind, text in texts.items()
                                           if kind in self._busy))

    # several tracks: a file each, planned (the paths, the ones there) on a thread, the overwrite asked once, then
    # written on a thread, each track's marks asked of the library's owner there
    def export_of_tracks(self, kind: str) -> None:
        """A ``kind`` file ("midi": the tempo map; "jams": the marks with the audio file's identity) of each selected
        track into the destination folder, named as one track's is (the tempo's mark from each track's BPM); the
        marks the deck's for the track it holds, else each one's stored ones."""
        if kind in self._busy or not self._several():
            return
        dest_dir = self._destination()
        if dest_dir is None:
            return
        rows = list(self._tracks)
        if kind == "midi":
            speed = self.speed() if self.chk_map_tempo.isChecked() else 1.0
            semitones = self.key_shift() if self.chk_map_key.isChecked() else 0.0
            options = dict(speed=speed, semitones=semitones)
        elif kind == "jams":
            options = dict(path=self.chk_jams_path.isChecked(), uid=self.chk_jams_uid.isChecked())
        else:
            return
        # the deck's marks as edited, for the track it holds (read here: the model is the GUI thread's)
        held = {row.uid: self._held_marks(kind, self._model, row) for row in rows if model_holds(self._model, row)}
        self._batch[kind] = (dest_dir, options, held)
        self._batch_rows[kind] = rows
        self._busy.add(kind)
        self._counts[kind] = tr("Finding the files...")
        self._update_buttons()
        self._show_progress()
        threading.Thread(target=self._batch_plan_job, args=(kind, rows, dest_dir, options), daemon=True).start()

    @staticmethod
    def _held_marks(kind: str, held, row: Optional[TrackRow]):
        """What a ``kind`` file is made of, read from what holds the track's marks (the deck, on the GUI thread; a
        stored analysis)."""
        if kind == "jams":
            return marks_of(held, (row.duration if row is not None else 0.0) or 0.0)
        return (held.beats, held.tempo_segments, held.key_segments, held.duration_sec)

    def _batch_plan_job(self, kind: str, rows: list, dest_dir: Path, options: dict) -> None:
        """A worker thread: each track's file named (one name a track: a second track of a name numbered) and
        looked for; a JAMS file's audio file found."""
        out, taken = [], set()
        for row in rows:
            title = row.title or Path(row.path or "").stem or row.uid
            try:
                if kind == "jams":
                    source = track_source(row, None)
                    if source is None or not source.is_file():
                        out.append((row.uid, title, None, False, tr("Source file not found at the specified path.")))
                        continue
                name = _batch_name(kind, row, options)
                stem, n = name, 2
                while path_key(str(dest_dir / name)) in taken:
                    name = f"{Path(stem).stem}_{n}{Path(stem).suffix}"
                    n += 1
                taken.add(path_key(str(dest_dir / name)))
                path = dest_dir / name
                out.append((row.uid, title, path, path.exists(), ""))
            except Exception as exc:
                out.append((row.uid, title, None, False, str(exc)))
        self._sig_batch_planned.emit(kind, out)

    def _confirm_batch(self, kind: str, planned: list) -> None:
        """The files there asked about once (overwritten, skipped, or nothing written), then the files written on a
        thread."""
        there = [p for p in planned if p[3]]
        skip = False
        if there:
            answer = QtWidgets.QMessageBox.question(
                self, tr("Export Track"),
                tr("Already in the destination folder: {count}\nOverwrite? (No: skip them)").format(count=len(there)),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.No)
            if answer not in (QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No):
                self._end_batch(kind)
                return
            skip = answer == QtWidgets.QMessageBox.No
        _dest, options, held = self._batch[kind]
        items = [p for p in planned if not (skip and p[3])]
        threading.Thread(target=self._batch_write_job, args=(kind, items, options, held, len(planned) - len(items)),
                         daemon=True).start()

    def _batch_write_job(self, kind: str, items: list, options: dict, held: dict, skipped: int) -> None:
        """A worker thread: each track's file made and written, its marks asked of the library's owner (the deck's
        for the track it holds), the next after it whatever it gave."""
        written, failed = [], []
        rows = {row.uid: row for row in self._batch_rows.get(kind, [])}
        for i, (uid, title, path, _there, error) in enumerate(items):
            if new_percent(i, len(items)):
                self._sig_batch_progress.emit(kind, i, len(items))
            if not error:
                try:
                    marks = held.get(uid)
                    if marks is None:
                        analysis = self._library.call(analysis_jobs.analysis, uid)
                        if analysis is None:
                            raise LookupError(tr("The track's analysis could not be read."))
                        marks = self._held_marks(kind, analysis, rows.get(uid))
                    if kind == "jams":
                        row = rows[uid]
                        source = track_source(row, None)
                        about = dict(title=row.title or "", artist=row.artist or "", album=row.album or "",
                                     path=str(source) if options["path"] else None,
                                     uid=row.uid if options["uid"] else None, total_samples=row.total_samples)
                        error = _write_jams(path, source, marks, about)
                    else:
                        error = _write_tempo_map(path, marks, title, options["speed"],
                                                 int(round(options["semitones"])))
                except Exception as exc:       # said for this track, the others go on
                    error = str(exc)
            if error:
                failed.append((title, error))
            else:
                written.append(str(path))
        self._sig_batch_done.emit(kind, written, (failed, skipped))

    def _on_batch_progress(self, kind: str, done: int, total: int) -> None:
        text = {"midi": tr("Writing the tempo maps... {done} / {total}"),
                "jams": tr("Writing the JAMS files... {done} / {total}")}[kind]
        self._counts[kind] = text.format(done=done, total=total)
        self._show_progress()

    def _end_batch(self, kind: str) -> None:
        self._busy.discard(kind)
        self._counts.pop(kind, None)
        self._batch.pop(kind, None)
        self._batch_rows.pop(kind, None)
        self._update_buttons()
        self._show_progress()

    def _on_batch_done(self, kind: str, written: list, more: tuple) -> None:
        failed, skipped = more
        folder = str(Path(written[0]).parent) if written else ""
        self._end_batch(kind)
        lines = [tr("Written: {count}").format(count=len(written))]
        if skipped:
            lines.append(tr("Skipped (already there): {count}").format(count=skipped))
        if failed:
            lines.append(tr("Failed: {count}").format(count=len(failed)))
        if folder:
            lines.append(tr("Folder: {folder}").format(folder=folder))
        show_outcome(self, tr("Export Track"), lines, failed)

    def _on_written(self, kind: str, path: str, error: str) -> None:
        self._busy.discard(kind)
        self._update_buttons()
        self._show_progress()
        if error:
            QtWidgets.QMessageBox.warning(self, tr("Export Track"), error)
        else:
            QtWidgets.QMessageBox.information(self, tr("Export Track"),
                                              tr("Written: {path}").format(path=path))

    def _load_jump_cues(self) -> Optional[list[JumpCueGroup]]:
        """The track's JumpCUE groups: the deck's (as edited) when it holds the track, else the stored ones as read
        on the library thread (set_track asks for them; None until they come)."""
        if self._jump_cues is not None:
            return self._jump_cues
        if self._track is None or not self._track.uid:
            return None
        # Prefer in-memory model data when it matches the requested track.
        if self._model_holds_track():
            self._jump_cues = list(self._model.jump_cues)
            return self._jump_cues
        return None

    def _model_holds_track(self) -> bool:
        return model_holds(self._model, self._track)

    def _read_jump_cues(self) -> None:
        """The track's stored analysis asked of the library's owner (not the deck's track); the JumpCUEs listed
        when it comes."""
        if self._track is None or not self._track.uid or self._load_jump_cues() is not None:
            return
        uid = self._track.uid

        def came(analysis) -> None:
            if self._track is None or self._track.uid != uid:
                return
            if analysis is None:
                self.status_label.setText(tr("The track's analysis could not be read."))
                return
            self._analysis = analysis
            self._jump_cues = list(analysis.jump_cues)
            self._populate_jump_cues()

        self._library.read(analysis_jobs.analysis, uid, done=came)

    def _populate_jump_cues(self) -> None:
        """The JumpCUEs in both pickers, each in its group's colour, by letter (any two may be picked: the jump need
        not be one of a group); the cue jumped from may be none (no jump)."""
        entries = jump_cue_colors(list(self._load_jump_cues() or []))
        self.btn_jump_from.setCues(entries)
        self.btn_jump_to.setCues(entries)
        self.btn_jump_from.setEnabled(bool(entries))
        self._update_jump_to()

    def _update_jump_to(self) -> None:
        """The cue jumped to picked only with a cue jumped from (by default the next one after it)."""
        jump_from = self.btn_jump_from.cue()
        self.btn_jump_to.setEnabled(jump_from is not None)
        cues = self.btn_jump_to.cues()
        if jump_from is not None and self.btn_jump_to.cue() in (None, jump_from) and len(cues) > 1:
            self.btn_jump_to.setCue(cues[(cues.index(jump_from) + 1) % len(cues)])


def show_first_of(title: ElidedLabel, artist: ElidedLabel, source: ElidedLabel, tracks: list[TrackRow]) -> None:
    """Several tracks in a tab's one-track fields: the first one's title, artist and file, each "and N more" after
    it (only the first one's value cut to the field: the count always shown)."""
    template = tr_n("{title} and {count} more", "{title} and {count} more", len(tracks) - 1).format(
        title="{part}", count=len(tracks) - 1)
    first = tracks[0]
    for label, value in ((title, first.title), (artist, first.artist), (source, first.path)):
        label.setTemplate(template, value or "-")


def _write_tempo_map(out_path: Path, marks: tuple, title: str, speed: float, semitones: int) -> str:
    """The tempo map of ``marks`` (beats, tempo rows, key rows, duration) made and written; the error ("": written)."""
    try:
        data = midi_tempo_map(*marks[:3], title=title, duration_sec=float(marks[3] or 0.0), speed=speed,
                              semitones=semitones)
        with atomic_output_path(out_path) as temporary:
            temporary.write_bytes(data)
    except TempoMapError:
        return tr("The track has no beatgrid to write.")
    except OSError as exc:
        return tr("The file could not be written: {error}").format(error=exc)
    return ""


def _write_jams(out_path: Path, source: Path, marks: dict, about: dict) -> str:
    """The audio file's hash read, the JAMS file of ``marks`` and ``about`` made and written; the error ("":
    written)."""
    try:
        audio = audio_packet_hash(str(source))
        if audio is None:
            return tr("The audio file could not be read.")
        document = jams_document(**marks, **about, file_size=source.stat().st_size, audio=audio,
                                 app_version=APP_VERSION)
        with atomic_output_path(out_path) as temporary:
            temporary.write_text(jams_text(document), encoding="utf-8")
    except OSError as exc:
        return tr("The file could not be written: {error}").format(error=exc)
    except Exception as exc:          # anything else said, the button given back
        return tr("The JAMS file could not be made: {error}").format(error=exc)
    return ""


def _batch_name(kind: str, row: TrackRow, options: dict) -> str:
    """A ``kind`` file's name for one of several tracks, as one track's is named: a JAMS file its title; a tempo
    map with the tempo's mark from its own BPM (its change in % where it has none), the key's shift."""
    title = sanitize_filename(row.title or Path(row.path or "").stem or "track")
    if kind == "jams":
        return f"{title}.jams"
    speed, semitones = options["speed"], options["semitones"]
    tempo = ""
    if speed != 1.0:
        tempo = ("_" + _number(float(row.bpm) * speed) + "BPM" if row.bpm and row.bpm > 0
                 else f"_{100.0 * (speed - 1.0):+.2f}%")
    key = "" if semitones == 0.0 else "_key" + ("+" if semitones > 0 else "") + _number(semitones)
    return f"{title}_tempo_map{tempo}{key}.mid"


def resolve_track_path(raw: str | None) -> Optional[Path]:
    """A stored path (a file:// URL too) as a local path; None: none or not a path."""
    if not raw:
        return None
    candidate: Optional[str]
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        path_part = unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            path_part = f"/{parsed.netloc}{path_part}"
        if os_support.IS_WINDOWS and path_part.startswith("/"):
            path_part = path_part.lstrip("/")
        candidate = path_part
    else:
        candidate = unquote(raw)
    try:
        return Path(candidate).expanduser()
    except (TypeError, ValueError):
        return None


def track_source(track: TrackRow, model: Optional[DataModel]) -> Optional[Path]:
    """The track's audio file: its stored path, else the deck's track's."""
    return resolve_track_path(track.path) or resolve_track_path(
        getattr(model, "properties", {}).get("path") if model else None)


DETAILS_MOST = 1000     # an outcome's details list this many tracks at most


def new_percent(i: int, n: int) -> bool:
    """Whether a loop's ``i``-th of ``n`` starts a new percent (its progress said then only: a signal per track
    would pile up in the GUI's queue over many thousands)."""
    return i == 0 or i * 100 // max(n, 1) != (i - 1) * 100 // max(n, 1)


def failure_counts(failed: list) -> list[str]:
    """Several tracks' failures ((title, error)) by error, each with how many tracks: no track named."""
    counts: dict[str, int] = {}
    for _title, error in failed:
        counts[error] = counts.get(error, 0) + 1
    return [tr("{error}: {count}").format(count=n, error=error.rstrip(".")) for error, n in counts.items()]


def show_outcome(parent: QtWidgets.QWidget, title: str, lines: list[str], failed: list) -> None:
    """A batch's outcome: ``lines``, then its failures counted by error; each track's own behind Show Details."""
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning if failed else QtWidgets.QMessageBox.Information,
                                title, "\n".join(list(lines) + failure_counts(failed)), parent=parent)
    if failed:
        lines = [tr("{title}: {error}").format(title=t, error=e) for t, e in failed[:DETAILS_MOST]]
        if len(failed) > DETAILS_MOST:
            more = len(failed) - DETAILS_MOST
            lines.append(tr("Not listed: {count}").format(count=more))
        box.setDetailedText("\n".join(lines))
    box.exec()


def model_holds(model: Optional[DataModel], track: Optional[TrackRow]) -> bool:
    """The deck holds ``track`` (its marks as edited are the model's)."""
    if model is None or track is None:
        return False
    model_path = (getattr(model, "properties", {}) or {}).get("path")
    return bool(model_path and track.path and path_key(model_path) == path_key(track.path))
