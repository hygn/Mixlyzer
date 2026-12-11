"""Import Analysis: an analysis file read as JAMS-mxl-sbx1's marks (third_party.jams' JamsMarks: a JAMS-mxl file
as it is, another program's JAMS made into one first, third_party.jams.plain_document, a MIDI tempo map too,
third_party.midi_tempo_map.midi_document), against a track's stored
marks kind by kind (core.library.records.MARK_KINDS): which differ and how each reads now and after, for the
confirmation (ImportAnalysisDialog, a ui.windows.changes_dialog with the track imported to over it: another library
track or a file the library does not hold, analyzed first, picked there); the kinds chosen as
core.library.jobs.import_marks takes them."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from PySide6 import QtCore, QtWidgets

from analyzer.audio.decoder import AUDIO_EXTENSIONS
from core.analysis_library.stored import StoredAnalysis
from core.library.records import MARK_KINDS
from core.marks.phrases import phrase_abbrev
from core.track.marks import jump_cue_groups, key_rows, tempo_rows
from system.i18n import tr, tr_mark, tr_n
from third_party.jams import MAX_TEXT_BYTES, JamsFormatError, JamsMarks, marks_from_document, read_any_jams
from third_party.midi_tempo_map import MAX_FILE_BYTES, midi_document
from ui.widgets.elided_label import ElidedLabel
from ui.windows.changes_dialog import ChangesDialog
from views.render.keystrip import key_segment_label

KIND_NAMES = {"beatgrid": tr_mark("Beatgrid"), "keys": tr_mark("Keys"), "phrases": tr_mark("Phrases"),
              "cue_points": tr_mark("CUE Points"), "jump_cues": tr_mark("JumpCUEs")}


# the files an analysis is imported from, by their suffix
JAMS_SUFFIXES = (".jams",)
MIDI_SUFFIXES = (".mid", ".midi")
ANALYSIS_SUFFIXES = JAMS_SUFFIXES + MIDI_SUFFIXES


def read_analysis_file(path: str) -> JamsMarks:
    """The marks of an analysis file (ANALYSIS_SUFFIXES), each through JAMS-mxl's reader (a JAMS of another
    program's and a MIDI tempo map made JAMS-mxl documents first); ValueError (JamsFormatError,
    MidiFormatError) for a file it cannot take, OSError for one it cannot read."""
    midi = path.lower().endswith(MIDI_SUFFIXES)
    if os.path.getsize(path) > (MAX_FILE_BYTES if midi else MAX_TEXT_BYTES):
        raise JamsFormatError("the file: too large")
    with open(path, "rb") as f:
        data = f.read()
    return marks_from_document(midi_document(data)) if midi else read_any_jams(data)


def kind_fields() -> list[tuple[str, str]]:
    """(kind, its name translated) in MARK_KINDS' order, as the confirmation shows them."""
    return [(kind, tr(KIND_NAMES[kind])) for kind in MARK_KINDS]


def _mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _bpm(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _beatgrid_text(beats: np.ndarray, rows: np.ndarray) -> str:
    if not np.size(beats):
        return ""
    tempos = np.concatenate([rows[:, 2], rows[:, 5]]) if rows.size else np.empty(0)
    if tempos.size == 0:
        bpm = "?"
    elif float(tempos.min()) == float(tempos.max()):
        bpm = _bpm(float(tempos.min()))
    else:
        bpm = f"{_bpm(float(tempos.min()))}–{_bpm(float(tempos.max()))}"
    n = int(np.size(beats))
    return tr_n("{n} beat at {bpm} BPM", "{n} beats at {bpm} BPM", n).format(n=n, bpm=bpm)


def _keys_text(rows: np.ndarray) -> str:
    names = [key_segment_label(int(pitch) % 12 + (12 if int(minor) == 1 else 0)) for pitch, minor, *_ in rows]
    return ", ".join(name for i, name in enumerate(names) if i == 0 or name != names[i - 1])


def _same_rows(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def mark_changes(now: StoredAnalysis, marks: JamsMarks) -> list[tuple[str, str, str]]:
    """The kinds whose marks the file has otherwise than the track: (kind, how the track's read, how the file's
    read); a kind alike left out."""
    out = []
    beats_now, rows_now = np.asarray(now.beats, dtype=float), tempo_rows(now.tempo_segments)
    if not (_same_rows(beats_now, marks.beats) and _same_rows(rows_now, marks.tempo_segments)):
        out.append(("beatgrid", _beatgrid_text(beats_now, rows_now),
                    _beatgrid_text(marks.beats, marks.tempo_segments)))
    keys_now = key_rows(now.key_segments)
    if not _same_rows(keys_now, marks.key_segments):
        out.append(("keys", _keys_text(keys_now), _keys_text(marks.key_segments)))
    phrases_now = tuple(now.phrases)
    if [(p.start, p.end, p.label) for p in phrases_now] != [(p.start, p.end, p.label) for p in marks.phrases]:
        out.append(("phrases", " ".join(phrase_abbrev(p.label) for p in phrases_now),
                    " ".join(phrase_abbrev(p.label) for p in marks.phrases)))

    def cue_text(points) -> str:
        return ", ".join(f"{c.label} {_mmss(c.time_sec)}" if c.label else _mmss(c.time_sec) for c in points)
    cues_now = tuple(sorted(now.cue_points, key=lambda c: c.time_sec))
    if [(c.time_sec, c.label, c.comment, c.color_idx) for c in cues_now] != \
            [(c.time_sec, c.label, c.comment, c.color_idx) for c in marks.cue_points]:
        out.append(("cue_points", cue_text(cues_now), cue_text(marks.cue_points)))

    def jumps(groups) -> list:
        return [([(c.label, c.comment, c.start, c.end, c.point) for c in g.cues], g.color_idx) for g in groups]

    def jump_text(groups) -> str:
        cues = sorted((c for g in groups for c in g.cues), key=lambda c: c.point)
        return ", ".join(f"{c.label} {_mmss(c.point)}" for c in cues)
    jumps_now = jump_cue_groups(now.jump_cues)
    if jumps(jumps_now) != jumps(marks.jump_cues):
        out.append(("jump_cues", jump_text(jumps_now), jump_text(marks.jump_cues)))
    return out


def chosen_marks(marks: JamsMarks, kinds) -> dict:
    """The file's marks of ``kinds`` as core.library.jobs.import_marks takes them."""
    values = {"beatgrid": (marks.beats, marks.tempo_segments), "keys": marks.key_segments,
              "phrases": marks.phrases, "cue_points": marks.cue_points, "jump_cues": marks.jump_cues}
    return {kind: values[kind] for kind in kinds}


def new_file_changes(marks: JamsMarks) -> list[tuple[str, str, str]]:
    """For a file the library does not hold, every kind: (kind, its analysis's (analyzed first), how the file's
    read)."""
    analyzed = tr("Its analysis")
    empty = StoredAnalysis()
    after = {kind: text for kind, _now, text in mark_changes(empty, marks)}
    return [(kind, analyzed, after.get(kind, "")) for kind in MARK_KINDS]


@dataclass(frozen=True)
class ImportTarget:
    """The file imported to: a library track's (``uid``, its stored analysis ``now``) or one the library does not
    hold (``uid`` "", ``now`` None); ``other_audio``: the analysis file names other audio than this file's."""
    path: str
    uid: str
    title: str
    now: Optional[StoredAnalysis]
    other_audio: bool = False


def _audio_filter() -> str:
    """The files a target is picked from: the library's drops' extensions."""
    return tr("Audio files ({patterns})").format(patterns=" ".join(f"*{ext}" for ext in sorted(AUDIO_EXTENSIONS)))


class ImportAnalysisDialog(ChangesDialog):
    """The kinds of marks the analysis file holds otherwise than the track, over them the track imported to and
    Change… to pick another file (a library track's, or one the library does not hold: analyzed first, every kind
    then listed). ``find(path, done)`` reads a file's ImportTarget off the GUI thread and gives ``done`` it (or the
    exception) on the GUI thread."""

    FLAT = True      # one track: nothing to fold

    def __init__(self, marks: JamsMarks, target: ImportTarget,
                 find: Callable[[str, Callable[[object], None]], None], parent: Optional[QtWidgets.QWidget] = None):
        self._marks = marks
        self._find = find
        self._busy = False
        self.target = target
        header = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QtWidgets.QLabel(tr("Import to:")))
        self.path_label = ElidedLabel(mode=QtCore.Qt.ElideMiddle)
        row.addWidget(self.path_label, 1)
        self.btn_change = QtWidgets.QPushButton(tr("Change…"))
        self.btn_change.clicked.connect(self._change)
        row.addWidget(self.btn_change)
        super().__init__([], title=tr("Import Analysis"), action=tr("Import"), fields=kind_fields(),
                         now_header=tr("Now"), after_header=tr("In the file"), header=header, parent=parent)
        self.show_target(target)

    def show_target(self, target: ImportTarget) -> None:
        """The track imported to, its kinds compared with the file's (the checks made again)."""
        self.target = target
        self.path_label.setText(target.path)
        notes = []
        if target.now is None:
            changes = new_file_changes(self._marks)
            notes.append(tr("This file is not in the library: it is analyzed first, then imported."))
        else:
            changes = mark_changes(target.now, self._marks)
            if not changes:
                notes.append(tr("The track already holds what the file holds."))
        if target.other_audio:
            notes.append(tr("The file was made from other audio than this track's."))
        self.set_changes([(target.uid or target.path, target.title, changes)] if changes else [], "\n".join(notes))

    def chosen_kinds(self) -> list[str]:
        """The kinds checked."""
        return [kind for kinds in self.chosen().values() for kind in kinds]

    def _ready(self) -> bool:
        return not self._busy

    def _change(self) -> None:
        folder = os.path.dirname(self.target.path)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, tr("Import to"), folder, _audio_filter())
        if not path:
            return
        self._set_busy(True)
        self._find(path, self._found)

    def _found(self, found) -> None:
        self._set_busy(False)
        if isinstance(found, Exception):
            QtWidgets.QMessageBox.warning(self, tr("Import Analysis"), str(found))
            return
        self.show_target(found)

    def _set_busy(self, busy: bool) -> None:
        """While another file is read: Change… and the action off."""
        self._busy = busy
        self.btn_change.setEnabled(not busy)
        self._rows_changed()
