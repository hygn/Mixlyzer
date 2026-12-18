import os

from PySide6 import QtCore
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.settings.config import RANGES, cuepointconfig, cuepointrule, default_cfg
from system.i18n import tr
from ui.config.path_field import PathKind, path_row
from ui.config.pipeline_map import PipelineMap
from ui.config.scroll import scroll_page


def _path_hints() -> tuple[str, str]:
    """The path fields' hints: a .npz model, a .json model."""
    return tr("relative or absolute .npz path"), tr("relative or absolute .json path")


def _model_row(form: QFormLayout, label: str, edit: QLineEdit, *, json: bool = False) -> None:
    """A model's path field with Browse… in ``form``: an NPZ file (``json``: a JSON file)."""
    file_filter = tr("JSON files (*.json)") if json else tr("NPZ files (*.npz)")
    form.addRow(label, path_row(edit, PathKind.OPEN, label, file_filter))


def _global_page(dialog) -> QWidget:
    """Global: the analyses' order and dependencies (a click opens one's tab)."""
    tab_global = QWidget(); f_global = QFormLayout(tab_global)
    grp_global = QGroupBox(tr("General"))
    f_global_general = QFormLayout(grp_global)
    dialog.sp_max_parallel_analyses = QSpinBox()
    # up to the logical cores, never below the default (a smaller computer keeps it unless the user lowers it)
    dialog.sp_max_parallel_analyses.setRange(
        1, max(os.cpu_count() or 1, default_cfg().analysisconfig.max_parallel_analyses))
    dialog.sp_max_parallel_analyses.setToolTip(tr("Set how many tracks are analyzed at once."))
    f_global_general.addRow(tr("Full analyses at once"), dialog.sp_max_parallel_analyses)
    # how much of the analysis is spent for its speed (assets/analysis/profiles.json)
    dialog.cb_analysis_profile = QComboBox()
    for value, text in (("full", tr("Full")), ("balanced", tr("Balanced")), ("fast", tr("Fast"))):
        dialog.cb_analysis_profile.addItem(text, value)
    dialog.cb_analysis_profile.setToolTip(tr(
        "<p>Choose how much of the analysis is traded for speed. Balanced is faster with nearly always the same "
        "results. Fast is faster still; its phrases and JumpCUEs are at times a little different.</p>"))
    f_global_general.addRow(tr("Analysis profile"), dialog.cb_analysis_profile)
    # the analyses, their order and what each needs; a click opens the analysis's settings tab
    dialog.lbl_pipeline_title = QLabel(tr("Analysis order and dependencies"))
    dialog.pipeline_map = PipelineMap()
    f_global_general.addRow(dialog.lbl_pipeline_title)
    f_global_general.addRow(dialog.pipeline_map)
    f_global.addRow(grp_global)
    return tab_global


def _beat_page(dialog) -> QWidget:
    """Beat: the BPM octave, dynamic analysis / downbeats; Advanced: the beat models."""
    npz_hint, json_hint = _path_hints()
    tab_beat = QWidget(); f_beat = QFormLayout(tab_beat)
    dialog.sp_bpm_min = QSpinBox(); dialog.sp_bpm_min.setRange(60,  400)
    dialog.sp_bpm_min.setToolTip(tr(
        "The beat tracker reads tempos from here to twice this;\n"
        "a song outside it is read at half or double tempo."
    ))
    dialog.lbl_bpm_range = QLabel()
    dialog.sp_bpm_min.valueChanged.connect(
        lambda value: dialog.lbl_bpm_range.setText(tr("BPM range: {low}–{high}").format(low=int(value), high=2 * int(value)))
    )
    dialog.cb_bpm_dynamic = QCheckBox(tr("Dynamic analysis"))
    dialog.cb_bpm_dynamic.setToolTip(tr(
        "Checked: finds tempo changes within a track.\nUnchecked: uses one steady BPM for the whole track."
    ))
    dialog.cb_dynamic_downbeat = QCheckBox(tr("Dynamic downbeat"))
    dialog.cb_dynamic_downbeat.setToolTip(tr(
        "Checked: finds odd bars and meter changes within a track.\nUnchecked: uses one bar length and downbeat "
        "phase for the whole track."
    ))

    def _follow_dynamic(on):
        # a dynamic grid always has dynamic bars; static analysis may have either
        if on:
            dialog._static_dynamic_downbeat = dialog.cb_dynamic_downbeat.isChecked()
            dialog.cb_dynamic_downbeat.setChecked(True)
        else:
            dialog.cb_dynamic_downbeat.setChecked(getattr(dialog, "_static_dynamic_downbeat", True))
        dialog.cb_dynamic_downbeat.setEnabled(not on)
    dialog.cb_bpm_dynamic.toggled.connect(_follow_dynamic)
    dialog.ed_refine_onset_parameter_path = QLineEdit()
    dialog.ed_refine_onset_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_refine_onset_parameter_path.setToolTip(tr(
        "Choose the model that places the tracker's tempo changes."
    ))
    dialog.ed_beat_tcn_parameter_path = QLineEdit()
    dialog.ed_beat_tcn_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_beat_tcn_parameter_path.setToolTip(tr(
        "Choose the model that detects the beats and downbeats."
    ))
    dialog.ed_beat_critic_parameter_path = QLineEdit()
    dialog.ed_beat_critic_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_beat_critic_parameter_path.setToolTip(tr(
        "Choose the model that judges 3:2 / 4:3 readings."
    ))
    dialog.ed_beat_decoder_parameter_path = QLineEdit()
    dialog.ed_beat_decoder_parameter_path.setPlaceholderText(json_hint)
    dialog.ed_downbeat_ctx_parameter_path = QLineEdit()
    dialog.ed_downbeat_ctx_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_downbeat_ctx_parameter_path.setToolTip(tr(
        "Choose the model that places the bars' downbeats."
    ))

    grp_bpm = QGroupBox("BPM")
    f_bpm = QFormLayout(grp_bpm)
    f_bpm.addRow(tr("BPM min"), dialog.sp_bpm_min)
    f_bpm.addRow("", dialog.lbl_bpm_range)
    f_bpm.addRow(dialog.cb_bpm_dynamic)
    f_bpm.addRow(dialog.cb_dynamic_downbeat)

    grp_beat_advanced = QGroupBox(tr("Advanced"))
    f_beat_advanced = QFormLayout(grp_beat_advanced)
    _model_row(f_beat_advanced, tr("Tempo-change onset (NPZ)"), dialog.ed_refine_onset_parameter_path)
    _model_row(f_beat_advanced, tr("Beat TCN (NPZ)"), dialog.ed_beat_tcn_parameter_path)
    _model_row(f_beat_advanced, tr("Metronome critic (NPZ)"), dialog.ed_beat_critic_parameter_path)
    _model_row(f_beat_advanced, tr("Downbeat model (NPZ)"), dialog.ed_downbeat_ctx_parameter_path)
    _model_row(f_beat_advanced, tr("Decoder costs (JSON)"), dialog.ed_beat_decoder_parameter_path, json=True)

    f_beat.addRow(grp_bpm)
    f_beat.addRow(grp_beat_advanced)
    return tab_beat


def _key_page(dialog) -> QWidget:
    """Key: dynamic analysis; Advanced: the key model."""
    npz_hint, _json_hint = _path_hints()
    tab_key = QWidget(); f_key = QFormLayout(tab_key)
    dialog.cb_key_dynamic = QCheckBox(tr("Dynamic analysis"))
    dialog.cb_key_dynamic.setToolTip(tr(
        "Finds key changes within a track. Off: uses one key for the whole track, the key of its intro, outro and "
        "interludes."
    ))
    grp_key_general = QGroupBox(tr("General"))
    f_key_general = QFormLayout(grp_key_general)
    f_key_general.addRow(dialog.cb_key_dynamic)
    f_key.addRow(grp_key_general)
    dialog.ed_key_parameter_path = QLineEdit()
    dialog.ed_key_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_key_parameter_path.setToolTip(tr(
        "If empty or missing, the shipped model is used."
    ))
    grp_key_advanced = QGroupBox(tr("Advanced"))
    f_key_advanced = QFormLayout(grp_key_advanced)
    _model_row(f_key_advanced, tr("Key model (NPZ)"), dialog.ed_key_parameter_path)
    f_key.addRow(grp_key_advanced)
    return tab_key


def _phrase_page(dialog) -> QWidget:
    """Phrase: Advanced: the phrase model."""
    npz_hint, _json_hint = _path_hints()
    tab_phrase = QWidget(); f_phrase = QFormLayout(tab_phrase)
    dialog.ed_phrase_parameter_path = QLineEdit()
    dialog.ed_phrase_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_phrase_parameter_path.setToolTip(tr("Choose the learned phrase model."))
    grp_phrase_advanced = QGroupBox(tr("Advanced"))
    f_phrase_advanced = QFormLayout(grp_phrase_advanced)
    _model_row(f_phrase_advanced, tr("Parameters (NPZ)"), dialog.ed_phrase_parameter_path)
    f_phrase.addRow(grp_phrase_advanced)
    return tab_phrase


def _cue_page(dialog) -> QWidget:
    """CUE: AutoCUE, the CUE point rules, the JumpCUE model."""
    npz_hint, _json_hint = _path_hints()
    tab_cue = QWidget(); f_cue = QFormLayout(tab_cue)
    dialog.cmb_autocue = QComboBox()
    dialog.cmb_autocue.addItem(tr("CUE point"), "cue_point")
    dialog.cmb_autocue.addItem("JumpCUE", "jumpcue")
    dialog.cmb_autocue.addItem(tr("Off"), "off")
    dialog.cmb_autocue.setToolTip(tr(
        "Choose the mark the analysis puts at the automatic start position."
    ))
    grp_autocue = QGroupBox("AutoCUE")
    f_autocue = QFormLayout(grp_autocue)
    f_autocue.addRow(tr("Automatic start"), dialog.cmb_autocue)
    grp_jumpcue = QGroupBox(tr("Automatic JumpCUE"))
    f_jumpcue = QFormLayout(grp_jumpcue)
    dialog.cb_jumpcue_analysis = QCheckBox(tr("Analyze JumpCUEs"))
    dialog.cb_jumpcue_analysis.setToolTip(tr("Off: the analysis finds no JumpCUE. AutoCUE's JumpCUE is still set."))
    f_jumpcue.addRow(dialog.cb_jumpcue_analysis)
    dialog.cmb_jumpcue_earlier = QComboBox()
    for text, value in ((tr("First CHORUS"), "first_chorus"), (tr("Any CHORUS"), "chorus"), (tr("Anywhere"), "any")):
        dialog.cmb_jumpcue_earlier.addItem(text, value)
    dialog.cmb_jumpcue_earlier.setToolTip(tr("Choose where the earlier point of the JumpCUE may be."))
    dialog.cmb_jumpcue_later = QComboBox()
    for text, value in ((tr("Last CHORUS"), "last_chorus"), (tr("Any CHORUS"), "chorus"), (tr("Anywhere"), "any")):
        dialog.cmb_jumpcue_later.addItem(text, value)
    dialog.cmb_jumpcue_later.setToolTip(tr("Choose where the later point of the JumpCUE may be."))
    dialog.sp_jumpcue_section_margin_beats = QSpinBox()
    dialog.sp_jumpcue_section_margin_beats.setRange(0, 32)
    dialog.sp_jumpcue_section_margin_beats.setToolTip(tr("A point this many beats before or after a section still counts as in it."))
    dialog.sp_jumpcue_min_score = QDoubleSpinBox()
    dialog.sp_jumpcue_min_score.setRange(0.0, 1.0)
    dialog.sp_jumpcue_min_score.setSingleStep(0.05)
    dialog.sp_jumpcue_min_score.setDecimals(2)
    dialog.sp_jumpcue_min_score.setToolTip(tr("Below this score the analysis makes no JumpCUE."))
    f_jumpcue.addRow(tr("Earlier point"), dialog.cmb_jumpcue_earlier)
    f_jumpcue.addRow(tr("Later point"), dialog.cmb_jumpcue_later)
    f_jumpcue.addRow(tr("Section margin (beats)"), dialog.sp_jumpcue_section_margin_beats)
    f_jumpcue.addRow(tr("Minimum score"), dialog.sp_jumpcue_min_score)
    dialog.ed_jumpcue_pairs_parameter_path = QLineEdit()
    dialog.ed_jumpcue_pairs_parameter_path.setPlaceholderText(npz_hint)
    dialog.ed_jumpcue_pairs_parameter_path.setToolTip(tr("Choose the learned JumpCUE model."))
    dialog.sp_jumpcue_min_gap_beats = QSpinBox()
    dialog.sp_jumpcue_min_gap_beats.setRange(8, 256)
    dialog.sp_jumpcue_min_gap_beats.setToolTip(tr("The two points are at least this many beats apart."))
    dialog.sp_jumpcue_first_sung_beats = QSpinBox()
    dialog.sp_jumpcue_first_sung_beats.setRange(0, 128)
    dialog.sp_jumpcue_first_sung_beats.setToolTip(tr("No point is placed within this many beats of where the "
                                                     "singing first starts."))
    dialog.cb_jumpcue_avoid_cue_points = QCheckBox(tr("Move a JumpCUE off CUE points"))
    dialog.cb_jumpcue_avoid_cue_points.setToolTip(tr("When both points sit on CUE points, the JumpCUE moves 8 beats earlier."))
    grp_jumpcue_advanced = QGroupBox(tr("Advanced JumpCUE"))
    f_jumpcue_advanced = QFormLayout(grp_jumpcue_advanced)
    f_jumpcue_advanced.addRow(tr("Least gap (beats)"), dialog.sp_jumpcue_min_gap_beats)
    f_jumpcue_advanced.addRow(tr("Clear after the first singing (beats)"), dialog.sp_jumpcue_first_sung_beats)
    f_jumpcue_advanced.addRow(dialog.cb_jumpcue_avoid_cue_points)
    _model_row(f_jumpcue_advanced, tr("Parameters (NPZ)"), dialog.ed_jumpcue_pairs_parameter_path)
    note = QLabel(tr("Applies to tracks analyzed (or reanalyzed) from now on."))
    note.setEnabled(False)
    f_jumpcue.addRow(note)
    rules = (dialog.cmb_jumpcue_earlier, dialog.cmb_jumpcue_later, dialog.sp_jumpcue_section_margin_beats,
             dialog.sp_jumpcue_min_score, grp_jumpcue_advanced)

    def follow_analysis(on: bool) -> None:
        for widget in rules:
            widget.setEnabled(on)
            label = f_jumpcue.labelForField(widget)
            if label is not None:
                label.setEnabled(on)

    dialog.cb_jumpcue_analysis.toggled.connect(follow_analysis)
    dialog.follow_jumpcue_analysis = follow_analysis
    f_cue.addRow(grp_autocue)
    f_cue.addRow(_build_cue_point_rules(dialog))
    f_cue.addRow(_build_cue_point_limits(dialog))
    f_cue.addRow(grp_jumpcue)
    f_cue.addRow(grp_jumpcue_advanced)
    return tab_cue


def build_analysis_tab(dialog) -> None:
    """Settings > Analysis: its pages (Global, Beat, Key, Phrase, CUE)."""
    dialog.tab_analysis = QWidget()
    root = QVBoxLayout(dialog.tab_analysis)
    analysis_tabs = QTabWidget(dialog.tab_analysis)
    tab_global, tab_beat, tab_key = _global_page(dialog), _beat_page(dialog), _key_page(dialog)
    tab_phrase, tab_cue = _phrase_page(dialog), _cue_page(dialog)

    # Assemble
    analysis_tabs.addTab(scroll_page(tab_global), tr("Global"))
    analysis_tabs.addTab(scroll_page(tab_beat), tr("Beat"))
    analysis_tabs.addTab(scroll_page(tab_key), tr("Key"))
    analysis_tabs.addTab(scroll_page(tab_phrase), tr("Phrase"))
    analysis_tabs.addTab(scroll_page(tab_cue), tr("CUE"))

    def open_tab(name: str) -> None:
        """An Analysis tab, or a top-level settings tab (the waveform's bands are in View), by its title
        (translated as the tab's)."""
        for tabs in (analysis_tabs, dialog.tabs):
            for index in range(tabs.count()):
                if tabs.tabText(index) == name:
                    tabs.setCurrentIndex(index)
                    return

    dialog.pipeline_map.tabRequested.connect(open_tab)
    root.addWidget(analysis_tabs)
    dialog.tabs.addTab(dialog.tab_analysis, tr("Analysis"))



def _build_cue_point_rules(dialog) -> QGroupBox:
    """Per phrase label: a CUE point at its start / end, and in a run of phrases of that label, how many of the
    boundaries between them get one, from the run's start and from its end."""
    grp = QGroupBox(tr("CUE points by phrase label"))
    grid = QGridLayout(grp)
    grid.setHorizontalSpacing(16)
    grid.addWidget(QLabel(tr("Between two of them")), 0, 3, 1, 2)
    grid.addWidget(QLabel(tr("from the first")), 1, 3)
    grid.addWidget(QLabel(tr("from the last")), 1, 4)
    lo, hi = RANGES[("cuepointrule", "same_label_first")]
    dialog.cue_rule_boxes = {}
    for row, name in enumerate(cuepointconfig.labels(), start=2):
        start = QCheckBox(tr("At start"))
        end = QCheckBox(tr("At end"))
        first, last = QSpinBox(), QSpinBox()
        label = name.upper()
        start.setToolTip(tr("Sets a CUE point where a {label} phrase starts.").format(label=label))
        end.setToolTip(tr("Sets a CUE point where a {label} phrase ends.").format(label=label))
        first.setToolTip(tr("Where {label} phrases follow each other, sets how many of the boundaries between them "
                            "get a CUE point, counted from the first.").format(label=label))
        last.setToolTip(tr("Where {label} phrases follow each other, sets how many of the boundaries between them "
                           "get a CUE point, counted from the last.").format(label=label))
        for spin in (first, last):
            spin.setRange(int(lo), int(hi))

        def _sync(_=None, start=start, end=end, first=first, last=last):
            for spin in (first, last):
                spin.setEnabled(start.isChecked() or end.isChecked())

        start.toggled.connect(_sync)
        end.toggled.connect(_sync)
        grid.addWidget(QLabel(label), row, 0)
        grid.addWidget(start, row, 1)
        grid.addWidget(end, row, 2)
        grid.addWidget(first, row, 3, QtCore.Qt.AlignLeft)
        grid.addWidget(last, row, 4, QtCore.Qt.AlignLeft)
        dialog.cue_rule_boxes[name] = (start, end, first, last)
    grid.setColumnStretch(5, 1)
    note = QLabel(tr("Applies to tracks analyzed (or reanalyzed) from now on."))
    note.setEnabled(False)
    grid.addWidget(note, len(dialog.cue_rule_boxes) + 2, 0, 1, 6)
    return grp


def _build_cue_point_limits(dialog) -> QGroupBox:
    """The track's limits on the CUE points: the least gap, the most points, which are kept first."""
    grp = QGroupBox(tr("CUE point limits"))
    form = QFormLayout(grp)
    dialog.sp_cue_min_gap_bars = QSpinBox()
    dialog.sp_cue_min_gap_bars.setRange(*(int(v) for v in RANGES[("cuepointconfig", "min_gap_bars")]))
    dialog.sp_cue_min_gap_bars.setSpecialValueText(tr("Off"))
    dialog.sp_cue_min_gap_bars.setToolTip(tr("No two CUE points are closer than this many bars."))
    dialog.sp_cue_max_points = QSpinBox()
    dialog.sp_cue_max_points.setRange(*(int(v) for v in RANGES[("cuepointconfig", "max_points")]))
    dialog.sp_cue_max_points.setSpecialValueText(tr("No limit"))
    dialog.sp_cue_max_points.setToolTip(tr("AutoCUE's CUE point counts toward it and is always kept."))
    form.addRow(tr("Least gap (bars)"), dialog.sp_cue_min_gap_bars)
    form.addRow(tr("Most CUE points"), dialog.sp_cue_max_points)

    dialog.lst_cue_priority = QListWidget()
    dialog.lst_cue_priority.setDragDropMode(QAbstractItemView.InternalMove)
    dialog.lst_cue_priority.setDefaultDropAction(QtCore.Qt.MoveAction)
    dialog.lst_cue_priority.setToolTip(tr("CUE points of the labels higher in the list are kept first. "
                                          "Drag one to move it."))
    priority = QWidget()
    priority.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
    row = QHBoxLayout(priority)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(dialog.lst_cue_priority, 1)
    buttons = QVBoxLayout()
    for text, step in ((tr("Up"), -1), (tr("Down"), 1)):
        button = QPushButton(text)
        button.clicked.connect(lambda _checked=False, step=step: _move_cue_priority(dialog, step))
        buttons.addWidget(button)
    buttons.addStretch(1)
    row.addLayout(buttons)
    form.addRow(tr("Priority"), priority)

    dialog.cmb_cue_drop_from = QComboBox()
    dialog.cmb_cue_drop_from.addItem(tr("Later ones"), "later")
    dialog.cmb_cue_drop_from.addItem(tr("Earlier ones"), "earlier")
    dialog.cmb_cue_drop_from.setToolTip(tr("Of CUE points of one priority, choose which are dropped first."))
    form.addRow(tr("Dropped first"), dialog.cmb_cue_drop_from)
    return grp


def _move_cue_priority(dialog, step: int) -> None:
    """The selected label a place up (``step`` -1) or down."""
    lst = dialog.lst_cue_priority
    row = lst.currentRow()
    if row < 0 or not 0 <= row + step < lst.count():
        return
    lst.insertItem(row + step, lst.takeItem(row))
    lst.setCurrentRow(row + step)


class AnalysisSettingsMixin:
    def _set_autocue(self, mode: str) -> None:
        self.cmb_autocue.setCurrentIndex(self.cmb_autocue.findData(mode))

    def _get_autocue(self) -> str:
        return str(self.cmb_autocue.currentData())

    def _set_jumpcue_rules(self, a) -> None:
        self.cb_jumpcue_analysis.setChecked(bool(a.jumpcue_analysis))
        self.follow_jumpcue_analysis(self.cb_jumpcue_analysis.isChecked())
        self.cmb_jumpcue_earlier.setCurrentIndex(max(0, self.cmb_jumpcue_earlier.findData(a.jumpcue_earlier)))
        self.cmb_jumpcue_later.setCurrentIndex(max(0, self.cmb_jumpcue_later.findData(a.jumpcue_later)))
        self.sp_jumpcue_section_margin_beats.setValue(int(a.jumpcue_section_margin_beats))
        self.sp_jumpcue_min_score.setValue(float(a.jumpcue_min_score))
        self.sp_jumpcue_min_gap_beats.setValue(int(a.jumpcue_min_gap_beats))
        self.sp_jumpcue_first_sung_beats.setValue(int(a.jumpcue_first_sung_beats))
        self.cb_jumpcue_avoid_cue_points.setChecked(bool(a.jumpcue_avoid_cue_points))

    def _get_jumpcue_rules(self) -> dict:
        """The analysisconfig fields of the automatic JumpCUE: whether it is analyzed and its rules."""
        return {"jumpcue_analysis": bool(self.cb_jumpcue_analysis.isChecked()),
                "jumpcue_earlier": str(self.cmb_jumpcue_earlier.currentData()),
                "jumpcue_later": str(self.cmb_jumpcue_later.currentData()),
                "jumpcue_section_margin_beats": int(self.sp_jumpcue_section_margin_beats.value()),
                "jumpcue_min_score": float(self.sp_jumpcue_min_score.value()),
                "jumpcue_min_gap_beats": int(self.sp_jumpcue_min_gap_beats.value()),
                "jumpcue_first_sung_beats": int(self.sp_jumpcue_first_sung_beats.value()),
                "jumpcue_avoid_cue_points": bool(self.cb_jumpcue_avoid_cue_points.isChecked())}

    def _set_cue_point_rules(self, rules: cuepointconfig) -> None:
        for name, (start, end, first, last) in self.cue_rule_boxes.items():
            rule = getattr(rules, name)
            start.setChecked(bool(rule.at_start))
            end.setChecked(bool(rule.at_end))
            first.setValue(int(rule.same_label_first))
            last.setValue(int(rule.same_label_last))
            for spin in (first, last):
                spin.setEnabled(start.isChecked() or end.isChecked())
        self.sp_cue_min_gap_bars.setValue(int(rules.min_gap_bars))
        self.sp_cue_max_points.setValue(int(rules.max_points))
        self.lst_cue_priority.clear()
        for name in rules.priority:
            item = QListWidgetItem(name.upper())
            item.setData(QtCore.Qt.UserRole, name)
            self.lst_cue_priority.addItem(item)
        lst = self.lst_cue_priority    # every label shown, no more
        lst.setFixedHeight(lst.sizeHintForRow(0) * lst.count() + 2 * lst.frameWidth())
        self.cmb_cue_drop_from.setCurrentIndex(max(0, self.cmb_cue_drop_from.findData(rules.drop_from)))

    def _get_cue_point_rules(self) -> cuepointconfig:
        rules = {
            name: cuepointrule(at_start=start.isChecked(), at_end=end.isChecked(),
                               same_label_first=int(first.value()), same_label_last=int(last.value()))
            for name, (start, end, first, last) in self.cue_rule_boxes.items()
        }
        priority = [str(self.lst_cue_priority.item(i).data(QtCore.Qt.UserRole))
                    for i in range(self.lst_cue_priority.count())]
        return cuepointconfig(**rules, min_gap_bars=int(self.sp_cue_min_gap_bars.value()),
                              max_points=int(self.sp_cue_max_points.value()), priority=priority,
                              drop_from=str(self.cmb_cue_drop_from.currentData()))
