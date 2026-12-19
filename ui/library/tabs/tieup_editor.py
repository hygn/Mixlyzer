"""The track panel's Tie-ups tab (core.tieups.domain): the works the track is used in, edited in a dialog; written at once. A
tie-up added goes to the track's versions (its Variants) too when Settings > Library says so."""
from __future__ import annotations

from typing import Callable, Optional
import urllib.parse

from PySide6.QtCore import QRegularExpression, QTimer, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.search import reading

from core.tieups import domain as tieup
from core.settings.config import default_cfg, searchconfig
from system.i18n import tr, tr_n
from core.library import jobs
from core.library.service import LibraryService
from core.workflows.tieup_web import Found
from ui.config.scroll import scroll_page
from ui.widgets import tooltips
from ui.widgets.language_picker import LanguageCombo

MATCHES_SHOWN = 30
FIND_PAUSE_MS = 120     # the works looked for once typing pauses this long
LANG = "lang"   # a column of ll-RR language tags (ui.widgets.language_picker: any locale, found by typing)


def date_name() -> str:
    """A work's date's name as a field's label (the column's: "Start Date")."""
    return tr("Start date")


def date_error() -> str:
    return tr("Write the date as YYYY/MM/DD: the day, or the month and the day, may be left out.")


class DateEdit(QLineEdit):
    """A work's date (Work.date) as written: YYYY/MM/DD, YYYY/MM, YYYY or nothing (tieup.WorkDate)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPlaceholderText("YYYY/MM/DD")
        self.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{0,4}(/\d{0,2}(/\d{0,2})?)?"), self))
        self.setToolTip(tr("When the work first aired or came out. Its tie-ups share it."))
        # as wide as its placeholder or a date, whichever is wider (letters are wider than digits), with the style
        # sheet's padding and frame: the placeholder was cut
        metrics = self.fontMetrics()
        self.setFixedWidth(max(metrics.horizontalAdvance("YYYY/MM/DD"), metrics.horizontalAdvance("0000/00/00")) + 32)

    def date(self) -> Optional[tieup.WorkDate]:
        """The date written (None: nothing); ValueError when it is no date."""
        return tieup.WorkDate.parse(self.text())

    def valid(self) -> bool:
        try:
            self.date()
        except ValueError:
            return False
        return True

    def set_date(self, date: Optional[tieup.WorkDate]) -> None:
        self.setText(date.text() if date else "")


def category_row(category: QComboBox, date: DateEdit) -> QWidget:
    """The category and the date on one row."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(category, 1)
    layout.addWidget(QLabel(date_name()))
    layout.addWidget(date)
    return row


def work_label(w: tieup.Work) -> str:
    """The work's title as a track's tie-ups list it: with its year, when known."""
    return f"{w.title()} ({w.date.year})" if w.date else w.title()


class _TextTable(QTableWidget):
    """Text columns, rows as many as needed: an empty row always last, a new one once its last column is typed in.
    A row counts when its last column is filled. ``picks`` make columns a combo box: column -> (code, name) choices,
    or LANG."""

    def __init__(self, *headers: str, rows_shown: int = 3, picks: Optional[dict] = None, parent=None):
        super().__init__(0, len(headers), parent)
        self._picks = picks or {}
        self.setHorizontalHeaderLabels(list(headers))
        for c in range(len(headers) - 1):
            self.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(len(headers) - 1, QHeaderView.Stretch)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.AllEditTriggers)
        self.setFixedHeight(self.horizontalHeader().sizeHint().height()
                            + self.verticalHeader().defaultSectionSize() * rows_shown + 4)
        self.itemChanged.connect(self._keep_empty_row)
        self.set_values([])

    def _combo(self, c: int, value: str) -> QComboBox:
        if self._picks[c] == LANG:
            return LanguageCombo(value)
        combo = QComboBox()
        for code, name in self._picks[c]:
            combo.addItem(tr(name), code)
        combo.setCurrentIndex(max(0, combo.findData(value)))
        return combo

    def _append(self, row: tuple) -> None:
        r = self.rowCount()
        self.insertRow(r)
        for c in range(self.columnCount()):
            text = str(row[c]) if c < len(row) else ""
            if c in self._picks:
                self.setCellWidget(r, c, self._combo(c, text))
            else:
                self.setItem(r, c, QTableWidgetItem(text))

    def set_values(self, values: list[tuple]) -> None:
        self.blockSignals(True)
        self.setRowCount(0)
        for row in list(values) + [()]:
            self._append(row)
        self.blockSignals(False)

    def set_first(self, row: Optional[tuple]) -> None:
        """The first row set in place (None: emptied), the others and their widgets kept."""
        if row is None:
            if self.rowCount() <= 1:
                self.set_values([])
                return
            row = ()
        self.blockSignals(True)
        if self.rowCount() == 0:
            self._append(())
        for c in range(self.columnCount()):
            text = str(row[c]) if c < len(row) else ""
            if c in self._picks:
                combo = self.cellWidget(0, c)
                if self._picks[c] == LANG:
                    combo.set_tag(text)
                else:
                    combo.setCurrentIndex(max(0, combo.findData(text)))
            else:
                self.setItem(0, c, QTableWidgetItem(text))
        self.blockSignals(False)
        self._keep_empty_row(None)

    def _cell(self, r: int, c: int) -> str:
        if c in self._picks:
            combo = self.cellWidget(r, c)
            return combo.tag() if self._picks[c] == LANG else str(combo.currentData())
        return self.item(r, c).text().strip() if self.item(r, c) else ""

    def values(self) -> list[tuple]:
        """The rows whose last column is filled."""
        rows = (tuple(self._cell(r, c) for c in range(self.columnCount())) for r in range(self.rowCount()))
        return [row for row in rows if row[-1]]

    def _keep_empty_row(self, _item) -> None:
        if self.rowCount() == 0 or self._cell(self.rowCount() - 1, self.columnCount() - 1):
            self.blockSignals(True)
            self._append(())
            self.blockSignals(False)


class TieupDialog(QDialog):
    """One tie-up: its work (found by a name in any script, or a new one) and its role in it."""

    def __init__(self, catalog: tieup.Catalog, t: tieup.TieUp, settings: searchconfig, parent=None, *,
                 adding: bool = False):
        """``catalog``: the library's works (read on the library thread before the dialog opens); ``adding``: a new
        tie-up (its button Add, else Save)."""
        super().__init__(parent)
        self.setWindowTitle(tr("Tie-up"))
        self._tieup = t
        self._settings = settings
        self._works = catalog.works
        self._keys = catalog.keys
        self._uses = catalog.uses

        # the work: typed to find one, or a new one
        self.ed_find = QLineEdit()
        self.ed_find.setPlaceholderText(tr("Type a title in any language or script"))
        self.ed_find.setToolTip(tr("<p>Finds the works already entered by any of their titles. Pick one to use it, "
                                   "or pick New work.</p>"))
        self.list_works = QListWidget()
        self.list_works.setFixedHeight(self.list_works.fontMetrics().lineSpacing() * 6 + 12)
        self.cmb_category = QComboBox()
        for code, name in tieup.CATEGORIES:
            self.cmb_category.addItem(tr(name), code)
        self.ed_date = DateEdit()
        self.tbl_titles = _TextTable(tr("Language"), tr("Title"), picks={0: LANG})
        self.tbl_titles.setToolTip(tr("<p>The work's official titles, each with its language. The library and the "
                                      "comment show the title in the interface's language.</p>"))
        self.tbl_aliases = _TextTable(tr("Type"), tr("Language"), tr("Alias"), rows_shown=2,
                                      picks={0: tieup.ALIAS_TYPES, 1: LANG})
        self.tbl_aliases.setToolTip(tr("<p>Other names the work is found by. They are never shown: a common name, "
                                       "an abbreviation or a search hint.</p>"))
        self.tbl_urls = _TextTable(tr("Label"), tr("URL"), rows_shown=2)

        self.cmb_role = QComboBox()
        for code, name, _short in tieup.ROLES:
            self.cmb_role.addItem(tr(name), code)
        self.sp_seq = QSpinBox()
        self.sp_seq.setRange(0, 99)
        self.sp_seq.setSpecialValueText("—")
        self.sp_seq.setToolTip(tr("The number when the work has several, as in OP2: 2."))
        self.ed_detail = QLineEdit()
        self.ed_detail.setPlaceholderText(tr("Season 2, episodes 1-12; TV size"))
        self.ed_detail.setToolTip(tr("Where and how the song is used: the episodes, the version of the song."))

        work_box = QGroupBox(tr("Work"))
        wf = QFormLayout(work_box)
        wf.addRow(tr("Find"), self.ed_find)
        wf.addRow("", self.list_works)
        wf.addRow(tr("Category"), category_row(self.cmb_category, self.ed_date))
        wf.addRow(tr("Titles"), self.tbl_titles)
        wf.addRow(tr("Aliases"), self.tbl_aliases)
        wf.addRow(tr("References"), self.tbl_urls)
        self.lbl_shared = QLabel()
        self.lbl_shared.setWordWrap(True)
        wf.addRow(self.lbl_shared)

        use_box = QGroupBox(tr("Use"))
        uf = QFormLayout(use_box)
        role_row = QWidget()
        rl = QHBoxLayout(role_row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.cmb_role, 1)
        rl.addWidget(QLabel(tr("No.")))
        rl.addWidget(self.sp_seq)
        uf.addRow(tr("Role"), role_row)
        uf.addRow(tr("Detail"), self.ed_detail)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Add") if adding else tr("Save"))
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root = QVBoxLayout(self)
        root.addWidget(work_box)
        root.addWidget(use_box)
        root.addWidget(buttons)
        self.resize(600, 680)

        # the matches looked for once typing pauses (each a reading of the text and a search of every name)
        self._find_timer = QTimer(self)
        self._find_timer.setSingleShot(True)
        self._find_timer.setInterval(FIND_PAUSE_MS)
        self._find_timer.timeout.connect(self._show_matches)
        self.ed_find.textChanged.connect(lambda _text: self._find_timer.start())
        self.list_works.currentItemChanged.connect(self._work_picked)
        self._loading = False
        self._picked: Optional[str] = None      # the work the tables show ("": a new one; None: none yet)
        self._set_tieup(t)

    # the work
    def _set_tieup(self, t: tieup.TieUp) -> None:
        self.cmb_role.setCurrentIndex(max(0, self.cmb_role.findData(t.role)))
        self.sp_seq.setValue(int(t.seq))
        self.ed_detail.setText(t.detail)
        self._loading = True
        self.ed_find.setText(t.work.title())
        self._loading = False
        self._show_matches(select=t.work.id or None)

    def _show_matches(self, _text: str = "", select: Optional[str] = None) -> None:
        if self._loading:
            return
        text = self.ed_find.text().strip()
        if text:
            s = self._settings
            query = reading.query_keys(text, s.query_languages, hangul_korean=s.query_hangul_korean,
                                       hangul_foreign=s.query_hangul_foreign, keyboard=s.query_keyboard_layout,
                                       han_run=s.han_run())
            found = {self._keys[i][0] for i in reading.find(query, [k for _w, k in self._keys], similar=True)}
            needle = text.casefold()
            found |= {w.id for w in self._works.values() if any(needle in n.casefold() for n in w.names())}
        else:
            found = set(self._works)
        shown = sorted((self._works[w] for w in found if w in self._works), key=lambda w: w.title().casefold())
        categories = dict(tieup.CATEGORIES)
        self.list_works.blockSignals(True)
        self.list_works.clear()
        new = QListWidgetItem(tr("New work: “{title}”").format(title=text) if text else tr("New work"))
        new.setData(Qt.UserRole, "")
        self.list_works.addItem(new)
        for w in shown[:MATCHES_SHOWN]:
            others = " / ".join(n for n in w.names() if n != w.title())[:80]
            kind = tr(categories.get(w.category, 'Other')) + (f", {w.date.text()}" if w.date else "")
            item = QListWidgetItem(f"{w.title()}  ({kind})"
                                   + (f" — {others}" if others else ""))
            item.setData(Qt.UserRole, w.id)
            self.list_works.addItem(item)
        self.list_works.blockSignals(False)
        target = select if select is not None else (shown[0].id if shown and self._exact(text, shown[0]) else "")
        for r in range(self.list_works.count()):
            if self.list_works.item(r).data(Qt.UserRole) == target:
                self.list_works.setCurrentRow(r)
                break

    @staticmethod
    def _exact(text: str, w: tieup.Work) -> bool:
        return any(n.casefold() == text.casefold() for n in w.names())

    def _work_picked(self, current, _previous=None) -> None:
        if current is None:
            return
        work_id = str(current.data(Qt.UserRole) or "")
        if work_id == self._picked:
            if not work_id:     # a new work, its title typed on: the first title follows (the tables not made again)
                text = self.ed_find.text().strip()
                self.tbl_titles.set_first((tieup.guess_lang(text), text) if text else None)
            return
        self._picked = work_id
        if work_id:
            w = self._works[work_id]
            self.cmb_category.setCurrentIndex(max(0, self.cmb_category.findData(w.category)))
            self.ed_date.set_date(w.date)
            self.tbl_titles.set_values(w.titles)
            self.tbl_aliases.set_values(w.aliases)
            self.tbl_urls.set_values(w.urls)
            uses = self._uses.get(work_id, 0)
            self.lbl_shared.setText(tr_n("Changes to the work apply to the {n} track using it.",
                                         "Changes to the work apply to the {n} tracks using it.",
                                         int(uses)).format(n=int(uses)))
        else:
            text = self.ed_find.text().strip()
            self.tbl_titles.set_values([(tieup.guess_lang(text), text)] if text else [])
            self.ed_date.set_date(None)
            self.tbl_aliases.set_values([])
            self.tbl_urls.set_values([])
            self.lbl_shared.setText("")

    def _accept(self) -> None:
        titles = self.tbl_titles.values()
        if not titles:
            QMessageBox.warning(self, tr("Tie-up"), tr("Give the work a title."))
            return
        aliases = self.tbl_aliases.values()
        bad = [lang for lang, _t in titles if not tieup.is_lang(lang)] + \
              [lang for _k, lang, _a in aliases if not tieup.is_lang(lang)]
        if bad:
            QMessageBox.warning(self, tr("Tie-up"),
                                tr("A language is written as ko-KR (language-REGION): {code}").format(code=bad[0]))
            return
        if not self.ed_date.valid():
            QMessageBox.warning(self, tr("Tie-up"), date_error())
            return
        current = self.list_works.currentItem()
        work_id = str(current.data(Qt.UserRole) or "") if current is not None else ""
        t = self._tieup
        t.work = tieup.Work(work_id, str(self.cmb_category.currentData()), titles, aliases, self.tbl_urls.values(),
                            self.ed_date.date())
        t.role = str(self.cmb_role.currentData())
        t.seq = int(self.sp_seq.value())
        t.detail = self.ed_detail.text().strip()
        self.accept()

    def tieup(self) -> tieup.TieUp:
        return self._tieup


class WebCandidatesDialog(QDialog):
    """The tie-ups found for the track, each to be added or not (a sure one checked): Wikimedia's with the theme song
    table's (core.tieups.web), or (not ``web``) the table's alone (core.tieups.offline)."""

    def __init__(self, candidates: list, parent=None, web: bool = True):
        super().__init__(parent)
        self.setWindowTitle(found_title(web))
        self._candidates = candidates
        roles = {code: name for code, name, _short in tieup.ROLES}
        self.list = QListWidget()
        for c in candidates:
            role = tr(roles.get(c.role, "Other")) + (f" {c.seq}" if c.seq else "")
            text = f"{c.work.title()} — {role}" + (f" ({c.detail})" if c.detail else "")
            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if c.sure else Qt.Unchecked)
            if web:
                item.setToolTip(tr("Read on {page}").format(page=urllib.parse.unquote(c.source)))
            self.list.addItem(item)
        note = QLabel(tr("From Japanese Wikipedia and Wikidata. The checked ones are added.") if web else
                      tr("From the theme song list that comes with the app. The checked ones are added."))
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Add Checked"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addWidget(self.list)
        layout.addWidget(buttons)
        self.resize(560, 360)

    def chosen(self) -> list:
        return [c for i, c in enumerate(self._candidates) if self.list.item(i).checkState() == Qt.Checked]


def found_title(web: bool) -> str:
    """A lookup's windows' title: Find on the Web's, or Find Locally's."""
    return tr("Tie-ups on the Web") if web else tr("Tie-ups in the Theme Song List")


class TieupBox(QGroupBox):
    """The track's tie-ups: listed, added, edited, removed (written at once), found in the theme song table alone
    (Find Locally) or on the web too (Find on the Web): the track shown when the candidates come, the user picks;
    another track, its sure one added as a new track's lookup adds it (none: its album's work,
    core.library.tieups.tag_by_album), the status bar told."""

    changed = Signal(list)   # the tracks whose tie-ups changed

    def __init__(self, library: Optional[LibraryService], settings: Callable[[], searchconfig],
                 to_versions: Callable[[], bool], parent=None,
                 lookup: Optional[Callable[[str, Callable[[Found], None], bool], None]] = None,
                 status: Callable[[str], None] = lambda _text: None):
        """``library``: where the tie-ups are read and written (core.library.service); ``lookup``: a track's lookup
        asked (its uid, what follows, whether on the web: core.workflows.tieup_web's request; None: no lookup);
        ``status``: a line for the status bar."""
        super().__init__(tr("Tie-ups"), parent)
        self.setToolTip(tr("<p>The works this track is used in.</p>"))
        self._library = library
        self._settings = settings
        self._to_versions = to_versions
        self._uid: Optional[str] = None
        self._tieups: list[tieup.TieUp] = []
        self._versions: set[str] = set()
        self._lookup = lookup
        self._status = status
        self._looking_up: dict[str, bool] = {}   # the tracks being looked up -> whether on the web

        self.lbl_versions = QLabel()
        self.lbl_versions.setWordWrap(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([tr("Work"), tr("Role"), tr("Detail")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()
                                  + self.table.verticalHeader().defaultSectionSize() * 4 + 4)
        self.table.itemDoubleClicked.connect(lambda _item: self._edit())
        self.btn_add = QPushButton(tr("Add…"))
        self.btn_edit = QPushButton(tr("Edit…"))
        self.btn_remove = QPushButton(tr("Remove"))
        self.btn_local = QPushButton(tr("Find Locally"))
        self.btn_local.setToolTip(tr("<p>Look the track up in the theme song list that comes with the app (nothing is "
                                     "sent), and pick the tie-ups to add.</p>"))
        self.btn_web = QPushButton(tr("Find on the Web"))
        self.btn_web.setToolTip(tr("<p>Look the track up in the theme song list that comes with the app and on Japanese "
                                   "Wikipedia and Wikidata (its title and artist are sent there), and pick the tie-ups "
                                   "to add.</p>"))
        self.btn_add.clicked.connect(self._add)
        self.btn_edit.clicked.connect(self._edit)
        self.btn_remove.clicked.connect(self._remove)
        self.btn_local.clicked.connect(lambda: self._find(False))
        self.btn_web.clicked.connect(lambda: self._find(True))
        # the list's buttons; the lookups below them, one over the other, as wide as each other (the panel is
        # narrow: side by side they are wider than its least width in English)
        buttons = QHBoxLayout()
        for b in (self.btn_add, self.btn_edit, self.btn_remove):
            buttons.addWidget(b)
        buttons.addStretch(1)
        web_row = QGridLayout()
        web_row.addWidget(self.btn_local, 0, 0)
        web_row.addWidget(self.btn_web, 1, 0)
        web_row.setColumnStretch(1, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addLayout(web_row)
        layout.addWidget(self.lbl_versions)
        self.set_track(None)

    def set_track(self, uid: Optional[str]) -> None:
        """The track's tie-ups, read on the library thread (shown when they come, while it is still shown); its
        versions from the library's snapshot."""
        self._uid = uid or None
        self._show(self._uid, [])
        if self._uid is not None and self._library is not None:
            u = self._uid
            self._library.read(jobs.track_tieups, u, done=lambda found: self._show(u, found))

    def _show(self, uid: Optional[str], tieups: list) -> None:
        if uid != self._uid:
            return
        self._tieups = list(tieups)
        self._versions = tieup.versions_of(uid, self._library.snapshot.variant_pairs) \
            if uid is not None and self._library is not None else set()
        self.table.setRowCount(len(self._tieups))
        roles = {code: name for code, name, _short in tieup.ROLES}
        for r, t in enumerate(self._tieups):
            role = tr(roles.get(t.role, "Other")) + (f" {t.seq}" if t.seq else "")
            for c, text in enumerate((work_label(t.work), role, t.detail)):
                item = QTableWidgetItem(text)
                item.setToolTip(tooltips.plain(text))
                self.table.setItem(r, c, item)
        n = len(self._versions)
        self.lbl_versions.setText(
            "" if not n else
            tr_n("A tie-up added here is added to its {n} other version too (Settings > Library).",
                 "A tie-up added here is added to its {n} other versions too (Settings > Library).", n).format(n=n)
            if self._to_versions() else
            tr_n("{n} other version of this track (Variants).", "{n} other versions of this track (Variants).",
                 n).format(n=n))
        enabled = self._uid is not None and self._library is not None
        self.btn_add.setEnabled(enabled)
        self.btn_edit.setEnabled(enabled and bool(self._tieups))
        self.btn_remove.setEnabled(enabled and bool(self._tieups))
        self._show_find_buttons()

    def _show_find_buttons(self) -> None:
        """Find Locally, Find on the Web: usable on any track but one being looked up (the one asked saying so)."""
        looking = self._looking_up.get(self._uid) if self._uid is not None else None
        self.btn_local.setText(tr("Looking up…") if looking is False else tr("Find Locally"))
        self.btn_web.setText(tr("Looking up…") if looking else tr("Find on the Web"))
        usable = self._uid is not None and self._library is not None and self._lookup is not None and looking is None
        self.btn_local.setEnabled(usable)
        self.btn_web.setEnabled(usable)

    def _selected(self) -> Optional[tieup.TieUp]:
        r = self.table.currentRow()
        return self._tieups[r] if 0 <= r < len(self._tieups) else None

    def _open(self, t: tieup.TieUp, old: Optional[tuple] = None) -> None:
        """The dialog, once the library's works are read (on the library thread); what it gives written there."""
        if self._library is None or self._uid is None:
            return
        uid = self._uid
        self._library.read(jobs.tieup_catalog, done=lambda catalog: self._edit_in(uid, catalog, t, old))

    def _edit_in(self, uid: str, catalog: tieup.Catalog, t: tieup.TieUp, old: Optional[tuple]) -> None:
        if uid != self._uid:
            return
        dialog = TieupDialog(catalog, t, self._settings(), self, adding=old is None)
        if dialog.exec() != QDialog.Accepted or uid != self._uid:
            return
        edited = dialog.tieup()
        versions = tuple(self._versions) if old is None and self._to_versions() else ()
        self._library.write(jobs.save_tieup, uid, edited, old, versions, done=self._written)

    def _written(self, tracks: list) -> None:
        """Tie-ups written (the library's snapshot has them): shown again, the tracks told (changed)."""
        self.set_track(self._uid)
        self.changed.emit(list(tracks))

    def _add(self) -> None:
        self._open(tieup.TieUp())

    def _edit(self) -> None:
        t = self._selected()
        if t is not None:
            self._open(t, t.key())

    def _find(self, web: bool) -> None:
        """The track shown looked up: in the theme song table alone, or (``web``) on the web too."""
        if self._uid is None or self._lookup is None or self._uid in self._looking_up:
            return
        self._looking_up[self._uid] = web
        self._show_find_buttons()
        self._lookup(self._uid, lambda found: self._on_found(found, web), web)

    def _on_found(self, found: Found, web: bool = True) -> None:
        """A lookup's answer: the track shown, the user picks; another, added unasked (_add_sure)."""
        self._looking_up.pop(found.uid, None)
        self._show_find_buttons()
        if found.uid != self._uid:
            self._add_sure(found, web)
            return
        if found.error:
            QMessageBox.warning(self, found_title(web), tr("The lookup failed:\n{error}").format(error=found.error))
            return
        if not found.candidates:
            QMessageBox.information(self, found_title(web), tr("Wikipedia has no tie-up for this track.") if web else
                                    tr("The theme song list has no tie-up for this track."))
            return
        dialog = WebCandidatesDialog(found.candidates, self, web)
        if dialog.exec() != QDialog.Accepted or not dialog.chosen() or self._library is None:
            return
        tracks = [found.uid] + (sorted(self._versions) if self._to_versions() else [])
        chosen = [c.as_tieup() for c in dialog.chosen()]
        self._library.write(jobs.add_found_tieups, tracks, chosen, done=self._written)

    def _add_sure(self, found: Found, web: bool = True) -> None:
        """A track no longer shown: its sure candidate added (to its versions too, as the shown track's are), else its
        album's work; the status bar told what came of it."""
        if self._library is None:
            return
        row = self._library.snapshot.track(found.uid)
        title = (row.title if row is not None else "") or found.uid
        if found.error:
            self._status(tr("{title}: the tie-up lookup failed.").format(title=title))
            return
        sure = next((c for c in found.candidates if c.sure), None)
        if sure is None:
            def by_album(tagged: list) -> None:
                if tagged:
                    self._written(tagged)
                    self._status(tr("{title}: the tie-up of its album's other tracks added.").format(title=title))
                else:
                    self._status(tr("{title}: no sure tie-up found on the web.").format(title=title) if web else
                                 tr("{title}: no sure tie-up found in the theme song list.").format(title=title))

            self._library.write(jobs.tag_by_album, [found.uid], done=by_album)
            return
        versions = tieup.versions_of(found.uid, self._library.snapshot.variant_pairs) if self._to_versions() else ()
        work = sure.work.title()

        def added(tracks: list) -> None:
            self._written(tracks)
            self._status(tr("{title}: tie-up {work} added from the web.").format(title=title, work=work) if web else
                         tr("{title}: tie-up {work} added from the theme song list.").format(title=title, work=work))

        self._library.write(jobs.add_found_tieups, [found.uid, *sorted(versions)], [sure.as_tieup()], done=added)

    def _remove(self) -> None:
        t = self._selected()
        if t is None or self._library is None:
            return
        self._library.write(jobs.delete_tieup, self._uid, t.key(), done=self._written)


class TieupPanel(QWidget):
    """The track panel's Tie-ups tab: the track's tie-ups (TieupBox, written at once); the library and the Rekordbox
    XML's comments follow each change."""

    def __init__(self, bus=None, library: Optional[LibraryService] = None,
                 settings: Optional[Callable[[], searchconfig]] = None, to_versions: Optional[Callable[[], bool]] = None):
        super().__init__()
        self._bus = bus
        self._uid: Optional[str] = None
        self.box = TieupBox(library, settings or (lambda: default_cfg().searchconfig),
                            to_versions or (lambda: default_cfg().libconfig.tieup_to_versions),
                            lookup=bus.sig_request_tieup_lookup.emit if bus is not None else None,
                            status=bus.sig_status_message.emit if bus is not None else (lambda _text: None))
        self.box.changed.connect(self._on_changed)
        body = QWidget()
        content = QVBoxLayout(body)
        content.addWidget(self.box)
        content.addStretch(1)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scroll_page(body), 1)

    def track_uid(self) -> Optional[str]:
        return self._uid

    def set_track(self, row) -> None:
        self._uid = row.uid if row is not None else None
        self.box.set_track(self._uid)

    def _on_changed(self, uids: list) -> None:
        """The tracks' tie-ups were written (the library's owner showed them): the Rekordbox XML takes their
        comments."""
        if self._bus is None:
            return
        for uid in uids:
            self._bus.sig_rekordbox_sync_track_requested.emit(str(uid))
