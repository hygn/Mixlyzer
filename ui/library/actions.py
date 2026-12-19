"""The tracks' actions: the context menu, remove, reveal, export, write tags, reanalyze, rebuild fingerprints, find
tie-ups; the selection they act on."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from system import os_support
from core.library import jobs
from core.library.records import FOLDER_NODE, TAG_FIELDS
from core.settings import store as settings_store
from core.tags.reader import read_file_tags
from core.analysis_library import jobs as analysis_jobs
from analyzer.audio.decoder import audio_packet_hash
from ui.library.files import is_audio_name
from ui.library.import_analysis import ImportAnalysisDialog, ImportTarget, chosen_marks, read_analysis_file
from ui.windows.reanalyze_dialog import ReanalyzeDialog
from ui.windows.reload_tags_dialog import ReloadTagsDialog
from ui.edit_panel.flash import flash
from ui.edit_panel.icons import folder_icon
from ui.widgets import ask
from system.i18n import tr, tr_n


class ActionsMixin:
    """This module's part of LibraryWidget (mixed into it)."""

    def _selected_rows(self) -> list[int]:
        """The rows selected (the ones the search leaves out are not in the table)."""
        return self.table.selected_rows()

    def _selected_paths(self) -> list[str]:
        return [t.path for t in self.table.rows.tracks(self._selected_rows()) if t.path]

    def _selected_uids(self) -> list[str]:
        """The analyzed tracks selected, each once."""
        return list(dict.fromkeys(t.uid for t in self.table.rows.tracks(self._selected_rows()) if t.uid))

    def _one_selected(self) -> bool:
        """One track selected: what acts on one track only (Load, Edit Track, the Edit / Index / Tie-ups tabs,
        a track's Rekordbox XML entry, Render Audio, Rebuild Audio Fingerprints, Find on the Web) is off while
        several are."""
        return len(self._selected_rows()) == 1

    def _for_one(self, handler):
        """``handler`` as a shortcut's: run with one track selected, nothing with several."""
        return lambda: handler() if self._one_selected() else None

    def _on_context_menu(self, pos):
        menu = QtWidgets.QMenu(self)
        selected_paths = self._selected_paths()
        analyzed_by_path = {track.path: track.analyzed for track in self._all_tracks}
        all_analyzed = bool(selected_paths) and all(
            analyzed_by_path.get(path, False) for path in selected_paths
        )
        # the track's own actions, the playlists, the file, then removing from the library alone at the end, set
        # apart (a click a row off must not reach it)
        act_edit = menu.addAction(tr("Edit Track"))
        act_reanalyze = menu.addAction(
            tr("Reanalyze Track") if all_analyzed else tr("Analyze Track")
        )
        act_reload_tags = menu.addAction(tr("Reload Tags"))
        act_find_tieups = menu.addAction(tr("Find Tie-ups Locally"))
        act_export = menu.addAction(tr("Export Track"))
        menu.addSeparator()
        add_menu = menu.addMenu(tr("Add to Playlist"))
        act_remove_playlist = None
        if self._playlist_shown():
            act_remove_playlist = menu.addAction(tr("Remove from Playlist"))
        menu.addSeparator()
        act_reveal = menu.addAction(tr("Show in Explorer") if os_support.IS_WINDOWS else
                                    tr("Show in Finder") if os_support.IS_MACOS else tr("Show in File Manager"))
        menu.addSeparator()
        act_remove = menu.addAction(tr("Remove from Library"))
        playlist_actions = {}
        children = self.library.snapshot.playlist_children()

        def add_playlists(into: QtWidgets.QMenu, folder_uid) -> None:
            """A folder's children in the sources panel's order, its folders as submenus."""
            for node, row in children.get(folder_uid, ()):
                if node == FOLDER_NODE:
                    sub = into.addMenu(folder_icon(False), row.name)
                    add_playlists(sub, row.uid)
                    sub.setEnabled(not sub.isEmpty())
                else:
                    playlist_actions[into.addAction(row.name)] = row.uid
        add_playlists(add_menu, None)
        if not playlist_actions:
            add_menu.setEnabled(False)
        act_remove.setEnabled(all_analyzed)
        act_edit.setEnabled(all_analyzed and self._one_selected())
        act_reload_tags.setEnabled(all_analyzed)
        act_find_tieups.setEnabled(all_analyzed)
        act_export.setEnabled(all_analyzed)
        act = menu.exec_(self.table.viewport().mapToGlobal(pos))
        if act == act_remove:
            self._on_remove_selected()
        elif act == act_reveal:
            self._reveal_selected()
        elif act == act_reanalyze:
            self._reanalyze_selected()
        elif act == act_edit:
            self._edit_selected()
        elif act == act_reload_tags:
            self._reload_tags_selected()
        elif act == act_find_tieups:
            self._find_tieups_locally_selected()
        elif act == act_export:
            self._export_selected()
        elif act == act_remove_playlist:
            self._remove_selected_from_playlist()
        elif act in playlist_actions:
            self._add_paths_to_playlist(playlist_actions[act], selected_paths)

    def _on_remove_selected(self):
        uids = self._selected_uids()
        if not uids:
            return
        if not self._confirm_remove(uids):
            return

        def removed(_r) -> None:
            for uid in uids:
                self.bus.sig_rekordbox_sync_track_requested.emit(uid)
            if self._loaded_uid in uids:    # the deck's track left the library: off the deck (nowhere to save it)
                self.bus.sig_unload_track_requested.emit()

        # the tracks, their features and thumbnails, and their place in the indexes made from them
        self.library.write(jobs.remove_tracks, list(uids), done=removed)

    def _confirm_remove(self, uids: list[str]) -> bool:
        """Asked before tracks leave the library (their analysis and edits deleted; Cancel by default)."""
        if len(uids) == 1:
            title = next((t.title for t in self._all_tracks if t.uid == uids[0]), "") or uids[0]
            # a long title cut, so the message box keeps its width
            title = QtGui.QFontMetrics(self.font()).elidedText(title, QtCore.Qt.ElideMiddle, 420)
            text = tr('Remove "{title}" from the library?\nIts analysis and edits are deleted; the audio file '
                      'stays.').format(title=title)
        else:
            text = tr_n("Remove {count} track from the library?\nIts analysis and edits are deleted; the audio "
                        "file stays.",
                        "Remove {count} tracks from the library?\nTheir analysis and edits are deleted; the audio "
                        "files stay.", len(uids)).format(count=len(uids))
        return ask.confirm(self, tr("Remove from Library"), text, tr("Remove"))

    # the system's file manager
    def _reveal_selected(self):
        for row in self._selected_rows():
            path = self.table.track(row).path
            if path:
                os_support.reveal_file(path)

    def _export_selected(self):
        if self._selected_uids():
            self.open_track_panel(self.EXPORT_TAB)

    def _write_tags_selected(self):
        """The Sync tab with the selected tracks, their checked fields written into each file's tags."""
        if self._selected_uids():
            self.open_track_panel(self.SYNC_TAB, focus=False)
            flash(self.sync_panel.btn_write_tags)
            self.sync_panel.write_tags()

    def _rekordbox_sync_selected(self):
        """The Sync tab with the selected track, written into the Rekordbox XML again (the XML only, whatever is
        checked there: rekordbox's phrases are written from the tab's button alone)."""
        if self._selected_uids():
            self.open_track_panel(self.SYNC_TAB, focus=False)
            if self.sync_panel._xml_ready():
                flash(self.sync_panel.cb_rekordbox_xml)
                self.sync_panel.sync_rekordbox()

    def _export_tempo_map_selected(self):
        """The Export tab with the selected tracks, a DAW's tempo map of each one's beatgrid."""
        if self._selected_uids():
            self.open_track_panel(self.EXPORT_TAB, focus=False)
            flash(self.export_panel.btn_tempo_map)
            self.export_panel.export_tempo_map()

    def _export_jams_selected(self):
        """The Export tab with the selected tracks, a JAMS file of each one's marks."""
        if self._selected_uids():
            self.open_track_panel(self.EXPORT_TAB, focus=False)
            flash(self.export_panel.btn_jams)
            self.export_panel.export_jams()

    def _render_audio_selected(self):
        """The Export tab with the selected track, its audio rendered as the tab is set."""
        if self._selected_uids():
            self.open_track_panel(self.EXPORT_TAB, focus=False)
            flash(self.export_panel.btn_render)
            self.export_panel.render_audio()

    # Reanalyze
    def _reanalyze_selected(self):
        """The selected tracks analyzed again: the analyzed ones once the reanalysis dialog is accepted, with
        the analysis settings set there for this run only (the saved ones stay); the others analyzed."""
        by_path = {track.path: track for track in self._all_tracks}
        paths = self._selected_paths()
        analyzed = [p for p in paths if by_path.get(p) is not None and by_path[p].analyzed]
        analysis = None
        if analyzed:
            saved = settings_store.current().analysisconfig
            dlg = ReanalyzeDialog(saved, [by_path[p].title or os.path.basename(p) for p in analyzed], self)
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return
            analysis = {k: v for k, v in dlg.analysis().items() if getattr(saved, k) != v} or None
        # each kind in one request, checked on a thread (one per file held the window for a large selection)
        if analyzed:
            self.bus.sig_reanalyze_requested.emit(analyzed, analysis)
        again = set(analyzed)
        not_analyzed = [p for p in paths if p not in again]
        if not_analyzed:
            self.bus.sig_request_analyze_files.emit(not_analyzed, None)

    # Reload Tags
    RELOAD_TAGS_THREADS = 8   # files read at once (FFmpeg's reads are processes of their own)

    def _reload_tags_selected(self) -> None:
        """The selected analyzed tracks' files read again (on threads); what they hold that the library does not shown
        (ReloadTagsDialog), the values checked there written over the library's; the files not read said."""
        by_uid = {track.uid: track for track in self._all_tracks}
        tracks = [by_uid[uid] for uid in self._selected_uids() if uid in by_uid]
        if not tracks:
            return

        def read_one(track):
            try:
                return track.uid, read_file_tags(track.path)
            except Exception:       # gone, or unreadable: left as it is
                return track.uid, None

        def read_all() -> None:
            try:
                with ThreadPoolExecutor(self.RELOAD_TAGS_THREADS) as pool:
                    found = dict(pool.map(read_one, tracks))
            except Exception:
                found = {track.uid: None for track in tracks}
            try:
                self._sig_thread_done.emit(self._tags_read, found)
            except RuntimeError:    # the widget gone meanwhile (the app quitting)
                pass

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)   # until the files are read
        threading.Thread(target=read_all, name="ReloadTags", daemon=True).start()

    def _tags_read(self, found: dict) -> None:
        """The files read: their changes shown, the ones checked written."""
        QtWidgets.QApplication.restoreOverrideCursor()
        read = {uid: tags for uid, tags in found.items() if tags is not None}
        failed = len(found) - len(read)
        changes = []
        for uid, (values, _sources) in read.items():
            row = self.library.snapshot.track(uid)
            if row is None:
                continue
            fields = [(field, now, after) for field, now, after in
                      ((f, _tag_shown(row, f), _tag_shown(values, f)) for f in TAG_FIELDS) if now != after]
            if fields:
                changes.append((uid, row.title or os.path.basename(row.path), fields))

        def said() -> None:
            if failed:
                QtWidgets.QMessageBox.warning(self, tr("Reload Tags"), tr(
                    "Unreadable (left as they were): {count}").format(count=failed))

        if not changes:
            said()
            if read:
                QtWidgets.QMessageBox.information(self, tr("Reload Tags"),
                                                  tr("Already the same: {count}").format(count=len(read)))
            return
        dialog = ReloadTagsDialog(changes, self)
        if dialog.exec() != QtWidgets.QDialog.Accepted or not dialog.chosen():
            return
        chosen = dialog.chosen()

        def written(_count) -> None:
            # the Rekordbox XML as the Edit tab's save (several: one sync of the library, its unchanged tracks kept);
            # the panel shows the values read
            if len(chosen) == 1:
                self.bus.sig_rekordbox_sync_track_requested.emit(next(iter(chosen)))
            else:
                self.bus.sig_rekordbox_sync_requested.emit(False)
            self._show_selection_in_panel(reload=True)
            said()

        self.library.write(jobs.reload_tags, read, chosen, done=written,
                           failed=lambda exc: QtWidgets.QMessageBox.warning(self, tr("Reload Tags"), str(exc)))

    # Import Analysis
    def _takes_analysis(self, row: int) -> bool:
        """A row an analysis file may be dropped on: an analyzed track's."""
        return bool(self._row_uid(row))

    def _import_analysis_dropped(self, path: str, row: int) -> None:
        """An analysis file dropped on a track's row: read on a thread with that track as the target
        (``_import_target``), then the kinds of marks that differ shown (ImportAnalysisDialog, where another file may
        be picked as the target), the ones checked written over the target's."""
        uid = self._row_uid(row)
        track = next((t for t in self._all_tracks if uid and t.uid == uid), None)
        if track is None:
            return

        def read():
            marks = read_analysis_file(path)
            return marks, self._import_target(track.path, marks.audio)

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)   # until the file is read
        self._off_gui(read, self._analysis_read)

    def _import_target(self, path: str, audio) -> ImportTarget:
        """(Off the GUI thread.) The file ``path`` as Import Analysis' target: the library's track of it with its
        stored analysis, else the file alone (analyzed when imported); its audio's hash compared with ``audio`` (the
        analysis file's JamsAudio; None: not compared)."""
        track = self.library.snapshot.find_file(path)
        if track is not None and track.uid:
            now = self.library.call(analysis_jobs.analysis, track.uid)
            if now is None:
                raise ValueError(tr("The track's analysis could not be read."))
            path, uid, title = track.path, track.uid, track.title or os.path.basename(track.path)
        elif not is_audio_name(os.path.basename(path)):
            raise ValueError(tr("Not an audio file the library takes: {file}").format(file=os.path.basename(path)))
        elif not os.path.isfile(path):
            raise OSError(tr("File not found: {path}").format(path=path))
        else:
            now, uid, title = None, "", os.path.basename(path)
        other_audio = False
        if audio is not None and os.path.isfile(path):
            found = audio_packet_hash(path)
            other_audio = found is not None and found.sha256 != audio.packets_sha256
        return ImportTarget(path, uid, title, now, other_audio)

    def _off_gui(self, work, done) -> None:
        """``work()`` on a thread of its own, ``done`` given its result (or its OSError / ValueError: JamsFormatError
        and MidiFormatError are ValueErrors) on the GUI thread."""
        def run() -> None:
            try:
                found = work()
            except (OSError, ValueError) as exc:
                found = exc
            try:
                self._sig_thread_done.emit(done, found)
            except RuntimeError:    # the widget gone meanwhile (the app quitting)
                pass

        threading.Thread(target=run, name="ImportAnalysis", daemon=True).start()

    def _analysis_read(self, found) -> None:
        """The file read: the kinds that differ shown, the ones checked written over the target's (a file the
        library does not hold: analyzed into it first, core.workflows.analysis_import)."""
        QtWidgets.QApplication.restoreOverrideCursor()
        if isinstance(found, Exception):
            QtWidgets.QMessageBox.warning(self, tr("Import Analysis"),
                                          tr("The file could not be imported: {error}").format(error=found))
            return
        marks, target = found
        dialog = ImportAnalysisDialog(
            marks, target, lambda path, done: self._off_gui(lambda: self._import_target(path, marks.audio), done),
            parent=self)
        if dialog.exec() != QtWidgets.QDialog.Accepted or not dialog.chosen_kinds():
            return
        target, chosen = dialog.target, chosen_marks(marks, dialog.chosen_kinds())
        if not target.uid:
            self.bus.sig_import_analysis_requested.emit(target.path, chosen)
            return

        def written(analysis) -> None:
            self.bus.sig_rekordbox_sync_track_requested.emit(target.uid)
            self.bus.sig_track_analysis_replaced.emit(target.uid, analysis)

        self.library.write(jobs.import_marks, target.uid, chosen,
                           bool(settings_store.current().libconfig.sync_stored_analysis), done=written,
                           failed=lambda exc: QtWidgets.QMessageBox.warning(self, tr("Import Analysis"), str(exc)))

    def _rebuild_fingerprints_selected(self) -> None:
        """The Search Index tab with the selected track, its audio fingerprints rebuilt."""
        if self._selected_uids():
            self.open_track_panel(self.INDEX_TAB, focus=False)
            flash(self.index_panel.btn_rebuild)
            self.index_panel.rebuild()

    def _find_tieups_selected(self) -> None:
        """The Tie-ups tab with the selected track, looked up on the web."""
        if self._selected_uids():
            self.open_track_panel(self.TIEUPS_TAB, focus=False)
            flash(self.tieup_panel.box.btn_web)
            self.tieup_panel.box.btn_web.click()

    def _find_tieups_locally_selected(self) -> None:
        """Find Locally: one track in the Tie-ups tab, its candidates offered; several, each without tie-ups given the
        theme song list's sure one, else its album's work, on the lookup's thread (core.workflows.tieup_web
        tag_locally), what came of it said."""
        uids = self._selected_uids()
        if len(uids) == 1 and self._one_selected():
            self.open_track_panel(self.TIEUPS_TAB, focus=False)
            flash(self.tieup_panel.box.btn_local)
            self.tieup_panel.box.btn_local.click()
        elif uids:
            self.bus.sig_request_tieup_local_batch.emit(uids, self._tieups_found_locally)

    def _tieups_found_locally(self, outcome) -> None:
        """Find Locally over several tracks done (core.workflows.tieup_web.Tagged): its counts."""
        lines = [tr("Added: {count}").format(count=outcome.added)]
        if outcome.by_album:
            lines.append(tr("Album's work added: {count}").format(count=outcome.by_album))
        lines.append(tr("Not found: {count}").format(count=outcome.none))
        if outcome.already:
            lines.append(tr("Left as they were (tie-ups already, no title): {count}").format(count=outcome.already))
        if outcome.error:
            lines.append(tr("Not looked up: {count}").format(count=outcome.failed))
            lines.append(tr("Error: {error}").format(error=outcome.error))
            QtWidgets.QMessageBox.warning(self, tr("Find Tie-ups Locally"), "\n".join(lines))
        else:
            QtWidgets.QMessageBox.information(self, tr("Find Tie-ups Locally"), "\n".join(lines))

    def open_works(self) -> None:
        """The tie-ups' works window (non-modal; one)."""
        if self._works_window is None:
            # imported here: it imports the tie-up editor's parts (ui.library.tabs), so ui.library at its top
            # would be a cycle
            from ui.windows.tieup_works import WorksWindow
            self._works_window = WorksWindow(self.bus, lambda: self.cfg, self.library, self.window())
        self._works_window.show_works()


def _tag_shown(source, field: str) -> str:
    """A Reload Tags field's value as shown, of a library row or a file's columns (read_file_tags): its columns' joined
    (a number and its total: 3/12), "" none."""
    get = source.get if isinstance(source, dict) else (lambda column: getattr(source, column, None))
    parts = [get(column) for column in TAG_FIELDS[field]]
    if field in ("disc", "track"):
        number, total = parts
        return "" if number is None else f"{number}/{total}" if total is not None else str(number)
    return str(parts[0] or "")
