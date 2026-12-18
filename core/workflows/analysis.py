"""Orchestration for full-track analysis jobs.

A request names its listener: the deck loading the track (AppWindow.load_track: it plays the file at once and takes
the analysis's results when they come: a library track's stored analysis at once) or none (into the library
alone: a file dropped on the library). A file being analyzed takes another request's listener too; a library track
being reanalyzed gives a deck its stored analysis at once, the new one when it is done.

Every analysis run is known by its analysis id (a UUID4's hex, given when it is asked for: ``analyze`` / ``reanalyze``
/ ``request`` return it), asked of by it (``state``) and told when it ends (``ended``: its result, or None and the
error). Another program's analysis (``request``, core.local_api) is stored in the library only when asked: an
analysis not stored hands its results on without the library (no uid, no index, no Variants, no tie-ups); one asked
again meanwhile, by the app or another request that stores, is stored.

A request may name what is done once its file is in the library (``then``: ``analyze_files``' asker, a playlist's
drop, Import Analysis): called once per file, on the GUI thread, with the track's uid (stored by this analysis or the
one in flight it joined, or in the library already) or None (not analyzed: failed, canceled, refused), never
otherwise; it rides the request, so no asker matches files to library updates."""

from __future__ import annotations

import os
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

from PySide6 import QtCore

from core.tags.reader import extract_tags, getAlbumArt
from core.analysis_library import jobs as analysis_jobs
from core.analysis_library.stored import StoredAnalysis
from core.library import jobs
from dataclasses import replace

from core.settings.config import default_cfg
from core.settings.store import current
from core.workers.analysis import AnalysisWorker
from system.i18n import tr, tr_n
from system.os_support import online_only, path_key, path_too_long


# the library's and a request's listener: the result (its StoredAnalysis ``analysis``, properties) of its track
ResultCallback = Callable[[dict], None]
StatusCallback = Callable[[str], None]
# what a request does once its file is in the library: the track's uid, None when it is not analyzed
ThenCallback = Callable[[Optional[str]], None]
# the library tracks asked for whose files are gone (MissingFile each), told once a request's files are all queued
MissingFileCallback = Callable[[list], None]

WAITING, RUNNING, SAVING = "waiting", "running", "saving"

FEED_FILES = 100     # a drop's checked files queued a turn of the event loop (~0.15 ms each: the window answers)


@dataclass(frozen=True)
class _Checked:
    """What the file system says of a file asked for (``AnalysisWorkflow._check``, on any thread)."""
    path: str
    too_long: bool = False        # its path is too long for Windows (long paths off)
    online: bool = False          # a sync client's placeholder: downloaded when read
    track: object = None          # the library's track of the file (core.library.records.TrackRow), or None
    missing: bool = False         # the library's track's file is gone


@dataclass(frozen=True)
class MissingFile:
    """A library track asked for whose file is gone: not queued (nothing waits in the queue), what was asked kept
    for the asker to ask again once the user sets its new path (AppWindow)."""
    track: object                          # core.library.records.TrackRow
    reanalyze: bool                        # analyzed again (Reanalyze), else into the library or onto the deck
    analysis: Optional[dict] = None        # the reanalysis's settings for this run only
    listener: Optional[Callable] = None    # the deck's load


@dataclass(frozen=True)
class _Batch:
    """A request of many files (``analyze_files``) as its thread hands it over: each file's _Checked, what follows
    each, and whether they are analyzed again (with analysis settings for this run only); the files found gone,
    gathered as it is queued and told once at its end."""
    checked: list
    then: Optional[Callable] = None
    reanalyze: bool = False
    analysis: Optional[dict] = None
    missing: list = field(default_factory=list)


@dataclass(frozen=True)
class AnalysisState:
    """An analysis in flight: waiting its turn (``position``: its place among the waiting, 1 the next), running
    (``progress`` 0 - 1, as the worker reports it) or saving (stored by the library's owner)."""
    analysis_id: str
    path: str
    state: str
    progress: float = 0.0
    position: int = 0


class AnalysisWorkflow(QtCore.QObject):
    """Own full-analysis requests, cache lookup, workers, and task progress."""

    # an analysis ended: its id, its result (as the listeners get it) or None, the error ("" when done)
    ended = QtCore.Signal(str, object, str)
    # a batch of files checked on its thread (analyze_files): its generation, the _Checked of each file
    _checked = QtCore.Signal(int, object)

    def __init__(
        self,
        *,
        library,
        taskmanager,
        result_callback: ResultCallback,
        reanalysis_result_callback: ResultCallback,
        status_callback: StatusCallback,
        missing_file_callback: MissingFileCallback | None = None,
        parent: QtCore.QObject | None = None,
        cfg_loader=current,
        albumart_provider=getAlbumArt,
        tag_extractor=extract_tags,
    ) -> None:
        super().__init__(parent)
        self._library = library          # core.library.service.LibraryService
        self.taskmanager = taskmanager
        self._result_callback = result_callback
        self._reanalysis_result_callback = reanalysis_result_callback
        self._status_callback = status_callback
        self._missing_file_callback = missing_file_callback
        self._cfg_loader = cfg_loader
        self._albumart_provider = albumart_provider
        self._tag_extractor = tag_extractor
        self._workers: dict[int, AnalysisWorker] = {}
        self._contexts: dict[int, dict] = {}     # every request in flight, running or waiting
        self._waiting: deque[int] = deque()      # the requests waiting to start, in their order
        self._ids: dict[str, int] = {}           # an analysis in flight's id -> its request
        # a file's path_key -> its requests in flight, in their order (_find_inflight_task: one lookup, not a pass over
        # every request, which made a drop of N files N² path_keys)
        self._by_path: dict[str, list[int]] = {}
        # the batches of analyze_files: a checked batch, or its rest still to queue, of an older one is dropped
        # (cancel_all raises it)
        self._batch = 0
        self._checked.connect(self._feed)

    def analyze_files(self, paths, then: ThenCallback | None = None, *, reanalyze: bool = False,
                      analysis: dict | None = None) -> None:
        """Files into the library (analyzed, not loaded: a drop's, Reanalyze's), however many: checked on a thread of
        their own (the file system's answers may block, a file alone too: a network drive, a sync client's
        placeholder, a sleeping disk), then queued FEED_FILES a turn of the event loop, the status bar saying how many
        once (a file alone: its own line, as ``analyze`` says it; with ``then`` only what was queued, the asker saying
        the rest). ``then``: each file's uid once it is in the library, None when it is not analyzed (the module's
        docstring). ``reanalyze``: each analyzed again, as ``reanalyze`` does, with ``analysis`` for this run only."""
        paths = [str(path) for path in paths if str(path)]
        if not paths:
            return
        batch = self._batch
        if len(paths) > 1:
            self._show_status(tr_n("Checking {n} file…", "Checking {n} files…", len(paths)).format(n=len(paths)))

        def check() -> None:
            checked = []
            for path in paths:
                try:
                    checked.append(self._check(path))
                except Exception as exc:     # said by the analysis then (it opens the file), never the batch lost
                    print(f"[AnalysisWorker] {os.path.basename(path)} could not be checked: {exc}")
                    checked.append(_Checked(path))
            try:
                self._checked.emit(batch, _Batch(checked, then, reanalyze, analysis))
            except RuntimeError:             # the workflow gone meanwhile (the app quitting)
                pass

        threading.Thread(target=check, name="AnalysisCheck", daemon=True).start()

    def _feed(self, batch: int, asked: _Batch, start: int = 0, queued: int = 0) -> None:
        """A checked batch queued from ``start``, FEED_FILES now and the rest at the next turn; dropped once another
        batch's generation is current (canceled meanwhile: its files not queued told None, its gone files not
        asked about). Its files found gone are told once it is all queued (never a box in the middle of it)."""
        checked, then = asked.checked, asked.then
        if batch != self._batch:
            for _item in checked[start:]:
                _call(then, None)
            return
        alone = len(checked) == 1 and then is None
        for item in checked[start:start + FEED_FILES]:
            if self._queue(item, force_analyze=asked.reanalyze, analysis=asked.analysis, quiet=not alone,
                           then=then, missing=asked.missing) is not None:
                queued += 1
        start += FEED_FILES
        if start < len(checked):
            QtCore.QTimer.singleShot(0, self, lambda: self._feed(batch, asked, start, queued))
            return
        if asked.missing:
            self._tell_missing(asked.missing)
        if alone or (then is not None and not queued):
            pass
        elif queued == len(checked):
            self._show_status(tr_n("{n} file queued for analysis.", "{n} files queued for analysis.",
                                   queued).format(n=queued))
        else:
            self._show_status(tr("{queued} of {total} files queued for analysis (the others are in the library "
                                 "already or could not be read).").format(queued=queued, total=len(checked)))

    def analyze(self, path: str, listener: ResultCallback | None = None) -> Optional[str]:
        """The track's analysis: a library track's stored one, else a new one; to ``listener`` (a deck) and
        the library (result_callback). The analysis id of the one run or joined (None: none run, or not yet: a
        library track's stored one read first)."""
        return self._start(path, force_analyze=False, listener=listener)

    def reanalyze(self, path: str, analysis: dict | None = None) -> Optional[str]:
        """A fresh full analysis; ``analysis``: analysis settings (analysisconfig fields) for this run only,
        over the saved ones (which stay as they are). Its analysis id (None: not run)."""
        return self._start(path, force_analyze=True, analysis=analysis)

    def request(self, path: str, *, store: bool) -> Optional[str]:
        """Another program's analysis of a file the library does not hold (core.local_api): the one in flight
        joined (stored when it or this asks), else a new one, stored in the library only when ``store``, waiting
        behind the deck's; its analysis id. None when the library holds the file (its stored analysis is the
        answer) or it is not analyzed (the status bar says why)."""
        if self.library_track(path) is not None:
            return None
        inflight = self._find_inflight_task(path)
        if inflight is not None:
            context = self._contexts[inflight]
            context["store"] = bool(context.get("store", True) or store)
            return context["analysis_id"]
        return self._start(path, force_analyze=False, store=bool(store))

    def state(self, analysis_id: str) -> Optional[AnalysisState]:
        """The analysis in flight of that id, None when there is none (ended, or never asked for)."""
        taskid = self._ids.get(str(analysis_id))
        context = self._contexts.get(taskid) if taskid is not None else None
        if context is None:
            return None
        path = str(context.get("path") or "")
        if context.get("saving"):
            return AnalysisState(analysis_id, path, SAVING, 1.0)
        if taskid in self._workers:
            return AnalysisState(analysis_id, path, RUNNING, float(context.get("progress", 0.0)))
        position = list(self._waiting).index(taskid) + 1 if taskid in self._waiting else 0
        return AnalysisState(analysis_id, path, WAITING, 0.0, position)

    def library_track(self, path: str):
        """The library's track of the file ``path`` (however the path spells it), or None."""
        return self._library.snapshot.find_file(path)

    def cancel_all(self, reason: str | None = None) -> None:
        reason = reason or tr("Analysis canceled")
        self._batch += 1                      # a batch being checked or queued: no more of it
        for taskid in list(self._waiting):    # not started: their tasks only
            self._waiting.remove(taskid)
            self._end(taskid, None, reason)
            try:
                self.taskmanager.rmtask(taskid, reason)
            except Exception:
                pass
        for taskid, worker in list(self._workers.items()):
            worker.stop()
            worker.deleteLater()
            try:
                self.taskmanager.rmtask(taskid, reason)
            except Exception:
                pass
            self._workers.pop(taskid, None)
            self._end(taskid, None, reason)

    def _start(self, path: str, *, force_analyze: bool, analysis: dict | None = None,
               listener: ResultCallback | None = None, store: bool = True) -> Optional[str]:
        return self._queue(self._check(path), force_analyze=force_analyze, analysis=analysis, listener=listener,
                           store=store)

    def _check(self, path: str) -> _Checked:
        """What the file system says of ``path``: all a request asks of it before it is queued (on any thread: the
        library's snapshot is read as it is now, never changed)."""
        if path_too_long(path):
            return _Checked(path, too_long=True)
        online = online_only(path)
        track = self.library_track(path)
        return _Checked(path, online=online, track=track, missing=track is not None and not os.path.isfile(track.path))

    def _queue(self, checked: _Checked, *, force_analyze: bool, analysis: dict | None = None,
               listener: ResultCallback | None = None, store: bool = True, quiet: bool = False,
               then: ThenCallback | None = None, missing: list | None = None) -> Optional[str]:
        """The request of a file checked (GUI thread); ``quiet``: the status bar not told of each file (a batch's:
        said once for all), its trouble still. ``then`` is called once, now or when the analysis ends. A library
        track whose file is gone goes into ``missing`` (a batch's, told at its end), else is told at the next turn:
        never a box here, in the middle of the queue."""
        path = checked.path
        if checked.too_long:
            # Python, soundfile and the tags would fail on it one by one: said once, before anything opens it
            self._show_status(tr("The path is too long for Windows ({count} characters) while Windows' long paths "
                                 "are off: {path}").format(count=len(os.path.abspath(path)), path=path))
            _call(then, None)
            return None
        if checked.online:    # a sync client's placeholder: read anyway, said (its download takes a while)
            self._show_status(tr("{file} is kept online only: it is downloaded before it is read.").format(
                file=os.path.basename(path)))
        cfg = self._cfg_loader()
        if analysis:
            cfg = replace(cfg, analysisconfig=replace(cfg.analysisconfig, **analysis))
        # a file in the library goes by the path it is stored under, however ``path`` spells it (a drop's
        # separators, another case, a link)
        track = checked.track
        if track is not None:
            path = track.path
            if checked.missing:
                # the track's file is gone: no guessing, the user sets its new path
                self._show_status(tr("File not found: {path}").format(path=path))
                _call(then, track.uid or None)      # in the library all the same (its file to be found again)
                gone = MissingFile(track, force_analyze, analysis, listener)
                if missing is not None:
                    missing.append(gone)
                else:
                    QtCore.QTimer.singleShot(0, self, lambda: self._tell_missing([gone]))
                return None

        inflight = self._find_inflight_task(path)
        # a library track being reanalyzed loads on the deck at once, with what is stored now (not an analysis asked
        # for: read below); the deck takes the new one when it is done (reanalysis_result_callback)
        loads_meanwhile = (inflight is not None and listener is not None and not force_analyze and track is not None
                           and bool(track.uid) and bool(self._contexts[inflight].get("force")))
        if inflight is not None and not loads_meanwhile:
            if listener is None:
                if not quiet:
                    self._show_status(tr("Analysis already in progress: {file}").format(file=os.path.basename(path)))
                if then is not None:      # its uid once stored: stored, as this request asks
                    context = self._contexts[inflight]
                    context["thens"].append(then)
                    context["store"] = True
                return self._contexts[inflight]["analysis_id"]
            # its result goes to this request's listener too (the file is on the deck meanwhile)
            self._show_status(tr("Analyzing: {file}").format(file=os.path.basename(path)))
            return self._join(inflight, listener, then)
        if track is not None and listener is None and not force_analyze:   # in the library: analyzed
            if not quiet:
                self._show_status(tr("Already in the library: {file}").format(file=os.path.basename(path)))
            _call(then, track.uid or None)
            return None

        # the task is named without opening the file: a library track by its title, the deck's new file by its tags,
        # any other by its file name; only the deck's file has its cover read (the deck shows it). Reading each dropped
        # file's tags and decoding its cover here (on the GUI thread, one after another) held the window for a folder;
        # the analysis reads them itself.
        thumbnail = self._albumart_provider(path) if listener is not None else None
        if track is not None and track.title:
            title = track.title
        elif listener is not None:
            title = self._tag_extractor(path)["title"]
        else:
            title = os.path.splitext(os.path.basename(path))[0]
        task_info = self.taskmanager.addtask(
            songname=title,
            status=tr("Loading the track"),
            progress=0.0,
        )
        taskid = task_info.taskid

        if track is not None and track.uid and not force_analyze:
            # its stored analysis, read on the library thread; none readable: analyzed
            def loaded(analysis) -> None:
                if analysis is None:
                    running = self._find_inflight_task(path)
                    if running is None:
                        self._analyze(path, cfg, taskid, thumbnail, force_analyze, listener, then=then)
                    else:      # none to read: the reanalysis under way gives it
                        self._join(running, listener, then)
                        self.taskmanager.rmtask(taskid)
                    return
                self._show_status(tr("Loaded from the library: {file}").format(file=os.path.basename(path)))
                result = {"analysis": analysis, "properties": track.to_meta(), "update_db": False,
                          "taskid": taskid, "album_art": thumbnail}
                try:
                    self._result_callback(result)
                    if listener is not None:
                        listener(result)
                finally:
                    _call(then, track.uid)

            def unread(exc: Exception) -> None:
                # an error the reader does not take for "none readable" (a damaged NPZ: zipfile's BadZipFile): as
                # none, so the task is not left at "Loading the track" for good and the deck still gets its analysis
                print(f"[AnalysisWorker] the stored analysis could not be read ({os.path.basename(path)}): {exc}")
                loaded(None)

            self._library.read(analysis_jobs.analysis, track.uid, done=loaded, failed=unread)
            return None
        return self._analyze(path, cfg, taskid, thumbnail, force_analyze, listener, store=store, quiet=quiet,
                             then=then)

    def _join(self, taskid: int, listener: ResultCallback, then: ThenCallback | None = None) -> str:
        """The analysis in flight's result goes to ``listener`` too (now the deck's: ahead of the others waiting;
        stored, as the deck's track is), its uid to ``then``; its analysis id."""
        context = self._contexts[taskid]
        context.setdefault("listeners", []).append(listener)
        if then is not None:
            context["thens"].append(then)
        context["store"] = True
        if taskid in self._waiting:
            self._waiting.remove(taskid)
            self._waiting.appendleft(taskid)
        return context["analysis_id"]

    def _analyze(self, path: str, cfg, taskid: int, thumbnail, force_analyze: bool,
                 listener: ResultCallback | None, *, store: bool = True, quiet: bool = False,
                 then: ThenCallback | None = None) -> str:
        """A full analysis asked for, given its analysis id (returned): started now while fewer than
        analysisconfig.max_parallel_analyses run, else waiting its turn (the deck's track ahead of the files only
        going into the library)."""
        analysis_id = uuid.uuid4().hex
        self._ids[analysis_id] = taskid
        self._contexts[taskid] = {
            "path": path,
            "cfg": cfg,
            "force": force_analyze,
            "listeners": [listener] if listener is not None else [],
            "thens": [then] if then is not None else [],     # called with the uid (or None) at its end, _end
            "album_art": thumbnail,
            "analysis_id": analysis_id,
            "store": bool(store),
            "progress": 0.0,
            "key": path_key(str(path).strip()),
        }
        self._by_path.setdefault(self._contexts[taskid]["key"], []).append(taskid)
        if listener is not None:
            self._waiting.appendleft(taskid)
        else:
            self._waiting.append(taskid)
        self._start_waiting()
        if taskid not in self._workers:        # not started: waiting (a deque's `in` walks it)
            self.taskmanager.updatetask(taskid, tr("Waiting for a free analysis slot"), 0.0, waiting=True)
            if not quiet:
                self._show_status(tr("Waiting to analyze: {file}").format(file=os.path.basename(path)))
        return analysis_id

    def _parallel_limit(self) -> int:
        """The full analyses run at once (Settings > Analysis > Global), as the settings say now: within what the
        settings dialog lets it be (a settings file may say any number: each is a process)."""
        try:
            most = max(os.cpu_count() or 1, default_cfg().analysisconfig.max_parallel_analyses)
            return max(1, min(most, int(self._cfg_loader().analysisconfig.max_parallel_analyses)))
        except Exception:
            return 1

    @QtCore.Slot(object, object)
    def settings_changed(self, _old, _new) -> None:
        """The settings saved (core.settings.store): more analyses allowed at once start the waiting ones now (fewer
        leave the running ones to finish)."""
        self._start_waiting()

    def _start_waiting(self) -> None:
        """The waiting analyses started, in their order, while there is room."""
        limit = self._parallel_limit()
        while self._waiting and len(self._workers) < limit:
            taskid = self._waiting.popleft()
            if taskid in self._contexts:
                self._start_worker(taskid)

    def _start_worker(self, taskid: int) -> None:
        context = self._contexts[taskid]
        path = context["path"]
        self._show_status(tr("Analyzing: {file}").format(file=os.path.basename(path)))
        worker = AnalysisWorker(
            path,
            context.pop("cfg"),
            taskid,
            parent=self,
        )
        self._workers[taskid] = worker
        worker.progress.connect(
            lambda status, progress, tid=taskid: self._on_progress(
                tid, status, progress
            )
        )
        worker.status.connect(
            lambda status, tid=taskid: self._on_status(tid, status)
        )
        worker.error.connect(
            lambda message, tid=taskid: self._on_error(tid, message)
        )
        worker.finished.connect(
            lambda payload, tid=taskid: self._on_success(tid, payload)
        )
        worker.start()

    def _find_inflight_task(self, path: str) -> int | None:
        path = str(path or "").strip()
        tasks = self._by_path.get(path_key(path)) if path else None
        return tasks[0] if tasks else None

    def _on_progress(self, taskid: int, status: str, progress: float) -> None:
        if taskid in self._workers:
            self.taskmanager.updatetask(taskid, status, float(progress))
            if taskid in self._contexts:
                self._contexts[taskid]["progress"] = float(progress)

    def _on_status(self, taskid: int, status: str) -> None:
        if not status:
            return
        path = self._contexts.get(taskid, {}).get("path")
        basename = os.path.basename(path) if path else ""
        self._show_status(f"{status}: {basename}" if basename else status)

    def _on_error(self, taskid: int, message: str) -> None:
        self.taskmanager.rmtask(taskid, message)
        path = self._contexts.get(taskid, {}).get("path")
        basename = os.path.basename(path) if path else ""
        prefix = tr("Error ({file})").format(file=basename) if basename else tr("Error")
        self._show_status(f"{prefix}: {message}")
        print(f"[AnalysisWorker] Error for task {taskid}: {message}")
        self._finalize(taskid, error=str(message or tr("Error")))

    def _on_success(self, taskid: int, payload: dict) -> None:
        """The analysis's results, stored by the library's owner (jobs.store_analysis: the analysis process does
        not open the library), then handed on (the deck, the library); the request stays in flight until then. One
        not to be stored (another program's, `request`) is handed on as the library would read it, unstored."""
        if payload.get("store") is None:
            self._deliver(taskid, payload)
            return
        context = self._contexts.get(taskid, {})
        if not context.get("store", True):
            self._deliver(taskid, self._unstored(payload))
            return
        context["saving"] = True
        self.taskmanager.updatetask(taskid, tr("Saving the result"), 0.95)
        self._library.write(
            jobs.store_analysis, payload, done=lambda stored: self._deliver(taskid, stored),
            failed=lambda exc: self._on_error(taskid, tr("The analysis could not be stored: {error}").format(
                error=exc)))

    @staticmethod
    def _unstored(payload: dict) -> dict:
        """An analysis's results handed on without the library: its ``analysis`` the StoredAnalysis of the arrays
        it would have stored (None when they do not read), its properties without a uid."""
        result = {k: v for k, v in payload.items() if k not in ("arrays", "store")}
        try:
            result["analysis"] = StoredAnalysis.from_arrays(payload.get("arrays"))
        except Exception as exc:
            result["analysis"] = None
            print(f"[AnalysisWorker] the analysis could not be read: {exc}")
        result["update_db"] = False
        result["stored"] = False
        return result

    def _deliver(self, taskid: int, payload: dict) -> None:
        result = None
        try:
            context = self._contexts.get(taskid, {})
            result = dict(payload)
            result.setdefault("album_art", context.get("album_art"))
            callback = (
                self._reanalysis_result_callback
                if context.get("force")
                else self._result_callback
            )
            callback(result)
            for listener in context.get("listeners", []):
                listener(result)
        finally:
            self._finalize(taskid, result=result)

    def _end(self, taskid: int, result: Optional[dict], error: str) -> None:
        """The request no longer in flight; its analysis's end told (``ended``)."""
        context = self._contexts.pop(taskid, None)
        if context is not None:
            key = context.get("key")
            tasks = self._by_path.get(key)
            if tasks is not None and taskid in tasks:
                tasks.remove(taskid)
                if not tasks:
                    del self._by_path[key]
        analysis_id = context.get("analysis_id") if context else None
        if analysis_id is None:
            return
        self._ids.pop(analysis_id, None)
        if result is None and not error:
            error = tr("Error")
        uid = None if error else str(dict(result.get("properties") or {}).get("uid") or "") or None
        for then in context.get("thens", ()):
            _call(then, uid)
        self.ended.emit(analysis_id, result if not error else None, error)

    def _finalize(self, taskid: int, *, result: Optional[dict] = None, error: str = "") -> None:
        worker = self._workers.pop(taskid, None)
        if worker is not None:
            worker.stop()
            worker.deleteLater()
        self._end(taskid, result, error)
        self._start_waiting()      # its slot to the next waiting

    def _tell_missing(self, gone: list) -> None:
        """The library tracks asked for whose files are gone, to the asker (MissingFileCallback), once a request is
        all queued."""
        if self._missing_file_callback is None:
            return
        try:
            self._missing_file_callback(list(gone))
        except Exception as exc:
            print(f"[AnalysisWorker] the files not found could not be asked about: {exc}")

    def _show_status(self, message: str) -> None:
        try:
            self._status_callback(message)
        except Exception:
            pass


def _call(then: ThenCallback | None, uid: Optional[str]) -> None:
    """A request's ``then`` told its file's uid (None: not analyzed); its failure printed, never the queue's."""
    if then is None:
        return
    try:
        then(uid)
    except Exception as exc:
        print(f"[AnalysisWorker] what was to follow the analysis failed: {exc}")
