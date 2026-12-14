"""The full analyses' queue (core.workflows.analysis): at most analysisconfig.max_parallel_analyses at once, the others
waiting in their order, the deck's track ahead of them; a slot freed starts the next; a cancel drops the waiting."""
import os
import threading
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore
from PySide6.QtWidgets import QApplication

from core.workflows import analysis as workflow

APP = QApplication.instance() or QApplication([])


class _Worker(QtCore.QObject):
    """An analysis process stand-in: started, stopped, and finished or failed by the test."""
    finished = QtCore.Signal(dict)
    error = QtCore.Signal(str)
    progress = QtCore.Signal(str, float)
    status = QtCore.Signal(str)
    started = []

    def __init__(self, path, cfg, taskid, parent=None):
        super().__init__(parent)
        self.path, self.taskid = path, taskid

    def start(self):
        _Worker.started.append(self.path)

    def stop(self):
        pass


class _Tasks:
    def __init__(self):
        self.next, self.status, self.removed, self.names = 0, {}, {}, []

    def addtask(self, **kw):
        self.next += 1
        self.names.append(kw.get("songname"))
        return SimpleNamespace(taskid=self.next)

    def updatetask(self, taskid, status, progress, waiting=False):
        self.status[taskid] = status

    def rmtask(self, taskid, reason=""):
        self.removed[taskid] = reason


class AnalysisQueueTests(unittest.TestCase):
    def setUp(self):
        _Worker.started = []
        self.limit = 2
        self.tasks = _Tasks()
        cfg = lambda: SimpleNamespace(analysisconfig=SimpleNamespace(max_parallel_analyses=self.limit))   # noqa: E731
        library = SimpleNamespace(snapshot=SimpleNamespace(find_file=lambda _p: None))
        patcher = mock.patch.object(workflow, "AnalysisWorker", _Worker)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.flow = workflow.AnalysisWorkflow(
            library=library, taskmanager=self.tasks, result_callback=lambda r: None,
            reanalysis_result_callback=lambda r: None, status_callback=lambda s: None, cfg_loader=cfg,
            albumart_provider=lambda p: None, tag_extractor=lambda p: {"title": os.path.basename(p)})

    def ask(self, name, deck=False):
        self.flow.analyze(name, listener=(lambda r: None) if deck else None)

    def finish(self, path):
        taskid = next(t for t, c in self.flow._contexts.items() if c["path"] == path)
        self.flow._finalize(taskid)

    def test_at_most_the_limit_at_once_then_in_order(self):
        with mock.patch.object(workflow.os.path, "isfile", return_value=True):
            for name in ("a.wav", "b.wav", "c.wav", "d.wav"):
                self.ask(name)
        self.assertEqual(_Worker.started, ["a.wav", "b.wav"])
        self.assertEqual(sorted(self.tasks.status.values()), ["Waiting for a free analysis slot"] * 2)
        self.finish("a.wav")
        self.assertEqual(_Worker.started, ["a.wav", "b.wav", "c.wav"])
        self.limit = 3                      # the setting raised: the next start takes it
        self.finish("b.wav")
        self.assertEqual(_Worker.started, ["a.wav", "b.wav", "c.wav", "d.wav"])

    def test_a_limit_raised_starts_the_waiting_at_once(self):
        self.limit = 1
        for name in ("a.wav", "b.wav", "c.wav", "d.wav"):
            self.ask(name)
        self.assertEqual(_Worker.started, ["a.wav"])
        self.limit = 3                      # the settings saved (core.settings.store's changed)
        self.flow.settings_changed(None, None)
        self.assertEqual(_Worker.started, ["a.wav", "b.wav", "c.wav"])
        self.limit = 1                      # lowered: the running ones go on
        self.flow.settings_changed(None, None)
        self.assertEqual(len(self.flow._workers), 3)

    def test_the_decks_track_goes_first(self):
        self.limit = 1
        self.ask("a.wav")
        self.ask("b.wav")
        self.ask("deck.wav", deck=True)
        self.ask("c.wav")
        self.ask("c.wav", deck=True)        # a file waiting, then loaded onto the deck: ahead of the others
        self.finish("a.wav")
        self.assertEqual(_Worker.started, ["a.wav", "c.wav"])
        self.finish("c.wav")
        self.assertEqual(_Worker.started, ["a.wav", "c.wav", "deck.wav"])

    def test_cancel_drops_the_waiting(self):
        self.limit = 1
        for name in ("a.wav", "b.wav", "c.wav"):
            self.ask(name)
        self.flow.cancel_all("stop")
        self.assertEqual(len(self.tasks.removed), 3)        # the running one and both waiting
        self.assertEqual((self.flow._waiting, self.flow._contexts), (workflow.deque(), {}))
        self.ask("d.wav")
        self.assertEqual(_Worker.started, ["a.wav", "d.wav"])

    def test_a_file_queued_for_the_library_is_not_read(self):
        """A drop's files are queued without their tags or cover: that read, on the GUI thread, held the window."""
        read = []
        self.flow._albumart_provider = lambda path: read.append(("art", path))
        self.flow._tag_extractor = lambda path: read.append(("tag", path)) or {"title": "T"}
        self.ask("a.wav")
        self.ask("b.wav")
        self.assertEqual(read, [])
        self.assertEqual(self.tasks.names, ["a", "b"])
        self.ask("deck.wav", deck=True)          # onto the deck: the one file is read
        self.assertEqual(read, [("art", "deck.wav"), ("tag", "deck.wav")])

    def test_a_file_in_flight_is_found_by_any_spelling_until_it_ends(self):
        """The requests in flight are looked up by the file's path_key (one lookup, not a pass over them): another
        spelling of a file waiting is that request; ended, the file is asked anew."""
        self.limit = 1
        for name in ("a.wav", "b.wav", "c.wav"):
            self.ask(name)
        other = "B.WAV" if os.name == "nt" else "./b.wav"
        waiting = self.flow._find_inflight_task("b.wav")
        self.assertIsNotNone(waiting)
        self.assertEqual(self.flow._find_inflight_task(os.path.abspath(other)), waiting)
        self.ask(other)                         # the one waiting, not a second
        self.assertEqual(len(self.flow._contexts), 3)
        self.finish("a.wav")
        self.assertIsNone(self.flow._find_inflight_task("a.wav"))
        self.ask("a.wav")
        self.assertEqual(len(self.flow._contexts), 3)     # b, c and a again
        self.flow.cancel_all()
        self.assertEqual(self.flow._by_path, {})

    def _drain(self, until) -> None:
        """The event loop run (a batch's check thread answering, its rest queued turn by turn) until ``until()``."""
        for _ in range(500):
            QtCore.QCoreApplication.processEvents()
            if until():
                return
            QtCore.QThread.msleep(5)
        self.fail("the batch was not queued")

    def test_a_drop_is_checked_on_a_thread_and_queued_in_order(self):
        """analyze_files: the file system asked on a thread (never the GUI's), the files queued in their order, the
        status bar told once for all (a file alone: its own line)."""
        said, asked_on = [], []
        self.flow._status_callback = said.append
        real_check = self.flow._check
        self.flow._check = lambda path: asked_on.append(threading.current_thread()) or real_check(path)
        names = [f"{i:03d}.wav" for i in range(3)]
        self.flow.analyze_files(names)
        self._drain(lambda: len(self.flow._contexts) == 3)
        self.assertNotIn(threading.main_thread(), asked_on)
        self.assertEqual([self.flow._contexts[t]["path"] for t in self.flow._contexts], names)
        # between them only the analyses started (at most the limit), never a line per file queued
        self.assertEqual((said[0], said[-1]), ("Checking 3 files…", "3 files queued for analysis."))
        self.assertNotIn("Waiting to analyze: 002.wav", said)
        said.clear()
        self.flow.analyze_files(["alone.wav"])
        self._drain(lambda: len(self.flow._contexts) == 4)
        self.assertEqual(said, ["Waiting to analyze: alone.wav"])

    def test_a_checked_batch_is_queued_a_hundred_a_turn_and_dropped_when_canceled(self):
        checked = [workflow._Checked(f"{i:03d}.wav") for i in range(250)]
        self.flow._feed(self.flow._batch, workflow._Batch(checked))
        self.assertEqual(len(self.flow._contexts), workflow.FEED_FILES)        # the rest at the next turns
        self._drain(lambda: len(self.flow._contexts) == 250)
        self.flow.cancel_all()
        self.flow._feed(self.flow._batch, workflow._Batch(checked))
        self.assertEqual(len(self.flow._contexts), workflow.FEED_FILES)
        self.flow.cancel_all()                                                  # the rest not queued after it
        for _ in range(20):
            QtCore.QCoreApplication.processEvents()
        self.assertEqual(len(self.flow._contexts), 0)

    def test_a_library_track_reanalyzed_is_named_by_its_title_unread(self):
        """Reanalyze on library tracks names each task by its stored title, the file not opened."""
        read = []
        self.flow._albumart_provider = lambda path: read.append(("art", path))
        self.flow._tag_extractor = lambda path: read.append(("tag", path)) or {"title": "T"}
        track = SimpleNamespace(path=os.path.abspath(__file__), uid="u1", title="Stored Title")
        self.flow.library_track = lambda _path: track
        self.flow.reanalyze(track.path)
        self.assertEqual(read, [])
        self.assertEqual(self.tasks.names, ["Stored Title"])

    def test_files_gone_are_told_once_the_batch_is_queued(self):
        """A batch's library tracks whose files are gone: not queued, told once at its end (never a box in the
        middle of the queue), each with what was asked."""
        told = []
        self.flow._missing_file_callback = told.append
        tracks = {f"{i:03d}.wav": SimpleNamespace(path=f"gone{i:03d}.wav", uid=f"u{i}", title="T") for i in range(150)}
        self.flow.library_track = tracks.get
        checked = [self.flow._check(path) for path in tracks]
        with mock.patch.object(workflow, "replace", lambda obj, **_kw: obj):     # the test's settings no dataclass
            self.flow._feed(self.flow._batch, workflow._Batch(checked, reanalyze=True, analysis={"bpm_min": 90}))
            self.assertEqual(told, [])                     # 100 queued: the rest at the next turn
            self._drain(lambda: told)
        self.assertEqual(len(told), 1)
        self.assertEqual([g.track.uid for g in told[0]], [f"u{i}" for i in range(150)])
        self.assertTrue(all(g.reanalyze and g.analysis == {"bpm_min": 90} for g in told[0]))
        self.assertEqual(self.flow._contexts, {})          # nothing waits in the queue

    def test_a_file_gone_asked_alone_is_told_after_the_call(self):
        told = []
        self.flow._missing_file_callback = told.append
        self.flow.library_track = lambda _p: SimpleNamespace(path="gone.wav", uid="u", title="T")
        deck = lambda r: None   # noqa: E731
        self.flow.analyze("a.wav", listener=deck)
        self.assertEqual(told, [])                         # not inside the deck's load
        self._drain(lambda: told)
        self.assertEqual(told[0][0].listener, deck)

    def test_library_tracks_reanalyzed_together_with_this_runs_settings(self):
        """Reanalyze on many tracks: one batch, checked on a thread, each analyzed again (not read from the library)
        with the settings for this run."""
        tracks = {f"{i}.wav": SimpleNamespace(path=f"{i}.wav", uid=f"u{i}", title=f"T{i}") for i in range(3)}
        self.flow.library_track = tracks.get
        cfgs = []
        real_cfg = self.flow._cfg_loader
        self.flow._cfg_loader = lambda: SimpleNamespace(analysisconfig=SimpleNamespace(
            max_parallel_analyses=self.limit, bpm_min=70))
        with mock.patch.object(workflow, "replace", lambda obj, **kw: cfgs.append(kw) or obj), \
                mock.patch.object(workflow.os.path, "isfile", return_value=True):
            self.flow.analyze_files(list(tracks), reanalyze=True, analysis={"bpm_min": 90})
            self._drain(lambda: len(self.flow._contexts) == 3)
        self.flow._cfg_loader = real_cfg
        self.assertTrue(all(c["force"] for c in self.flow._contexts.values()))
        self.assertEqual(self.tasks.names, ["T0", "T1", "T2"])
        self.assertIn({"bpm_min": 90}, cfgs)

    def test_a_new_file_being_analyzed_loads_without_saying_it_is_already(self):
        said = []
        self.flow._status_callback = said.append
        self.ask("a.wav")                   # into the library
        self.ask("a.wav")                   # again: nothing new to do, said
        self.assertEqual(said[-1], "Analysis already in progress: a.wav")
        got = []
        self.flow.analyze("a.wav", listener=got.append)    # onto the deck: it takes the result when done
        self.assertEqual(said[-1], "Analyzing: a.wav")
        self.assertEqual(_Worker.started, ["a.wav"])
        self.flow._deliver(next(iter(self.flow._contexts)), {"properties": {"path": "a.wav"}})
        self.assertEqual(len(got), 1)


class AnalysisIdTests(unittest.TestCase):
    """Every analysis known by its id: asked of by it (waiting, running, saving), told when it ends (its result, or
    its error, a cancel's too); another program's (``request``) stored only when asked, or when joined by one that
    stores; a file the library holds not analyzed for it."""

    def setUp(self):
        _Worker.started = []
        self.tasks = _Tasks()
        self.writes, self.results, self.ended = [], [], []
        self.held = set()
        library = SimpleNamespace(
            snapshot=SimpleNamespace(find_file=lambda p: SimpleNamespace(uid="u", path=p) if p in self.held else None),
            write=lambda job, payload, done, failed: self.writes.append((payload, done, failed)))
        patcher = mock.patch.object(workflow, "AnalysisWorker", _Worker)
        patcher.start()
        self.addCleanup(patcher.stop)
        cfg = SimpleNamespace(analysisconfig=SimpleNamespace(max_parallel_analyses=1))
        self.flow = workflow.AnalysisWorkflow(
            library=library, taskmanager=self.tasks, result_callback=self.results.append,
            reanalysis_result_callback=lambda r: None, status_callback=lambda s: None, cfg_loader=lambda: cfg,
            albumart_provider=lambda p: None, tag_extractor=lambda p: {"title": os.path.basename(p)})
        self.flow.ended.connect(lambda *args: self.ended.append(args))

    def taskid(self, analysis_id):
        return self.flow._ids[analysis_id]

    @staticmethod
    def payload(path):
        return {"properties": {"path": path, "title": "t"}, "update_db": True, "taskid": 0,
                "arrays": {"beats_time_sec": [0.5, 1.0]}, "store": {"index": None}}

    def test_ids_and_states(self):
        first = self.flow.analyze("a.wav")
        second = self.flow.request("b.wav", store=False)
        self.assertRegex(first, r"^[0-9a-f]{32}$")
        self.assertNotEqual(first, second)
        self.assertEqual(self.flow.analyze("a.wav"), first)                  # asked again: the same analysis
        self.assertEqual(self.flow.state(first).state, workflow.RUNNING)
        waiting = self.flow.state(second)
        self.assertEqual((waiting.state, waiting.position), (workflow.WAITING, 1))
        self.flow._on_progress(self.taskid(first), "Beats", 0.5)
        self.assertEqual(self.flow.state(first).progress, 0.5)
        self.flow._on_success(self.taskid(first), self.payload("a.wav"))
        self.assertEqual(self.flow.state(first).state, workflow.SAVING)
        payload, done, _failed = self.writes[-1]
        done(dict(payload, analysis="stored"))
        self.assertIsNone(self.flow.state(first))
        self.assertEqual(self.ended[0][0], first)
        self.assertEqual((self.ended[0][1]["analysis"], self.ended[0][2]), ("stored", ""))
        self.assertIsNone(self.flow.state("f" * 32))

    def test_another_programs_analysis_not_stored(self):
        analysis_id = self.flow.request("a.wav", store=False)
        self.flow._on_success(self.taskid(analysis_id), self.payload("a.wav"))
        self.assertEqual(self.writes, [])                                   # the library never asked
        _id, result, error = self.ended[-1]
        self.assertEqual(error, "")
        self.assertNotIn("uid", result["properties"])
        self.assertEqual(list(result["analysis"].beats), [0.5, 1.0])         # as the library would read it
        self.assertFalse(result["update_db"])
        self.assertEqual(len(self.results), 1)                              # its task finished by the window

    def test_stored_when_joined_by_one_that_stores(self):
        analysis_id = self.flow.request("a.wav", store=False)
        self.assertEqual(self.flow.request("a.wav", store=True), analysis_id)
        self.flow._on_success(self.taskid(analysis_id), self.payload("a.wav"))
        self.assertEqual(len(self.writes), 1)
        other = self.flow.request("b.wav", store=False)
        deck = []
        self.assertEqual(self.flow.analyze("b.wav", listener=deck.append), other)   # loaded onto the deck
        self.assertTrue(self.flow._contexts[self.taskid(other)]["store"])

    def test_a_file_in_the_library_is_not_analyzed_for_it(self):
        self.held.add("a.wav")
        self.assertIsNone(self.flow.request("a.wav", store=True))
        self.assertEqual(_Worker.started, [])

    def test_errors_and_cancels_are_told(self):
        failing = self.flow.request("a.wav", store=False)
        waiting = self.flow.request("b.wav", store=False)
        with mock.patch("builtins.print"):
            self.flow._on_error(self.taskid(failing), "bad file")
        self.assertEqual(self.ended[-1], (failing, None, "bad file"))
        self.flow.cancel_all("stop")
        self.assertEqual(self.ended[-1], (waiting, None, "stop"))
        self.assertEqual(self.flow._ids, {})

    def feed(self, paths, then) -> None:
        """analyze_files' batch as its thread hands it over (checked), queued now."""
        self.flow._feed(self.flow._batch, workflow._Batch([self.flow._check(p) for p in paths], then))

    def test_then_told_each_files_uid_once_in_the_library(self):
        """A request's then: a library track's uid at once, a new file's once stored (a request joining it too,
        which makes it stored), None for one not analyzed; once each, whatever the order."""
        told = []
        then = lambda name: (lambda uid: told.append((name, uid)))   # noqa: E731
        self.held.add("held.wav")
        self.flow.request("new.wav", store=False)                    # another program's, not to be stored
        self.feed(["held.wav", "new.wav", "bad.wav"], then("drop"))
        self.assertEqual(told, [("drop", "u")])                      # in the library: at once
        self.feed(["new.wav"], then("again"))
        taskid = self.flow._find_inflight_task("new.wav")
        self.assertTrue(self.flow._contexts[taskid]["store"])        # its uid asked for: stored
        self.flow._on_success(taskid, self.payload("new.wav"))
        payload, done, _failed = self.writes[-1]
        done(dict(payload, properties={"path": "new.wav", "uid": "n"}))
        self.assertEqual(told[1:], [("drop", "n"), ("again", "n")])
        with mock.patch("builtins.print"):
            self.flow._on_error(self.flow._find_inflight_task("bad.wav"), "bad file")
        self.assertEqual(told[3:], [("drop", None)])

    def test_then_told_none_for_files_canceled_queued_or_not(self):
        told = []
        checked = [workflow._Checked(f"{i:03d}.wav") for i in range(150)]
        self.flow._feed(self.flow._batch, workflow._Batch(checked, told.append))
        self.flow.cancel_all()                       # 100 queued, 50 still to queue at the next turn
        for _ in range(20):
            QtCore.QCoreApplication.processEvents()
        self.assertEqual(told, [None] * 150)


class LoadedWhileReanalyzedTests(unittest.TestCase):
    """A library track being reanalyzed loads on the deck at once: its stored analysis now, the new one when done."""

    def setUp(self):
        _Worker.started = []
        self.tasks = _Tasks()
        self.stored = "the stored analysis"
        self.said, self.results, self.reanalyzed = [], [], []
        track = SimpleNamespace(uid="u", path="a.wav", title="A", to_meta=lambda: {"path": "a.wav"})
        self.read_error = None     # the read's exception (a damaged NPZ), else the stored analysis answered
        library = SimpleNamespace(snapshot=SimpleNamespace(find_file=lambda _p: track),
                                  read=lambda _job, _uid, done, failed=None:
                                  failed(self.read_error) if self.read_error is not None else done(self.stored))
        for patcher in (mock.patch.object(workflow, "AnalysisWorker", _Worker),
                        mock.patch.object(workflow.os.path, "isfile", return_value=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        cfg = SimpleNamespace(analysisconfig=SimpleNamespace(max_parallel_analyses=2))
        self.flow = workflow.AnalysisWorkflow(
            library=library, taskmanager=self.tasks, result_callback=self.results.append,
            reanalysis_result_callback=self.reanalyzed.append, status_callback=self.said.append,
            cfg_loader=lambda: cfg, albumart_provider=lambda p: None,
            tag_extractor=lambda p: {"title": os.path.basename(p)})
        self.flow.reanalyze("a.wav")
        self.running = next(iter(self.flow._contexts))
        self.deck = []

    def load(self):
        self.flow.analyze("a.wav", listener=self.deck.append)

    def test_the_stored_analysis_at_once_then_the_new_one(self):
        self.load()
        self.assertEqual([r["analysis"] for r in self.deck], [self.stored])
        self.assertEqual(self.said[-1], "Loaded from the library: a.wav")
        self.assertNotIn("Analysis already in progress: a.wav", self.said)
        self.assertEqual(_Worker.started, ["a.wav"])                 # no second analysis
        self.flow._deliver(self.running, {"analysis": "new", "properties": {"path": "a.wav"}})
        self.assertEqual([r["analysis"] for r in self.reanalyzed], ["new"])     # to the deck by the window, if it holds it
        self.assertEqual(len(self.deck), 1)
        self.assertEqual(self.flow._contexts, {})

    def test_none_stored_to_read_the_reanalysis_gives_it(self):
        self.stored = None
        self.load()
        self.assertEqual(self.deck, [])
        self.assertEqual(_Worker.started, ["a.wav"])                 # joined, not a second analysis
        self.assertEqual(len(self.tasks.removed), 1)                 # its own task gone
        self.flow._deliver(self.running, {"analysis": "new", "properties": {"path": "a.wav"}})
        self.assertEqual([r["analysis"] for r in self.deck], ["new"])

    def test_a_stored_analysis_that_raises_is_taken_as_none(self):
        """The read failing with what the reader does not take for "none readable" (a damaged NPZ): as none read,
        the deck given the new analysis, its task not left at Loading Track."""
        self.read_error = zipfile.BadZipFile("File is not a zip file")
        with mock.patch("builtins.print"):
            self.load()
        self.assertEqual(len(self.tasks.removed), 1)                 # its own task gone (joined the reanalysis)
        self.flow._deliver(self.running, {"analysis": "new", "properties": {"path": "a.wav"}})
        self.assertEqual([r["analysis"] for r in self.deck], ["new"])

    def test_a_second_reanalysis_is_still_refused(self):
        self.flow.reanalyze("a.wav")
        self.assertEqual(self.said[-1], "Analysis already in progress: a.wav")
        self.assertEqual(_Worker.started, ["a.wav"])


if __name__ == "__main__":
    unittest.main()
