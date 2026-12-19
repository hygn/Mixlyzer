"""The Workers window's tabs per task kind, and a new track's background tie-up lookup reported as a task."""
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from core.library import jobs
from core.tieups import lookup_process
from core.tieups import offline as tieup_offline
from core.tieups import web as tieup_web
from core.workflows import tieup_web as tieup_web_lookup
from core.workflows.event_bus import EventBus
from core.workflows.taskmanager import ANALYSIS, TIEUP_LOOKUP, taskmanager
from core.workflows.tieup_web import TieupWebLookup
from ui.windows.workers import WorkersDialog

APP = QApplication.instance() or QApplication([])



def _row_texts(listed, row: int) -> tuple[str, str]:
    """A task row's name and status, as its labels show them."""
    name, status = listed.itemWidget(listed.item(row)).findChildren(QLabel)[:2]
    return name.text(), status.text()


def HERE(fn, *args):
    """The lookups run in the test's process (the workflow's own run is a worker process)."""
    return fn(*args)

class WorkersTabTests(unittest.TestCase):
    def test_a_tab_per_kind(self):
        bus = EventBus()
        tasks = taskmanager(bus)
        dialog = WorkersDialog()
        dialog.set_bus(bus)
        a = tasks.addtask("song", "Decoding", 0.1)
        b = tasks.addtask("song 2", "Waiting", 0.0, kind=TIEUP_LOOKUP)
        tasks.addtask("song 3", "Waiting", 0.0, kind=TIEUP_LOOKUP)
        self.assertEqual((dialog.lists[ANALYSIS].count(), dialog.lists[TIEUP_LOOKUP].count()), (1, 2))
        self.assertTrue(dialog.tabs.tabText(1).endswith("(2)"))
        tasks.rmtask(b.taskid)
        tasks.rmtask(a.taskid)
        self.assertEqual((dialog.lists[ANALYSIS].count(), dialog.lists[TIEUP_LOOKUP].count()), (0, 1))
        self.assertFalse(dialog.tabs.tabText(0).endswith(")"))

    def test_rows_for_the_first_tasks_the_rest_counted(self):
        """A tab makes rows for its first ROWS tasks and counts the rest under them; a task without a row gets one
        at the top once it is worked on (a deck's track ahead of the queue), and a row ended gives its room to the
        next; a waiting task's update makes none."""
        bus = EventBus()
        tasks = taskmanager(bus)
        dialog = WorkersDialog()
        dialog.set_bus(bus)
        rows = dialog.ROWS
        made = [tasks.addtask(f"song {i}", "Loading the track", 0.0) for i in range(rows + 5)]
        for t in made:
            tasks.updatetask(t.taskid, "Waiting for a free analysis slot", 0.0, waiting=True)
        listed = dialog.lists[ANALYSIS]
        self.assertEqual(listed.count(), rows)
        self.assertFalse(dialog.left[ANALYSIS].isHidden())
        self.assertEqual(dialog.left[ANALYSIS].text(), "5 tracks left")
        self.assertTrue(dialog.tabs.tabText(0).endswith(f"({rows + 5})"))

        deck = made[-1]                          # the deck's track, started ahead of the others
        tasks.updatetask(deck.taskid, "Analyzing beats", 0.0)
        self.assertEqual(listed.count(), rows + 1)
        self.assertEqual(_row_texts(listed, 0), (deck.songname, "Analyzing beats"))
        self.assertEqual(dialog.left[ANALYSIS].text(), "4 tracks left")

        tasks.rmtask(made[0].taskid)            # a row ended: no room yet (one over, the deck's)
        self.assertEqual((listed.count(), dialog.left[ANALYSIS].text()), (rows, "4 tracks left"))
        tasks.rmtask(made[1].taskid)            # room: the next task's row, its status as updated
        self.assertEqual(listed.count(), rows)
        self.assertEqual(_row_texts(listed, rows - 1), (made[rows].songname, "Waiting for a free analysis slot"))
        self.assertEqual(dialog.left[ANALYSIS].text(), "3 tracks left")

        tasks.rmtask(made[rows + 2].taskid)     # one without a row ended: counted no more
        self.assertEqual(dialog.left[ANALYSIS].text(), "2 tracks left")
        for t in made[2:rows + 4]:
            if t.taskid in tasks.tasks and t is not deck:
                tasks.rmtask(t.taskid)
        tasks.rmtask(deck.taskid)
        self.assertEqual(listed.count(), 0)
        self.assertTrue(dialog.left[ANALYSIS].isHidden())

    def test_a_background_lookup_reported(self):
        class Owner:        # the library's owner: the song asked for, the tie-up given to write
            writes = 0

            def call(self, _job, *_args, write=False):
                Owner.writes += write
                return None if write else ("曲", "歌手", "")

        lookup = TieupWebLookup(library=Owner(), enabled=lambda: True, web=lambda: True, run=HERE)
        events = []
        lookup.queued.connect(lambda uid, title, web: events.append(("queued", uid, title, web)))
        lookup.started.connect(lambda uid: events.append(("started", uid)))
        lookup.done.connect(lambda uid, outcome: events.append(("done", uid, outcome)))
        with mock.patch.object(tieup_offline, "sure_of", return_value=None), \
                mock.patch.object(tieup_web, "sure_of", return_value=SimpleNamespace(as_tieup=lambda: None)):
            lookup.new_track("u1", "曲")
            deadline = time.monotonic() + 5
            while len(events) < 3 and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(0.01)
        self.assertEqual(events, [("queued", "u1", "曲", True), ("started", "u1"), ("done", "u1", "tagged")])
        self.assertEqual(Owner.writes, 1)        # written by the owner, not the lookup's thread

    def test_the_web_asked_only_where_the_table_has_none_and_it_is_allowed(self):
        """A new track: the shipped table's sure tie-up written without the web; the web asked only where the table
        has none and Settings allows it."""
        class Owner:
            def call(self, job, *_args, write=False):
                return [] if job is jobs.tag_by_album else (None if write else ("曲", "歌手", ""))

        sure = SimpleNamespace(as_tieup=lambda: None)
        for table, web_on, web_asked, outcome in ((sure, True, False, "tagged"), (None, True, True, "tagged"),
                                                  (None, False, False, "none")):
            lookup = TieupWebLookup(library=Owner(), enabled=lambda: True, web=lambda w=web_on: w, run=HERE)
            done = []
            lookup.done.connect(lambda uid, o: done.append(o))
            with mock.patch.object(tieup_offline, "sure_of", return_value=table), \
                    mock.patch.object(tieup_web, "sure_of", return_value=sure) as web:
                lookup.new_track("u1", "曲")
                deadline = time.monotonic() + 5
                while not done and time.monotonic() < deadline:
                    APP.processEvents()
                    time.sleep(0.01)
            self.assertEqual((done, web.called), ([outcome], web_asked))

    def test_a_lookup_asked_while_the_thread_ends_is_done(self):
        """A new track put while the idle thread asks its albums' works (its last step): looked up all the same."""
        album_asked, release = threading.Event(), threading.Event()
        album_calls = []

        class Owner:
            def call(self, job, *args, write=False):
                if job is jobs.tag_by_album:
                    album_calls.append(list(args[0]))
                    if len(album_calls) == 2:       # the idle thread's: the track put now, then it goes on
                        album_asked.set()
                        release.wait(5.0)
                    return []
                return None if write else ("曲", "歌手", "")

        lookup = TieupWebLookup(library=Owner(), enabled=lambda: True, run=HERE)
        done = []
        lookup.done.connect(lambda uid, outcome: done.append(uid))
        with mock.patch.object(tieup_web_lookup, "IDLE_SEC", 0.05), \
                mock.patch.object(tieup_offline, "sure_of", return_value=None):
            lookup.new_track("u1", "曲")                # nothing found: its album asked at once, then when idle
            self.assertTrue(album_asked.wait(5.0))
            lookup.new_track("u2", "曲 2")
            release.set()
            deadline = time.monotonic() + 5
            while "u2" not in done and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(0.01)
        self.assertIn("u2", done)

    def test_find_on_the_web_tells_its_then_once(self):
        """A Find on the Web request: a task of the tab, its candidates (or why it failed) told to what follows it,
        once, on the GUI thread."""
        class Owner:
            def call(self, _job, *_args, write=False):
                return ("曲", "歌手", "")

        lookup = TieupWebLookup(library=Owner(), run=HERE)
        events, told = [], []
        lookup.queued.connect(lambda uid, title, web: events.append(("queued", uid, title, web)))
        lookup.done.connect(lambda uid, outcome: events.append(("done", uid, outcome)))
        main = threading.current_thread()

        def then(found):
            told.append((found.uid, list(found.candidates), found.error, threading.current_thread() is main))

        def wait(n):
            deadline = time.monotonic() + 5
            while len(told) < n and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(0.01)

        with mock.patch.object(lookup_process, "candidates", return_value=["c"]):
            lookup.find("u1", then, title="曲")
            wait(1)
        with mock.patch.object(lookup_process, "candidates", side_effect=OSError("offline")):
            lookup.find("u2", then)
            wait(2)
        self.assertEqual(told, [("u1", ["c"], "", True), ("u2", [], "offline", True)])
        self.assertEqual(events, [("queued", "u1", "曲", True), ("done", "u1", "found"), ("queued", "u2", "", True),
                                  ("done", "u2", "failed")])

    def test_find_locally_asks_the_table_alone(self):
        """Find Locally: the table's candidates, the web's lookup never run; its task said not to be the web's."""
        class Owner:
            def call(self, _job, *_args, write=False):
                return ("曲", "歌手", "")

        lookup = TieupWebLookup(library=Owner(), run=HERE)
        events, told = [], []
        lookup.queued.connect(lambda uid, title, web: events.append((uid, web)))
        with mock.patch.object(tieup_offline, "candidates", return_value=["c"]) as table, \
                mock.patch.object(lookup_process, "candidates") as web:
            lookup.find("u1", told.append, title="曲", web=False)
            deadline = time.monotonic() + 5
            while not told and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(0.01)
        self.assertEqual([(f.uid, f.candidates) for f in told], [("u1", ["c"])])
        self.assertEqual((events, table.call_args.args, web.called), ([("u1", False)], ("曲", "歌手", ""), False))

    def test_find_locally_over_several_tracks(self):
        """Several tracks: the ones with tie-ups left, each other's sure one written with its versions', the rest
        given their album's work after; one task by percent; what came of it told once."""
        written, album = [], []

        class Owner:
            def call(self, job, *args, write=False):
                if job is jobs.songs_of:
                    uids = args[0]
                    return {u: (f"曲{u}", "", "") for u in uids if u not in ("tagged", "untitled")}, \
                        [u for u in uids if u == "tagged"]
                if job is jobs.add_tieups_by_track:
                    written.extend(args[0])
                    return [u for tracks, _t in args[0] for u in tracks]
                if job is jobs.tag_by_album:
                    album.append(list(args[0]))
                    return args[0][:1]
                raise AssertionError(job)

        def sure(song):
            return SimpleNamespace(as_tieup=lambda: song[0]) if song[0] in ("曲a", "曲b") else None

        pairs = (SimpleNamespace(a="a", b="a2"),)
        uids = ["a", "tagged", "b", "untitled", "c", "d"]
        lookup = TieupWebLookup(library=Owner(), run=HERE)
        told, progress, tagged = [], [], []
        lookup.batch_progress.connect(lambda batch, percent: progress.append(percent))
        lookup.tagged.connect(tagged.append)
        with mock.patch.object(tieup_web_lookup, "BATCH", 4), mock.patch.object(tieup_offline, "sure_of", sure):
            lookup.tag_locally(uids, told.append, pairs)
            deadline = time.monotonic() + 5
            while not told and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(0.01)
            APP.processEvents()
        self.assertEqual(written, [(["a", "a2"], "曲a"), (["b"], "曲b")])
        self.assertEqual(album, [["c", "d"]])
        self.assertEqual(progress, [66, 100])
        self.assertEqual(tagged, [["a", "a2", "b", "c"]])
        o = told[0]
        self.assertEqual((o.added, o.by_album, o.none, o.already, o.failed, o.error), (2, 1, 1, 2, 0, ""))


if __name__ == "__main__":
    unittest.main()
