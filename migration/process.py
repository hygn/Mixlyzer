"""The migration's protocol: it always runs in a process of its own, never in the app's.

    run(folder, report, reading)   the library in ``folder`` migrated (migration.chain.migrate) in a spawned process; the
                          caller waits (the start: its splash), told the progress; the MigrationSummary, or
                          MigrationFailed

The process holds the library alone while it runs: the app opens the library (core.library.service) only after it
has ended. It imports the steps (the analysis's modules among them) where the app's process imports none; a crash
there ends it, not the app, and the library is left as the last step done left it (each step goes on from where it
was cut, migration.chain). Messages, process -> app (one queue):

    ("progress", fraction, text)      the run's fraction done, what it is doing ("" keeps the last)
    ("done", MigrationSummary)
    ("failed", message, traceback)
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time
import traceback
from queue import Empty
from typing import Callable

from migration.chain import MigrationSummary
from system.i18n import tr

POLL_SEC = 0.05            # the caller told (its splash repainted) at least this often while it waits
ENDED_GRACE_SEC = 2.0      # a process that ended: its last messages read this long
JOIN_SEC = 30.0


class MigrationFailed(RuntimeError):
    def __init__(self, message: str, details: str = "") -> None:
        super().__init__(message)
        self.details = details


def _main(folder: str, reading, queue) -> None:
    """The process: the chain run, each report and the end sent to the app."""
    from system.process_worker import install_parent_watchdog
    from migration.chain import migrate
    install_parent_watchdog()      # the app gone: ended (the step goes on at the next start)
    try:
        summary = migrate(folder, lambda fraction, text: queue.put(("progress", float(fraction), str(text))),
                          reading)
        queue.put(("done", summary))
    except BaseException as exc:
        queue.put(("failed", f"{type(exc).__name__}: {exc}", traceback.format_exc()))


def run(folder: str, report: Callable[[float, str], None], reading=None) -> MigrationSummary:
    """The library in ``folder`` migrated in a process of its own; blocks until it has ended, calling ``report``
    (fraction, text) with its progress, and at least every POLL_SEC meanwhile (with "": the text kept). ``reading``:
    the readings' settings (migration.chain.Reading; None: all languages)."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_main, args=(str(folder), reading, queue), name="mixlyzer-migration")
    # Process.start() returns once the child has read its arguments (seconds on Windows): on a thread of its own
    started: list[BaseException] = []

    def start() -> None:
        try:
            process.start()
        except BaseException as exc:
            started.append(exc)

    starter = threading.Thread(target=start, name="mixlyzer-migration-start", daemon=True)
    starter.start()
    fraction, ended_at = 0.0, None
    try:
        while True:
            try:
                message = queue.get(timeout=POLL_SEC)
            except Empty:
                if started:
                    raise MigrationFailed(tr("The migration could not be started: {error}").format(
                        error=started[0]))
                if not starter.is_alive() and not process.is_alive():
                    ended_at = ended_at or time.monotonic()
                    if time.monotonic() - ended_at > ENDED_GRACE_SEC:
                        raise MigrationFailed(tr("The migration ended without finishing (exit code {code}).").format(
                            code=process.exitcode))
                report(fraction, "")
                continue
            kind = message[0]
            if kind == "progress":
                fraction = message[1]
                report(fraction, message[2])
            elif kind == "done":
                return message[1]
            elif kind == "failed":
                raise MigrationFailed(message[1], message[2])
    finally:
        starter.join(JOIN_SEC)
        if process.pid is not None:
            process.join(JOIN_SEC)
            if process.is_alive():
                process.terminate()
        queue.close()
