"""The chain: a library of an earlier version brought to this app's, one version at a time.

From v0.2.0 on, every tagged release's library is migrated, one way, to every later release's. The versions are
VERSIONS, in order, each a package of migration/versions/ (its form, and the upgrade from the version before it);
a library of version V runs every upgrade after V's, one after another, never one that skips a version. A library of
a later version, or of a version not in VERSIONS (a development version between two releases), has no chain and is
not opened (no version is added for development: library.db's schema only grows within one, and a stored analysis
carries its own form, core.analysis_library.stored.SCHEMA).

    plan(version)              the versions' packages to run from ``version``, None when there is no chain
    migrate(folder, report)    the chain run on the library in ``folder``, then migration.finish: a MigrationSummary

Run in a process of its own only (migration.process), which holds the library alone while it runs: the app's owner
(core.library.service) opens it once the process has ended.

Each upgrade:
- reads only the version before's form and writes its own;
- can run again after it was cut short (a crash, a power cut): it does what is left and skips what is done;
- keeps what it replaces in the library's ``migration_backups/<the version it reads>/`` (the runner keeps library.db
  and VERSION there first), never deleting the user's data;
- reports its progress and what it could not bring over (StepReport), never failing the whole library for one track.
VERSION is written after each upgrade but the last; the last's once migration.finish is done too, so a run cut short
anywhere goes on at the next start from where it stopped.
"""
from __future__ import annotations

import importlib
import os
import shutil
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

from core.library.version import CURRENT_LIBRARY_VERSION, DB_FILENAME, LibraryVersionError, read_library_version, \
    write_library_version
from migration.step import Report, StepContext, StepReport
from system.i18n import tr

# every library version, in order (migration/versions/<name>); the last is this app's
VERSIONS = ("v0_1_0", "v0_7_0", "v1_0_0")
BACKUP_FOLDER = "migration_backups"
UNVERSIONED = "v0_1_0"      # v0.1.0 wrote no VERSION: a library.db without one is its


def _package(name: str):
    return importlib.import_module(f"migration.versions.{name}")


def version_of(name: str) -> str:
    return _package(name).VERSION


def library_version(folder: str) -> Optional[str]:
    """The library's version: its VERSION's, else v0.1.0's when it holds a library.db (written without one); None
    when it holds no library."""
    found = read_library_version(folder)
    if found is not None:
        return found
    return version_of(UNVERSIONED) if os.path.exists(os.path.join(folder, DB_FILENAME)) else None


def plan(version: Optional[str]) -> Optional[tuple[str, ...]]:
    """The versions whose upgrades bring a library of ``version`` to this app's, in order (none: it is this app's);
    None when there is no chain from it."""
    names = [version_of(name) for name in VERSIONS]
    if version not in names:
        return None
    return VERSIONS[names.index(version) + 1:]


@dataclass(frozen=True)
class Reading:
    """The search settings the readings are made in (searchconfig: db_languages, han_run()); None: all."""
    languages: Optional[tuple[str, ...]] = None
    han_run: Optional[int] = None


@dataclass(frozen=True)
class MigrationSummary:
    source: str                              # the version the library was
    target: str                              # the version it is now
    backup: str                              # where the replaced files are kept
    steps: tuple[tuple[str, str, StepReport], ...] = field(default_factory=tuple)
    finish: object = None                    # migration.finish.FinishReport


def _keep(folder: str, backup: str) -> None:
    """library.db and VERSION as they were before the upgrade, copied into its backup once (a run cut short keeps
    the first copies). SQLite's backup copies its write-ahead log's pages too."""
    os.makedirs(backup, exist_ok=True)
    source, kept = os.path.join(folder, DB_FILENAME), os.path.join(backup, DB_FILENAME)
    if os.path.exists(source) and not os.path.exists(kept):
        partial = kept + ".partial"
        src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        try:
            dst = sqlite3.connect(partial)
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
        os.replace(partial, kept)
    version = os.path.join(folder, "VERSION")
    if os.path.exists(version) and not os.path.exists(os.path.join(backup, "VERSION")):
        shutil.copy2(version, os.path.join(backup, "VERSION"))


def migrate(folder: str, report: Report, reading=None) -> MigrationSummary:
    """The library in ``folder`` brought to this app's version: the upgrades, then migration.finish (``reading``: its
    readings' settings, Reading; None: all languages).
    LibraryVersionError when no chain leads from its version; an upgrade's error is raised as it is (what was done is
    kept, and VERSION says the last version reached)."""
    from migration import finish
    found = library_version(folder)
    names = plan(found)
    if not names:
        raise LibraryVersionError(folder, found or "none")
    parts = len(names) + 1          # the upgrades, then the finish
    done, at = [], found
    for i, name in enumerate(names):
        target = version_of(name)
        title = tr("Library version {source} to {target}").format(source=at, target=target)

        def step_report(fraction: float, text: str, i=i, title=title) -> None:
            report((i + min(max(fraction, 0.0), 1.0)) / parts, f"{title}: {text}" if text else title)

        backup = os.path.join(folder, BACKUP_FOLDER, at)
        _keep(folder, backup)
        print(f"[Migration] {at} -> {target}")
        result = importlib.import_module(f"migration.versions.{name}.upgrade").run(
            StepContext(folder, backup, step_report))
        print(f"[Migration] {at} -> {target}: {result.converted} / {result.tracks} stored analyses in its form, "
              f"{result.not_converted} not")
        for note in result.notes:
            print(f"[Migration]   {note}")
        done.append((at, target, result))
        at = target
        if at != CURRENT_LIBRARY_VERSION:
            write_library_version(folder, at)
    finished = finish.run(folder, lambda fraction, text: report(
        (parts - 1 + min(max(fraction, 0.0), 1.0)) / parts, text), reading or Reading())
    write_library_version(folder, CURRENT_LIBRARY_VERSION)
    report(1.0, "")
    return MigrationSummary(found, CURRENT_LIBRARY_VERSION, os.path.join(folder, BACKUP_FOLDER), tuple(done),
                            finished)
