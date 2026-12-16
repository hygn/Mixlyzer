"""The library folder checked before the app opens it (migration.status), at the start and when the settings name
another: a new folder made a library of this version, this version's opened, an earlier release's migrated first (in
a process of its own: migration.process, at the start only: a library chosen while the app runs is migrated by a
restart), any other refused. The texts of every case are here."""
from __future__ import annotations

import os
from typing import Optional

from PySide6 import QtWidgets

from app.startup import StartupSplash, StartupTask, run_startup
from core.library.version import prepare_new_library
from migration import process
from migration.chain import BACKUP_FOLDER, MigrationSummary, Reading
from migration.status import LibraryStatus, State, inspect
from system.i18n import tr, tr_n


def _refusal(status: LibraryStatus) -> str:
    if status.state is State.NEWER:
        return tr("This library was made by a later Mixlyzer (library version {found}); this Mixlyzer reads version "
                  "{required} and the earlier releases' libraries. Open it with that Mixlyzer or a later one.\n\n"
                  "Library: {path}").format(found=status.version, required=status.required, path=status.path)
    return tr("This library's version ({found}) is not one this Mixlyzer can migrate from: only the released "
              "versions' libraries are migrated.\n\nLibrary: {path}").format(found=status.version, path=status.path)


def _backup(status: LibraryStatus) -> str:
    return os.path.join(os.path.abspath(status.path), BACKUP_FOLDER)


def _migrate_question(status: LibraryStatus, now: bool) -> str:
    text = tr("This library was made by an earlier Mixlyzer (library version {found}). This Mixlyzer uses version "
              "{required}: the library is migrated before it opens. Each track's audio file is read once, which "
              "takes a while for a large library.\n\nLibrary: {path}\n\nThe files the migration replaces are kept "
              "in {backup}.").format(found=status.version, required=status.required, path=status.path,
                                     backup=_backup(status))
    if now:
        return text + "\n\n" + tr("Migrate it now?")
    return text + "\n\n" + tr("Mixlyzer restarts to migrate it. Restart now?")


def _migrated(summary: MigrationSummary) -> str:
    tracks = summary.finish.tracks
    lines = [tr_n("The library was migrated from version {source} to {target}: {n} track.",
                  "The library was migrated from version {source} to {target}: {n} tracks.", tracks).format(
        source=summary.source, target=summary.target, n=f"{tracks:,}")]
    without = summary.finish.without_overview
    failed = summary.steps[-1][2].not_converted     # the last version's: a track left without stays so
    if without:
        lines.append(tr_n("{n} track has no overview waveform: its audio file was not found. Reanalyze it once the "
                          "file is found.",
                          "{n} tracks have no overview waveform: their audio files were not found. Reanalyze them "
                          "once the files are found.", without).format(n=f"{without:,}"))
    if failed:
        lines.append(tr_n("{n} track's analysis could not be migrated: it is analyzed again when it is loaded.",
                          "{n} tracks' analyses could not be migrated: they are analyzed again when they are loaded.",
                          failed).format(n=f"{failed:,}"))
    lines.append(tr("The files the migration replaced are kept in {backup}. Once the library works as it should, "
                    "that folder can be deleted.").format(backup=summary.backup))
    return "\n\n".join(lines)


def _reading(cfg) -> Reading:
    search = cfg.searchconfig
    return Reading(tuple(search.db_languages), int(search.han_run()))


def check_at_start(cfg, splash: StartupSplash) -> Optional[int]:
    """The start's check, before the library is opened: None to go on, else the exit code to end with (the user
    declined the migration: 0; refused or failed: 1)."""
    lib_path = cfg.libconfig.libpath
    status = inspect(lib_path)
    if status.state is State.NEW:
        prepare_new_library(lib_path)
        return None
    if status.state is State.CURRENT:
        return None
    splash.hide()
    if status.state is not State.MIGRATE:
        QtWidgets.QMessageBox.critical(None, tr("Incompatible Library Version"), _refusal(status))
        return 1
    answer = QtWidgets.QMessageBox.question(None, tr("Migrate the Library"), _migrate_question(status, True))
    if answer != QtWidgets.QMessageBox.Yes:
        return 0
    splash.show()
    try:
        summary = run_startup(splash, [StartupTask(tr("Migrating the library"), 1.0,
                                                   lambda progress: process.run(lib_path, progress, _reading(cfg)))])[0]
    except process.MigrationFailed as exc:
        print(f"[Migration] failed: {exc}\n{exc.details}")
        splash.hide()
        QtWidgets.QMessageBox.critical(None, tr("Migrate the Library"), tr(
            "The library could not be migrated: {error}\n\nWhat was migrated is kept, and the files replaced are in "
            "{backup}. Mixlyzer goes on from there at the next start.").format(error=exc, backup=_backup(status)))
        return 1
    splash.hide()
    QtWidgets.QMessageBox.information(None, tr("Migrate the Library"), _migrated(summary))
    splash.show()
    return None


def check_new_path(lib_path: str, parent: QtWidgets.QWidget) -> tuple[bool, bool]:
    """The settings' library folder ``lib_path`` checked before the app takes it: (taken, restart). A new folder made
    a library, this version's taken; an earlier release's taken with a restart (the start migrates it) if the user
    agrees, else not taken; any other refused (not taken)."""
    status = inspect(lib_path)
    if status.state is State.NEW:
        prepare_new_library(lib_path)
        return True, False
    if status.state is State.CURRENT:
        return True, False
    if status.state is not State.MIGRATE:
        QtWidgets.QMessageBox.warning(parent, tr("Incompatible Library Version"), _refusal(status))
        return False, False
    answer = QtWidgets.QMessageBox.question(parent, tr("Migrate the Library"), _migrate_question(status, False))
    return (True, True) if answer == QtWidgets.QMessageBox.Yes else (False, False)
