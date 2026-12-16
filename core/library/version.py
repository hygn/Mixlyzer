"""The library's version: the ``VERSION`` file in its folder, the form its files are in (library.db, the stored
analyses, the indexes). A folder holding neither a VERSION nor a library.db is no library yet, and is made one with
both (``claim_new_folder`` / ``prepare_new_library``: a library is never without its version). The app opens a library
of its own version only (core.library.service, ``check_current``); what an earlier release's library is and how it is
brought to this one is migration/'s alone."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from system.atomic_io import atomic_write_text


CURRENT_LIBRARY_VERSION = "0.7.0"
VERSION_FILENAME = "VERSION"
DB_FILENAME = "library.db"


def version_file_path(lib_path: str | Path) -> Path:
    return Path(lib_path) / VERSION_FILENAME


def is_new_folder(lib_path: str | Path) -> bool:
    """No library yet: neither a VERSION nor a library.db (an empty or missing folder, or one of other files)."""
    return not version_file_path(lib_path).exists() and not (Path(lib_path) / DB_FILENAME).exists()


def read_library_version(lib_path: str | Path) -> Optional[str]:
    """The VERSION file's version; None when there is none (or it does not read)."""
    try:
        return version_file_path(lib_path).read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeDecodeError):
        return None


def write_library_version(lib_path: str | Path, version: str) -> None:
    version_path = version_file_path(lib_path)
    atomic_write_text(version_path, str(version).strip() + "\n")


def claim_new_folder(lib_path: str | Path) -> bool:
    """A folder with no library yet given this version's VERSION (made when missing), before anything writes a
    library.db there: a library.db without it would be read as v0.1.0's. Whether it was one."""
    if not is_new_folder(lib_path):
        return False
    os.makedirs(lib_path, exist_ok=True)
    write_library_version(lib_path, CURRENT_LIBRARY_VERSION)
    return True


def prepare_new_library(lib_path: str | Path) -> bool:
    """A folder with no library yet made an empty library of this version: its VERSION, then its library.db with
    every table (the library's owner opens it as any other). Whether it was one; a library already there is left as
    it is."""
    if not claim_new_folder(lib_path):
        return False
    from core.library.db import LibraryDB
    db = LibraryDB(os.path.join(str(lib_path), DB_FILENAME))
    db.connect()
    db.close()
    return True


class LibraryVersionError(RuntimeError):
    """A library of another version than this app's, not opened (an earlier release's is migrated first: migration/;
    a later one's is not opened by this app)."""

    def __init__(self, lib_path: str | Path, found: str) -> None:
        super().__init__(f"the library at {lib_path} is version {found}, this Mixlyzer's {CURRENT_LIBRARY_VERSION}")
        self.lib_path, self.found = str(lib_path), found


def check_current(lib_path: str | Path) -> None:
    """Before the library is opened: a folder with none made one of this version (claim_new_folder), a library of
    another version refused (LibraryVersionError)."""
    claim_new_folder(lib_path)
    found = read_library_version(lib_path)
    if found != CURRENT_LIBRARY_VERSION:
        raise LibraryVersionError(lib_path, found or "unknown")
