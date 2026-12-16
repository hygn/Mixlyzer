"""What a library folder is to this app, before the app opens it: the start (app/library_check.py) and the settings'
library folder (AppWindow) ask, and act on the answer.

    NEW          no library yet: made one of this version (core.library.version.prepare_new_library)
    CURRENT      this app's version: opened
    MIGRATE      an earlier release's, a chain of steps leads to this one: migrated first (migration.process)
    NEWER        a later version's: not opened (this app cannot read what a later one wrote)
    UNSUPPORTED  a version no chain leads from (a development version between two releases, not a version)
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.library.version import CURRENT_LIBRARY_VERSION, is_new_folder
from migration.chain import library_version, plan

class State(enum.Enum):
    NEW = enum.auto()
    CURRENT = enum.auto()
    MIGRATE = enum.auto()
    NEWER = enum.auto()
    UNSUPPORTED = enum.auto()


@dataclass(frozen=True)
class LibraryStatus:
    path: Path
    state: State
    version: Optional[str]        # the library's (None: no library yet)
    steps: int = 0                # the steps a migration runs

    @property
    def required(self) -> str:
        return CURRENT_LIBRARY_VERSION


def parse_version(text: str) -> Optional[tuple[int, ...]]:
    """``"1.0.0"`` as (1, 0, 0), ordered as the versions are; None when it is no version."""
    parts = str(text).strip().split(".")
    if not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def inspect(folder: str | Path) -> LibraryStatus:
    path = Path(folder)
    if is_new_folder(path):
        return LibraryStatus(path, State.NEW, None)
    version = library_version(path)
    if version == CURRENT_LIBRARY_VERSION:
        return LibraryStatus(path, State.CURRENT, version)
    steps = plan(version)
    if steps:
        return LibraryStatus(path, State.MIGRATE, version, len(steps))
    ours, theirs = parse_version(CURRENT_LIBRARY_VERSION), parse_version(version)
    if theirs is not None and ours is not None and theirs > ours:
        return LibraryStatus(path, State.NEWER, version)
    return LibraryStatus(path, State.UNSUPPORTED, version)
