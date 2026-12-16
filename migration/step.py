"""What a version's upgrade (migration/versions/vX_Y_Z/upgrade.py) is given and reports. Fixed: every version's
package imports it, so a change here is a change to every step (add, never change a field)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

# fraction of the step done (0 - 1), what it is doing (a count, a file's name: not translated, the chain words it)
Report = Callable[[float, str], None]


@dataclass(frozen=True)
class StepReport:
    """What a step brought over and what it could not (each track counted once)."""
    tracks: int = 0                # the library's tracks
    converted: int = 0             # their stored analyses in the target's form
    not_converted: int = 0         # left without one (none, or it did not read: kept in the backup), analyzed again
    notes: tuple[str, ...] = ()    # each of those, for the console (the track by its uid, never its name)


@dataclass
class StepContext:
    """What a step is given: the library's folder, where it keeps what it replaces, and its progress."""
    folder: str
    backup: str                  # migration_backups/<the version it reads>
    report: Report

    def set_aside(self, name: str) -> Optional[str]:
        """The library's file ``name`` (relative to its folder) moved into the backup, replacing one an earlier run
        put there; where it is kept now (also when an earlier run moved it and the library has none), None when it is
        in neither."""
        source, kept = os.path.join(self.folder, name), os.path.join(self.backup, name)
        if os.path.exists(source):
            os.makedirs(os.path.dirname(kept), exist_ok=True)
            os.replace(source, kept)
        return kept if os.path.exists(kept) else None
