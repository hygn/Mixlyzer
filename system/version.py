"""Mixlyzer's version, as pyproject.toml names it (tests/unit/system_tests/test_version.py: the two agree), and the
commit a package was built from (``build_commit``: BUILD_INFO, which build/mixlyzer.spec writes into the package;
a run from the source has none)."""
from __future__ import annotations

import json
import re
import sys
from functools import cache
from pathlib import Path

APP_VERSION = "0.2.0"

BUILD_INFO = "build_info.json"      # {"commit": the 40 hex digits, "modified": tracked files changed from it}
_COMMIT = re.compile(r"[0-9a-f]{40}")


def read_build_info(path: Path) -> str | None:
    """The commit a BUILD_INFO file names, its first 12 digits, " modified" after them when the build's tracked
    files differed from it; None when the file is missing or not one."""
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    commit = info.get("commit") if isinstance(info, dict) else None
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        return None
    return commit[:12] + (" modified" if info.get("modified") is True else "")


@cache
def build_commit() -> str | None:
    """The commit this package was built from (``read_build_info``); None from the source or when unknown."""
    if not getattr(sys, "frozen", False):
        return None
    from system.resource_paths import resource_path
    return read_build_info(resource_path(BUILD_INFO))


def version_text() -> str:
    """The version with where it runs from: "0.2.0 (package, commit 0123456789ab)", "0.2.0 (source)"."""
    if not getattr(sys, "frozen", False):
        return f"{APP_VERSION} (source)"
    return f"{APP_VERSION} (package, commit {build_commit() or 'unknown'})"
