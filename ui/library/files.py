"""The audio files of what is dropped on the library or listed from a folder: a folder walked into, the files a file
manager hides left out."""
from __future__ import annotations

import os

from analyzer.audio.decoder import AUDIO_EXTENSIONS


def hidden(name: str) -> bool:
    """A file or folder name a file manager hides: a dot first (macOS's ``._name`` beside each file on FAT / exFAT
    and network volumes, its .DS_Store, .Trashes and .Spotlight-V100; Unix's dot files)."""
    return name.startswith(".")


def is_audio_name(name: str) -> bool:
    """A name the library takes as an audio file: one of its extensions, not hidden."""
    return not hidden(name) and os.path.splitext(name)[1].lower() in AUDIO_EXTENSIONS


def has_folder(paths) -> bool:
    """Whether one of ``paths`` is a folder (walking it is file IO: off the GUI thread)."""
    return any(os.path.isdir(path) for path in paths)


def audio_files(paths) -> list[str]:
    """The audio files of ``paths``, in their order: a file as it is, a folder's files and then its folders', each in
    name order; hidden names left out, a link never followed into a folder, a folder that cannot be read skipped."""
    found: list[str] = []
    for path in paths:
        path = str(path)
        if os.path.isdir(path):
            for folder, dirs, names in os.walk(path, followlinks=False):
                dirs[:] = sorted((d for d in dirs if not hidden(d)), key=str.casefold)
                found.extend(os.path.join(folder, name) for name in sorted(names, key=str.casefold)
                             if is_audio_name(name) and os.path.isfile(os.path.join(folder, name)))
        elif os.path.isfile(path) and is_audio_name(os.path.basename(path)):
            found.append(path)
    return found
