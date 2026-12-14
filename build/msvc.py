"""Visual Studio's C++ tools for the Windows builds (build/audio_engine.py, build/ffmpeg.py): the environment of its
x64 developer prompt, for the newest installation that has them (Visual Studio 2022 or its Build Tools with
"Desktop development with C++": MSVC and the Windows SDK), found by vswhere."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def environment() -> dict:
    """os.environ with vcvars64.bat's variables (PATH, INCLUDE, LIB ...) set; SystemExit when there is none."""
    installer = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio"
    vswhere = installer / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        sys.exit("Visual Studio not found: install Visual Studio 2022 or its Build Tools with "
                 "\"Desktop development with C++\"")
    found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True, check=True).stdout.strip()
    vcvars = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if found else None
    if vcvars is None or not vcvars.is_file():
        sys.exit("Visual Studio has no C++ tools: add \"Desktop development with C++\" in the Visual Studio Installer")
    out = subprocess.run(f'"{vcvars}" >nul && set', shell=True, capture_output=True, text=True, check=True).stdout
    env = dict(os.environ)
    for line in out.splitlines():
        name, sep, value = line.partition("=")
        if sep and name:
            env[name] = value
    return env
