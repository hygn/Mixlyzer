"""Builds Mixlyzer's package for this system, every step in order:

    uv run --group native python build/make.py [--console]

1. FFmpeg (build/ffmpeg.py), unless the repository root's is already this recipe's build;
2. the native audio engine and its VOLK (build/audio_engine.py: VOLK when its tag or compiler changed, the engine as
   cargo finds it changed);
3. the third-party notices (build/notices.py), which name the FFmpeg and the crates built;
4. the package (build/mixlyzer.spec, PyInstaller) in dist/Mixlyzer; on macOS also the app bundle
   dist/Mixlyzer.app, the one handed out (its data in ~/Library/Application Support/Mixlyzer).

Each system with its own compilers: Windows MSVC (Visual Studio 2022 or its Build Tools with "Desktop development
with C++"; build/msvc.py), macOS clang (Xcode's command line tools), Linux the system's cc (gcc); what else each step
needs is in its script's docstring. --console builds a program with a console (its output and errors readable, for
testing: MIXLYZER_CONSOLE=1)."""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_engine  # noqa: E402
import ffmpeg  # noqa: E402
import notices  # noqa: E402
from system import os_support  # noqa: E402

# each system's compilers (the steps' scripts pick them by os_support's flags)
COMPILERS = {os_support.WINDOWS: "MSVC (Visual Studio's C++ tools), Rust stable-x86_64-pc-windows-msvc",
             os_support.MACOS: "clang (Xcode's command line tools), Rust stable",
             os_support.LINUX: "the system's cc / c++ (gcc), Rust stable"}
SPEC = ROOT / "build" / "mixlyzer.spec"
DIST = ROOT / "dist"
WORK = ROOT / "build" / "_pyinstaller"


def step(name: str, action) -> None:
    print(f"\n=== {name}", flush=True)
    start = time.monotonic()
    action()
    print(f"=== {name}: done in {time.monotonic() - start:.0f} s", flush=True)


def build_ffmpeg() -> None:
    if ffmpeg.current():
        print(f"{ffmpeg.EXE} is this recipe's build: kept")
        return
    ffmpeg.main()


def package(console: bool) -> None:
    env = dict(os.environ)
    if console:
        env["MIXLYZER_CONSOLE"] = "1"
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(DIST),
                    "--workpath", str(WORK), str(SPEC)], env=env, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Builds Mixlyzer's package for this system.")
    parser.add_argument("--console", action="store_true", help="a program with a console (for testing)")
    args = parser.parse_args()
    if not os_support.IS_SUPPORTED:
        sys.exit(f"no build for this system ({platform.system()}): Windows, Linux and macOS are built")
    print(f"system: {os_support.os_name()} ({platform.machine()})\ncompilers: {COMPILERS[os_support.OS]}")
    step("FFmpeg", build_ffmpeg)
    step("Native audio engine", audio_engine.main)
    step("Third-party notices", notices.main)
    step("Package", lambda: package(args.console))
    print(f"\nbuilt {DIST / 'Mixlyzer'}")


if __name__ == "__main__":
    main()
