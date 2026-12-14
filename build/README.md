# Building Mixlyzer

One command builds the package for the system it runs on (Windows, Linux or macOS):

```
uv run --group native python build/make.py
```

It builds FFmpeg (unless the repository root's is already this recipe's build), the native audio engine, the third-party notices, then the package with PyInstaller into `dist/Mixlyzer`. `--console` builds an exe with a console window, for testing. It prints the system it detected and the compilers it uses.

## What you need

Everywhere: [uv](https://github.com/astral-sh/uv), git, [Rust](https://rustup.rs) (rustup) and [nasm](https://www.nasm.us) (on PATH, or its folder named by `NASM`).

- **Windows (x64)**: Visual Studio 2022 or its Build Tools with "Desktop development with C++" (found by `build/msvc.py`; nothing to open by hand), [Git for Windows](https://gitforwindows.org) (its bash runs FFmpeg's configure) and a GNU make on PATH (`make`, `gmake` or `mingw32-make`, e.g. Strawberry Perl's) or named by `MAKE`. The Rust toolchain `stable-x86_64-pc-windows-msvc` is installed by the script if missing.
- **Linux**: gcc (the system's cc / c++), make, and the ALSA and JACK headers (`libasound2-dev libjack-jackd2-dev`, or `alsa-lib-devel pipewire-jack-audio-connection-kit-devel`).
- **macOS**: Xcode's command line tools (clang).

The native engine is developed and tested on Windows; on Linux and macOS it builds but is not yet tested there.

## Each step alone

| Command | Builds |
| --- | --- |
| `uv run python build/ffmpeg.py` | FFmpeg (the repository root's `ffmpeg.exe` / `ffmpeg`): FFmpeg's own code only, LGPL, at a fixed commit. Run `build/notices.py` after it. |
| `uv run --group native python build/audio_engine.py` | The native audio engine and VOLK into `audioengine/native/bin`. A running Mixlyzer's engine is moved aside; the next start takes the new one. |
| `uv run python build/notices.py` | `assets/notices/THIRD_PARTY_NOTICES.txt` (Help > About). Run again when a dependency changes. |
| `uv run python build/translations.py` | Updates the translation catalogs after the UI's texts change. |
| `uv run python build/fonts.py` | `assets/fonts` (the Noto Sans weights the UI draws). Only when the fonts change. |
| `uv run python build/cantonese.py` | `assets/readings/cantonese_*.tsv` (the search's Cantonese readings). Only when their data changes. |
| `uv run python -m PyInstaller build/mixlyzer.spec` | The package alone, from what is already built. |

Each script's docstring has the details.
