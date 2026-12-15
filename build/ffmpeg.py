"""Builds the FFmpeg the package carries (the repository root's ffmpeg.exe / ffmpeg, which analyzer/audio/decoder.py
runs): FFmpeg's own code alone, under the GNU LGPL v2.1 or later, with nothing of another project linked into it
(--disable-autodetect, no external library: build/notices.py refuses a build that has one), and only what the app
asks of it (decoder.py): the audio formats the library takes (MP3, AAC / ALAC in MP4, FLAC, WAV / W64, AIFF,
Ogg Vorbis / Opus, WMA) decoded to 32-bit float PCM at another rate or channel count, their tags as ffmetadata, a
cover copied out as it is, the audio's packets copied out as they are (its hash, which tags do not change), and the
start's warm-up (a short silence from lavfi to null).

    uv run python build/ffmpeg.py

FFmpeg's source is the commit FFMPEG_COMMIT (a release of the branch the app's decoder offsets were measured on:
each format's decoded audio the same, byte for byte, as the build they were measured with), downloaded from GitHub
into build/_ffmpeg (git-ignored) and built only when the archive is the one named here (FFMPEG_SHA256). Also needed:
- nasm (https://www.nasm.us: the x86 SIMD code, as the builds the decoder was checked with have it), its folder on
  PATH or named by NASM;
- Windows (x64): Visual Studio's C++ tools (as build/audio_engine.py: build/msvc.py), FFmpeg's MSVC toolchain with
  the C runtime linked in (-MT: nothing to install beside the program); Git for Windows' bash and tools (configure is
  a shell script); GNU make, on PATH (make, gmake or mingw32-make) or named by MAKE;
- Linux / macOS: a C compiler and make.
The result is written over the repository root's FFmpeg; then run build/notices.py (its notice names this build)."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from system import os_support  # noqa: E402
import msvc  # noqa: E402  (build/msvc.py)

FFMPEG_COMMIT = "bfc1195a2bc9b3d88cd4d1fddfb23193a6ef08ee"
# its version as git describe gives it (release/7.1's tag), written into the source's VERSION: an archive has no
# history, and FFmpeg's version.sh would read the repository around it (this one) instead
FFMPEG_VERSION = "n7.1.6"
SOURCE_URL = f"https://github.com/FFmpeg/FFmpeg/archive/{FFMPEG_COMMIT}.tar.gz"
# the archive's SHA-256: one that is not this is not built (a new FFMPEG_COMMIT has its own: sha256sum of the
# archive, after the decoded audio of each format was compared with the build before)
FFMPEG_SHA256 = "f8202df32ea5d4aa072231ca84c68cb89a6e8f001c516b5e30578cf539b32f94"
WORK = ROOT / "build" / "_ffmpeg"
EXE = "ffmpeg.exe" if os_support.IS_WINDOWS else "ffmpeg"
EXTRA_VERSION = "mixlyzer"      # build/notices.py knows this build (its recipe: this file) by it

DEMUXERS = ("aac", "aiff", "asf", "flac", "mov", "mp3", "ogg", "w64", "wav")
# each format's decoder as a full build picks it (MP1 / MP2's fixed-point first, MP3's float), so the PCM is the same
DECODERS = ("aac", "alac", "flac", "mp1", "mp1float", "mp2", "mp2float", "mp3float", "opus", "vorbis",
            "wmav1", "wmav2", "wmapro", "wmalossless",
            "pcm_s8", "pcm_u8", "pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be", "pcm_s32le", "pcm_s32be",
            "pcm_f32le", "pcm_f32be", "pcm_f64le", "pcm_f64be", "pcm_alaw", "pcm_mulaw",
            "adpcm_ima_wav", "adpcm_ms")
PARSERS = ("aac", "flac", "mpegaudio", "opus", "vorbis", "mjpeg", "png")
ENCODERS = ("pcm_f32le", "pcm_s16le")          # the PCM read; null's default (the warm-up)
# pcm_f32le: the format f32le; data: packets as they are (a raw muxer of PCM takes its own codec only)
MUXERS = ("pcm_f32le", "ffmetadata", "image2pipe", "data", "null")
FILTERS = ("aresample", "aformat", "anull", "atrim", "anullsrc")
PROTOCOLS = ("file", "pipe")
INDEVS = ("lavfi",)


def run(cmd: list, env: dict | None = None, cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, check=True)


def configure_options() -> list[str]:
    def each(kind: str, names) -> list[str]:
        return [f"--enable-{kind}={n}" for n in names]
    return ["--disable-everything", "--disable-autodetect", "--disable-network", "--disable-doc",
            "--disable-debug", "--disable-ffplay", "--disable-ffprobe", "--disable-swscale",
            f"--extra-version={EXTRA_VERSION}",
            *each("demuxer", DEMUXERS), *each("decoder", DECODERS), *each("parser", PARSERS),
            *each("encoder", ENCODERS), *each("muxer", MUXERS), *each("filter", FILTERS),
            *each("protocol", PROTOCOLS), *each("indev", INDEVS),
            # Windows: MSVC, its C runtime linked in
            *(["--toolchain=msvc", "--target-os=win64", "--arch=x86_64", "--extra-cflags=-MT"]
              if os_support.IS_WINDOWS else [])]


def current() -> bool:
    """The repository root's FFmpeg is this recipe's build: its version and configuration as main would make them."""
    path = ROOT / EXE
    if not path.is_file():
        return False
    try:
        text = subprocess.run([str(path), "-hide_banner", "-version"], capture_output=True, text=True,
                              timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    lines = text.splitlines()
    configuration = next((l.split()[1:] for l in lines if l.startswith("configuration:")), None)
    return (bool(lines) and f"version {FFMPEG_VERSION}-{EXTRA_VERSION} " in lines[0]
            and configuration == configure_options())


def tool_folder(variable: str, exe: str, hint: str) -> Path:
    named = os.environ.get(variable)
    for folder in ((Path(named), Path(named) / "bin") if named else ()):
        if (folder / exe).is_file():
            return folder
    found = shutil.which(exe)
    if found:
        return Path(found).parent
    sys.exit(f"{exe} not found: put its folder on PATH or set {variable} ({hint})")


def gnu_make() -> str:
    named = os.environ.get("MAKE")
    if named and Path(named).is_file():
        return named
    for name in ("make", "gmake", "mingw32-make"):
        found = shutil.which(name)
        if found:
            return found
    sys.exit("GNU make not found: put it on PATH (make, gmake or mingw32-make) or name it by MAKE")


def git_bash() -> Path:
    """Git for Windows' bash (not System32's, WSL's)."""
    git = shutil.which("git")
    if git:
        for up in (Path(git).parent.parent, Path(git).parent.parent.parent):
            if (up / "bin" / "bash.exe").is_file():
                return up / "bin" / "bash.exe"
    sys.exit("Git for Windows' bash not found (configure is a shell script)")


def source() -> Path:
    """FFmpeg's source at FFMPEG_COMMIT, unpacked anew for each build (built inside it: a Windows make reads no MSYS
    path, which a build beside it would give it) from its archive, downloaded once and checked each time
    (FFMPEG_SHA256)."""
    src = WORK / f"FFmpeg-{FFMPEG_COMMIT}"
    archive = WORK / f"{FFMPEG_COMMIT}.tar.gz"
    if not archive.is_file():
        WORK.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SOURCE_URL}", flush=True)
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as resp, open(archive.with_suffix(".part"), "wb") as out:
            shutil.copyfileobj(resp, out)
        archive.with_suffix(".part").replace(archive)
    with open(archive, "rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != FFMPEG_SHA256:
        sys.exit(f"{archive} is not FFmpeg's source at {FFMPEG_COMMIT}: its SHA-256 is {found}, not {FFMPEG_SHA256} "
                 "(delete it to download it again; nothing was built)")
    shutil.rmtree(src, ignore_errors=True)
    with tarfile.open(archive) as tar:
        tar.extractall(WORK, filter="data")
    (src / "VERSION").write_text(FFMPEG_VERSION + "\n", encoding="ascii")
    return src


def english_compiler_name(config_h: Path) -> None:
    """The compiler FFmpeg names (its "built with", which build/notices.py quotes) in English: configure takes cl's
    banner, which is in the language of the Visual Studio installed."""
    text = config_h.read_text(encoding="utf-8", errors="replace")
    line = next(l for l in text.splitlines() if l.startswith("#define CC_IDENT "))
    version = re.search(r"\d+\.\d+\.\d+", line)
    if version is None:
        sys.exit(f"no compiler version in {line!r}")
    named = f'#define CC_IDENT "Microsoft (R) C/C++ Optimizing Compiler Version {version.group()} for x64"'
    config_h.write_text(text.replace(line, named), encoding="utf-8", newline="\n")


def main() -> None:
    src = source()
    nasm = tool_folder("NASM", "nasm.exe" if os_support.IS_WINDOWS else "nasm", "https://www.nasm.us")
    options = configure_options()
    jobs = str(max(1, (os.cpu_count() or 2) - 2))
    configure = "./configure"
    if os_support.IS_WINDOWS:
        env = msvc.environment()
        bash = git_bash()
        make = Path(gnu_make())
        # MSVC's folders first (its link.exe, not Git's coreutils link), then nasm, make and Git's tools
        env["PATH"] = os.pathsep.join((env["PATH"], str(nasm), str(make.parent),
                                       str(bash.parent.parent / "usr" / "bin")))
        quoted = " ".join(f"'{o}'" for o in options)
        # no dependency files (each build is from a fresh source): MSVC's are made by an awk a Windows make quotes
        # wrongly
        no_deps = " ".join(f"{k}DEP=" for k in ("CC", "CXX", "AS", "HOSTCC"))
        run([bash, "-c", f"{configure} {quoted}"], env, cwd=src)
        english_compiler_name(src / "config.h")
        run([bash, "-c", f"'{make.name}' -j{jobs} {no_deps}"], env, cwd=src)
    else:
        env = dict(os.environ)
        env["PATH"] = str(nasm) + os.pathsep + env["PATH"]
        run([configure, *options], env, cwd=src)
        run(["make", f"-j{jobs}"], env, cwd=src)
    built = src / EXE
    shutil.copy2(built, ROOT / EXE)
    print(f"built {ROOT / EXE} ({(ROOT / EXE).stat().st_size / 1e6:.1f} MB); run build/notices.py next")


if __name__ == "__main__":
    main()
