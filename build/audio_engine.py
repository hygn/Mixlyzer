"""Builds the native audio engine (audioengine/native) for this system into audioengine/native/bin: VOLK
(LGPL-3.0-or-later: the SIMD kernels, picked at run time for the CPU) from its source, then the engine.

    uv run --group native python build/audio_engine.py

(the native group: cmake, ninja, mako for VOLK's generated sources, pkgconf). Also needed: git, Rust (rustup: the
release RUST_VERSION, installed here when missing; the crates as Cargo.lock names them), and per system
- Windows (x64): Visual Studio 2022 or its Build Tools with "Desktop development with C++" (MSVC and the Windows
  SDK, found by vswhere: build/msvc.py); Rust's x86_64-pc-windows-msvc toolchain. The C runtime is linked in (VOLK
  /MT, the engine +crt-static): nothing to install beside the program.
- Linux: gcc or clang, and the ALSA and JACK headers for the audio output (libasound2-dev libjack-jackd2-dev /
  alsa-lib-devel pipewire-jack-audio-connection-kit-devel).
- macOS: Xcode's command line tools.
The engine finds its VOLK beside it (bin/: Windows' DLL search, an rpath of $ORIGIN / @executable_path).

VOLK under MSVC: its sources are compiled as C++ there (MSVC's C has no complex.h), and three things of VOLK's
keep that from linking or from its AVX-512 kernels; the checkout is patched for them (patch_volk_for_msvc):
its declarations take C linkage only under GCC (so every export would be C++-mangled), its machines are defined
without it, and it gives MSVC /arch:AVX512F / CD / DQ, which MSVC does not have (/arch:AVX512 is its one).

A running Mixlyzer holds bin's engine and VOLK: they are moved aside (target/replaced, on the same drive: a
running program's file can be renamed) and the new ones put in; the engine started next is the new one.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from system import os_support  # noqa: E402
import msvc  # noqa: E402  (build/msvc.py)

NATIVE = ROOT / "audioengine" / "native"
THIRD = NATIVE / "third_party"
BIN = NATIVE / "bin"
REPLACED = NATIVE / "target" / "replaced"
VOLK_URL = "https://github.com/gnuradio/volk.git"
VOLK_TAG = "v3.3.0"
# the commits the tag and its cpu_features submodule name: a checkout of others is not built (a tag can be moved)
VOLK_COMMIT = "511fff053e190316919733fb148b70946f139a9e"
CPU_FEATURES_COMMIT = "ba4bffa86cbb5456bdb34426ad22b9551278e2c0"
# the Rust release the engine is built with (a new one: here, then build/notices.py again), the crates as
# Cargo.lock names them (--locked)
RUST_VERSION = "1.99.1"
# VOLK's text as its tag has it -> as MSVC needs it (patch_volk_for_msvc)
MSVC_PATCHES = {
    Path("include/volk/volk_common.h"): [("#if defined(__cplusplus) && (__GNUC__)\n", "#if defined(__cplusplus)\n")],
    Path("tmpl/volk_machine_xxx.tmpl.c"): [
        ("\nstruct volk_machine volk_machine_${this_machine.name} = {\n",
         '\n#ifdef __cplusplus\nextern "C"\n#endif\nstruct volk_machine volk_machine_${this_machine.name} = {\n')],
    Path("gen/archs.xml"): [(f"/arch:AVX512{k}<", "/arch:AVX512<") for k in ("F", "CD", "DQ")],
}


def run(cmd: list, env: dict | None = None, cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, check=True)


def python_tool(name: str) -> str:
    """A tool installed with the build's Python (the native dependency group), else from PATH."""
    scripts = Path(sys.executable).parent
    for candidate in (scripts / name, scripts / f"{name}.exe"):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if not found:
        sys.exit(f"{name} not found: uv run --group native python build/audio_engine.py")
    return found


def rust_toolchain() -> str:
    """rustup's name of the toolchain the engine is built with: RUST_VERSION, on Windows the MSVC one."""
    return f"{RUST_VERSION}-x86_64-pc-windows-msvc" if os_support.IS_WINDOWS else RUST_VERSION


def cargo() -> list[str]:
    """rustup's cargo (from PATH, else rustup's folder) at the engine's toolchain, installed when missing."""
    suffix = ".exe" if os_support.IS_WINDOWS else ""
    found = shutil.which("cargo")
    if not found:
        home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "bin"
        if not (home / f"cargo{suffix}").is_file():
            sys.exit("Rust not found: install it with rustup (https://rustup.rs)")
        found = str(home / f"cargo{suffix}")
    rustup = Path(found).with_name(f"rustup{suffix}")
    if not rustup.is_file():
        sys.exit(f"{found} is not rustup's cargo: the engine is built with Rust {RUST_VERSION}, which rustup "
                 "installs (https://rustup.rs)")
    toolchain = rust_toolchain()
    listed = subprocess.run([str(rustup), "toolchain", "list"], capture_output=True, text=True, check=True).stdout
    if not any(line.split()[0] == toolchain for line in listed.splitlines() if line.strip()):
        run([rustup, "toolchain", "install", toolchain, "--profile", "minimal"])
    return [found, f"+{toolchain}"]


def checked_out(src: Path) -> None:
    """Ends the build unless VOLK's checkout and its cpu_features are at the commits named here."""
    for folder, commit, name in ((src, VOLK_COMMIT, "VOLK"), (src / "cpu_features", CPU_FEATURES_COMMIT, "cpu_features")):
        found = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True,
                               check=True).stdout.strip()
        if found != commit:
            sys.exit(f"{name}'s checkout ({folder}) is at {found}, not {commit} as {VOLK_TAG} had it: nothing was "
                     "built (delete audioengine/native/third_party/volk-src to clone it again)")


def build_env() -> dict:
    env = msvc.environment() if os_support.IS_WINDOWS else dict(os.environ)
    tools = Path(python_tool("cmake")).parent
    env["PATH"] = str(tools) + os.pathsep + env["PATH"]
    return env


def patch_volk_for_msvc(src: Path) -> None:
    """VOLK's checkout made to build under MSVC (MSVC_PATCHES; the module's docstring); each change made once."""
    for name, changes in MSVC_PATCHES.items():
        path = src / name
        text = path.read_text(encoding="utf-8")
        for old, new in changes:
            if old in text:
                text = text.replace(old, new)
            elif new not in text:
                sys.exit(f"VOLK's {name} is not as {VOLK_TAG} has it: update MSVC_PATCHES for it")
        path.write_text(text, encoding="utf-8", newline="\n")


def build_volk(env: dict) -> Path:
    """VOLK's source (git, at VOLK_TAG, with its cpu_features: the commits named here, else nothing is built), built
    and installed under third_party (again when its commit or the compiler changes)."""
    src, build, install = THIRD / "volk-src", THIRD / "volk-build", THIRD / "volk-install"
    made = f"{VOLK_TAG} {VOLK_COMMIT} {'msvc' if os_support.IS_WINDOWS else 'cc'}"
    stamp = install / "VERSION"
    if stamp.is_file() and stamp.read_text().strip() == made:
        return install
    shutil.rmtree(build, ignore_errors=True)
    shutil.rmtree(install, ignore_errors=True)
    if not (src / "CMakeLists.txt").is_file():
        THIRD.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "--branch", VOLK_TAG, "--recurse-submodules", "--shallow-submodules",
             VOLK_URL, src])
    checked_out(src)
    configure = [
        python_tool("cmake"), "-S", src, "-B", build, "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={python_tool('ninja')}",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={install}",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        "-DENABLE_TESTING=OFF", "-DENABLE_MODTOOL=OFF", "-DENABLE_STATIC_LIBS=OFF",
    ]
    if os_support.IS_WINDOWS:
        patch_volk_for_msvc(src)
        configure += ["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl",
                      "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"]
    if os_support.IS_MACOS:
        configure += ["-DCMAKE_INSTALL_NAME_DIR=@rpath", "-DCMAKE_MACOSX_RPATH=ON"]
    run(configure, env)
    run([python_tool("cmake"), "--build", build, "--parallel", str(max(1, (os.cpu_count() or 2) - 2))], env)
    run([python_tool("cmake"), "--install", build], env)
    stamp.write_text(made)
    return install


SYSTEM_PKGCONFIG = ("/usr/local/lib/*/pkgconfig", "/usr/local/lib/pkgconfig", "/usr/local/share/pkgconfig",
                    "/usr/lib/*/pkgconfig", "/usr/lib64/pkgconfig", "/usr/lib/pkgconfig", "/usr/share/pkgconfig")


def system_pkgconfig() -> list[str]:
    """Linux: the system's pkg-config folders (ALSA's and JACK's .pc files, which cpal links to), after the ones
    PKG_CONFIG_PATH names: the native group's pkgconf searches its own prefix alone."""
    if not os_support.IS_LINUX:
        return []
    named = [p for p in os.environ.get("PKG_CONFIG_PATH", "").split(os.pathsep) if p]
    return named + [p for pattern in SYSTEM_PKGCONFIG for p in sorted(glob.glob(pattern)) if os.path.isdir(p)]


def build_engine(env: dict, volk: Path) -> Path:
    pkgconfig = [p.as_posix() for p in (volk / "lib" / "pkgconfig", volk / "lib64" / "pkgconfig") if p.is_dir()]
    pkgconfig += system_pkgconfig()
    env = dict(env)
    env["PKG_CONFIG"] = python_tool("pkgconf")
    env["PKG_CONFIG_PATH"] = os.pathsep.join(pkgconfig)
    env["CARGO_TARGET_DIR"] = str(NATIVE / "target")
    # from the crate's folder: cargo reads .cargo/config.toml (the static C runtime, the rpath) from the current
    # folder, not the manifest's
    run(cargo() + ["build", "--release", "--locked"], env, cwd=NATIVE)
    name = "mixlyzer-audio.exe" if os_support.IS_WINDOWS else "mixlyzer-audio"
    exe = NATIVE / "target" / "release" / name
    if os_support.IS_WINDOWS:
        check_version_resource(exe)
    return exe


def version_resource(path: Path) -> dict:
    """Windows: a file's version resource's ProductName and ProductVersion (US English, Unicode: the table the
    engine's build.rs and the spec write), {} without one."""
    import ctypes
    from ctypes import wintypes
    version = ctypes.WinDLL("version")
    size = version.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return {}
    data = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(str(path), 0, size, data):
        return {}
    found = {}
    for key in ("ProductName", "ProductVersion"):
        value, length = ctypes.c_void_p(), wintypes.UINT()
        if version.VerQueryValueW(data, f"\\StringFileInfo\\040904B0\\{key}", ctypes.byref(value),
                                  ctypes.byref(length)) and length.value:
            found[key] = ctypes.wstring_at(value, length.value).rstrip("\0")
    return found


def check_version_resource(exe: Path) -> None:
    """The engine names Mixlyzer and the app's version, as code signing reads them (build.rs)."""
    from system.version import APP_VERSION
    found = version_resource(exe)
    if found != {"ProductName": "Mixlyzer", "ProductVersion": APP_VERSION}:
        sys.exit(f"{exe.name}'s version resource is {found or 'missing'}, not Mixlyzer {APP_VERSION}: the engine's "
                 "build.rs needs the Windows SDK's rc.exe, and Cargo.toml's version is the app's")


def volk_library(volk: Path) -> Path:
    """The shared library the engine loads, by the name it loads it by."""
    if os_support.IS_WINDOWS:
        return volk / "bin" / "volk.dll"
    libs = [p for d in ("lib", "lib64") for p in (volk / d).glob("libvolk*") if p.is_file() or p.is_symlink()]
    pattern = r"libvolk\.\d+\.\d+\.dylib$" if os_support.IS_MACOS else r"libvolk\.so\.\d+\.\d+$"
    for p in libs:
        if re.match(pattern, p.name):
            return p
    sys.exit(f"VOLK's shared library not found in {volk}")


def clear_bin(keep: set[str]) -> None:
    """bin's files but ``keep`` taken out: deleted, or moved to REPLACED when a running engine holds them."""
    BIN.mkdir(parents=True, exist_ok=True)
    for path in BIN.iterdir():
        if path.name in keep or not path.is_file():
            continue
        try:
            path.unlink()
        except PermissionError:
            REPLACED.mkdir(parents=True, exist_ok=True)
            path.replace(REPLACED / f"{time.strftime('%Y%m%d-%H%M%S')}-{path.name}")
    for old in REPLACED.glob("*") if REPLACED.is_dir() else ():
        try:
            old.unlink()
        except OSError:
            pass                # still held by an engine running: taken out on a later build


def main() -> None:
    env = build_env()
    volk = build_volk(env)
    exe = build_engine(env, volk)
    lib = volk_library(volk)
    clear_bin(keep=set())
    shutil.copy2(exe, BIN / exe.name)
    shutil.copy2(lib, BIN / lib.name, follow_symlinks=True)
    # VOLK's licence beside the library it covers (LGPL-3.0: the library is replaceable, as it is a file)
    shutil.copy2(THIRD / "volk-src" / "COPYING", BIN / "volk-COPYING.txt")
    print(f"built into {BIN}: {', '.join(sorted(p.name for p in BIN.iterdir()))}")


if __name__ == "__main__":
    main()
