"""Builds the native audio engine (audioengine/native) for this system into audioengine/native/bin: VOLK
(LGPL-3.0-or-later: the SIMD kernels, picked at run time for the CPU) from its source, then the engine.

    uv run --group native python build/audio_engine.py

(the native group: cmake, ninja, mako for VOLK's generated sources, pkgconf). Also needed: git, Rust (rustup), and
per system
- Windows (x64): Visual Studio 2022 or its Build Tools with "Desktop development with C++" (MSVC and the Windows
  SDK, found by vswhere: build/msvc.py); the Rust toolchain stable-x86_64-pc-windows-msvc (installed here when
  missing). The C runtime is linked in (VOLK /MT, the engine +crt-static): nothing to install beside the program.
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
WINDOWS_TOOLCHAIN = "stable-x86_64-pc-windows-msvc"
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


def cargo() -> list[str]:
    """cargo (from PATH, else rustup's folder), with the Windows toolchain installed and named there."""
    found = shutil.which("cargo")
    if not found:
        home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "bin"
        candidate = home / ("cargo.exe" if os_support.IS_WINDOWS else "cargo")
        if not candidate.is_file():
            sys.exit("Rust not found: install it with rustup (https://rustup.rs)")
        found = str(candidate)
    if not os_support.IS_WINDOWS:
        return [found]
    rustup = str(Path(found).with_name("rustup.exe"))
    listed = subprocess.run([rustup, "toolchain", "list"], capture_output=True, text=True, check=True).stdout
    if WINDOWS_TOOLCHAIN not in listed:
        run([rustup, "toolchain", "install", WINDOWS_TOOLCHAIN, "--profile", "minimal"])
    return [found, f"+{WINDOWS_TOOLCHAIN}"]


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
    """VOLK's source (git, at VOLK_TAG, with its cpu_features), built and installed under third_party (again when
    its tag or the compiler changes)."""
    src, build, install = THIRD / "volk-src", THIRD / "volk-build", THIRD / "volk-install"
    made = f"{VOLK_TAG} {'msvc' if os_support.IS_WINDOWS else 'cc'}"
    stamp = install / "VERSION"
    if stamp.is_file() and stamp.read_text().strip() == made:
        return install
    shutil.rmtree(build, ignore_errors=True)
    shutil.rmtree(install, ignore_errors=True)
    if not (src / "CMakeLists.txt").is_file():
        THIRD.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "--branch", VOLK_TAG, "--recurse-submodules", "--shallow-submodules",
             VOLK_URL, src])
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


def build_engine(env: dict, volk: Path) -> Path:
    pkgconfig = [p.as_posix() for p in (volk / "lib" / "pkgconfig", volk / "lib64" / "pkgconfig") if p.is_dir()]
    env = dict(env)
    env["PKG_CONFIG"] = python_tool("pkgconf")
    env["PKG_CONFIG_PATH"] = os.pathsep.join(pkgconfig)
    env["CARGO_TARGET_DIR"] = str(NATIVE / "target")
    # from the crate's folder: cargo reads .cargo/config.toml (the static C runtime, the rpath) from the current
    # folder, not the manifest's
    run(cargo() + ["build", "--release"], env, cwd=NATIVE)
    name = "mixlyzer-audio.exe" if os_support.IS_WINDOWS else "mixlyzer-audio"
    return NATIVE / "target" / "release" / name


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
