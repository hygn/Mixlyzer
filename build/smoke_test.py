"""The built package's smoke test: the package in dist/ started as a user starts it, one file analysed, then quit
(app/smoke.py, `--smoke-test`), its report read. What only a package can get wrong is checked: it starts, its
frozen worker processes run, the bundled FFmpeg and models are found. The file is made here (30 s of a 120 BPM
kick and click, written with the standard library): no track of anyone's is needed.

    uv run python build/smoke_test.py [DIST]      (DIST: the folder the package was built into, dist/ by default)

On Windows the app refuses to run as administrator, which the CI's account is: run as one, this starts the package
with the account's own token restricted (the Administrators group deny-only, as `runas /trustlevel` does), in the
same session and desktop (another account's process has no right to the runner's desktop: its start failed and
waited on an error box). SMOKE_DIR names a folder the restricted token can write (its folder and the package's
granted to the account itself, the manual workflow), which the file and the report go to."""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from system import os_support  # noqa: E402
RATE = 44100
SECONDS = 30
BPM = 120.0
WAIT_SEC = 1200


def executable(dist: Path) -> Path:
    if os_support.IS_MACOS:
        return dist / "Mixlyzer.app" / "Contents" / "MacOS" / "Mixlyzer"
    return dist / "Mixlyzer" / ("Mixlyzer.exe" if os_support.IS_WINDOWS else "Mixlyzer")


def write_clicks(path: Path) -> None:
    """A kick on every beat and a click over it, louder on each bar's first (4/4), stereo 16-bit."""
    frames = bytearray()
    beat = 60.0 / BPM
    for n in range(RATE * SECONDS):
        t = n / RATE
        k, since = divmod(t, beat)
        accent = 1.0 if int(k) % 4 == 0 else 0.6
        kick = math.sin(2 * math.pi * 55.0 * since) * math.exp(-since / 0.08)
        click = math.sin(2 * math.pi * 2000.0 * since) * math.exp(-since / 0.01)
        v = int(max(-1.0, min(1.0, accent * (0.6 * kick + 0.3 * click))) * 32767)
        frames += struct.pack("<hh", v, v)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames))


def run(exe: Path, args: list[str]) -> subprocess.CompletedProcess:
    command = [str(exe), *args]
    if os_support.IS_WINDOWS and os_support.is_elevated():
        code = run_restricted(command, exe.parent)
        return subprocess.CompletedProcess(command, code, "", "")
    return subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=WAIT_SEC)


def run_restricted(command: list[str], folder: Path) -> int:
    """Windows: ``command`` run with this process's token, the Administrators group deny-only (IsUserAnAdmin then
    false), waited for up to WAIT_SEC (then ended); its exit code. A restricted version of the caller's own token
    needs no privilege to start a process with (CreateProcessAsUserW). The token's default DACL, the access its
    processes and threads are made with, grants the user and SYSTEM: an administrator's grants the Administrators
    group, which the restricted token cannot use, and a worker process could not open its parent (multiprocessing's
    handles: the analysis process ended at once)."""
    import ctypes
    from ctypes import wintypes as w
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    def check(ok, what):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error(), what)

    class SidAndAttributes(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", w.DWORD)]

    class StartupInfo(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("lpReserved", w.LPWSTR), ("lpDesktop", w.LPWSTR), ("lpTitle", w.LPWSTR),
                    ("dwX", w.DWORD), ("dwY", w.DWORD), ("dwXSize", w.DWORD), ("dwYSize", w.DWORD),
                    ("dwXCountChars", w.DWORD), ("dwYCountChars", w.DWORD), ("dwFillAttribute", w.DWORD),
                    ("dwFlags", w.DWORD), ("wShowWindow", w.WORD), ("cbReserved2", w.WORD),
                    ("lpReserved2", ctypes.c_void_p), ("hStdInput", w.HANDLE), ("hStdOutput", w.HANDLE),
                    ("hStdError", w.HANDLE)]

    class ProcessInformation(ctypes.Structure):
        _fields_ = [("hProcess", w.HANDLE), ("hThread", w.HANDLE), ("dwProcessId", w.DWORD),
                    ("dwThreadId", w.DWORD)]

    kernel32.GetCurrentProcess.restype = w.HANDLE
    advapi32.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)]
    advapi32.CreateWellKnownSid.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.POINTER(w.DWORD)]
    advapi32.CreateRestrictedToken.argtypes = [w.HANDLE, w.DWORD, w.DWORD, ctypes.POINTER(SidAndAttributes),
                                               w.DWORD, ctypes.c_void_p, w.DWORD, ctypes.c_void_p,
                                               ctypes.POINTER(w.HANDLE)]
    advapi32.GetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD,
                                             ctypes.POINTER(w.DWORD)]
    advapi32.SetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    advapi32.InitializeAcl.argtypes = [ctypes.c_void_p, w.DWORD, w.DWORD]
    advapi32.AddAccessAllowedAce.argtypes = [ctypes.c_void_p, w.DWORD, w.DWORD, ctypes.c_void_p]
    advapi32.CreateProcessAsUserW.argtypes = [w.HANDLE, w.LPCWSTR, w.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                              w.BOOL, w.DWORD, ctypes.c_void_p, w.LPCWSTR,
                                              ctypes.POINTER(StartupInfo), ctypes.POINTER(ProcessInformation)]
    kernel32.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel32.WaitForSingleObject.restype = w.DWORD
    kernel32.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
    kernel32.TerminateProcess.argtypes = [w.HANDLE, w.UINT]
    kernel32.CloseHandle.argtypes = [w.HANDLE]

    TOKEN_ASSIGN_PRIMARY, TOKEN_DUPLICATE, TOKEN_QUERY = 0x0001, 0x0002, 0x0008
    TOKEN_ADJUST_DEFAULT, TOKEN_ADJUST_SESSIONID = 0x0080, 0x0100
    WIN_BUILTIN_ADMINISTRATORS_SID, WIN_LOCAL_SYSTEM_SID, DISABLE_MAX_PRIVILEGE = 26, 22, 0x1
    TOKEN_USER_CLASS, TOKEN_DEFAULT_DACL_CLASS, ACL_REVISION, GENERIC_ALL = 1, 6, 2, 0x10000000
    WAIT_TIMEOUT = 0x102

    token, restricted = w.HANDLE(), w.HANDLE()
    check(advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE
                                    | TOKEN_QUERY | TOKEN_ADJUST_DEFAULT | TOKEN_ADJUST_SESSIONID,
                                    ctypes.byref(token)), "OpenProcessToken")
    sid = ctypes.create_string_buffer(68)       # SECURITY_MAX_SID_SIZE
    size = w.DWORD(len(sid))
    check(advapi32.CreateWellKnownSid(WIN_BUILTIN_ADMINISTRATORS_SID, None, sid, ctypes.byref(size)),
          "CreateWellKnownSid")
    deny = SidAndAttributes(ctypes.cast(sid, ctypes.c_void_p), 0)
    check(advapi32.CreateRestrictedToken(token, DISABLE_MAX_PRIVILEGE, 1, ctypes.byref(deny), 0, None, 0, None,
                                         ctypes.byref(restricted)), "CreateRestrictedToken")
    user = ctypes.create_string_buffer(256)        # TOKEN_USER: the user's SID and its attributes
    size = w.DWORD()
    check(advapi32.GetTokenInformation(token, TOKEN_USER_CLASS, user, len(user), ctypes.byref(size)),
          "GetTokenInformation")
    user_sid = SidAndAttributes.from_buffer(user).Sid
    system = ctypes.create_string_buffer(68)
    size = w.DWORD(len(system))
    check(advapi32.CreateWellKnownSid(WIN_LOCAL_SYSTEM_SID, None, system, ctypes.byref(size)), "CreateWellKnownSid")
    acl = ctypes.create_string_buffer(512)
    check(advapi32.InitializeAcl(acl, len(acl), ACL_REVISION), "InitializeAcl")
    for who in (user_sid, ctypes.cast(system, ctypes.c_void_p)):
        check(advapi32.AddAccessAllowedAce(acl, ACL_REVISION, GENERIC_ALL, who), "AddAccessAllowedAce")
    default_dacl = ctypes.c_void_p(ctypes.cast(acl, ctypes.c_void_p).value)     # TOKEN_DEFAULT_DACL: the ACL
    check(advapi32.SetTokenInformation(restricted, TOKEN_DEFAULT_DACL_CLASS, ctypes.byref(default_dacl),
                                       ctypes.sizeof(default_dacl)), "SetTokenInformation")
    startup, info = StartupInfo(), ProcessInformation()
    startup.cb = ctypes.sizeof(startup)
    line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
    try:
        check(advapi32.CreateProcessAsUserW(restricted, None, line, None, None, False, 0, None, str(folder),
                                            ctypes.byref(startup), ctypes.byref(info)), "CreateProcessAsUserW")
        try:
            if kernel32.WaitForSingleObject(info.hProcess, WAIT_SEC * 1000) == WAIT_TIMEOUT:
                kernel32.TerminateProcess(info.hProcess, 1)
                print(f"the package did not end in {WAIT_SEC} s: ended")
                return 1
            code = w.DWORD()
            check(kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)), "GetExitCodeProcess")
            return int(code.value)
        finally:
            kernel32.CloseHandle(info.hThread)
            kernel32.CloseHandle(info.hProcess)
    finally:
        kernel32.CloseHandle(restricted)
        kernel32.CloseHandle(token)


def main() -> int:
    exe = executable(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "dist")
    if not exe.is_file():
        print(f"no package at {exe}: build it first (build/make.py)")
        return 1
    # SMOKE_DIR as it is (a folder made by Python 3.13's mkdtemp is its owner's alone on Windows: the restricted
    # token, the Administrators group deny-only, may not be its owner)
    with tempfile.TemporaryDirectory(prefix="mixlyzer-smoke-") as tmp:
        folder = Path(os.environ.get("SMOKE_DIR") or tmp)
        audio, report = folder / "clicks.wav", folder / "report.json"
        write_clicks(audio)
        done = run(exe, ["-platform", "offscreen", "--smoke-test", str(report), str(audio)])
        if not report.is_file():
            print(f"no report (exit code {done.returncode})")
            print((done.stdout + done.stderr)[-6000:])
            return 1
        result = json.loads(report.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    if not result.get("ok"):
        print((done.stdout + done.stderr)[-6000:])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
