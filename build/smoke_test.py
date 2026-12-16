"""The built package's smoke test: the package in dist/ started as a user starts it, one file analysed, then quit
(app/smoke.py, `--smoke-test`), its report read. What only a package can get wrong is checked: it starts, its
frozen worker processes run, the bundled FFmpeg and models are found. The file is made here (30 s of a 120 BPM
kick and click, written with the standard library): no track of anyone's is needed.

    uv run python build/smoke_test.py [DIST]      (DIST: the folder the package was built into, dist/ by default)

On Windows the app refuses to run as administrator, which the CI's account is: SMOKE_USER and SMOKE_PASSWORD in the
environment name a standard account it is started as instead (the manual workflow makes one), and SMOKE_DIR a folder
it can write, which the file and the report go to; the package's folder writable by it too."""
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
    user = os.environ.get("SMOKE_USER")
    if os_support.IS_WINDOWS and user:
        quoted = ", ".join("'" + a.replace("'", "''") + "'" for a in args)
        script = ("$c = New-Object System.Management.Automation.PSCredential($env:SMOKE_USER, "
                  "(ConvertTo-SecureString $env:SMOKE_PASSWORD -AsPlainText -Force)); "
                  f"$p = Start-Process -FilePath '{exe}' -ArgumentList @({quoted}) -Credential $c "
                  f"-WorkingDirectory '{exe.parent}' -PassThru; $p.WaitForExit()")
        command = ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]
    else:
        command = [str(exe), *args]
    return subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=WAIT_SEC)


def main() -> int:
    exe = executable(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "dist")
    if not exe.is_file():
        print(f"no package at {exe}: build it first (build/make.py)")
        return 1
    # SMOKE_DIR as it is (a folder made by Python 3.13's mkdtemp is its owner's alone on Windows: not SMOKE_USER's)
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
