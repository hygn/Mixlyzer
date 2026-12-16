"""Libraries made by the tagged releases themselves, for the migration's tests (test_migration_releases.py) and for
looking at the migration in the app.

Each release's library is in release_libraries_data/<version>/, as that release wrote it: its library.db and stored
analyses of the made-up songs below, analysed by the release's own code from its tag. The audio is not kept: it is
made again (the same samples each time) beside a copy of the library, whose tracks' paths are pointed at it.

    uv run python tests/release_libraries.py make v0.1.0-beta     the release's library made again (git, uv; minutes)
    uv run python tests/release_libraries.py prepare DEST [VERSION]
        a copy to open in the app: DEST/library (choose it as the library folder) and DEST/music, the last song's
        file left out (a track whose audio is gone)
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "release_libraries_data")
RATE = 44100
# the tags whose libraries are kept, and the library version each wrote (none written: v0.1.0)
RELEASES = {"v0.1.0-beta": "0.1.0"}
PITCHES = {"C": 0, "D": 2, "E": 4, "G": 7}


@dataclass(frozen=True)
class Song:
    file: str
    title: str
    artist: str
    album: str
    comment: str
    bpm: float
    keys: tuple[tuple[float, str, bool], ...]       # (from, tonic, minor)


SONGS = (
    Song("song_a.flac", "テスト曲 A", "テスト歌手", "テストアルバム", "made up", 120.0,
         ((0.0, "C", False), (20.0, "D", False))),
    Song("song_b.flac", "Test Song B", "Test Artist feat. 테스트", "Test Album", "", 128.0, ((0.0, "G", True),)),
    Song("song_c.flac", "테스트 곡 C", "테스트 가수", "", "its file is gone", 140.0, ((0.0, "E", False),)),
)
GONE = SONGS[-1].file


# the songs' form, bars a section: an intro, verse and chorus twice (each section its own chords and melody), an
# outro; the chords as steps from the tonic (major; in minor the same steps from the relative major), a melody note a
# half beat as scale steps
FORM = (("intro", 2), ("verse", 4), ("chorus", 4), ("verse", 4), ("chorus", 4), ("outro", 2))
CHORDS = {"intro": (0, 5), "verse": (0, 9, 5, 7), "chorus": (5, 7, 4, 9), "outro": (5, 0)}
MELODY = {"intro": (0, 2, 4, 2, 0, 2, 4, 7), "verse": (4, 4, 2, 0, 2, 4, 4, 4), "chorus": (7, 9, 7, 4, 5, 4, 2, 0),
          "outro": (4, 2, 0, -1, 0, 0, 0, 0)}
SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_THIRDS = {2, 4, 9}        # the steps whose triad is minor in a major key
BARS = sum(n for _, n in FORM)


def seconds(song: Song) -> float:
    return BARS * 4 * 60.0 / song.bpm


def _key_at(song: Song, t: float) -> tuple[int, bool]:
    tonic, minor = song.keys[0][1:]
    for start, name, is_minor in song.keys:
        if t >= start:
            tonic, minor = name, is_minor
    return PITCHES[tonic], minor


def _tone(f: float, n: int, gain: float) -> np.ndarray:
    t = np.arange(n) / RATE
    env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (n / RATE - t + 1e-9) / 0.03)
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * gain * env


def render(song: Song) -> np.ndarray:
    """The song's samples (stereo float32): a kick on each beat, a hat between, and a bass, chords and a melody by
    FORM in the key at that bar. The same samples each time."""
    n = int(seconds(song) * RATE)
    out = np.zeros(n, np.float64)
    beat = 60.0 / song.bpm
    rng = np.random.default_rng(7)
    kick_len = int(0.15 * RATE)
    tk = np.arange(kick_len) / RATE
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-tk * 30)) * tk) * np.exp(-tk * 18)
    hat_len = int(0.04 * RATE)
    hat = rng.standard_normal(hat_len) * np.exp(-np.arange(hat_len) / RATE * 90) * 0.15
    for i, t in enumerate(np.arange(0.0, seconds(song) - 1e-6, beat)):
        a = int(t * RATE)
        k = kick[: n - a] * (1.0 if i % 4 == 0 else 0.7)
        out[a: a + len(k)] += k
        b = int((t + beat / 2) * RATE)
        if b < n:
            h = hat[: n - b]
            out[b: b + len(h)] += h
    bar_len, bar = 4 * beat, 0
    for section, count in FORM:
        chords = CHORDS[section]
        for j in range(count):
            t = bar * bar_len
            tonic, minor = _key_at(song, t + 1e-6)
            home = tonic + (3 if minor else 0)          # the relative major's tonic
            step = chords[j % len(chords)]
            third = 3 if step in MINOR_THIRDS else 4
            a, b = int(t * RATE), min(n, int((t + bar_len) * RATE))
            for interval, gain in ((0, 0.08), (third, 0.07), (7, 0.07)):
                out[a:b] += _tone(261.63 * 2 ** (((home + step) % 12 + interval) / 12), b - a, gain)
            out[a:b] += _tone(65.41 * 2 ** (((home + step) % 12) / 12), b - a, 0.2)
            for m, degree in enumerate(MELODY[section]):
                ma = a + int(m * beat / 2 * RATE)
                mb = min(n, ma + int(beat / 2 * RATE))
                octave, idx = divmod(degree, 7)
                f = 523.25 * 2 ** ((home % 12 + SCALE[idx] + 12 * octave) / 12)
                out[ma:mb] += _tone(f, mb - ma, 0.12)
            bar += 1
    out *= 0.8 / np.max(np.abs(out))
    return np.stack([out, out], axis=1).astype(np.float32)


def write_audio(folder: str, leave_out: tuple[str, ...] = ()) -> dict[str, str]:
    """The songs' FLAC files (tagged) in ``folder``: file name -> path."""
    import soundfile
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for song in SONGS:
        path = os.path.join(folder, song.file)
        paths[song.file] = path
        if song.file in leave_out:
            continue
        with soundfile.SoundFile(path, "w", RATE, 2, "PCM_16", format="FLAC") as f:
            for name in ("title", "artist", "album", "comment"):
                if getattr(song, name):
                    setattr(f, name, getattr(song, name))
            f.write(render(song))
    return paths


def prepare(dest: str, version: str = "0.1.0", leave_out: tuple[str, ...] = (GONE,)) -> tuple[str, dict[str, str]]:
    """A copy of ``version``'s library in ``dest``/library, its tracks pointed at the songs made in ``dest``/music
    (by file name). The library folder, and file name -> path."""
    lib, music = os.path.join(dest, "library"), os.path.join(dest, "music")
    if os.path.exists(lib):
        raise FileExistsError(lib)
    shutil.copytree(os.path.join(DATA, version), lib)
    paths = write_audio(music, leave_out)
    con = sqlite3.connect(os.path.join(lib, "library.db"))
    try:
        rows = con.execute("SELECT path FROM tracks").fetchall()
        for (path,) in rows:
            name = os.path.basename(path.replace("\\", "/"))
            if name in paths:
                con.execute("UPDATE tracks SET path = ? WHERE path = ?", (paths[name], path))
        con.commit()
    finally:
        con.close()
    return lib, paths


# run by the release's own Python, in its source tree: each song analysed as the app did (its precompute_features),
# then one track's rating and comment set as its Edit did
_DRIVER = r"""
import os, sqlite3, sys
from core.config import default_cfg
from analyzer_core.global_analyzer import precompute_features

lib, paths = sys.argv[1], sys.argv[2:-1]
cfg = default_cfg()
cfg.libconfig.libpath = lib
os.makedirs(lib, exist_ok=True)

class Tasks:
    def updatetask(self, *args, **kwargs):
        return None

for path in paths:
    for _ in precompute_features(path, cfg, Tasks(), 0, force_analyze=True):
        pass
con = sqlite3.connect(os.path.join(lib, "library.db"))
con.execute("UPDATE tracks SET rating = 4, comment = 'edited' WHERE path = ?", (paths[0],))
con.commit()
uid = con.execute("SELECT uid FROM tracks WHERE path = ?", (paths[0],)).fetchone()[0]
con.close()

# the first song's analysis finds no JumpCUE (its key changes): one pair set by hand, as its editor stored them, from
# the second verse to the first (the beats nearest their starts)
from core.analysis_lib_handler import FeatureNPZStore
import numpy as np
store = FeatureNPZStore(base_dir=lib, compressed=True)
features = store.load(uid)
if not len(np.asarray(features.get("jump_cues_np.forward_label", []))):
    beats = np.asarray(features["beats_time_sec"], dtype=float)
    def at(t):
        return float(beats[np.argmin(np.abs(beats - t))])
    bar = 4 * 60.0 / float(sys.argv[-1])
    second, first = at(12 * bar), at(2 * bar)
    pair = {"forward_label": ["A"], "forward_start": [second], "forward_end": [at(16 * bar)],
            "forward_point": [second], "backward_label": ["B"], "backward_start": [first],
            "backward_end": [at(6 * bar)], "backward_point": [first]}
    features.update({f"jump_cues_np.{k}": np.asarray(v) for k, v in pair.items()})
    store.save(uid, features)
"""


def make(tag: str) -> str:
    """The library ``tag``'s code makes of the songs, kept in release_libraries_data/<its library version>/ (one there
    before is replaced). Needs git and uv; the release's environment is made from its own lock."""
    version = RELEASES[tag]
    with tempfile.TemporaryDirectory(prefix="mixlyzer_release_") as tmp:
        src = os.path.join(tmp, "src")
        os.makedirs(src)
        archive = subprocess.run(["git", "-C", ROOT, "archive", tag], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", src], input=archive, check=True)
        # the release's own environment (not this one's), FFmpeg found where its decoder looks: on PATH
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        env["PATH"] = ROOT + os.pathsep + env.get("PATH", "")
        subprocess.run(["uv", "sync", "--frozen"], cwd=src, env=env, check=True)
        paths = write_audio(os.path.join(tmp, "music"))
        lib = os.path.join(tmp, "library")
        subprocess.run(["uv", "run", "--frozen", "python", "-c", _DRIVER, lib, *paths.values(),
                        str(SONGS[0].bpm)], cwd=src, env=env, check=True)
        out = os.path.join(DATA, version)
        if os.path.exists(out):
            shutil.rmtree(out)
        os.makedirs(out)
        for name in sorted(os.listdir(lib)):
            if name == "library.db" or name.endswith(".npz") or name == "VERSION":
                shutil.copy2(os.path.join(lib, name), os.path.join(out, name))
        return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "make":
        print(make(sys.argv[2]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "prepare":
        folder, _ = prepare(sys.argv[2], *(sys.argv[3:4]))
        print(folder)
    else:
        print(__doc__)
        sys.exit(2)
