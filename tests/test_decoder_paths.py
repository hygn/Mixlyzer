"""The decoder's FFmpeg calls on the paths a library holds: a Windows path over 260 characters, a name in NFD (as
macOS gives it), a name starting with "-", and on Linux and macOS a name FFmpeg would take for another protocol's URL
("pipe:1.mp3"): each decoded, its tags, its cover and its length read, through FFmpeg's file protocol alone."""
import os
import shutil
import subprocess
import tempfile
import unicodedata
import unittest
from pathlib import Path

from analyzer.audio import decoder
from ffmpeg_fixtures import APP_FFMPEG, MAKER
from system import os_support

TITLE = "ロキ"


def refuses_ircam() -> bool:
    """The decoder's FFmpeg has no IRCAM demuxer, as the app's build (build/ffmpeg.py: the library's formats alone);
    a full build (a system's package) reads an IRCAM file."""
    if not APP_FFMPEG:
        return False
    try:
        out = subprocess.run([decoder._ffmpeg_command(), "-hide_banner", "-demuxers"], capture_output=True,
                             timeout=30).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return False
    return " ircam " not in out


class DecoderInputTests(unittest.TestCase):
    def test_the_file_protocol_alone(self):
        args = decoder._input("pipe:1.mp3")
        self.assertEqual(args[:3], ["-protocol_whitelist", "file", "-i"])
        self.assertEqual(args[3], "file:" + os.path.abspath("pipe:1.mp3"))


@unittest.skipUnless(APP_FFMPEG, "the app's FFmpeg reads the test file")
class DecodedSampleTests(unittest.TestCase):
    """A float file's samples that are no numbers, or far past full scale, are not handed on."""

    def test_samples_that_are_no_numbers_are_silence(self):
        import struct
        import numpy as np
        samples = np.zeros((4410, 2), dtype="<f4")
        samples[:, 0] = 0.25
        samples[100, 0], samples[200, 1], samples[300, 0], samples[400, 1] = np.nan, np.inf, -np.inf, 1e30
        body = samples.tobytes()
        head = b"fmt " + struct.pack("<IHHIIHH", 16, 3, 2, 44100, 44100 * 8, 8, 32)
        data = b"data" + struct.pack("<I", len(body)) + body
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "float.wav"
            path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(head) + len(data)) + b"WAVE" + head + data)
            pcm = decoder.decode_to_memmap(str(path), 44100, 2)
        self.assertEqual(pcm.shape, (4410, 2))
        self.assertTrue(np.isfinite(pcm).all())
        self.assertLessEqual(float(np.abs(pcm).max()), decoder.MAX_SAMPLE)
        self.assertEqual((pcm[100, 0], pcm[200, 1], pcm[300, 0], pcm[400, 1]), (0.0, 0.0, 0.0, decoder.MAX_SAMPLE))
        self.assertAlmostEqual(float(pcm[50, 0]), 0.25)


class OneReaderTests(unittest.TestCase):
    """FFmpeg alone opens an audio file: no other library's reader is handed one (libsndfile picks its reader by
    the file's content, whatever its name: a second set of parsers on every file)."""
    ROOT = Path(__file__).resolve().parent.parent
    PACKAGES = ("analyzer", "app", "audioengine", "core", "migration", "system", "third_party", "ui", "views")
    WRITER = "ui/render/track_audio.py"       # writes the rendered WAV: soundfile's one use, nothing read

    def test_soundfile_reads_no_file(self):
        users = [path.relative_to(self.ROOT).as_posix() for package in self.PACKAGES
                 for path in (self.ROOT / package).rglob("*.py")
                 if "import soundfile" in path.read_text(encoding="utf-8")]
        self.assertEqual(users, [self.WRITER])
        text = (self.ROOT / self.WRITER).read_text(encoding="utf-8")
        for call in ("sf.read", "sf.info", "sf.SoundFile", "sf.blocks"):
            self.assertNotIn(call, text)

    @unittest.skipUnless(refuses_ircam(), "the app's FFmpeg refuses the test file (a full build reads it)")
    def test_a_file_ffmpeg_refuses_is_not_read(self):
        import numpy as np
        import soundfile as sf
        from analyzer.audio.load import fast_load
        from analyzer.errors import AnalysisError
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "song.mp3"       # an IRCAM file by its content: libsndfile reads it
            sf.write(str(path), np.zeros((1024, 1), dtype="float32"), 44100, format="IRCAM", subtype="PCM_16")
            self.assertEqual(sf.info(str(path)).frames, 1024)
            self.assertEqual(decoder.audio_format(str(path)), (0, ""))
            self.assertEqual(decoder.get_total_samples(str(path)), 0)
            with self.assertRaises(AnalysisError):
                fast_load(str(path), 44100)


@unittest.skipUnless(APP_FFMPEG and MAKER, "an FFmpeg makes the test file (ffmpeg_fixtures), the app's reads it")
class DecoderPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cover = cls.dir / "cover.png"
        cls.source = cls.dir / "source.mp3"
        run = lambda *args: subprocess.run([str(MAKER), "-v", "error", *args], check=True,  # noqa: E731
                                           **os_support.hidden_subprocess_kwargs())
        run("-f", "lavfi", "-i", "color=c=red:s=32x32", "-frames:v", "1", str(cover))
        run("-f", "lavfi", "-i", "sine=f=440:d=1", "-i", str(cover), "-map", "0", "-map", "1", "-c:a", "libmp3lame",
            "-c:v", "copy", "-disposition:v", "attached_pic", "-id3v2_version", "3", "-metadata", f"title={TITLE}",
            str(cls.source))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def check(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.source, path)
        pcm = decoder.decode_to_memmap(str(path), 44100, 2)
        self.assertGreater(pcm.shape[0], 40000)
        self.assertEqual(decoder.read_metadata(str(path)).get("title"), TITLE)
        self.assertTrue(decoder.read_cover(str(path)))
        self.assertEqual(decoder.audio_format(str(path)), (44100, "mono"))
        self.assertEqual(decoder.get_total_samples(str(path)), pcm.shape[0])

    def test_a_long_path(self):
        if os_support.path_too_long(self.dir / ("x" * 300)):
            self.skipTest("Windows' long paths are off here")
        path = self.dir.joinpath(*["ラブライブ！サンシャイン!!_" + "x" * 30] * 6, "青空Jumping Heart.mp3")
        self.assertGreater(len(str(path)), os_support.WINDOWS_MAX_PATH)
        self.check(path)

    def test_a_name_in_nfd(self):
        self.check(self.dir / unicodedata.normalize("NFD", "ギガンティックO.T.N.mp3"))

    def test_a_name_starting_with_a_dash(self):
        self.check(self.dir / "-i.mp3")

    @unittest.skipIf(os_support.IS_WINDOWS, "Windows' names hold no ':'")
    def test_a_name_like_a_protocol(self):
        self.check(self.dir / "pipe:1.mp3")


if __name__ == "__main__":
    unittest.main()
