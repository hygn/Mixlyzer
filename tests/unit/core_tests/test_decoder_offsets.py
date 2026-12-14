"""A lossy file's start as FFmpeg reads it (third_party.decoder_start) and rekordbox's time against it
(third_party.rekordbox.time_offset): what the XML and the PSSI phrases are written in."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

import numpy as np

from third_party import rekordbox
from third_party.decoder_start import mp3_start, mp4_start


def mp3(path: Path, encoder: bytes | None, delay: int = 576) -> Path:
    """An MP3 (MPEG-1 layer III, 44.1 kHz, stereo) after an ID3 tag: its first frame an Info frame with ``encoder``'s
    LAME tag giving ``delay`` (None: a plain frame, no Info frame)."""
    head = b"\xff\xfb\x90\x64" + bytes(32)
    if encoder is None:
        frame = head + bytes(400)
    else:
        lame = encoder + bytes(17) + (delay << 12 | 1000).to_bytes(3, "big") + bytes(16)
        frame = head + b"Info" + struct.pack(">I", 15) + bytes(4 + 4 + 100 + 4) + lame + bytes(200)
    path.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x10" + bytes(16) + frame)
    return path


def box(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def mp4(path: Path, codec: bytes, rate: int, media_time: int | None) -> Path:
    """An MP4 with one audio track of ``codec`` at ``rate``, its edit list's media time ``media_time`` (None: none)."""
    edts = b"" if media_time is None else box(b"edts", box(b"elst", struct.pack(">IIIiI", 0, 1, 1000, media_time, 1)))
    mdhd = box(b"mdhd", struct.pack(">IIIII", 0, 0, 0, rate, 0))
    hdlr = box(b"hdlr", struct.pack(">II4s", 0, 0, b"soun") + bytes(12))
    stsd = box(b"stsd", struct.pack(">II", 0, 1), box(codec, bytes(28)))
    trak = box(b"trak", edts, box(b"mdia", mdhd, hdlr, box(b"minf", box(b"stbl", stsd))))
    path.write_bytes(box(b"ftyp", b"M4A ") + box(b"mdat", bytes(64)) + box(b"moov", trak))
    return path


class DecoderStartTests(unittest.TestCase):
    def test_an_mp3s_start(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            self.assertEqual(mp3_start(mp3(f / "a.mp3", b"LAME")).dropped, 576 + 529)
            self.assertEqual(mp3_start(mp3(f / "b.mp3", b"Lavf", 1105)).dropped, 1105 + 529)
            start = mp3_start(mp3(f / "c.mp3", b"XXXX"))             # an Info frame, no tag FFmpeg reads
            self.assertEqual((start.info_frame, start.dropped, start.sample_rate), (True, 0, 44100))
            self.assertFalse(mp3_start(mp3(f / "d.mp3", None)).info_frame)
            self.assertEqual(mp3_start(f / "missing.mp3").sample_rate, 0)

    def test_an_mp4s_start(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            start = mp4_start(mp4(f / "a.m4a", b"mp4a", 44100, 2112))
            self.assertEqual((start.codec, start.timescale, start.dropped), (b"mp4a", 44100, 2112))
            self.assertEqual(mp4_start(mp4(f / "b.m4a", b"mp4a", 48000, None)).dropped, 0)
            self.assertEqual(mp4_start(mp4(f / "c.m4a", b"mp4a", 48000, -1)).dropped, 0)     # an empty edit
            (f / "d.m4a").write_bytes(b"\x00\x00\x00\x10moov" + bytes(4))                   # cut short
            self.assertEqual(mp4_start(f / "d.m4a").codec, b"")


class RekordboxTimeTests(unittest.TestCase):
    def test_rekordbox_time_by_format(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            offset = rekordbox.time_offset
            self.assertAlmostEqual(offset(mp3(f / "a.mp3", b"LAME")), (1152 + 1105 - 48) / 44100)
            self.assertAlmostEqual(offset(mp3(f / "b.mp3", b"XXXX")), (1152 - 48) / 44100)
            self.assertAlmostEqual(offset(mp3(f / "c.mp3", None)), -48 / 44100)
            self.assertAlmostEqual(offset(mp4(f / "d.m4a", b"mp4a", 48000, 1024)), (1024 + 33) / 48000)
            self.assertAlmostEqual(offset(mp4(f / "e.m4a", b"mp4a", 44100, None)), 33 / 44100)
            self.assertEqual(offset(mp4(f / "f.m4a", b"alac", 44100, None)), 0.0)
            self.assertEqual(offset(f / "g.flac"), 0.0)
            self.assertEqual(offset(f / "missing.mp3"), 0.0)

    def test_the_xml_in_rekordboxs_time(self):
        from analyzer.music.marks import CuePoint
        from core.analysis_library.cue_points import build_cue_points_np
        from core.analysis_library.stored import StoredAnalysis
        from core.library.records import TrackRow
        segments = np.array([[0.0, 60.0, 120.0, 0.5, 4.0, 120.0]])     # start, end, BPM, downbeat, beats a bar, end BPM
        analysis = StoredAnalysis.from_arrays({"tempo_segments": segments, "cue_points_np": build_cue_points_np([
            CuePoint(id=0, time_sec=12.5, label="Drop", color_idx=2)])})
        with tempfile.TemporaryDirectory() as folder:
            audio = mp3(Path(folder) / "a.mp3", b"LAME")
            element = rekordbox.build_rekordbox_track_element(
                TrackRow(path=str(audio), uid=str(uuid4()), title="T"), analysis,
                resolve_path=lambda _p: None, audio_path=audio)
        shift = (1152 + 1105 - 48) / 44100
        self.assertEqual(element.find("TEMPO").attrib["Inizio"], f"{shift:.3f}")     # the first beat, 0.0 s
        self.assertEqual(element.find("POSITION_MARK").attrib["Start"], f"{12.5 + shift:.3f}")

    def test_the_phrases_put_on_rekordboxs_beats_in_its_time(self):
        from analyzer.music.marks import Phrase
        from third_party import rekordbox_phrases as rp
        from tests.unit.core_tests.test_rekordbox_phrases import anlz, dat
        with tempfile.TemporaryDirectory() as folder:
            share = Path(folder)
            (share / "ANLZ0000.DAT").write_bytes(dat([250 + 500 * i for i in range(200)]))
            (share / "ANLZ0000.EXT").write_bytes(anlz(rp.pssi_tag([(1, 1)], 200)))
            files = (share / "ANLZ0000.DAT", share / "ANLZ0000.EXT")
            phrases = [Phrase(0.0, 15.95, "INTRO"), Phrase(15.95, 48.0, "CHORUS")]   # nearer beat 32 (15.75 s)
            with mock.patch.object(rp, "_analysis_files", return_value=files), \
                    mock.patch.object(rp, "running", return_value=False), \
                    mock.patch.object(rp, "time_offset", return_value=0.0):
                self.assertEqual(rp.read_phrases(rp.plan("a.mp3", phrases).new)[3], [(1, 1), (32, 9)])
            with mock.patch.object(rp, "_analysis_files", return_value=files), \
                    mock.patch.object(rp, "running", return_value=False), \
                    mock.patch.object(rp, "time_offset", return_value=0.1):
                self.assertEqual(rp.read_phrases(rp.plan("a.mp3", phrases).new)[3], [(1, 1), (33, 9)])


if __name__ == "__main__":
    unittest.main()
