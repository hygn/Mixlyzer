import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from core.tags import writer as tw
from core.library.db import LibraryDB, TrackRow

AUDIO = (0.3 * np.sin(np.linspace(0, 200 * np.pi, 22050))).astype(np.float32)
VALUES = {"title": "テスト ☆ 제목", "artist": "Ａｒｔｉｓｔ", "album": "Album", "comment": "c1\nc2", "bpm": 174.5,
          "key": "F#m"}
# the app's own FFmpeg reads (as the decoder does), another makes the MP4 files (ffmpeg_fixtures)
from ffmpeg_fixtures import APP_FFMPEG, MAKER  # noqa: E402


def ss(n: int) -> bytes:
    return bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])


def id3_frame(fid: bytes, data: bytes) -> bytes:
    return fid + len(data).to_bytes(4, "big") + b"\x00\x00" + data


MP3_FRAMES = (bytes([0xFF, 0xFB, 0x90, 0x64]) + bytes(413)) * 20


def mp3(body: bytes, trailer: bytes = b"") -> bytes:
    return b"ID3\x03\x00\x00" + ss(len(body)) + body + MP3_FRAMES + trailer


class TagWriterTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def roundtrip(self, path: Path, audio_from) -> None:
        """Every field written where the format keeps it, read back, the audio the same; then fields removed,
        the others kept."""
        before = audio_from(path)
        tw.write_tags(path, VALUES)
        got = tw.read_tags(path)
        expect = {**{k: str(v) for k, v in VALUES.items()}, "bpm": "174.5"}
        if tw.tag_format(path) == "mp4":
            expect["bpm"] = "174"
        self.assertEqual({k: got.get(k) for k in expect}, expect)
        self.assertEqual(audio_from(path), before)
        tw.write_tags(path, {"comment": "", "key": ""})
        found = tw.read_spellings(path)
        for places in tw.targets(tw.tag_format(path), ["comment", "key"]).values():
            for spelling in places:
                self.assertNotIn(spelling, found)
        self.assertEqual(tw.read_tags(path)["title"], VALUES["title"])
        self.assertEqual(audio_from(path), before)
        self.assertEqual(list(self.dir.glob(".mixlyzer-tags-*")), [])

    def sf_audio(self, path: Path) -> bytes:
        return sf.read(path, dtype="float32")[0].tobytes()

    def test_flac_wav_aiff(self):
        for name, fmt in (("a.flac", "FLAC"), ("a.wav", "WAV"), ("a.aiff", "AIFF")):
            path = self.dir / name
            sf.write(path, AUDIO, 22050, format=fmt)
            with self.subTest(fmt):
                self.roundtrip(path, self.sf_audio)

    def test_flac_grows_beyond_padding_and_back_in_place(self):
        path = self.dir / "a.flac"
        sf.write(path, AUDIO, 22050, format="FLAC")
        before = self.sf_audio(path)
        tw.write_tags(path, {"comment": "x" * 50_000})
        size = path.stat().st_size
        tw.write_tags(path, {"comment": "short"})
        self.assertEqual(path.stat().st_size, size)   # in the padding left the first time
        self.assertEqual(tw.read_tags(path)["comment"], "short")
        self.assertEqual(self.sf_audio(path), before)

    def test_written_where_the_value_came_from(self):
        # WAV: the artist read from the ID3 chunk goes back there; INFO (the format's own place) too
        path = self.dir / "a.wav"
        sf.write(path, AUDIO, 22050, format="WAV")
        tw.write_tags(path, {"artist": "Orchestra"}, {"artist": ["id3:TPE1"]})
        sources = tw.tag_sources(path, {"title": "", "artist": "Orchestra", "album": "", "comment": ""})
        self.assertEqual(sources["artist"], ["info:IART", "id3:TPE1"])
        self.assertEqual(sources["title"], [])
        # a source another field's (an earlier version's: FLAC's PERFORMER, MP3's album artist): the artist's own
        path = self.dir / "a.flac"
        sf.write(path, AUDIO, 22050, format="FLAC")
        tw.write_tags(path, {"artist": "Orchestra"}, {"artist": ["vorbis:PERFORMER"]})
        found = tw.read_spellings(path)
        self.assertEqual(found["vorbis:ARTIST"], ["Orchestra"])
        self.assertNotIn("vorbis:PERFORMER", found)

    def test_a_source_the_format_lacks_goes_to_its_default_places(self):
        path = self.dir / "a.wav"   # the file was a FLAC once: its sources say PERFORMER
        sf.write(path, AUDIO, 22050, format="WAV")
        self.assertEqual(tw.targets("wav", ["artist"], {"artist": ["vorbis:PERFORMER"]})["artist"],
                         ("info:IART", "id3:TPE1"))
        tw.write_tags(path, {"artist": "A"}, {"artist": ["vorbis:PERFORMER"]})
        found = tw.read_spellings(path)
        self.assertEqual((found["info:IART"], found["id3:TPE1"]), (["A"], ["A"]))

    def test_mp3_keeps_other_frames_and_the_audio_bytes(self):
        other = id3_frame(b"GEOB", b"\x00x\x00\x00Serato Markers2\x00" + bytes(range(256)) * 4)
        txxx = id3_frame(b"TXXX", b"\x00comment\x00ffmpeg's comment")
        album_artist = id3_frame(b"TPE2", b"\x00Album Artist")
        path = self.dir / "a.mp3"
        path.write_bytes(mp3(other + txxx + album_artist + bytes(64)))
        tw.write_tags(path, {"comment": "c"})   # no source: the comment's copies the file has (FFmpeg's TXXX)
        found = tw.read_spellings(path)
        self.assertEqual(found["id3:TXXX:comment"], ["c"])
        self.assertEqual(found["id3:COMM"], ["c"])   # and ID3's own comment, which DJ software reads
        self.roundtrip(path, lambda p: p.read_bytes()[-len(MP3_FRAMES):])
        found = tw.read_spellings(path)
        self.assertNotIn("id3:TXXX:comment", found)   # emptied with its copies
        self.assertIn(other, path.read_bytes())
        # the artist is TPE1's: the album artist (another field) is left, also when the artist is emptied
        tw.write_tags(path, {"artist": "A"}, {"artist": ["id3:TPE1"]})
        tw.write_tags(path, {"artist": ""}, {"artist": ["id3:TPE1"]})
        found = tw.read_spellings(path)
        self.assertNotIn("id3:TPE1", found)
        self.assertEqual(found["id3:TPE2"], ["Album Artist"])
        # a source the album artist (an earlier version read the artist from it): the artist written to TPE1
        tw.write_tags(path, {"artist": "AA"}, {"artist": ["id3:TPE2"]})
        found = tw.read_spellings(path)
        self.assertEqual((found["id3:TPE1"], found["id3:TPE2"]), (["AA"], ["Album Artist"]))

    def test_a_value_read_from_id3v1_goes_to_id3v2(self):
        v1 = b"TAG" + b"v1 title".ljust(30, b"\x00") + bytes(64) + b"v1 comment".ljust(30, b"\x00") + b"\x00"
        path = self.dir / "a.mp3"
        path.write_bytes(mp3(id3_frame(b"TPE1", b"\x00A") + bytes(32), v1))
        sources = tw.tag_sources(path, {"title": "v1 title", "artist": "A", "album": "", "comment": "v1 comment"})
        self.assertEqual((sources["title"], sources["comment"]), (["id3v1:title"], ["id3v1:comment"]))
        tw.write_tags(path, {"title": "長いタイトル", "comment": "c"}, sources)
        found = tw.read_spellings(path)
        self.assertEqual((found["id3:TIT2"], found["id3:COMM"]), (["長いタイトル"], ["c"]))
        self.assertEqual(found["id3v1:title"], ["v1 title"])   # ID3v1 is not written
        self.assertTrue(path.read_bytes().endswith(v1))

    def test_unsupported_and_damaged_files_stay(self):
        cases = {
            "a.ogg": b"OggS" + bytes(100),
            "v22.mp3": b"ID3\x02\x00\x00" + ss(20) + bytes(20) + bytes([0xFF, 0xFB]) + bytes(100),
            "bad.mp3": b"ID3\x03\x00\x00" + ss(30) + b"tit2" + bytes(26) + bytes([0xFF, 0xFB]) + bytes(100),
            "cut.flac": b"fLaC" + bytes([0x00, 0x00, 0x00, 0x22]) + bytes(10),
        }
        for name, data in cases.items():
            path = self.dir / name
            path.write_bytes(data)
            with self.subTest(name):
                with self.assertRaises(tw.TagWriteError):
                    tw.write_tags(path, VALUES)
                self.assertEqual(path.read_bytes(), data)
        self.assertIsNone(tw.tag_format(self.dir / "a.ogg"))
        self.assertIsNone(tw.tag_format(self.dir / "v22.mp3"))

    @unittest.skipUnless(APP_FFMPEG and MAKER, "an FFmpeg makes the MP4 files, the app's reads them")
    def test_mp4_moov_first_and_last(self):
        def ff_audio(p: Path) -> bytes:
            return subprocess.run([str(APP_FFMPEG), "-v", "error", "-i", str(p), "-f", "f32le", "-"],
                                  capture_output=True, check=True).stdout

        for flags in ([], ["-movflags", "+faststart"]):
            path = self.dir / ("fast.m4a" if flags else "end.m4a")
            subprocess.run([str(MAKER), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", "-c:a", "aac",
                            *flags, "-metadata", "title=old", str(path)], check=True)
            with self.subTest(path.name):
                self.roundtrip(path, ff_audio)
                tw.write_tags(path, {"comment": "y" * 20_000})   # moov grows: the offsets follow
                self.assertEqual(tw.read_tags(path)["comment"], "y" * 20_000)
                self.assertEqual(ff_audio(path), ff_audio(path))


    @unittest.skipUnless(MAKER, "an FFmpeg makes the MP4 file")
    def test_the_formats_own_place_written_too(self):
        # a store's M4A (mora's): ©cmt a space, the credits in desc. The comment is ©cmt as written (the one rekordbox
        # reads, and other players), the description its own field; a comment written goes to ©cmt alone
        path = self.dir / "store.m4a"
        subprocess.run([str(MAKER), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac",
                        "-metadata", "comment= ", "-metadata", "description=JASRAC / ASOBINOTES", str(path)],
                       check=True)
        read = tw.read_fields(path)
        self.assertEqual((read["comment"], read["description"]), (" ", "JASRAC / ASOBINOTES"))
        sources = tw.tag_sources(path, {"title": "", "artist": "", "album": "", "comment": " "})
        self.assertEqual(sources["comment"], ["mp4:©cmt"])
        new = "JASRAC / ASOBINOTES [ヴヴヴ OP]"
        self.assertEqual(tw.planned_writes(path, {"comment": new}, sources)["comment"],
                         [("mp4:©cmt", "©cmt", [" "], [new], "source")])
        # the places chosen only (the confirmation's checks): a field without a place not written
        tw.write_tags(path, {"comment": new, "title": "ヴヴヴ"}, sources, places={"comment": ["mp4:©cmt"]})
        found = tw.read_spellings(path)
        self.assertEqual((found["mp4:©cmt"], found["mp4:desc"]), ([new], ["JASRAC / ASOBINOTES"]))
        self.assertNotIn("mp4:©nam", found)
        self.assertTrue(all(now == after for _s, _n, now, after, _k
                            in tw.planned_writes(path, {"comment": new}, sources)["comment"]))


class SeratoTagTests(unittest.TestCase):
    """Serato's beatgrid and hot cues in each format (an ID3 GEOB frame in MP3, WAV and AIFF; base64 after its
    header in FLAC's comment and MP4's freeform item), read back as written; the old Markers_ emptied; the other
    tags and the audio as they were."""
    BEATGRID = b"\x01\x00\x00\x00\x00\x01" + struct.pack(">ff", 0.7148, 174.0) + b"\x00"
    MARKERS = b"\x01\x01" + b"AQFCUE\nAAA" + b"\x00" * 460

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def files(self) -> list[Path]:
        out = []
        for name, fmt in (("a.flac", "FLAC"), ("a.wav", "WAV"), ("a.aiff", "AIFF")):
            sf.write(self.dir / name, AUDIO, 22050, format=fmt)
            out.append(self.dir / name)
        (self.dir / "a.mp3").write_bytes(mp3(id3_frame(b"TIT2", b"\x00old") + bytes(32)))
        out.append(self.dir / "a.mp3")
        if MAKER:
            subprocess.run([str(MAKER), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac",
                            str(self.dir / "a.m4a")], check=True)
            out.append(self.dir / "a.m4a")
        return out

    def test_each_format(self):
        for path in self.files():
            with self.subTest(path.suffix):
                tw.write_tags(path, {"title": "ヴヴヴ"})
                before = tw.read_tags(path)
                tw.write_tags(path, {"serato_beatgrid": self.BEATGRID, "serato_markers": self.MARKERS})
                got = tw.read_tags(path)
                self.assertEqual(got["serato_beatgrid"].encode("latin-1"), self.BEATGRID)
                self.assertEqual(got["serato_markers"].encode("latin-1"), self.MARKERS)
                self.assertEqual(got["title"], before["title"])
                # the old Markers_ written (as another program would), then emptied with the new ones
                tw.write_tags(path, {"serato_markers_old": b"\x02\x05" + bytes(10)})
                self.assertIn("serato_markers_old", tw.read_tags(path))
                tw.write_tags(path, {"serato_markers_old": ""})
                got = tw.read_tags(path)
                self.assertNotIn("serato_markers_old", got)
                self.assertEqual(got["serato_markers"].encode("latin-1"), self.MARKERS)
                # Serato's own Tempo Map (as its analysis writes it), emptied with a beatgrid written
                tw.write_tags(path, {"serato_tempo_map": b"\x02\x00\x00\x01" + bytes(45)})
                self.assertIn("serato_tempo_map", tw.read_tags(path))
                tw.write_tags(path, {"serato_beatgrid": self.BEATGRID, "serato_tempo_map": ""})
                got = tw.read_tags(path)
                self.assertNotIn("serato_tempo_map", got)
                self.assertEqual(got["serato_beatgrid"].encode("latin-1"), self.BEATGRID)

    def test_the_places(self):
        names = {path.suffix: [p[1] for p in tw.planned_writes(path, {"serato_beatgrid": self.BEATGRID})
                               ["serato_beatgrid"]] for path in self.files()}
        self.assertEqual(names[".mp3"], ["GEOB:Serato BeatGrid"])
        self.assertEqual(names[".flac"], ["SERATO_BEATGRID"])
        if MAKER:
            self.assertEqual(names[".m4a"], ["----:com.serato.dj:beatgrid"])


def apic(ptype: int, image: bytes) -> bytes:
    return id3_frame(b"APIC", b"\x00image/jpeg\x00" + bytes([ptype]) + b"\x00" + image)


def flac_with_picture(path: Path, mime: bytes, image: bytes) -> None:
    """A FLAC file with a PICTURE block (front cover) right after its STREAMINFO."""
    sf.write(path, AUDIO, 22050, format="FLAC")
    data = bytearray(path.read_bytes())
    last = data[4] & 0x80
    data[4] &= 0x7F
    body = ((3).to_bytes(4, "big") + len(mime).to_bytes(4, "big") + mime + (0).to_bytes(4, "big") + bytes(16)
            + len(image).to_bytes(4, "big") + image)
    block = bytes([6 | last]) + len(body).to_bytes(3, "big") + body
    path.write_bytes(bytes(data[:42]) + block + bytes(data[42:]))


class TagReaderTests(unittest.TestCase):
    """The analysis's own tag and picture readers (no native tag library parses an outside file)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_levels_values_joined_and_kept_as_written(self):
        path = self.dir / "a.mp3"
        path.write_bytes(mp3(id3_frame(b"TPE1", b"\x03A") + id3_frame(b"TPE1", b"\x03B")
                             + id3_frame(b"TIT2", b"\x03X / Y")))
        self.assertEqual(tw.read_fields(path), {"artist": "A / B", "title": "X / Y"})

    def test_values_as_written_and_no_field_for_another(self):
        # an artist set to a space on purpose (full-width or not): kept as written (shown blank), as TagLib, mutagen
        # and the players on them keep it; the album artist is its own field, never read for the artist
        path = self.dir / "a.mp3"
        path.write_bytes(mp3(id3_frame(b"TPE1", b"\x03\xe3\x80\x80") + id3_frame(b"TPE2", b"\x03Album Artist")))
        self.assertEqual(tw.read_fields(path), {"artist": "　", "album_artist": "Album Artist"})
        path.write_bytes(mp3(id3_frame(b"TPE1", b"\x03 A ")))
        self.assertEqual(tw.read_fields(path)["artist"], " A ")
        path.write_bytes(mp3(id3_frame(b"TPE2", b"\x03Album Artist")))        # no artist: none
        self.assertNotIn("artist", tw.read_fields(path))
        # a format FFmpeg reads
        from core.tags import reader
        with mock.patch.object(reader, "read_metadata",
                               return_value={"artist": "　", "album_artist": "Album Artist", "title": "x"}):
            fields = reader._file_fields(str(self.dir / "a.ogg"))
            self.assertEqual((fields["artist"], fields["album_artist"]), ("　", "Album Artist"))
        with mock.patch.object(reader, "read_metadata", return_value={"performer": "P", "album_artist": "AA"}):
            self.assertNotIn("artist", reader._file_fields(str(self.dir / "a.ogg")))

    def test_the_standard_fields(self):
        from core.tags.reader import standard_columns
        path = self.dir / "a.mp3"
        frames = [(b"TPE2", "Album Artist"), (b"TRCK", "3/12"), (b"TPOS", "1/2"), (b"TDRC", "2019-04-03"),
                  (b"TCON", "(145)"), (b"TCOM", "C"), (b"TIT1", "G"), (b"TPUB", "L"), (b"TPE4", "R"),
                  (b"TSRC", "JPXX01900001")]
        path.write_bytes(mp3(b"".join(id3_frame(fid, b"\x03" + text.encode()) for fid, text in frames)))
        read = tw.read_fields(path)
        self.assertEqual({f: read.get(f) for f in ("album_artist", "track", "disc", "date", "genre", "isrc")},
                         {"album_artist": "Album Artist", "track": "3/12", "disc": "1/2", "date": "2019-04-03",
                          "genre": "Anime", "isrc": "JPXX01900001"})
        columns = standard_columns(read)
        self.assertEqual((columns["track_no"], columns["track_total"], columns["disc_no"], columns["disc_total"]),
                         (3, 12, 1, 2))
        self.assertEqual((columns["composer"], columns["grouping"], columns["label"], columns["remixer"]),
                         ("C", "G", "L", "R"))
        self.assertEqual(columns["description"], "")
        # FLAC: the totals in their own fields, foobar2000's "ALBUM ARTIST"
        path = self.dir / "a.flac"
        sf.write(path, AUDIO, 22050, format="FLAC")
        found ={"vorbis:TRACKNUMBER": ["03"], "vorbis:TOTALTRACKS": ["12"], "vorbis:ALBUM ARTIST": ["AA"],
                 "vorbis:GENRE": ["Rock"]}
        with mock.patch.object(tw, "read_spellings", return_value=found), \
                mock.patch.object(tw, "tag_format", return_value="flac"):
            read = tw.read_fields(path)
        columns = standard_columns(read)
        self.assertEqual((columns["track_no"], columns["track_total"], columns["album_artist"], columns["genre"]),
                         (3, 12, "AA", "Rock"))
        self.assertEqual(standard_columns({"track": "A1", "disc": "0"})["track_no"], None)   # a side's, none

    @unittest.skipUnless(MAKER, "an FFmpeg makes the MP4 file")
    def test_the_standard_fields_of_mp4(self):
        path = self.dir / "a.m4a"
        subprocess.run([str(MAKER), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac",
                        "-metadata", "album_artist=AA", "-metadata", "track=3/12", "-metadata", "disc=1/2",
                        "-metadata", "date=2019", "-metadata", "genre=Anime", "-metadata", "composer=C",
                        "-metadata", "grouping=G", str(path)], check=True)
        read = tw.read_fields(path)
        self.assertEqual({f: read.get(f) for f in ("album_artist", "track", "disc", "date", "genre", "composer",
                                                   "grouping")},
                         {"album_artist": "AA", "track": "3/12", "disc": "1/2", "date": "2019", "genre": "Anime",
                          "composer": "C", "grouping": "G"})

    def test_genres_by_number(self):
        from core.tags.genres import genre_name
        self.assertEqual([genre_name(t) for t in ("(17)", "17", "(145)", "(17)Rock 'n' Roll", "Anison", "(999)")],
                         ["Rock", "Rock", "Anime", "Rock 'n' Roll", "Anison", "(999)"])

    def test_pictures_front_cover_first_whatever_the_mime(self):
        path = self.dir / "a.mp3"
        path.write_bytes(mp3(apic(0, b"\xff\xd8\xffother") + apic(3, b"\xff\xd8\xfffront")))
        self.assertEqual(tw.read_picture(path), b"\xff\xd8\xfffront")
        path = self.dir / "a.flac"
        flac_with_picture(path, b"application/jpg", b"\xff\xd8\xffcover")   # a MIME FFmpeg does not take
        self.assertEqual(tw.read_picture(path), b"\xff\xd8\xffcover")
        self.assertEqual(tw.read_tags(path), {})

    def test_a_compressed_frame_unpacking_too_far_is_not_read(self):
        import time
        import zlib
        bomb = zlib.compress(b"\x03" + b"a" * (100 << 20), 9)
        frame = b"TIT2" + ss(len(bomb)) + b"\x00\x08" + bomb   # v2.4: compressed
        path = self.dir / "bomb.mp3"
        path.write_bytes(b"ID3\x04\x00\x00" + ss(len(frame)) + frame + MP3_FRAMES)
        start = time.perf_counter()
        self.assertNotIn("id3:TIT2", tw.read_spellings(path))
        self.assertLess(time.perf_counter() - start, 5.0)

    def test_ffmetadata(self):
        from analyzer.audio.decoder import _ffmetadata
        bs = chr(92)
        text = (f";FFMETADATA1\ntitle=a{bs}=b{bs};c{bs}#d{bs}{bs}e\ncomment=line1{bs}\nline2\n; a comment\n"
                "#another\n[STREAM]\ntitle=not global\n")
        self.assertEqual(_ffmetadata(text), {"title": f"a=b;c#d{bs}e", "comment": "line1\nline2"})
        self.assertEqual(_ffmetadata("not metadata"), {})
        # a tag of no name: its value read as written (a ; in it no comment), the next line's tag its own
        self.assertEqual(_ffmetadata(";FFMETADATA1\n=;x\ntitle=Song\n"), {"": ";x", "title": "Song"})


class TagSourceStoreTests(unittest.TestCase):
    def test_sources_kept_cleared_with_the_file_and_the_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = LibraryDB(str(Path(tmp) / "library.db"))
            db.connect()
            try:
                uid = str(uuid4())
                db.upsert_many([TrackRow(uid=uid, path=str(Path(tmp) / "a.flac"), title="T")])
                db.set_tag_sources(uid, {"title": [], "artist": ["vorbis:PERFORMER", "vorbis:ARTIST"]})
                self.assertEqual(db.tag_sources(uid), {"artist": ["vorbis:PERFORMER", "vorbis:ARTIST"], "title": []})
                db.set_tag_sources(uid, {"artist": ["vorbis:ARTIST"]})   # the other fields as they are
                self.assertEqual(db.tag_sources(uid), {"artist": ["vorbis:ARTIST"], "title": []})
                other = Path(tmp) / "b.m4a"
                other.write_bytes(b"x")
                db.set_path(uid, str(other))   # another file: found again
                self.assertEqual(db.tag_sources(uid), {})
                db.set_tag_sources(uid, {"title": ["mp4:titl"]})
                db.delete_tracks([uid])
                count = db.conn.execute("SELECT COUNT(*) FROM track_tag_sources").fetchone()[0]
                self.assertEqual(count, 0)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
