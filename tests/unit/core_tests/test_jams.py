"""third_party.jams: a track's marks as a JAMS document (JAMS-mxl-sbx1), checked against JAMS 0.3's schema as its
text states it (every observation's four fields, times not negative, each namespace's values: beat a number, tempo a
BPM with a confidence 0-1, key_mode its pattern, segment_open a string) and the extension's own parts: the beats'
places in their bars (a pickup counted back from the first downbeat, a junction's short bar), the keys spelled as
their signatures, a ramp's end BPM beside its row, the phrases without UNASSIGNED, the CUE points and JumpCUEs as
blobs, each time exactly as the library stores it (a float32 mark widened, equal to the beat it sits on), the
file's identity in the sandbox, the text ASCII."""
import hashlib
import json
import math
import re
import unittest
from pathlib import Path

import numpy as np

from analyzer.audio.decoder import AudioPacketHash
from analyzer.music.marks import CuePoint, JumpCue, JumpCueGroup, Phrase
from core.marks.phrases import UNASSIGNED
from analyzer.music.beat_geometry import downbeat_beat_indices
from analyzer.music.tempo_rows import rebuild_grid_from_segments
from third_party.jams import FORMAT, MAX_TEXT_BYTES, SANDBOX, JamsFormatError, beat_positions, jams_document, \
    read_any_jams, \
    jams_text, key_mode_value, read_jams

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "example.jams"

# key_mode's value pattern as JAMS 0.3's namespace states it
KEY_MODE = re.compile(r"^N|([A-G][b#]?)(:(major|minor|ionian|dorian|phrygian|lydian|mixolydian|aeolian|locrian))?$")
AUDIO = AudioPacketHash("ab" * 32, 1234, "flac", 44100, "stereo", "n7.1-test")


def document(**changes) -> dict:
    marks = dict(
        beats=0.5 * np.arange(1, 20),                                   # 120 BPM from 0.5 s
        tempo_segments=np.asarray([[0.0, 8.0, 120.0, 1.5, 4.0, 120.0],   # its first downbeat the 3rd beat
                                   [8.0, 10.0, 120.0, 8.0, 3.0, 132.0]]),
        key_segments=np.asarray([[1.0, 0.0, 0.0, 6.0], [10.0, 1.0, 6.0, 10.0], [3.0, 1.0, np.nan, 11.0]]),
        phrases=[Phrase(0.0, 1.5, UNASSIGNED), Phrase(1.5, 5.5, "INTRO"), Phrase(5.5, 10.0, "CHORUS")],
        cue_points=[CuePoint(5.5, "CHORUS", "drop", 0)],
        jump_cues=[JumpCueGroup((JumpCue("A", "", 1.5, 3.5, 1.5), JumpCue("B", "last", 5.5, 9.5, 5.5)), 1)],
        duration_sec=10.5, title="ヴヴヴ", artist="アーティスト", album="", path="C:/music/ヴヴヴ.flac",
        file_size=99, uid="0f8fad5b-d9cb-469f-a165-70867728950e", audio=AUDIO, total_samples=463050,
        app_version="0.1.0")
    marks.update(changes)
    return jams_document(**marks)


def example_document() -> dict:
    """examples/example.jams, a made-up track: 128 BPM from a pickup beat, its last chorus speeding up to 140 BPM
    and a semitone up; phrases, two CUE points (mix in, mix out) and a JumpCUE pair, the first chorus to the last.
    Written again by ``uv run python -m tests.unit.core_tests.test_jams --example``."""
    period = 60.0 / 128.0
    rows = np.asarray([[0.0, 129 * period, 128.0, period, 4.0, 128.0],
                       [129 * period, 96.0, 128.0, 129 * period, 4.0, 140.0]])
    beats = rebuild_grid_from_segments(rows)
    b = [float(t) for t in beats]
    phrases = [Phrase(b[1], b[33], "INTRO"), Phrase(b[33], b[65], "VERSE"), Phrase(b[65], b[97], "CHORUS"),
               Phrase(b[97], b[129], "INTERLUDE"), Phrase(b[129], b[193], "CHORUS"), Phrase(b[193], 96.0, "OUTRO")]
    return jams_document(
        beats=beats, tempo_segments=rows,
        key_segments=np.asarray([[6.0, 1.0, 0.0, b[129]], [7.0, 1.0, b[129], 96.0]]),
        phrases=phrases,
        cue_points=[CuePoint(b[1], "Mix in", "", 0), CuePoint(b[193], "Mix out", "", 0)],
        jump_cues=[JumpCueGroup((JumpCue("A", "first chorus", b[65], b[97], b[65]),
                                 JumpCue("B", "last chorus", b[129], b[193], b[129])), 2)],
        duration_sec=96.0, title="Example", artist="Mixlyzer", album="", path=None, file_size=0, uid=None,
        audio=AudioPacketHash(hashlib.sha256(b"no audio: a made-up track").hexdigest(), 0, "flac", 44100, "stereo",
                              "n7.1"),
        total_samples=96 * 44100, app_version="0.1.0")


def annotation(doc: dict, namespace: str, kind: str | None = None) -> dict:
    found = [a for a in doc["annotations"] if a["namespace"] == namespace
             and (kind is None or a.get("sandbox", {}).get(SANDBOX, {}).get("kind") == kind)]
    assert len(found) == 1, (namespace, kind)
    return found[0]


class SchemaTests(unittest.TestCase):
    def test_jams_shape_and_namespaces(self):
        doc = document()
        self.assertEqual(set(doc), {"file_metadata", "annotations", "sandbox"})
        meta = doc["file_metadata"]
        self.assertRegex(meta["jams_version"], r"^[0-9]\.[0-9]\.[0-9]$")
        self.assertEqual((meta["title"], meta["release"], meta["duration"]), ("ヴヴヴ", "", 10.5))
        for a in doc["annotations"]:
            self.assertTrue({"annotation_metadata", "data", "namespace"} <= set(a))
            self.assertEqual(a["annotation_metadata"]["annotation_tools"], "Mixlyzer 0.1.0")
            for o in a["data"]:
                self.assertEqual(set(o), {"time", "duration", "value", "confidence"})
                self.assertGreaterEqual(o["time"], 0.0)
                self.assertGreaterEqual(o["duration"], 0.0)
        self.assertTrue(all(isinstance(o["value"], int) for o in annotation(doc, "beat")["data"]))
        for o in annotation(doc, "tempo")["data"]:
            self.assertGreater(o["value"], 0)
            self.assertTrue(0.0 <= o["confidence"] <= 1.0)
        for o in annotation(doc, "key_mode")["data"]:
            self.assertRegex(o["value"], KEY_MODE)
        self.assertTrue(all(isinstance(o["value"], str) for o in annotation(doc, "segment_open")["data"]))

    def test_text_is_ascii_json_without_nan(self):
        text = jams_text(document())
        self.assertTrue(text.isascii())

        def refuse(name):
            raise AssertionError(f"{name} in the JSON")
        self.assertEqual(json.loads(text, parse_constant=refuse)["file_metadata"]["title"], "ヴヴヴ")


class MarksTests(unittest.TestCase):
    def test_beats_in_their_bars(self):
        beats = annotation(document(), "beat")["data"]
        # the pickup (0.5, 1.0) counted back from the downbeat at 1.5; at the junction a bar of one beat (7.5), then
        # the second row's bars of 3 from 8.0
        self.assertEqual([o["value"] for o in beats],
                         [3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 1, 2, 3, 1])
        self.assertEqual([o["time"] for o in beats][:3], [0.5, 1.0, 1.5])
        self.assertEqual(beat_positions(np.empty(0), None).size, 0)

    def test_tempo_rows_with_their_end_bpm(self):
        tempo = annotation(document(), "tempo")
        self.assertEqual([(o["time"], o["duration"], o["value"]) for o in tempo["data"]],
                         [(0.0, 8.0, 120.0), (8.0, 2.0, 120.0)])
        self.assertEqual(tempo["sandbox"][SANDBOX], {"bpm_end": [120.0, 132.0], "inizio": [1.5, 8.0],
                                                     "beats_per_bar": [4, 3]})

    def test_keys_spelled_as_their_signatures(self):
        keys = annotation(document(), "key_mode")["data"]
        self.assertEqual([(o["time"], o["value"]) for o in keys], [(0.0, "Db:major"), (6.0, "Bb:minor")])  # NaN out
        names = [key_mode_value(p, m) for m in (False, True) for p in range(12)]
        self.assertEqual(names, ["C:major", "Db:major", "D:major", "Eb:major", "E:major", "F:major", "F#:major",
                                 "G:major", "Ab:major", "A:major", "Bb:major", "B:major",
                                 "C:minor", "C#:minor", "D:minor", "D#:minor", "E:minor", "F:minor", "F#:minor",
                                 "G:minor", "G#:minor", "A:minor", "Bb:minor", "B:minor"])

    def test_phrases_without_unassigned(self):
        phrases = annotation(document(), "segment_open")["data"]
        self.assertEqual([(o["time"], o["duration"], o["value"]) for o in phrases],
                         [(1.5, 4.0, "INTRO"), (5.5, 4.5, "CHORUS")])

    def test_cues_as_blobs(self):
        doc = document()
        (cue,) = annotation(doc, "blob", "cue_points")["data"]
        self.assertEqual((cue["time"], cue["duration"]), (5.5, 0.0))
        self.assertEqual(cue["value"], {"name": "CHORUS", "comment": "drop", "color": "#ff2828"})
        jumps = annotation(doc, "blob", "jump_cues")["data"]
        self.assertEqual([o["time"] for o in jumps], [1.5, 5.5])
        self.assertEqual(jumps[1]["value"], {"slot": "B", "name": "last", "group": 0, "color": "#0099cc",
                                             "passage": [5.5, 9.5]})

    def test_times_exactly_as_stored(self):
        # a phrase and a JumpCUE on a beat whose float64 is a float32's (as the library has them), a CUE point and
        # a passage's end edited in the deck (float64) written as saving stores them (float32)
        start = float(np.float32(1.306975))
        end, cue = 16.075950123456, 88.960311234567
        doc = document(beats=np.asarray([start, 1.7685058520316548]), phrases=[Phrase(start, end, "INTRO")],
                       cue_points=[CuePoint(cue)],
                       jump_cues=[JumpCueGroup((JumpCue("A", "", start, end, start),), 0)])
        text = json.loads(jams_text(doc))      # as a JSON reader takes them (float64)
        beat = annotation(text, "beat")["data"][0]["time"]
        (phrase,) = annotation(text, "segment_open")["data"]
        (jump,) = annotation(text, "blob", "jump_cues")["data"]
        self.assertEqual(annotation(text, "beat")["data"][1]["time"], 1.7685058520316548)   # float64 in full
        self.assertEqual(phrase["time"], beat)                       # on the beat, the very value
        self.assertEqual(jump["time"], beat)
        self.assertEqual(jump["value"]["passage"][1], float(np.float32(end)))
        self.assertEqual(annotation(text, "blob", "cue_points")["data"][0]["time"], float(np.float32(cue)))
        self.assertEqual(phrase["duration"], float(np.float32(end)) - start)

    def test_the_file_identified(self):
        mx = document()["sandbox"][SANDBOX]
        self.assertEqual(mx["format"], FORMAT)
        self.assertEqual(mx["uid"], "0f8fad5b-d9cb-469f-a165-70867728950e")
        self.assertEqual(mx["file"], {"path": "C:/music/ヴヴヴ.flac", "size": 99, "audio": {
            "packets_sha256": "ab" * 32, "packets_bytes": 1234, "codec": "flac", "sample_rate": 44100,
            "channels": "stereo", "samples": 463050, "ffmpeg": "n7.1-test"}})
        self.assertIsNone(document(total_samples=None)["sandbox"][SANDBOX]["file"]["audio"]["samples"])

    def test_path_and_uid_left_out(self):
        mx = document(path=None, uid=None)["sandbox"][SANDBOX]
        self.assertNotIn("uid", mx)
        self.assertNotIn("path", mx["file"])
        self.assertEqual(mx["file"]["audio"]["packets_sha256"], "ab" * 32)

    def test_a_track_without_marks(self):
        doc = document(beats=np.empty(0), tempo_segments=np.empty((0, 6)), key_segments=np.empty((0, 4)),
                       phrases=[], cue_points=[], jump_cues=[])
        self.assertTrue(all(a["data"] == [] for a in doc["annotations"]))
        self.assertFalse(math.isnan(doc["file_metadata"]["duration"]))


class ReferenceReaderTests(unittest.TestCase):
    """examples/jams_mxl_sbx1.py, the format's reference reader, reads back what the writer writes."""

    def test_round_trip(self):
        from examples import jams_mxl_sbx1 as reader
        track = reader.parse(json.loads(jams_text(document())))
        self.assertEqual((track.title, track.artist, track.duration, track.app_version), ("ヴヴヴ", "アーティスト", 10.5,
                                                                                          "0.1.0"))
        self.assertEqual((track.uid, track.path, track.size), ("0f8fad5b-d9cb-469f-a165-70867728950e",
                                                               "C:/music/ヴヴヴ.flac", 99))
        self.assertEqual(track.audio, reader.AudioIdentity("ab" * 32, 1234, "flac", 44100, "stereo", 463050,
                                                           "n7.1-test"))
        self.assertEqual(track.beats[:3], (reader.Beat(0.5, 3), reader.Beat(1.0, 4), reader.Beat(1.5, 1)))
        self.assertEqual(track.downbeats, (1.5, 3.5, 5.5, 7.5, 8.0, 9.5))
        self.assertEqual(track.tempo, (reader.TempoRow(0.0, 8.0, 120.0, 120.0, 1.5, 4),
                                       reader.TempoRow(8.0, 10.0, 120.0, 132.0, 8.0, 3)))
        self.assertEqual([r.is_ramp for r in track.tempo], [False, True])
        self.assertEqual([(k.start, k.tonic, k.minor) for k in track.keys], [(0.0, "Db", False), (6.0, "Bb", True)])
        self.assertEqual(track.phrases, (reader.Phrase(1.5, 5.5, "INTRO"), reader.Phrase(5.5, 10.0, "CHORUS")))
        self.assertEqual(track.cue_points, (reader.CuePoint(5.5, "CHORUS", "drop", "#ff2828"),))
        self.assertEqual(track.jump_groups(), {0: (reader.JumpCue(1.5, "A", "", 0, "#0099cc", (1.5, 3.5)),
                                                   reader.JumpCue(5.5, "B", "last", 0, "#0099cc", (5.5, 9.5)))})
        bare = reader.parse(json.loads(jams_text(document(path=None, uid=None))))
        self.assertEqual((bare.uid, bare.path), (None, None))

    def test_the_standard_library_alone(self):
        import ast
        import sys
        from pathlib import Path
        source = Path(__file__).resolve().parents[3] / "examples" / "jams_mxl_sbx1.py"
        names = set()
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        self.assertEqual(names - set(sys.stdlib_module_names) - {"__future__"}, set())

    def test_another_programs_annotations_left_alone(self):
        from examples import jams_mxl_sbx1 as reader
        doc = json.loads(jams_text(document()))
        doc["annotations"].append({"namespace": "beat", "annotation_metadata": {"annotation_tools": "madmom"},
                                   "data": [{"time": 0.1, "duration": 0.0, "value": 1, "confidence": 0.5}]})
        self.assertEqual(len(reader.parse(doc).beats), 19)

    def test_other_files_refused(self):
        from examples import jams_mxl_sbx1 as reader
        doc = json.loads(jams_text(document()))
        plain = {k: v for k, v in doc.items() if k != "sandbox"}             # a JAMS file of another program
        for bad in (plain, {**doc, "sandbox": {SANDBOX: {**doc["sandbox"][SANDBOX], "format": "JAMS-mxl-sbx2"}}}):
            with self.assertRaises(reader.FormatError):
                reader.parse(bad)
        broken = json.loads(jams_text(document()))
        broken["annotations"][0]["data"][0]["time"] = -1.0
        with self.assertRaises(reader.FormatError):
            reader.parse(broken)


class ReadTests(unittest.TestCase):
    """read_jams: a JAMS-mxl-sbx1 file's marks in the forms the loaded track takes."""

    def test_the_marks_read_back(self):
        marks = read_jams(jams_text(document()))
        np.testing.assert_array_equal(marks.beats, 0.5 * np.arange(1, 20))
        np.testing.assert_array_equal(marks.tempo_segments, [[0.0, 8.0, 120.0, 1.5, 4.0, 120.0],
                                                             [8.0, 10.0, 120.0, 8.0, 3.0, 132.0]])
        np.testing.assert_array_equal(marks.key_segments, [[1.0, 0.0, 0.0, 6.0], [10.0, 1.0, 6.0, 10.0]])
        self.assertEqual(marks.phrases, (Phrase(1.5, 5.5, "INTRO"), Phrase(5.5, 10.0, "CHORUS")))
        self.assertEqual(marks.cue_points, (CuePoint(5.5, "CHORUS", "drop", 0),))
        self.assertEqual(marks.jump_cues, (JumpCueGroup((JumpCue("A", "", 1.5, 3.5, 1.5),
                                                         JumpCue("B", "last", 5.5, 9.5, 5.5)), 1),))
        self.assertEqual((marks.title, marks.artist, marks.album, marks.duration_sec, marks.app_version, marks.uid),
                         ("ヴヴヴ", "アーティスト", "", 10.5, "0.1.0", "0f8fad5b-d9cb-469f-a165-70867728950e"))
        self.assertEqual((marks.audio.packets_sha256, marks.audio.samples, marks.size, marks.path),
                         ("ab" * 32, 463050, 99, "C:/music/ヴヴヴ.flac"))
        self.assertEqual(read_jams(jams_text(document()).encode("utf-8")).beats.size, 19)

    def test_tempo_rows_exactly_as_written(self):
        """A short row at a junction, a row whose inizio lies before it: each row as it was, to the bit."""
        rows = np.asarray([[0.0, 6.0, 120.0, 0.0, 4.0, 120.0], [6.0, 7.2, 120.0, 6.0, 4.0, 120.0],
                           [7.2, 12.0, 120.0, 7.0, 3.0, 120.0]])
        beats = 0.5 * np.arange(24)
        marks = read_jams(jams_text(document(beats=beats, tempo_segments=rows, duration_sec=12.0)))
        np.testing.assert_array_equal(marks.tempo_segments, rows)

    def test_a_rows_end_its_neighbours_start(self):
        doc = json.loads(jams_text(document()))
        key = annotation(doc, "key_mode")["data"]
        key[0]["time"], key[0]["duration"] = 0.1, 0.30000000000000004 - 0.1   # 0.1 + its duration: not 0.3
        key[1]["time"] = 0.30000000000000004
        self.assertEqual(read_jams(json.dumps(doc)).key_segments[0, 3], 0.30000000000000004)

    def test_another_programs_annotations_left_alone(self):
        doc = json.loads(jams_text(document()))
        doc["annotations"].append({"namespace": "beat", "annotation_metadata": {"annotation_tools": "madmom"},
                                   "data": [{"time": 0.1, "duration": 0.0, "value": 1, "confidence": 0.5}]})
        self.assertEqual(read_jams(json.dumps(doc)).beats.size, 19)

    def test_other_files_refused(self):
        def changed(change) -> str:
            doc = json.loads(jams_text(document()))
            change(doc)
            return json.dumps(doc)

        def setitem(path, value):
            def change(doc):
                target = doc
                for key in path[:-1]:
                    target = target[key] if not callable(key) else key(target)
                target[path[-1]] = value
            return change
        beat = lambda doc: annotation(doc, "beat")["data"]
        bad = {
            "not JSON": "{",
            "NaN": jams_text(document()).replace('"duration": 10.5', '"duration": NaN'),
            "another program's JAMS": changed(lambda doc: doc.pop("sandbox")),
            "another format": changed(setitem(["sandbox", SANDBOX, "format"], "JAMS-mxl-sbx2")),
            "a negative time": changed(setitem([beat, 0, "time"], -1.0)),
            "beats out of order": changed(setitem([beat, 1, "time"], 0.25)),
            "a downbeat not the rows'": changed(setitem([beat, 3, "value"], 1)),
            "a key not a key": changed(setitem([lambda d: annotation(d, "key_mode")["data"], 0, "value"], "H:major")),
            "a label not a label": changed(setitem([lambda d: annotation(d, "segment_open")["data"], 0, "value"],
                                                   "DROP")),
            "two cues in a slot": changed(setitem([lambda d: annotation(d, "blob", "jump_cues")["data"], 1, "value",
                                                   "slot"], "A")),
            "a colour not a colour": changed(setitem([lambda d: annotation(d, "blob", "cue_points")["data"], 0,
                                                      "value", "color"], "red")),
            "a ramp without its end": changed(lambda d: annotation(d, "tempo")["sandbox"][SANDBOX]["bpm_end"].pop()),
            "a row without its inizio": changed(lambda d: annotation(d, "tempo")["sandbox"][SANDBOX].pop("inizio")),
            "a bar of 3.5 beats": changed(setitem([lambda d: annotation(d, "tempo")["sandbox"][SANDBOX],
                                                   "beats_per_bar", 0], 3.5)),
            "two beat annotations": changed(lambda d: d["annotations"].append(annotation(d, "beat"))),
            "too large": " " * (MAX_TEXT_BYTES + 1),
        }
        for name, text in bad.items():
            with self.subTest(name), self.assertRaises(JamsFormatError):
                read_jams(text)

    def test_what_the_file_lacks_not_there(self):
        """Annotations, tags, the length and the file left out: no marks of them, "" / 0 / None."""
        doc = json.loads(jams_text(document()))
        doc["annotations"] = [a for a in doc["annotations"] if a["namespace"] in ("beat", "tempo")]
        doc["file_metadata"] = {}
        del doc["sandbox"][SANDBOX]["file"], doc["sandbox"][SANDBOX]["uid"]
        marks = read_jams(json.dumps(doc))
        self.assertEqual(marks.beats.size, 19)
        self.assertEqual((marks.key_segments.shape, marks.phrases, marks.cue_points, marks.jump_cues),
                         ((0, 4), (), (), ()))
        self.assertEqual((marks.title, marks.artist, marks.album, marks.duration_sec), ("", "", "", 0.0))
        self.assertEqual((marks.uid, marks.path, marks.size, marks.audio), (None, None, None, None))

    def test_the_beatgrid_required(self):
        for left in ("beat", "tempo"):
            doc = json.loads(jams_text(document()))
            doc["annotations"] = [a for a in doc["annotations"] if a["namespace"] != left]
            with self.subTest(left), self.assertRaises(JamsFormatError):
                read_jams(json.dumps(doc))
        with self.assertRaises(JamsFormatError):
            read_jams(jams_text(document(beats=np.empty(0), tempo_segments=np.empty((0, 6)))))

    def test_a_colour_of_no_preset_the_first(self):
        doc = json.loads(jams_text(document()))
        annotation(doc, "blob", "cue_points")["data"][0]["value"]["color"] = "#123456"
        self.assertEqual(read_jams(json.dumps(doc)).cue_points[0].color_idx, 0)


def plain(*annotations, duration=30.0) -> dict:
    """Another program's JAMS document (no Mixlyzer sandbox), as the JAMS library writes one."""
    return {"file_metadata": {"title": "T", "artist": "A", "release": "", "duration": duration,
                              "identifiers": {}, "jams_version": "0.3.4"},
            "annotations": [{"namespace": ns, "annotation_metadata": {}, "sandbox": {},
                             "data": [{"time": t, "duration": d, "value": v, "confidence": float("nan")}
                                      for t, d, v in data]} for ns, data in annotations],
            "sandbox": {"content_path": "song.wav"}}


def plain_text(doc: dict) -> bytes:
    return json.dumps(doc).encode("utf-8")          # NaN written as the JAMS library writes it


class PlainJamsTests(unittest.TestCase):
    def test_beats_bars_keys_and_segments(self):
        """A pickup of two beats, bars of 4 then of 3: a row a run, each its beats' BPM; a key per mode by its
        signature; the segments Mixlyzer has a label for, the others a gap; none of the tag's."""
        beats = [(0.5 + 0.5 * i, 0.0, [3, 4, 1, 2, 3, 4, 1, 2, 3, 4][i]) for i in range(10)]
        beats += [(5.5 + 0.6 * i, 0.0, i % 3 + 1) for i in range(9)]
        doc = plain(("tag_open", [(0.0, 30.0, "slow")]), ("beat", beats),
                    ("key_mode", [(0.0, 10.0, "Eb:major"), (10.0, 5.0, "D:dorian"), (15.0, 5.0, "N"),
                                  (20.0, 0.0, "F:mixolydian")]),
                    ("segment_salami_function", [(0.0, 1.5, "Intro"), (1.5, 4.0, "verse2"), (5.5, 4.0, "solo"),
                                                 (9.5, 20.5, "Chorus_A")]))
        marks = read_any_jams(plain_text(doc))
        np.testing.assert_array_equal(marks.beats, [t for t, _d, _v in beats])
        downs = downbeat_beat_indices(marks.beats, marks.tempo_segments)
        self.assertEqual(downs.tolist(), [2, 6, 10, 13, 16])
        self.assertEqual(marks.tempo_segments[:, [0, 1, 3, 4]].tolist(), [[0.0, 5.5, 1.5, 4.0],
                                                                           [5.5, 30.0, 5.5, 3.0]])
        self.assertAlmostEqual(marks.tempo_segments[0, 2], 120.0)
        self.assertAlmostEqual(marks.tempo_segments[1, 2], 100.0)
        self.assertEqual(marks.key_segments.tolist(), [[3.0, 0.0, 0.0, 10.0], [9.0, 1.0, 10.0, 15.0],
                                                       [10.0, 0.0, 20.0, 30.0]])
        self.assertEqual([(p.start, p.end, p.label) for p in marks.phrases],
                         [(0.0, 1.5, "INTRO"), (1.5, 5.5, "VERSE"), (9.5, 30.0, "CHORUS")])
        self.assertEqual((marks.cue_points, marks.jump_cues, marks.audio, marks.title), ((), (), None, "T"))

    def test_segment_labels(self):
        """A label's words, its parentheses, numbers and a letter after it aside; one of two words, none."""
        from third_party.jams import _segment_label
        self.assertEqual([_segment_label(v) for v in ("verse_(instrumental)", "VerseB", "versea", "inst2",
                                                       "outro_(fade-out)", "intro/verse", "postchorus")],
                         ["VERSE", "VERSE", "VERSE", "INTERLUDE", "OUTRO", None, None])

    def test_a_pause_in_the_beats(self):
        """A held chord before the last beats: the row's BPM its beats' usual interval's, not slowed by the pause."""
        times = [0.5 * i for i in range(8)] + [10.0 + 0.5 * i for i in range(4)]
        marks = read_any_jams(plain_text(plain(("beat", [(t, 0.0, i % 4 + 1) for i, t in enumerate(times)]))))
        self.assertEqual(marks.tempo_segments[:, 2].tolist(), [120.0])

    def test_no_bars_told(self):
        """Every beat at 1 (a beat tracker's file) or none: 4/4 from the first beat, as the app reads a grid without
        bars."""
        for value in (1.0, None):
            marks = read_any_jams(plain_text(plain(("beat", [(0.2 + 0.5 * i, 0.0, value) for i in range(12)]))))
            self.assertEqual(downbeat_beat_indices(marks.beats, marks.tempo_segments).tolist(), [0, 4, 8])

    def test_beat_position(self):
        data = [(0.5 * i, 0.0, {"position": i % 3 + 1, "measure": i // 3, "num_beats": 3, "beat_units": 4})
                for i in range(9)]
        marks = read_any_jams(plain_text(plain(("beat_position", data))))
        self.assertEqual(downbeat_beat_indices(marks.beats, marks.tempo_segments).tolist(), [0, 3, 6])

    def test_refused(self):
        for doc in (plain(("tag_open", [(0.0, 1.0, "x")])), plain(("beat", [(1.0, 0.0, 1), (1.0, 0.0, 2)])),
                    plain(("beat", [(0.5 * i, 0.0, 1) for i in range(4)]), ("key_mode", [(0.0, 1.0, "H:major")]))):
            with self.assertRaises(JamsFormatError):
                read_any_jams(plain_text(doc))

    def test_mixlyzers_own_read_strictly(self):
        """A document with Mixlyzer's sandbox is JAMS-mxl: a NaN in it refused, as read_jams refuses it."""
        text = jams_text(example_document()).replace('"confidence": null', '"confidence": NaN', 1)
        with self.assertRaises(JamsFormatError):
            read_any_jams(text.encode("utf-8"))
        self.assertEqual(read_any_jams(EXAMPLE.read_bytes()).beats.size, read_jams(EXAMPLE.read_bytes()).beats.size)


class ExampleFileTests(unittest.TestCase):
    """examples/example.jams: example_document()'s text, read by read_jams and the reference reader."""

    def test_the_example_is_the_documents_text(self):
        self.assertEqual(EXAMPLE.read_text(encoding="utf-8"), jams_text(example_document()))

    def test_both_readers_read_it(self):
        from examples import jams_mxl_sbx1 as reader
        track = reader.load(str(EXAMPLE))
        marks = read_jams(EXAMPLE.read_bytes())
        self.assertEqual((track.uid, track.path, marks.uid, marks.path), (None, None, None, None))
        self.assertEqual(track.downbeats, tuple(marks.beats[downbeat_beat_indices(marks.beats,
                                                                                  marks.tempo_segments)]))
        self.assertEqual([k.key for k in track.keys], ["F#:minor", "G:minor"])
        self.assertEqual([p.label for p in marks.phrases], ["INTRO", "VERSE", "CHORUS", "INTERLUDE", "CHORUS",
                                                            "OUTRO"])
        self.assertEqual([r.is_ramp for r in track.tempo], [False, True])
        self.assertEqual([c.label for g in marks.jump_cues for c in g.cues], ["A", "B"])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--example"]:
        EXAMPLE.write_text(jams_text(example_document()), encoding="utf-8", newline="\n")
    else:
        unittest.main()
