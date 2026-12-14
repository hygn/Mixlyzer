"""core.analysis_library.stored: the stored format's version (stable, dev) every {uid}.npz carries."""
import unittest

import numpy as np

from core.analysis_library import stored
from core.analysis_library.stored import SCHEMA, Schema, TrackEdits, apply_edits, migratable, schema_of


def _edits() -> TrackEdits:
    return TrackEdits(beats=np.array([0.5, 1.0]), tempo_segments=np.array([[0.0, 2.0, 120.0, 0.5, 4.0, 120.0]]),
                      key_segments=np.empty((0, 4)), phrases=(), jump_cues=(), cue_points=())


class SchemaTests(unittest.TestCase):
    def test_order_and_production(self):
        self.assertLess(Schema(0, 0), Schema(0, 1))
        self.assertLess(Schema(0, 9), Schema(1, 0))
        self.assertTrue(Schema(1, 0).production)
        self.assertFalse(Schema(0, 1).production)

    def test_migratable(self):
        self.assertTrue(migratable(SCHEMA))
        self.assertTrue(migratable(Schema(0, 0)))               # a release's format, older
        self.assertFalse(migratable(Schema(SCHEMA.stable, SCHEMA.dev + 1)))   # newer
        self.assertFalse(migratable(Schema(SCHEMA.stable + 1, 0)))
        if SCHEMA.dev > 1:                                      # an earlier development format: not kept up with
            self.assertFalse(migratable(Schema(SCHEMA.stable, SCHEMA.dev - 1)))

    def test_unversioned_arrays(self):
        self.assertIsNone(schema_of({}))
        self.assertIsNone(stored.StoredAnalysis.from_arrays({}).schema)

    def test_the_editors_save_writes_the_version(self):
        arrays = {}
        apply_edits(arrays, _edits())
        self.assertEqual(schema_of(arrays), SCHEMA)
        self.assertEqual(stored.StoredAnalysis.from_arrays(arrays).schema, SCHEMA)
        # as the store keeps them: 0-d integer arrays
        kept = {k: np.asarray(v) for k, v in arrays.items() if not isinstance(v, dict)}
        self.assertEqual(schema_of(kept), SCHEMA)

    def test_a_newer_format_is_not_written_over(self):
        newer = {stored.SCHEMA_STABLE_KEY: np.int32(SCHEMA.stable), stored.SCHEMA_DEV_KEY: np.int32(SCHEMA.dev + 1)}
        before = dict(newer)
        with self.assertRaises(ValueError):
            apply_edits(newer, _edits())
        self.assertEqual(newer, before)


class ReadTests(unittest.TestCase):
    """from_arrays: a file's numbers are a track's, or it is not read (as a file that cannot be opened)."""

    def _arrays(self) -> dict:
        return {"duration_sec": np.float64(40.0), "sr": np.int64(44100), "tempo_global": np.float64(120.0),
                "beats_time_sec": np.arange(80) * 0.5,
                "tempo_segments": np.array([[0.0, 40.0, 120.0, 0.0, 4.0, 120.0]], dtype=np.float32),
                "key_segments": np.array([[0.0, 0.0, 0.0, 40.0]]), "key_segments_auto": np.array([[0.0, 0.0, 0.0, 40.0]]),
                "wave_minmax_np": np.zeros((64, 2), dtype=np.int8), "wave_minmax_ref": np.ones(1, dtype=np.float32),
                "wave_bands_np": np.zeros((16, 12), dtype=np.uint8), "wave_bands_ref": np.ones(12, dtype=np.float32),
                "cue_points_np.cue_time_sec": np.array([1.0], dtype=np.float32)}

    def test_the_apps_own_is_read(self):
        read = stored.StoredAnalysis.from_arrays(self._arrays())
        self.assertEqual((read.duration_sec, len(read.beats), read.wave is not None), (40.0, 80, True))
        five = self._arrays()
        five["tempo_segments"] = five["tempo_segments"][:, :5]      # the rows before the tempo's end was stored
        self.assertEqual(stored.StoredAnalysis.from_arrays(five).tempo_segments.shape, (1, 5))
        self.assertEqual(stored.StoredAnalysis.from_arrays({}).duration_sec, 0.0)

    def test_numbers_that_are_no_tracks_are_not_read(self):
        nan, inf = float("nan"), float("inf")
        cases = [("duration_sec", np.float64(v)) for v in (nan, inf, -41.0, 1e15)]
        cases += [("beats_time_sec", v) for v in (np.array([0.0, nan]), np.array([0.0, inf]), np.array([1e12]),
                                                  np.zeros((3, 3)), np.array(["a"]), np.zeros(stored.MAX_BEATS + 1))]
        cases += [("tempo_segments", v) for v in (np.array([[nan, 40.0, 120.0, 0.0, 4.0, 120.0]]),
                                                  np.array([[0.0, 1e12, 120.0, 0.0, 4.0, 120.0]]), np.zeros((2, 3)),
                                                  np.zeros(7))]
        cases += [("key_segments", v) for v in (np.array([[nan, 0.0, 0.0, 40.0]]), np.array([[0.0, 0.0, 0.0, inf]]))]
        cases += [("key_segments_auto", np.array([[0.0, nan, 0.0, 40.0]])),
                  ("cue_points_np.cue_time_sec", np.array([nan], dtype=np.float32)),
                  ("sr", np.float64(nan)), ("tempo_global", np.float64(inf))]
        for key, value in cases:
            with self.subTest(key=key, value=str(value)[:40]):
                arrays = self._arrays()
                arrays[key] = value
                with self.assertRaises(ValueError):
                    stored.StoredAnalysis.from_arrays(arrays)

    def test_a_waveform_of_another_form_is_none(self):
        for key, value in (("wave_bands_np", np.zeros((0, 12), dtype=np.uint8)),
                           ("wave_bands_ref", np.ones(5, dtype=np.float32)),
                           ("wave_minmax_np", np.zeros((64, 3), dtype=np.int8)),
                           ("wave_minmax_np", np.zeros((64, 2))),
                           ("wave_minmax_ref", np.array([np.nan], dtype=np.float32))):
            with self.subTest(key=key):
                arrays = self._arrays()
                arrays[key] = value
                self.assertIsNone(stored.StoredAnalysis.from_arrays(arrays).wave)


if __name__ == "__main__":
    unittest.main()
