import json
import os
import tempfile
import unittest
from pathlib import Path

from core.settings import config


class UnreadableConfigTests(unittest.TestCase):
    """A config.json that cannot be read is kept aside (its settings not lost) and the defaults written."""

    def setUp(self):
        self.cwd = os.getcwd()
        self.dir = tempfile.TemporaryDirectory()
        os.chdir(self.dir.name)

    def tearDown(self):
        os.chdir(self.cwd)
        config._unreadable_kept.clear()
        self.dir.cleanup()

    def test_kept_aside(self):
        for name, data in (("json", b'{"libconfig": {'), ("utf8", b"\xff\xfe{}"), ("not an object", b"[1, 2]")):
            with self.subTest(name):
                config._unreadable_kept.clear()
                Path("config.json").write_bytes(data)
                cfg = config.load_cfg()
                kept = dict(config.unreadable_settings()).get(config.CONFIG_FILE)
                self.assertIsNotNone(kept)
                self.assertEqual(kept.read_bytes(), data)
                self.assertEqual(json.loads(Path("config.json").read_text(encoding="utf-8")),
                                 json.loads(json.dumps(cfg.to_dict())))
                kept.unlink()

    def test_missing_is_no_warning(self):
        config.load_cfg()
        self.assertEqual(config.unreadable_settings(), [])
        self.assertTrue(Path("config.json").is_file())


class RangeTests(unittest.TestCase):
    """A number read from a settings file is one the app runs on (config.RANGES, CHOICES)."""

    def test_the_defaults_are_in_range(self):
        defaults = config.default_cfg()
        self.assertEqual(config.config.from_dict(defaults.to_dict(), defaults.deck_dict()), defaults)
        for cls, name in (*config.RANGES, *config.CHOICES):
            self.assertTrue(hasattr(getattr(defaults, cls), name), (cls, name))

    def test_every_number_has_a_range(self):
        defaults = config.default_cfg()
        for section, values in (*defaults.to_dict().items(), ("deckconfig", defaults.deck_dict())):
            for name, value in values.items() if isinstance(values, dict) else ():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.assertTrue((section, name) in config.RANGES or (section, name) in config.CHOICES,
                                    f"{section}.{name} has no range")

    def test_a_value_outside_is_held(self):
        defaults = config.default_cfg()
        for value in (0, -1, 2 ** 40, 1e300, -1e300, float("nan"), float("inf"), "x", None, [], {}):
            payload, deck = defaults.to_dict(), defaults.deck_dict()
            for (cls, name) in (*config.RANGES, *config.CHOICES):
                target = deck if cls == "deckconfig" else payload[cls]
                target[name] = [value, value] if isinstance(target[name], (list, tuple)) else value
            read = config.config.from_dict(payload, deck)
            for (cls, name), (lo, hi) in config.RANGES.items():
                got = getattr(getattr(read, cls), name)
                for number in got if isinstance(got, tuple) else (got,):
                    self.assertTrue(lo <= number <= hi, (cls, name, value, number))
            self.assertIn(read.deckconfig.tempo_range, config.CHOICES[("deckconfig", "tempo_range")])

    def test_no_number_is_kept_as_the_default_and_the_others_as_they_are(self):
        defaults = config.default_cfg()
        payload = defaults.to_dict()
        payload["analysisconfig"]["jumpcue_min_score"] = float("nan")
        payload["viewconfig"]["fps"] = 30
        read = config.config.from_dict(payload, defaults.deck_dict())
        self.assertEqual(read.analysisconfig.jumpcue_min_score, defaults.analysisconfig.jumpcue_min_score)
        self.assertEqual(read.viewconfig.fps, 30)

    def test_the_ranges_are_the_controls(self):
        from audioengine import volume
        self.assertEqual(config.RANGES[("deckconfig", "volume_trim_dbfs")], volume.TRIM_DB_RANGE)


if __name__ == "__main__":
    unittest.main()
