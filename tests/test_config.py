import json
import os
import tempfile
import unittest
from dataclasses import fields, is_dataclass
from pathlib import Path

from core.settings import config


def _holders(settings, cls: str) -> list:
    """The values of the settings class ``cls`` in ``settings``: a section, or each one inside the sections."""
    if hasattr(settings, cls):
        return [getattr(settings, cls)]
    return [getattr(section, f.name) for section in (getattr(settings, s.name) for s in fields(settings))
            for f in fields(section) if type(getattr(section, f.name)).__name__ == cls]


def _payload_holders(payload: dict, deck: dict, cls: str) -> list[dict]:
    """``_holders`` in config.json's and deck.json's dicts."""
    if cls == "deckconfig":
        return [deck]
    if cls in payload:
        return [payload[cls]]
    defaults = config.default_cfg()
    return [payload[s.name][f.name] for s in fields(defaults) if s.name != "deckconfig"
            for f in fields(getattr(defaults, s.name))
            if type(getattr(getattr(defaults, s.name), f.name)).__name__ == cls]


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
            holders = _holders(defaults, cls)
            self.assertTrue(holders, cls)
            for holder in holders:
                self.assertTrue(hasattr(holder, name), (cls, name))

    def test_every_number_has_a_range(self):
        def numbers(value):
            for f in fields(value):
                item = getattr(value, f.name)
                if is_dataclass(item):
                    yield from numbers(item)
                elif isinstance(item, (int, float)) and not isinstance(item, bool):
                    yield type(value).__name__, f.name

        for key in numbers(config.default_cfg()):
            self.assertTrue(key in config.RANGES or key in config.CHOICES, f"{key} has no range")

    def test_a_value_outside_is_held(self):
        defaults = config.default_cfg()
        for value in (0, -1, 2 ** 40, 1e300, -1e300, float("nan"), float("inf"), "x", None, [], {}):
            payload, deck = defaults.to_dict(), defaults.deck_dict()
            for (cls, name) in (*config.RANGES, *config.CHOICES):
                for target in _payload_holders(payload, deck, cls):
                    target[name] = [value, value] if isinstance(target[name], (list, tuple)) else value
            read = config.config.from_dict(payload, deck)
            for (cls, name), (lo, hi) in config.RANGES.items():
                for holder in _holders(read, cls):
                    got = getattr(holder, name)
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


class CuePointConfigTests(unittest.TestCase):
    """Settings > Analysis > CUE as config.json keeps it."""

    def test_an_earlier_files_also_between_them(self):
        payload = config.default_cfg().to_dict()
        payload["cuepointconfig"]["chorus"] = {"at_start": True, "at_end": False, "same_label_boundaries": True}
        payload["cuepointconfig"]["verse"] = {"at_start": True, "at_end": False, "same_label_boundaries": False}
        read = config.config.from_dict(payload, None).cuepointconfig
        self.assertEqual((read.chorus.same_label_first, read.chorus.same_label_last),
                         (config.RANGES[("cuepointrule", "same_label_first")][1], 0))
        self.assertEqual((read.verse.same_label_first, read.verse.same_label_last), (0, 0))

    def test_the_priority_holds_every_label_once(self):
        payload = config.default_cfg().to_dict()
        payload["cuepointconfig"]["priority"] = ["verse", "nonsense", "verse", 3]
        priority = config.config.from_dict(payload, None).cuepointconfig.priority
        self.assertEqual(priority[0], "verse")
        self.assertEqual(sorted(priority), sorted(config.cuepointconfig.labels()))


if __name__ == "__main__":
    unittest.main()
