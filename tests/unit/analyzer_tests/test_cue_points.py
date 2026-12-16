"""analyzer.phrase.cue_points: the CUE points of each label's rule (a run of one label's boundaries counted from its
start and its end) and the track's limits (the least gap in bars, the most points, the priority, AutoCUE kept)."""
import unittest

import numpy as np

from analyzer.music.marks import Phrase
from analyzer.phrase.cue_points import build_phrase_cue_points, limit_cue_points, phrase_cue_points
from analyzer.settings import CueRule, CuePointRules

BAR = 2.0                       # 120 BPM in 4/4
BEATS = np.arange(0.0, 200.0, 0.5)


def song(*labels: str, bars: int = 8) -> list[Phrase]:
    """Phrases of ``bars`` bars each, one after another."""
    length = bars * BAR
    return [Phrase(i * length, (i + 1) * length, label) for i, label in enumerate(labels)]


def times(points) -> list[float]:
    return [float(p.time_sec) for p in points]


CHORUSES = song("INTRO", "CHORUS", "CHORUS", "CHORUS", "CHORUS", "OUTRO")   # the run's boundaries at 32, 48, 64


class SameLabelRunTests(unittest.TestCase):
    def starts(self, first: int, last: int) -> list[float]:
        return times(build_phrase_cue_points(CHORUSES, {"CHORUS": CueRule(True, False, first, last)}))

    def test_only_next_to_another_label(self):
        self.assertEqual(self.starts(0, 0), [16.0])

    def test_from_the_first(self):
        self.assertEqual(self.starts(1, 0), [16.0, 32.0])
        self.assertEqual(self.starts(2, 0), [16.0, 32.0, 48.0])

    def test_from_the_last(self):
        self.assertEqual(self.starts(0, 1), [16.0, 64.0])

    def test_both_and_every_one(self):
        self.assertEqual(self.starts(1, 1), [16.0, 32.0, 64.0])
        self.assertEqual(self.starts(16, 0), [16.0, 32.0, 48.0, 64.0])

    def test_ends_counted_alike(self):
        ends = build_phrase_cue_points(CHORUSES, {"CHORUS": CueRule(False, True, 0, 1)})
        self.assertEqual(times(ends), [64.0, 80.0])
        self.assertTrue(all(p.label == "CHORUS_OUT" for p in ends))


def limited(points_at: list[tuple[float, str]], **limits) -> list[tuple[float, str]]:
    from analyzer.music.marks import CuePoint
    points = [CuePoint(id=i, time_sec=t, label=label) for i, (t, label) in enumerate(points_at)]
    kept = limit_cue_points(points, CuePointRules(**limits), BEATS, None)
    return [(float(p.time_sec), p.label) for p in kept]


class LimitTests(unittest.TestCase):
    POINTS = [(0.0, "AUTOCUE"), (16.0, "VERSE"), (20.0, "CHORUS"), (48.0, "CHORUS"), (80.0, "OUTRO")]
    PRIORITY = ("CHORUS", "OUTRO", "VERSE")

    def test_no_limits_keeps_them(self):
        self.assertEqual(limited(self.POINTS, priority=self.PRIORITY), self.POINTS)

    def test_least_gap_drops_the_lower_priority(self):
        # VERSE at 16 s is 2 bars from CHORUS at 20 s
        self.assertEqual(limited(self.POINTS, min_gap_bars=4, priority=self.PRIORITY),
                         [(0.0, "AUTOCUE"), (20.0, "CHORUS"), (48.0, "CHORUS"), (80.0, "OUTRO")])

    def test_most_points_by_priority_autocue_counted(self):
        self.assertEqual(limited(self.POINTS, max_points=3, priority=self.PRIORITY),
                         [(0.0, "AUTOCUE"), (20.0, "CHORUS"), (48.0, "CHORUS")])

    def test_of_one_priority_the_later_or_the_earlier_dropped(self):
        self.assertEqual(limited(self.POINTS, max_points=2, priority=self.PRIORITY),
                         [(0.0, "AUTOCUE"), (20.0, "CHORUS")])
        self.assertEqual(limited(self.POINTS, max_points=2, priority=self.PRIORITY, drop_from="earlier"),
                         [(0.0, "AUTOCUE"), (48.0, "CHORUS")])

    def test_autocue_always_kept(self):
        self.assertEqual(limited([(16.0, "CHORUS"), (17.0, "LEAD_IN_OUT")], max_points=1, min_gap_bars=8,
                                 priority=self.PRIORITY),
                         [(17.0, "LEAD_IN_OUT")])

    def test_an_end_by_its_label_and_a_shared_point_by_its_best(self):
        points = [(16.0, "VERSE_OUT/CHORUS"), (48.0, "VERSE"), (64.0, "OUTRO")]
        self.assertEqual(limited(points, max_points=2, priority=self.PRIORITY),
                         [(16.0, "VERSE_OUT/CHORUS"), (64.0, "OUTRO")])

    def test_unlisted_labels_last(self):
        self.assertEqual(limited([(16.0, "BRIDGE"), (48.0, "VERSE")], max_points=1, priority=("VERSE",)),
                         [(48.0, "VERSE")])

    def test_no_grid_no_gap(self):
        from analyzer.music.marks import CuePoint
        points = [CuePoint(id=0, time_sec=16.0, label="VERSE"), CuePoint(id=1, time_sec=17.0, label="CHORUS")]
        kept = limit_cue_points(points, CuePointRules(min_gap_bars=8), None, None)
        self.assertEqual(times(kept), [16.0, 17.0])


class PhraseCuePointsTests(unittest.TestCase):
    def test_rules_then_limits(self):
        rules = CuePointRules(by_label={"CHORUS": CueRule(True, False, 16, 0), "OUTRO": CueRule(True, False)},
                              max_points=3, priority=("OUTRO", "CHORUS"))
        self.assertEqual(times(phrase_cue_points(CHORUSES, BEATS, None, rules, "off")), [16.0, 32.0, 80.0])


if __name__ == "__main__":
    unittest.main()
