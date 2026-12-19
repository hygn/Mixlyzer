"""core.tieups.offline: the shipped theme song table's lookup, on a made-up table (no real songs)."""
import os
import tempfile
import unittest
from unittest import mock

from core.tieups import offline

ROWS = [
    # song, artist, role, work, page, category, date
    ("星のかけら", "青空バンド", "opening", "架空アニメ", "架空アニメ", "anime", "2019/04/05"),
    ("星のかけら", "別の歌手", "ending", "別のドラマ", "別のドラマ (テレビドラマ)", "drama"),
    ("同名曲", "", "insert", "作品甲", "作品甲", "anime"),
    ("同名曲", "", "ending", "作品乙", "作品乙", "game"),
    ("一曲目", "ユニット丙", "opening", "シリーズ丙", "シリーズ丙", "anime"),
    ("二曲目", "ユニット丙", "ending", "シリーズ丙 第2期", "シリーズ丙 第2期", "anime"),
    ("三曲目", "ひとり歌手", "ending", "作品丁", "作品丁", "anime"),
    ("四曲目", "キャラ戊 (CV.声優戊)", "insert", "作品戊", "作品戊", "game"),
    ("約束の歌", "ユニット己", "", "シリーズ己", "シリーズ己", "anime"),       # the franchise's list of its songs
    ("約束の歌", "", "ending", "映画 シリーズ己 完結編", "映画 シリーズ己 完結編", "anime"),     # its use: the film's ending
    ("挿入曲", "誰か", "insert", "ぼっち・ざ・ろっく!", "ぼっち・ざ・ろっく! (アニメ)", "anime"),    # tests.test_tieup_web's Fake has it
]


class OfflineLookupTests(unittest.TestCase):
    def setUp(self):
        fd, path = tempfile.mkstemp(suffix=".tsv")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write("song\tartist\trole\twork\tpage\tcategory\tdate\n")
            for r in ROWS:
                f.write("\t".join(r + ("",) * (7 - len(r))) + "\n")
        self.addCleanup(os.remove, path)
        patcher = mock.patch.object(offline, "_table", offline._Table(path))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_song_with_its_artist_is_sure(self):
        sure = offline.sure_of(("星のかけら", "青空バンド", ""))
        self.assertEqual((sure.work.titles[0][1], sure.role, sure.source), ("架空アニメ", "opening", "theme_songs"))
        self.assertEqual(sure.work.urls[0][1], "https://ja.wikipedia.org/wiki/%E6%9E%B6%E7%A9%BA%E3%82%A2%E3%83%8B%E3%83%A1")
        self.assertEqual(sure.work.date, offline.tieup.WorkDate(2019, 4, 5))      # when the work first aired
        other = offline.sure_of(("星のかけら", "別の歌手", ""))
        self.assertEqual((other.work.titles[0][1], other.work.category), ("別のドラマ", "drama"))
        self.assertIsNone(other.work.date)

    def test_another_artist_finds_nothing(self):
        self.assertIsNone(offline.sure_of(("星のかけら", "知らない人", "")))

    def test_rows_naming_no_singer_are_all_taken_and_none_sure(self):
        found = offline.candidates("同名曲", "誰か", "")
        self.assertEqual(sorted(c.work.titles[0][1] for c in found), ["作品乙", "作品甲"])
        self.assertFalse(any(c.sure for c in found))

    def test_the_album_quoting_a_work(self):
        sure = offline.sure_of(("知らない曲", "知らない人", "TVアニメ「作品丁」キャラクターソングアルバム"))
        self.assertEqual((sure.work.titles[0][1], sure.source, sure.role), ("作品丁", "album", "character_song"))   # the album says so
        self.assertIsNone(offline.sure_of(("知らない曲", "知らない人", "「どこにもない作品」")))

    def test_a_singer_of_one_work_family(self):
        sure = offline.sure_of(("新曲", "ユニット丙", ""))           # two rows, one family (a season): its root work
        self.assertEqual((sure.work.titles[0][1], sure.source), ("シリーズ丙", "singer"))
        self.assertIsNone(offline.sure_of(("新曲", "ひとり歌手", "")))        # one row: no sign
        sure = offline.sure_of(("新曲", "キャラ戊 (CV.声優戊)", ""))           # a character's credit: one row is
        self.assertEqual(sure.work.titles[0][1], "作品戊")

    def test_a_films_ending_over_the_franchises_list(self):
        sure = offline.sure_of(("約束の歌", "ユニット己", ""))         # 映画 X is X's family; its use is the tie-up
        self.assertEqual((sure.work.titles[0][1], sure.role), ("映画 シリーズ己 完結編", "ending"))

    def test_the_works_other_titles_from_wikidata_where_allowed(self):
        from core.tieups import lookup_process, web
        from tests.test_tieup_web import Fake
        song = ("挿入曲", "誰か", "")
        api = web.Wikimedia(Fake())
        with mock.patch.object(web, "shared", return_value=api):
            plain = lookup_process.sure_of(song, False, False)
            self.assertEqual(plain.work.titles, [("ja-JP", "ぼっち・ざ・ろっく!")])
            self.assertEqual(api._fetch.calls, [])                          # nothing asked
            sure = lookup_process.sure_of(song, False, True)
        self.assertEqual(sure.work.titles[0], ("ja-JP", "ぼっち・ざ・ろっく!"))  # the table's title first
        self.assertIn(("ko-KR", "봇치 더 록!"), sure.work.titles)
        self.assertEqual((sure.role, sure.source, sure.work.category), ("insert", "theme_songs", "anime"))
        self.assertIn("Wikidata", [name for name, _u in sure.work.urls])
        offline_api = web.Wikimedia(mock.Mock(side_effect=OSError("offline")))
        with mock.patch.object(web, "shared", return_value=offline_api):
            kept = lookup_process.sure_of(song, False, True)            # no network: the table's work as it is
        self.assertEqual(kept.work.titles, [("ja-JP", "ぼっち・ざ・ろっく!")])


if __name__ == "__main__":
    unittest.main()
