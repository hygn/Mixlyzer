"""The tie-up reader's training reads Wikipedia from the dumps alone (training.tieup_wiki): a made-up page store and
search index answer the lookup's requests as the API would, and the reader's pages and sentences come from them
with nothing sent; the chooser's fit keeps each weight's sign (training.tieup_chooser)."""
import bz2
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core.tieups import chooser, web
from training import tieup_chooser, tieup_wiki

PAGES = {
    "星の歌": "『'''星の歌'''』は、[[青空バンド]]の楽曲。テレビアニメ『[[架空アニメ]]』のオープニングテーマ。\n"
              "[[Category:2020年のシングル]]\n",
    "架空アニメ": "『'''架空アニメ'''』は日本のアニメ作品。\n== 主題歌 ==\n; 「星の歌」\n: 青空バンドによるオープニングテーマ。\n"
                 "[[Category:アニメ作品 か]]\n[[Category:隠れた分類]]\n",
    "Category:隠れた分類": "{{Hiddencat}}",
    "曖昧な名": "'''曖昧な名'''\n* 何か\n{{Aimai}}\n",
}
REDIRECTS = {"星の歌 (曲)": "星の歌"}


def _store(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE page (title TEXT PRIMARY KEY, ns INTEGER, text TEXT)")
    con.execute("CREATE TABLE redirect (title TEXT PRIMARY KEY, target TEXT)")
    con.executemany("INSERT INTO page VALUES (?, ?, ?)",
                    [(t, 14 if t.startswith("Category:") else 0, x) for t, x in PAGES.items()])
    con.executemany("INSERT INTO redirect VALUES (?, ?)", REDIRECTS.items())
    con.commit()
    con.close()


def _shard(path: Path) -> None:
    lines = []
    for i, (title, text) in enumerate(t for t in PAGES.items() if not t[0].startswith("Category:")):
        lines.append(json.dumps({"index": {"_id": i}}))
        lines.append(json.dumps({"page_id": i + 1, "namespace": 0, "title": title, "text": text,
                                 "redirect": [{"namespace": 0, "title": r} for r, t in REDIRECTS.items() if t == title],
                                 "incoming_links": 3}, ensure_ascii=False))
    with bz2.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class LocalWikipediaTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        _store(root / "pages.db")
        _shard(root / "jawiki_content-20260101-00000.json.bz2")
        (root / "index").mkdir()
        tieup_wiki.index(root / "jawiki_content-20260101-00000.json.bz2", root / "index" / "full_00000.db")
        self.wiki = tieup_wiki.LocalWikimedia(root / "pages.db", root / "index")
        self.addCleanup(lambda: [c.close() for c in self.wiki.index.dbs] and None)
        self.addCleanup(self.wiki.store.con.close)

    def test_the_api_answered_from_the_dumps(self):
        api = self.wiki.api()
        pages, cats = web._categories(api, ["架空アニメ"])
        self.assertEqual(cats, ["アニメ作品 か"])                   # the hidden one left out
        self.assertEqual(web.page_category(api, "架空アニメ"), "anime")
        moved = api.get(web.WIKIPEDIA, **web._categories_params(["星の歌 (曲)"]))["query"]
        self.assertEqual(moved["redirects"], [{"from": "星の歌 (曲)", "to": "星の歌"}])
        props = api.get(web.WIKIPEDIA, action="query", titles="曖昧な名|星の歌", prop="pageprops",
                        ppprop="disambiguation")["query"]["pages"]
        self.assertEqual([("disambiguation" in p["pageprops"]) for p in props], [True, False])
        self.assertEqual([t for t, _x in web.search_pages(api, '"星の歌"')][:2], ["星の歌", "架空アニメ"])

    def test_the_readers_pages_with_no_request(self):
        with mock.patch.object(web.Wikimedia, "_http", side_effect=AssertionError("a request")):
            pages, songs = web.reader_pages(self.wiki.api(), "星の歌", "青空バンド")
        self.assertEqual(songs[0], "星の歌")
        self.assertIn("架空アニメ", [p.title for p in pages])
        spans = [sp["work"] for x in chooser.sentences(pages, songs, "", artist_check=False) for sp in x["spans"]]
        self.assertIn("架空アニメ", spans)


class WorkDateTests(unittest.TestCase):
    """The theme song table's dates (training.theme_songs.work_date), on made-up pages: the first year the medium's
    year categories file the work under, with its infoboxes' date of that year; an adaptation's own article read too;
    without categories, the work's own medium's infobox alone."""
    PAGES = {
        "作品A": "{{Infobox animanga/Manga\n| 開始日 = 2017年1月1日\n}}\n[[Category:2017年の漫画]]",
        "作品A (テレビアニメ)": "{{Infobox animanga/TVAnime\n| 放送開始 = [[2019年]][[4月5日]]<ref>出典 2018年</ref>\n}}\n"
                             "{{Infobox animanga/TVAnime\n| 放送開始 = 2021年1月\n}}\n"
                             "[[Category:2019年のテレビアニメ]]\n[[Category:2021年のテレビアニメ]]",
        "作品B": "{{Infobox Film\n| 公開 = {{Flagicon|JPN}} 1995年8月12日\n}}\n"
                "{{Infobox Film\n| 公開 = 2017年8月18日<br />2018年1月1日\n}}\n[[Category:2017年のアニメ映画]]",
        "作品C": "{{コンピュータゲーム\n| Title = 作品C\n| Date = 2015年9月3日（iOS）<br>2015年9月10日（Android）\n}}",
        "作品D": "作品DはOVA。\n[[Category:1990年のOVA]]",
        "作品E": "{{Infobox Film\n| 公開 = 1988年12月24日\n}}",
        "作品F (漫画)": "[[Category:2010年の漫画]]",
        "作品F (アニメ)": "{{Infobox animanga/TVAnime\n| 放送開始 = 2012年1月6日\n}}\n[[Category:2012年のテレビアニメ]]",
        "作品G": "{{Infobox animanga/Movie\n| 封切日 = 2026年5月8日\n}}\n"
                "{{Infobox animanga/TVAnime\n| 放送開始 = 2027年1月10日\n}}\n[[Category:2027年のテレビアニメ]]",
        "作品H": "{{コンピュータゲーム\n| Date = 2005年10月28日（PC）<br>2014年11月27日（PS Vita）\n}}\n"
                "[[Category:2005年のアダルトゲーム]]\n[[Category:2014年のコンピュータゲーム]]",
    }

    def setUp(self):
        from training import theme_songs
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "pages.db"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE page (title TEXT PRIMARY KEY, ns INTEGER, text TEXT)")
        con.execute("CREATE TABLE redirect (title TEXT PRIMARY KEY, target TEXT)")
        con.executemany("INSERT INTO page VALUES (?, 0, ?)", self.PAGES.items())
        con.commit()
        con.close()
        self.store = tieup_wiki.PageStore(path)
        self.addCleanup(self.store.con.close)
        self.ts = theme_songs

    def date(self, page, category):
        d = self.ts.work_date(self.store, page, category)
        return d.text() if d else None

    def test_dates(self):
        self.assertEqual(self.date("作品A", "anime"), "2019/04/05")      # its TV anime's own article, first season
        self.assertEqual(self.date("作品B", "anime"), "2017/08/18")      # the anime film, not the earlier live one
        self.assertEqual(self.date("作品C", "game"), "2015/09/03")       # the first platform's
        self.assertEqual(self.date("作品D", "anime"), "1990")            # filed under a year, no infobox
        self.assertIsNone(self.date("作品E", "anime"))                   # a film unconfirmed for an anime: none
        self.assertEqual(self.date("作品E", "movie"), "1988/12/24")
        self.assertIsNone(self.date("ない作品", "anime"))
        self.assertEqual(self.date("作品F (漫画)", "anime"), "2012/01/06")     # a source's page: its anime's read
        self.assertEqual(self.date("作品G", "anime"), "2027/01/10")
        self.assertEqual(self.date("作品G", "idol_2d"), "2026/05/08")     # a project spanning media: its earliest
        self.assertEqual(self.date("作品H", "game"), "2005/10/28")        # the PC original, not the port

    def test_companions(self):
        from core.tieups import work_dates
        self.assertEqual(work_dates.companions("日常 (漫画)", "movie"), ["日常 (映画)", "日常 (アニメ映画)"])
        self.assertEqual(work_dates.companions("作品", "game"), ["作品 (ゲーム)", "作品 (コンピュータゲーム)"])
        self.assertEqual(work_dates.companions("作品 (映画)", "anime"), [])           # the film's own page
        self.assertEqual(work_dates.companions("学校の怪談 (某氏の漫画)", "anime"), [])  # another work of the name

    def test_dates_as_written(self):
        from core.tieups import work_dates
        D = work_dates.WorkDate
        self.assertEqual(work_dates.dates_in("{{Start date|2014|6|22}}"), [D(2014, 6, 22)])
        self.assertEqual(work_dates.dates_in("<!-- 2001年 -->2002年9月"), [D(2002, 9)])
        self.assertEqual(work_dates.dates_in("2019年2月30日"), [])           # no such day


class ChooserFitTests(unittest.TestCase):
    def test_each_weight_keeps_its_reasons_sign(self):
        rng = np.random.default_rng(0)
        X = rng.random((400, len(chooser.FEATURES)))
        y = (X[:, 0] - X[:, chooser.FEATURES.index("dist")] + 0.3 * rng.standard_normal(400) > 0).astype(float)
        X[:, chooser.FEATURES.index("own_order")] = 1 - X[:, 0]       # its reason says less is likelier: held <= 0
        m = tieup_chooser.SignedLR().fit(X, y)
        for f, w in zip(chooser.FEATURES, m.weights):
            sign = tieup_chooser.SIGNS.get(f, 0)
            self.assertTrue(sign == 0 or w * sign >= -1e-9, f)
        self.assertGreater(m.weights[0], 0)


if __name__ == "__main__":
    unittest.main()
