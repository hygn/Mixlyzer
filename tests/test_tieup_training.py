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
