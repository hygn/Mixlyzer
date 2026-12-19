import io
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from types import SimpleNamespace
from unittest import mock

from core.tieups import domain as tieup

from core.tieups import web as tw
from core.library import jobs, tieups
from core.library.db import LibraryDB
from core.library.records import TrackRow

SONG_PAGE = """{{Infobox Single
| Name = 青い鳥
}}
『'''青い鳥'''』は、[[結束バンド]]の楽曲。
[[テレビアニメ]]「[[ぼっち・ざ・ろっく! (アニメ)|ぼっち・ざ・ろっく!]]」第2期オープニングテーマ。<ref>{{Cite web|title=x}}</ref>
同作の第3話 - 第12話で[[エンディングテーマ]]としても使われたほか、劇場版『[[ぼっち・ざ・ろっく! (アニメ)|劇場総集編]]』の主題歌。
[[ゲーム]]「[[ボッチモバイル]]」の挿入歌でもある。
"""
ALBUM_PAGE = """# '''青い鳥'''
#* テレビアニメ「[[別の作品]]」エンディングテーマ。
# '''別の曲'''
#* テレビアニメ「[[関係ない作品]]」オープニングテーマ。
"""


class Fake:
    """Wikipedia / Wikidata answers for a few pages."""

    def __init__(self, own: bool = True):
        self.own = own
        self.calls = []

    def __call__(self, url: str, params: dict) -> dict:
        self.calls.append(params)
        if params.get("generator") == "search":
            return {"query": {"pages": [{"title": "結束バンド (アルバム)", "index": 1}]}}
        if "pageprops" in params.get("prop", "") and "ppprop" in params:
            pages = [{"title": "青い鳥 (曲)", "pageid": 1}] if self.own else [{"title": "青い鳥", "missing": True}]
            return {"query": {"pages": pages}}
        if params.get("action") == "parse":
            return {"parse": {"wikitext": SONG_PAGE if params["page"] == "青い鳥 (曲)" else ALBUM_PAGE}}
        if params.get("prop") == "categories":      # one title or several (asked together: prefetch_categories)
            known = {"ぼっち・ざ・ろっく! (アニメ)": ["アニメ作品 ほ"], "ボッチモバイル": ["2020年のコンピュータゲーム"],
                     "別の作品": ["アニメ作品 へ"]}
            return {"query": {"pages": [{"title": t, "categories": [{"title": f"Category:{c}"} for c in known[t]]}
                                        if t in known else {"title": t, "missing": True}
                                        for t in params["titles"].split("|")]}}
        if "pageprops" in params.get("prop", ""):
            items = {"ぼっち・ざ・ろっく! (アニメ)": "Q1", "ボッチモバイル": "Q2"}
            return {"query": {"pages": [{"title": t, "pageprops": {"wikibase_item": items[t]} if t in items else {}}
                                        for t in params["titles"].split("|")]}}
        if params.get("action") == "wbgetentities":
            entities = {
                "Q1": {"labels": {"ja": {"value": "ぼっち・ざ・ろっく!"}, "ko": {"value": "봇치 더 록!"},
                                  "en": {"value": "Bocchi the Rock!"}, "fr": {"value": "Bocchi (fr)"}},
                       "aliases": {"ja": [{"value": "ぼざろ"}]},
                       "claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q63952888"}}}}]}},
                "Q2": {"labels": {"ja": {"value": "ボッチモバイル"}}, "claims": {}},
            }
            return {"entities": {i: entities[i] for i in params["ids"].split("|")}}
        raise AssertionError(params)


class TieupWebTests(unittest.TestCase):
    def test_mentions_as_articles_write_them(self):
        got = {(w, r, s, d, c) for w, _p, r, s, d, c in tw.mentions(SONG_PAGE, "青い鳥", whole=True)}
        self.assertIn(("ぼっち・ざ・ろっく!", "opening", 0, "", "anime"), got)
        self.assertIn(("ボッチモバイル", "insert", 0, "", "game"), got)
        self.assertIn(("劇場総集編", "theme", 0, "", "movie"), got)
        # on another page only the lines naming the song are read
        album = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(ALBUM_PAGE, "青い鳥", whole=False)}
        self.assertEqual(album, {("別の作品", "ending")})

    def test_no_tie_up_where_the_page_states_none(self):
        # 粛聖!! ロリ神レクイエム☆ (an original song) as its page has it: a chart's TOP100 has no OP, an アニメーション no
        # アニメ, its covers' section is the covers' (a game's character's cover, in the game)
        page = ("同曲のミュージック・ビデオ自体も日本国外で認知度を高めているが、メンフィス・カルトの楽曲「9mm」の"
                "リズムに合わせて踊るように編集された9歳のしぐれういの二次創作動画も話題となった。公式SNSアカウントで、"
                "同曲のミュージック・ビデオに収録されている踊る9歳のしぐれういのアニメーションと「9mm」を組み合わせた"
                "動画を投稿。\n"
                "|scope=row |[[TBSテレビ|TBS]]の『[[COUNT DOWN TV]]』 - 今週のTOP100\n"
                "| style=\"text-align:center\"|27\n"
                "== カバー ==\n"
                "* 筆島しぐれ（[[吉岡麻耶]]） - 音楽ゲーム「[[ワールドダイスター 夢のステラリウム]]」に収録"
                "（2024年6月29日追加）。\n"
                "== 脚注 ==\n")
        self.assertEqual(tw.mentions(page, "粛聖!! ロリ神レクイエム☆", whole=True), [])

    def test_a_singles_other_songs_tie_ups_are_theirs(self):
        # S・M・L☆'s own page: its coupling song ミライボタン's tie-up (a game's ending) is not its own
        page = ("「S・M・L☆」（エス・エム・エル）は、アフィリア・サーガの楽曲。\n"
                "== 概要 ==\n"
                "TVアニメ『俺の脳内選択肢が、学園ラブコメを全力で邪魔している』のOPで使用された楽曲。\n"
                "== 収録曲 ==\n"
                "=== DVD付盤 ===\n"
                "# S・M・L☆ [4:50]\n"
                "#: 作詞 - 桃井はるこ / 作曲 - 濱田幹浩 / 編曲 - MACARONI☆\n"
                "#: テレビアニメ「俺の脳内選択肢が、学園ラブコメを全力で邪魔している」オープニングテーマ\n"
                "# ミライボタン [3:44]\n"
                "#: 作詞 - 林達也 / 作曲 - 濱田幹浩 / 編曲 - 河合英嗣\n"
                "#: PS Vita用ソフト「超次次元ゲイム ネプテューヌRe;Birth1」エンディングテーマ\n"
                "# S・M・L☆(off Vocal)\n"
                "# ミライボタン(off Vocal)\n")
        got = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(page, "S・M・L☆", whole=True)}
        self.assertEqual(got, {("俺の脳内選択肢が、学園ラブコメを全力で邪魔している", "opening")})
        # a double A-side single's section in Poppin'Party's discography: the tie-up is 「最高！」's, not 二重の虹's
        section = ("=== 二重の虹（ダブル レインボウ）/最高（さあ行こう）！ ===\n"
                   "10thシングル。2018年7月11日に発売された。\n"
                   "表題曲のひとつである「最高！」はテレビアニメ『フューチャーカード 神バディファイト』オープニングテーマに"
                   "起用されており、メンバーの西本りみが同番組の主人公・末門友牙の弟である末門晴役で出演している。\n")
        got = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(section, "二重の虹(ダブル レインボウ)", whole=False,
                                                                page="Poppin'Partyのディスコグラフィ")}
        # the page's own work listed, no role (the search then drops it: Poppin'Party's page is a group's)
        self.assertEqual(got, {("Poppin'Party", "unspecified")})
        # a song's page naming the singer's earlier tie-up: the role followed by that song's name is that song's
        page = ("「歌甲」は、歌手乙の楽曲。テレビアニメ『作品丙』のオープニングテーマとして書き下ろされた。\n"
                "歌手乙がアニメ主題歌を担当するのは、『作品丁』のオープニングテーマ「歌戊」以来となった。\n")
        got = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(page, "歌甲", whole=True)}
        self.assertEqual(got, {("作品丙", "opening")})
        # a track list's lines run together: the name after the role is another work's, which a role follows
        page = ("「歌己」は、歌手庚の楽曲。\n== 収録曲 ==\n#'''歌己'''<br />テレビ東京系『番組辛』8月度エンディングテーマ<br />"
                "「催し壬」テーマソング\n")
        got = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(page, "歌己", whole=True)}
        self.assertIn(("番組辛", "ending"), got)

    @unittest.expectedFailure
    def test_a_franchise_pages_anime_section(self):
        # Re:ステージ!'s page lists 憧れFuture Sign under its TV anime's theme songs: the work is the anime
        # (Re:ステージ! ドリームデイズ♪, named in the section's first line), not the franchise its page is
        page = ("== テレビアニメ ==\n"
                "2019年7月より9月まで『Re:ステージ！ ドリームデイズ♪』（リステージ ドリームデイズ）のタイトルで、"
                "TOKYO MXほかにて放送された。\n"
                "=== 主題歌 ===\n"
                "; エンディングテーマ\n"
                ":; 「憧れFuture Sign」（第1話 - 第7話、第9話 - 第11話）\n"
                ":: 作詞 - やしきん / 作曲・編曲 - 伊藤翼 / 歌 - KiRaRe\n")
        works = {w for w, *_rest in tw.mentions(page, "憧れFuture Sign", whole=False, page="Re:ステージ!")}
        self.assertEqual(works, {"Re:ステージ！ ドリームデイズ♪"})

    def test_a_titles_own_words_on_its_tie_up(self):
        # left out of the names searched; the work they name is the sure one (幼女社長R, not 幼女社長)
        self.assertEqual(tw.song_title("オ・ヒ・メ・サ・マ！(アニメ幼女社長R EDテーマ)")[0], "オ・ヒ・メ・サ・マ！")
        self.assertEqual(tw.title_note("オ・ヒ・メ・サ・マ！(アニメ幼女社長R EDテーマ)"), "(アニメ幼女社長R EDテーマ)")
        self.assertEqual(tw.song_title("ふゆびより (포근한 겨울날) - TV애니메이션 『유루캠프』 ED테마")[0], "ふゆびより")
        # the work a cover album names the song's origin by
        self.assertEqual(tw.song_title("侵略ノススメ☆ (from 侵略!イカ娘)")[0], "侵略ノススメ☆")
        self.assertEqual(tw.title_note("侵略ノススメ☆ (from 侵略!イカ娘)"), " (from 侵略!イカ娘)")
        self.assertEqual(tw.song_title("ハレ晴レユカイ（『涼宮ハルヒの憂鬱』より）")[0], "ハレ晴レユカイ")
        self.assertEqual(tw.song_title("Message from Earth")[0], "Message from Earth")     # no note
        # a Korean translation after the title is left out; a Korean title's own parenthesis kept
        self.assertEqual(tw.song_title("ツナグ、ソラモヨウ (이어진 하늘 모양)")[0], "ツナグ、ソラモヨウ")
        self.assertEqual(tw.song_title("다시 만난 세계 (소녀시대)")[0], "다시 만난 세계 (소녀시대)")

    def test_the_own_page_naming_its_work_without_a_role(self):
        page = ("『Yes! BanG_Dream!』は、Poppin'Partyのデビューシングルである。\n"
                "このユニットは、ブシロードのメディアミックスプロジェクト『[[BanG_Dream!]]』にて誕生しており、…\n")
        got = {(w, p, r, c) for w, p, r, _s, _d, c in tw.mentions(page, "Yes! BanG_Dream!", whole=True)}
        self.assertEqual(got, {("BanG_Dream!", "BanG_Dream!", tieup.UNSPECIFIED, "media_mix")})
        # elsewhere a work named by its medium is any page's prose
        self.assertEqual(tw.mentions("* 「Yes! BanG_Dream!」 テレビアニメ『[[別作品]]』に出演\n", "Yes! BanG_Dream!",
                                     False), [])

    def test_the_names_a_song_is_looked_up_by(self):
        self.assertEqual(tw.song_title("影響力∞アイドル feat.ハコニワリリィ"), ("影響力∞アイドル", ["ハコニワリリィ"]))
        self.assertEqual(tw.song_title("Song (feat. Someone)"), ("Song", ["Someone"]))
        self.assertEqual(tw.song_title("紅蓮華 (TV size)"), ("紅蓮華", []))
        self.assertEqual(tw.song_title("Defeat the Beast"), ("Defeat the Beast", []))   # not a feat.
        # a credit with a parenthesis of its own, bracketed or running to the end
        self.assertEqual(tw.song_title("夜の歌 (feat. キャラ (CV:声優))"), ("夜の歌", ["キャラ (CV:声優)"]))
        self.assertEqual(tw.song_title("夜の歌 feat.キャラ(CV:声優)"), ("夜の歌", ["キャラ(CV:声優)"]))
        # the other names a title holds: a Korean title's Japanese original, a romanization, each part of a pair,
        # the title without its marks; a producer's credit is no name
        self.assertIn("夜の歌", tw.song_names("밤의 노래 (夜の歌)"))
        self.assertEqual(tw.song_names("夜の歌 (Yoru no Uta)"), ["夜の歌", "夜の歌 (Yoru no Uta)", "Yoru no Uta"])
        self.assertEqual(tw.song_names("夜の歌 / 朝の歌"), ["夜の歌 / 朝の歌", "夜の歌", "朝の歌"])
        self.assertEqual(tw.song_names("夜の歌☆"), ["夜の歌☆", "夜の歌"])
        self.assertNotIn("Prod.Someone", tw.song_names("夜の歌(Prod.Someone)"))
        songs, artists, searches = tw.queries("恋の歌 〜Ver.2〜 feat.Singer", "MARUMOCHI from HoneyWorks",
                                              "TVアニメ「X」OP")
        self.assertEqual(songs, ["恋の歌", "恋の歌 〜Ver.2〜 feat.Singer"])     # a version note between wave dashes
        self.assertEqual(artists, ["MARUMOCHI", "HoneyWorks", "Singer"])
        self.assertEqual(searches, ['"恋の歌"', '"恋の歌 〜Ver.2〜 feat.Singer"', '"恋の歌" MARUMOCHI',
                                    '"恋の歌" HoneyWorks', '"TVアニメ「X」OP"'])
        # version notes in any place of the parenthesis, a title's own parenthesis kept
        self.assertEqual(tw.song_title("よしなしOKI☆DOKI(さくひまば～じょん)")[0], "よしなしOKI☆DOKI")
        self.assertEqual(tw.song_title("100%ちゅ～学生 (Kijibato remix)")[0], "100%ちゅ～学生")
        self.assertEqual(tw.song_title("FLY two BLUE (Letiamash Bootleg)")[0], "FLY two BLUE")    # a DJ's version
        self.assertEqual(tw.song_title("Love Song (Forever)")[0], "Love Song (Forever)")
        self.assertNotIn("Song (Hoge", tw.queries("Song (Hoge～Fuga)")[0])     # not cut inside it
        # between dashes or wave dashes; Korean and Chinese notes
        self.assertEqual(tw.song_title("紅蓮華 -TV size-")[0], "紅蓮華")
        self.assertEqual(tw.song_title("残酷な天使のテーゼ～TV size～")[0], "残酷な天使のテーゼ")
        self.assertEqual(tw.song_title("Butter-Fly -instrumental-")[0], "Butter-Fly")
        self.assertEqual(tw.song_title("めざせポケモンマスター -20th Anniversary-")[0],
                         "めざせポケモンマスター -20th Anniversary-")      # a subtitle, no version's word
        self.assertEqual(tw.song_title("Butter-Fly - Live")[0], "Butter-Fly - Live")
        for title, song in (("君の知らない物語 (TV 사이즈)", "君の知らない物語"), ("다시 만난 세계 (MR)", "다시 만난 세계"),
                            ("다시 만난 세계 [반주]", "다시 만난 세계"), ("孤勇者 (伴奏)", "孤勇者"),
                            ("孤勇者 (纯音乐)", "孤勇者"), ("紅蓮華 (TV版)", "紅蓮華")):
            self.assertEqual(tw.song_title(title)[0], song, title)
        # "A meets B", a credit after a bracketed name; a colon inside a name kept
        self.assertEqual(tw.artist_names("HoneyWorks meets TrySail"), ["HoneyWorks", "TrySail"])
        self.assertEqual(tw.artist_names("SawanoHiroyuki[nZk]:Aimer"), ["SawanoHiroyuki", "nZk", "Aimer"])
        self.assertEqual(tw.artist_names("Re:vale"), ["Re:vale"])
        # a character's credit: the unit, the voice actors, the characters
        self.assertEqual(tw.artist_names("さくひま*ひまさく[大室櫻子(CV:加藤英美里)&古谷向日葵(CV:三森すずこ)]"),
                         ["さくひま*ひまさく", "加藤英美里", "三森すずこ", "大室櫻子", "古谷向日葵"])
        self.assertEqual(tw.artist_names("あおい(CV.井口裕香)/ひなた(CV.阿澄佳奈)"),
                         ["井口裕香", "阿澄佳奈", "あおい", "ひなた"])
        self.assertEqual(tw.artist_names("Aqu3ra & 月見ヤチヨ(cv.早見沙織)"), ["Aqu3ra", "早見沙織", "月見ヤチヨ"])
        # a parenthesis without "CV": the voice actor or the members after the name before it
        self.assertEqual(tw.artist_names("シャロ(内田真礼)"), ["シャロ", "内田真礼"])
        self.assertEqual(tw.artist_names("ゆいかおり(小倉唯&石原夏織)"), ["ゆいかおり", "小倉唯", "石原夏織"])
        self.assertEqual(tw.artist_names("レンチンメリケンサック (Mono. + Rostel)"),
                         ["レンチンメリケンサック", "Mono.", "Rostel"])
        self.assertEqual(tw.artist_names("部(沼倉･赤崎)"), ["沼倉", "赤崎"])
        self.assertEqual(tw.artist_names("コーロ(シャミ子・リリス)/CV:小原好美・鬼頭明里"),
                         ["コーロ", "小原好美", "鬼頭明里", "シャミ子", "リリス"])
        self.assertEqual(tw.artist_names("Artist (Club remix)"), ["Artist"])      # a version note, no name

    def test_a_name_kept_whole(self):
        """The names an artist field holds checked on 48,932 names of real artists (one person or one group each):
        the rules keep a name's own separators, the shipped list (assets/artists/default_artist_names.tsv) the
        names they cannot tell from a credit; collaborations and lists still split."""
        tw.kept_names.cache_clear()
        # featuring is not "feat" + "uring"
        self.assertEqual(tw.artist_names("ROUND TABLE featuring Nino"), ["ROUND TABLE", "Nino"])
        self.assertEqual(tw.artist_names("FictionJunction featuring YUUKA"), ["FictionJunction", "YUUKA"])
        # a middle dot between two katakana words, or with a "the", is a name's; between single letters too
        self.assertEqual(tw.artist_names("アフィリア・サーガ"), ["アフィリア・サーガ"])
        self.assertEqual(tw.artist_names("アフター・ザ・レイン"), ["アフター・ザ・レイン"])
        self.assertEqual(tw.artist_names("リリー・ベイカー(CV：天城サリー)、草壁葵衣(CV：小山内怜央)"),
                         ["天城サリー", "小山内怜央", "リリー・ベイカー", "草壁葵衣"])
        self.assertEqual(tw.artist_names("桜木ひな子(CV:M・A・O)/夏川くいな(CV:富田美憂)"),
                         ["M・A・O", "富田美憂", "桜木ひな子", "夏川くいな"])
        self.assertEqual(tw.artist_names("22/7"), ["22/7"])
        # a list of names still split at its dots, a collaboration at its "&", "×", ","
        self.assertEqual(tw.artist_names("コーロまちカド(シャミ子・桃・リリス・ミカン)/CV:小原好美・鬼頭明里・高橋未奈美・高柳知葉"),
                         ["コーロまちカド", "小原好美", "鬼頭明里", "高橋未奈美", "高柳知葉", "シャミ子", "桃", "リリス", "ミカン"])
        self.assertEqual(tw.artist_names("KOTONOHOUSE & Neko Hacker"), ["KOTONOHOUSE", "Neko Hacker"])
        self.assertEqual(tw.artist_names("Neko Hacker, ななひら, mochari, をとは"),
                         ["Neko Hacker", "ななひら", "mochari", "をとは"])
        self.assertEqual(tw.artist_names("카스미×란×아야×유키나×코코로"), ["카스미", "란", "아야", "유키나", "코코로"])
        # the shipped list: a separator in the name, a name under 3 letters
        for name in ("Wake Up, Girls!", "Hello, Happy World!", "ハロー、ハッピーワールド!", "MYTH & ROID", "CROSS×KEY",
                     "ひみつ×戦士 ファントミラージュ!", "Can/goo", "(K)NoW_NAME", "μ's", "≠ME"):
            self.assertEqual(tw.artist_names(name), [name], name)
        self.assertEqual(tw.artist_names("MYTH&ROID"), ["MYTH&ROID"])          # its spellings, any case
        self.assertEqual(tw.artist_names("Run Girls, Run! & Wake Up, Girls!"), ["Run Girls, Run!", "Wake Up, Girls!"])
        self.assertEqual(tw.artist_names("μ's & Aqours"), ["μ's", "Aqours"])
        self.assertEqual(tw.artist_names("Wake Up, Girls! feat. Hello"), ["Wake Up, Girls!", "Hello"])

    def test_the_users_names_after_the_shipped_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            shipped, users = Path(tmp) / "default.tsv", Path(tmp) / "user.tsv"
            shipped.write_text("# a comment\nMYTH & ROID\twikidata Q24175566\n", encoding="utf-8")
            users.write_text("Daisy×Daisy\n\n", encoding="utf-8")
            with mock.patch.object(tw, "NAMES_FILE", str(shipped)), mock.patch.object(tw, "USER_NAMES_FILE", str(users)):
                tw.kept_names.cache_clear()
                try:
                    self.assertEqual(set(tw.kept_names()), {"MYTH & ROID", "Daisy×Daisy"})
                    self.assertEqual(tw.artist_names("Daisy×Daisy & MYTH & ROID"), ["Daisy×Daisy", "MYTH & ROID"])
                finally:
                    tw.kept_names.cache_clear()

    def test_the_song_found_in_a_page_as_the_search_finds_a_title(self):
        lines = ["「シュガーソング・ビターステップ」はテレビアニメ「[[作品]]」オープニングテーマ。", "関係ない行。"]
        self.assertEqual(tw.found_in("ウィッチクラフト", ["ウイッチクラフト"], similar=False), [0])   # its sounds
        self.assertEqual(tw.found_in("シュガーソングとビターステップ", lines), [0])        # a sound off
        self.assertEqual(tw.found_in("シュガーソングとビターステップ", lines, similar=False), [])
        got = {(w, r) for w, _p, r, *_ in tw.mentions("\n".join(lines), "シュガーソングとビターステップ", False)}
        self.assertEqual(got, {("作品", "opening")})          # the song's own spelling never taken for a work

    def test_a_work_inside_the_work_and_a_discography(self):
        page = ("== Bird ==\n=== 星の歌 ===\n2020年に発売された1stシングル。\n"
                "# 星の歌\n#: 作詞：誰か\n#:* 作中作『劇中のアニメ』主題歌。\n# 次の歌\n#* テレビアニメ「[[別作品]]」挿入歌。\n")
        got = {(w, p, r) for w, p, r, *_ in tw.mentions(page, "星の歌", False, "作品のディスコグラフィ")}
        self.assertEqual(got, {("作品", "作品", tieup.UNSPECIFIED)})        # the IP, no role; not the next song's
        table = ("{| class=\"wikitable\"\n|-\n| rowspan=\"2\"|2022年 || 想いのち晴れ/別の歌\n| 歌手\n| 「想いのち晴れ」\n"
                 "| テレビアニメ『[[山の作品]]』オープニングテーマ\n|-\n| 2023年 || 次の歌\n| 「次の歌」\n| 『別作品』挿入歌\n|}\n")
        got = {(w, r) for w, _p, r, *_ in tw.mentions(table, "想いのち晴れ", False, "歌手")}
        self.assertEqual(got, {("山の作品", "opening")})                   # its row's cells, not the next row's
        label = "; 「星降る海」{{R|x}}\n: 月見ヤチヨ（早見沙織）による劇中歌。\n; 「別の歌」\n: 主題歌。\n"
        got = {(w, r) for w, _p, r, *_ in tw.mentions(label, "星降る海", False, "作品 (アニメ)")}
        self.assertEqual(got, {("作品", "insert")})
        # a work's songs' page named by the work in quotes: that work
        self.assertEqual(tw.listed_work("「けいおん!」イメージソング"), "けいおん!")
        self.assertEqual(tw.listed_work("TVアニメ『作品』キャラクターソング"), "作品")
        self.assertEqual(tw.listed_work("作品のディスコグラフィ"), "作品")
        self.assertEqual(tw.listed_work("歌手"), "歌手")
        got = {(w, p) for w, p, *_ in tw.mentions("== 田井中律 ==\n# Drumming Shining My Life\n", "Drumming Shining My Life",
                                                  False, "「けいおん!」イメージソング")}
        self.assertEqual(got, {("けいおん!", "けいおん!")})

    def test_a_work_page_listing_the_song_under_a_role(self):
        page = ("=== 主題歌 ===\n; 「影響力∞アイドル」\n: HoneyWorks によるオープニングテーマ。\n"
                "; 「星を巡る」\n: エンディングテーマ。\n== 挿入歌 ==\n* 「別の歌」\n")
        got = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(page, "影響力∞アイドル", False, "作品 (アニメ)")}
        self.assertEqual(got, {("作品", "opening")})
        got = {(w, r) for w, _p, r, _s, _d, _c in tw.mentions(page, "別の歌", False, "作品 (アニメ)")}
        self.assertEqual(got, {("作品", "insert")})                 # the heading it is listed under

    def test_the_songs_own_page_and_a_sure_one(self):
        api = tw.Wikimedia(Fake())
        cands = tw.search(api, "青い鳥", "結束バンド")
        sure = [c for c in cands if c.sure]
        self.assertEqual(len(sure), 1)
        c = sure[0]
        self.assertEqual((c.role, c.work.category), ("opening", "anime"))
        self.assertEqual(c.work.titles, [("ja-JP", "ぼっち・ざ・ろっく!"), ("ko-KR", "봇치 더 록!"), ("en-US", "Bocchi the Rock!")])
        self.assertEqual(c.work.aliases, [("synonym", "ja-JP", "ぼざろ")])   # French left out: no ll-RR for it here
        self.assertTrue(all(tieup.is_lang(lang) for lang, _t in c.work.titles))
        self.assertIn(("Wikidata", "https://www.wikidata.org/wiki/Q1"), c.work.urls)
        # no search asked: the song's page said it
        self.assertFalse(any(p.get("generator") == "search" for p in api._fetch.calls))

    def test_a_search_alone_gives_its_best_guess(self):
        api = tw.Wikimedia(Fake(own=False))
        cands = tw.search(api, "青い鳥", "")
        self.assertEqual([(c.work.title("ja-JP"), c.role, c.sure) for c in cands], [("別の作品", "ending", True)])
        page = "* 「青い鳥」 - テレビアニメ「[[作品A]]」オープニング、ゲーム「[[作品B]]」挿入歌\n"
        read = tw._Reading()
        read.page(tw.Wikimedia(lambda _u, _p: {"parse": {"wikitext": page}}), "ページ", ["青い鳥"], ["青い鳥"])
        self.assertEqual(len(read.found), 2)
        works = {k[0] for k in read.found}
        self.assertIsNone(tw._agreed(read, works, agreed=True))     # not agreed: the searches go on
        picked = read.found[tw._agreed(read, works)]                # but a tag all the same: the anime first
        self.assertEqual((picked.work.title("ja-JP"), picked.role), ("作品A", "opening"))
        not_a_work = {k[0] for k in read.found if read.found[k].work.title("ja-JP") == "作品B"}
        picked = read.found[tw._agreed(read, not_a_work)]            # the anime's page no work's: the game
        self.assertEqual(picked.work.title("ja-JP"), "作品B")
        self.assertIsNone(tw._agreed(read, set()))                  # no work's page: no tag

    def test_a_works_page_by_its_categories(self):
        pages = {"CUE!": ["2019年のコンピュータゲーム", "2022年のテレビアニメ", "アニメ作品 き"],
                 "ゆるゆり": ["2008年の漫画", "ゆるゆり", "漫画作品 ゆ"],
                 "アイドルマスター": ["アイドルマスター"],
                 "世界最強の魔女": ["2022年の小説", "漫画作品 せ"],
                 "井口裕香": ["1988年生", "アニメソング歌手", "存命人物", "日本の女性声優"],
                 "結束バンド (アルバム)": ["2022年のアルバム", "ぼっち・ざ・ろっく!の音楽", "テレビアニメ主題歌"],
                 "坂上忍": ["1967年生", "坂上忍", "存命人物"],
                 "ClariS": ["3人組の音楽グループ", "アニメソング歌手"],
                 "Re:ステージ!": ["2015年の小説", "アイドルを題材とした小説", "メディアミックス作品"],
                 "蓮ノ空女学院スクールアイドルクラブ": ["8人組の音楽グループ", "声優ユニット", "架空の音楽グループ",
                                                    "蓮ノ空女学院スクールアイドルクラブ"],
                 "結束バンド": ["4人組の音楽グループ", "架空の音楽グループ", "結束バンド"],
                 # a franchise's virtual idols: its project; its concert, a game's virtual idol character and a
                 # virtual idol of no franchise are not (their categories as Wikipedia has them)
                 "Vα-liv": ["アイドルマスター", "バーチャルYouTuber", "バーチャルYouTuber関連の組織", "バーチャルアイドル"],
                 "アイカツアカデミー!": ["アイカツ!", "バーチャルYouTuber", "バーチャルアイドル"],
                 "THE IDOLM@STER M@STERS OF IDOL WORLD!!": ["アイドルマスター"],
                 "永瀬麗子": ["ナムコキャラクター", "バーチャルアイドル", "リッジレーサー"],
                 "キズナアイ": ["Upd8のバーチャルYouTuber", "エレクトロニック・ミュージックの歌手", "キズナアイ",
                           "バーチャルYouTuber"],
                 # their categories' categories
                 "Category:アイドルマスター": ["アイドルを題材とした作品", "メディアミックス作品"],
                 "Category:蓮ノ空女学院スクールアイドルクラブ": ["ラブライブ!のユニット"],
                 "Category:結束バンド": ["ぼっち・ざ・ろっく!"],
                 "Category:声優を題材とした作品": ["声優"],
                 "Category:バーチャルアイドル": ["アイドル", "架空の芸能人"],
                 "Category:アイカツ!": ["アイドルを題材としたコンピュータゲーム", "メディアミックス作品"],
                 "Category:リッジレーサー": ["カーレースゲーム", "ナムコのゲームソフト"],
                 "Category:ナムコキャラクター": ["コンピュータゲームメーカー別の登場人物", "ナムコ"],
                 "Category:バーチャルYouTuber": ["アバター", "キャラクター", "ジャンル別のYouTuber"]}

        def fetch(_url, params):
            return {"query": {"pages": [{"title": t, "categories": [{"title": f"Category:{c}"} for c in pages.get(t, [])]}
                                        for t in params["titles"].split("|")]}}

        api = tw.Wikimedia(fetch)
        pages["CUE!"].append("声優を題材とした作品")
        works = ("CUE!", "ゆるゆり", "アイドルマスター", "世界最強の魔女", "井口裕香", "結束バンド (アルバム)", "坂上忍",
                 "ClariS", "Re:ステージ!", "蓮ノ空女学院スクールアイドルクラブ", "結束バンド", "Vα-liv",
                 "アイカツアカデミー!", "THE IDOLM@STER M@STERS OF IDOL WORLD!!", "永瀬麗子", "キズナアイ")
        got = {p: tw.page_category(api, p) for p in works}
        self.assertEqual(got, {"CUE!": "anime", "ゆるゆり": "anime", "アイドルマスター": "idol_2d",
                               "世界最強の魔女": "anime", "井口裕香": None, "結束バンド (アルバム)": None,
                               "坂上忍": None, "ClariS": None, "Re:ステージ!": "idol_2d",
                               "蓮ノ空女学院スクールアイドルクラブ": "idol_2d", "結束バンド": None, "Vα-liv": "idol_2d",
                               "アイカツアカデミー!": "idol_2d", "THE IDOLM@STER M@STERS OF IDOL WORLD!!": None,
                               "永瀬麗子": None, "キズナアイ": None})

    def test_pages_agreeing_on_the_work_only(self):
        """Two pages naming one work under different roles: the work is sure, its role not specified; a singer's page
        listing the song is no work."""
        texts = {"声優A": "* 「星の歌」 - テレビアニメ「[[作品]]」オープニングテーマ\n",
                 "声優B": "* 「星の歌」 - テレビアニメ「[[作品]]」エンディングテーマ\n",
                 "歌手": "== シングル ==\n* 星の歌\n"}
        items = {"作品": "Q1", "歌手": "Q2"}

        def fetch(_url, params):
            if params.get("generator") == "search":
                return {"query": {"pages": [{"title": t, "index": i} for i, t in enumerate(("歌手", "声優A", "声優B"))]}}
            if params.get("ppprop"):
                return {"query": {"pages": [{"title": "星の歌", "missing": True}]}}
            if params.get("action") == "parse":
                return {"parse": {"wikitext": texts[params["page"]] + "声優A 声優B"}}
            if params.get("prop") == "categories":
                cats = {"作品": ["漫画作品 さ"], "歌手": ["存命人物", "日本の女性歌手"]}.get(params["titles"], [])
                return {"query": {"pages": [{"title": params["titles"],
                                             "categories": [{"title": f"Category:{c}"} for c in cats]}]}}
            if "pageprops" in params.get("prop", ""):
                item = items.get(params["titles"])
                return {"query": {"pages": [{"pageprops": {"wikibase_item": item} if item else {}}]}}
            classes = {"Q1": "Q21198342", "Q2": "Q215380"}
            return {"entities": {params["ids"]: {"labels": {"ja": {"value": "作品"}}, "claims": {"P31": [
                {"mainsnak": {"datavalue": {"value": {"id": classes[params["ids"]]}}}}]}}}}

        cands = tw.search(tw.Wikimedia(fetch), "星の歌", "歌手A(CV:声優A)")
        sure = [c for c in cands if c.sure]
        self.assertEqual([(c.work.title("ja-JP"), c.role, c.work.category) for c in sure],
                         [("作品", tieup.UNSPECIFIED, "anime")])
        self.assertEqual(tieup.TieUp(sure[0].work, sure[0].role).short(), "作品")    # shown as the work alone
        self.assertNotIn("歌手", [c.work.title("ja-JP") for c in cands])

    def test_roles_on_a_track_that_has_the_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = LibraryDB(str(Path(tmp) / "library.db"))
            db.connect()
            uid = str(uuid4())
            db.upsert(TrackRow(uid=uid, path="a.wav", title="歌", added_ts=1))
            db.conn.commit()
            work = tieup.Work("", "anime", [("ja-JP", "作品")])
            with db.conn:
                tieups.save_tieup(db.conn, uid, tieup.TieUp(work, "opening"))
            found = lambda role: tw.Candidate(tieup.Work("", "anime", [("ja-JP", "作品")]), role)  # noqa: E731
            roles = lambda: [(t.work.id, t.role) for t in tieups.track_tieups(db.conn, uid)]  # noqa: E731
            with db.conn:
                tieups.add_found(db.conn, uid, found(tieup.UNSPECIFIED).as_tieup())   # the track has the work: nothing more
            self.assertEqual(roles(), [(work.id, "opening")])
            with db.conn:
                tieups.add_found(db.conn, uid, found("ending").as_tieup())            # another role: added
            self.assertEqual(roles(), [(work.id, "opening"), (work.id, "ending")])
            other = tieup.Work("", "game", [("ja-JP", "ゲーム")])
            with db.conn:
                tieups.save_tieup(db.conn, uid, tieup.TieUp(other, tieup.UNSPECIFIED))
                tieups.add_found(db.conn, uid,
                                 tw.Candidate(tieup.Work("", "game", [("ja-JP", "ゲーム")]), "theme").as_tieup())
            self.assertEqual(roles(), [(work.id, "opening"), (work.id, "ending"), (other.id, "theme")])  # its place
            db.close()

    def test_added_into_the_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = LibraryDB(str(Path(tmp) / "library.db"))
            db.connect()
            uid = str(uuid4())
            db.upsert(TrackRow(uid=uid, path="a.wav", title="青い鳥", artist="結束バンド", added_ts=1))
            db.conn.commit()
            # the library has the work under one of its names already: that work, its other names added
            with db.conn:
                mine = tieups.save_work(db.conn, tieup.Work("", "anime", [("ja-JP", "ぼっち・ざ・ろっく！")]))
            api = tw.Wikimedia(Fake())
            cache = str(Path(tmp) / "cache.db")
            lib = SimpleNamespace(db=db)      # the jobs' library (core.library.service.Library)
            # as the lookup's thread does it (core.workflows.tieup_web): the song asked of the library's owner,
            # Wikimedia asked, the sure one written by the owner
            song = jobs.song_of(lib, uid, untagged=True)
            sure = tw.sure_of(api, song, cache)
            with db.conn:
                jobs.add_found_tieups(lib, [uid], [sure.as_tieup()])
            calls = len(api._fetch.calls)
            self.assertIsNone(jobs.song_of(lib, uid, untagged=True))                          # has one now
            self.assertEqual(tw.lookup(api, *song[:2], cache, song[2])[0].role, "opening")
            self.assertEqual(len(api._fetch.calls), calls)                                    # the cache answered
            got = tieups.track_tieups(db.conn, uid)
            self.assertEqual([(t.work.id, t.role) for t in got], [(mine, "opening")])
            self.assertEqual(got[0].work.title("ko-KR"), "봇치 더 록!")
            self.assertEqual(got[0].work.title("ja-JP"), "ぼっち・ざ・ろっく！")   # the library's own kept first
            db.close()

    def test_a_maxlag_refusal_asked_again(self):
        fake, refused = Fake(), {"n": 0}

        def fetch(url, params):     # Wikipedia lagging for its first two answers of the song's page
            if params.get("action") == "parse" and refused["n"] < tw.MAXLAG_TRIES - 1:
                refused["n"] += 1
                return {"error": {"code": "maxlag", "info": "Waiting for a database server: 6 seconds lagged",
                                  "lag": 6}}
            return fake(url, params)

        found = tw.search(tw.Wikimedia(fetch), "青い鳥", "結束バンド")
        self.assertEqual(refused["n"], tw.MAXLAG_TRIES - 1)
        self.assertEqual((found[0].work.title("ja-JP"), found[0].role), ("ぼっち・ざ・ろっく!", "opening"))

    def test_still_refused_the_lookup_fails_and_nothing_is_kept(self):
        fake = Fake()

        def fetch(url, params):
            if params.get("action") == "parse":
                return {"error": {"code": "maxlag", "info": "Waiting for a database server: 9 seconds lagged",
                                  "lag": 9}}
            return fake(url, params)

        with tempfile.TemporaryDirectory() as tmp:
            cache = str(Path(tmp) / "cache.db")
            with self.assertRaises(tw.Busy):     # not an answer without the song's page kept for CACHE_DAYS
                tw.lookup(tw.Wikimedia(fetch), "青い鳥", "結束バンド", cache)
            self.assertEqual(tw.lookup(tw.Wikimedia(Fake()), "青い鳥", "結束バンド", cache)[0].work.title("ko-KR"),
                             "봇치 더 록!")    # asked again, not answered from the cache

    def test_maxlag_asked_of_wikipedia_not_of_wikidata(self):
        # Wikidata's counts its query service's lag in, which a read does not add to (often over 5 s for long)
        urls = []

        class Answer:
            def __enter__(self):
                return io.BytesIO(b"{}")

            def __exit__(self, *_exc):
                return False

        def urlopen(req, timeout):
            urls.append(req.full_url)
            return Answer()

        with mock.patch.object(tw.urllib.request, "urlopen", urlopen):
            api = tw.Wikimedia()
            api._http(tw.WIKIPEDIA, {"action": "query"})
            api._http(tw.WIKIDATA, {"action": "wbgetentities"})
        self.assertIn("maxlag=5", urls[0])
        self.assertNotIn("maxlag", urls[1])

    def test_a_credit_that_tells_no_tie_up(self):
        self.assertTrue(tw.credit_untold("夜の歌", []))                                  # no singer
        self.assertTrue(tw.credit_untold("夜の歌 (DJ Remix)", ["DJ"]))                   # a remixer's
        self.assertTrue(tw.credit_untold("夜の歌", ["誰か"], "架空トリビュート"))          # a cover album's
        self.assertFalse(tw.credit_untold("夜の歌", ["誰か"], "夜の歌"))

    def test_a_release_code_left_out(self):
        self.assertEqual(tw.song_title("M@STERPIECE [ORT]")[0], "M@STERPIECE")
        self.assertEqual(tw.song_title("Song [ex]")[0], "Song [ex]")     # capitals only

    def test_a_topic_in_a_category_of_its_own_name_is_no_franchise(self):
        # 人口 is in Category:人口 as BanG Dream! is in Category:BanG Dream!: only the franchise's category is a work's
        above = {"Category:人口": ["人口統計学", "個体群"], "Category:BanG Dream!": ["メディアミックス作品"]}

        def fetch(_url, params):
            titles = params["titles"]
            if titles.startswith("Category:"):
                cats = [c for t in titles.split("|") for c in above.get(t, [])]
            else:
                cats = [titles]
            return {"query": {"pages": [{"title": titles.split("|")[0], "categories": [
                {"title": f"Category:{c}"} for c in cats]}]}}

        api = tw.Wikimedia(fetch)
        self.assertIsNone(tw.page_category(api, "人口"))
        self.assertEqual(tw.page_category(api, "BanG Dream!"), "media_mix")

    def test_a_person_is_no_work(self):
        """A writer's page (日本のライトノベル作家, 存命人物) is no work, though a light novel's category is one."""
        cats = {"作家": ["日本のライトノベル作家", "東京都出身の人物"], "作家2": ["日本のライトノベル作家", "存命人物"],
                "小説": ["日本のライトノベル", "ライトノベルを原作とするアニメ作品"]}

        def fetch(_url, params):
            titles = params["titles"]
            return {"query": {"pages": [{"title": titles.split("|")[0], "categories": [
                {"title": f"Category:{c}"} for c in cats.get(titles, [])]}]}}

        api = tw.Wikimedia(fetch)
        self.assertIsNone(tw.page_category(api, "作家"))
        self.assertIsNone(tw.page_category(api, "作家2"))
        self.assertEqual(tw.page_category(api, "小説"), "anime")

    def test_an_adult_game_is_a_bishoujo_game_but_its_anime_stays_an_anime(self):
        """An adult game's, a bishōjo game's or an all-ages gal game's page is a bishōjo game; one with its anime on
        the page an anime; a game for women (an otome game, a BL game, adult or not) a women-oriented game; a rhythm
        game of its own a rhythm game, not a media mix's or a character's, nor one in another series."""
        cats = {"成人": ["2005年のアダルトゲーム", "2006年のコンピュータゲーム"], "美少女": ["美少女ゲーム"],
                "アニメ化": ["2004年のアダルトゲーム", "2006年のテレビアニメ"], "一般": ["2010年のコンピュータゲーム"],
                "ギャルゲー": ["2003年のコンピュータゲーム", "恋愛シミュレーションゲーム"],
                "ADV": ["2002年のコンピュータゲーム", "ギャルゲー", "アドベンチャーゲーム"],
                "RPG": ["2021年のコンピュータゲーム", "ギャルゲー", "シミュレーションRPG"],
                "乙女": ["2010年のコンピュータゲーム", "恋愛アドベンチャーゲーム", "乙女ゲーム"],
                "成人乙女": ["2009年のアダルトゲーム", "乙女ゲーム"], "BL": ["2006年のアダルトゲーム", "ボーイズラブゲーム"],
                "女性向け": ["2016年のコンピュータゲーム", "女性向けゲーム"],
                "音ゲー": ["2018年のアーケードゲーム", "音楽ゲーム"], "成人音ゲー": ["2018年のアダルトゲーム", "音楽ゲーム"],
                "シリーズ": ["コナミのゲームソフト", "BEMANIシリーズ"],
                "キャラゲー": ["2017年のコンピュータゲーム", "音楽ゲーム", "アニメのキャラクターゲーム"],
                "外伝": ["2015年のコンピュータゲーム", "音楽ゲーム", "ペルソナシリーズ"]}
        above = {"Category:BEMANIシリーズ": ["音楽ゲーム"], "Category:ペルソナシリーズ": ["ロールプレイングゲームのシリーズ"]}

        def fetch(_url, params):
            titles = params["titles"]
            listed = above if titles.startswith("Category:") else cats
            return {"query": {"pages": [{"title": titles.split("|")[0], "categories": [
                {"title": f"Category:{c}"} for t in titles.split("|") for c in listed.get(t, [])]}]}}

        api = tw.Wikimedia(fetch)
        self.assertEqual({p: tw.page_category(api, p) for p in cats},
                         {"成人": "bishoujo_game", "美少女": "bishoujo_game", "アニメ化": "anime", "一般": "game",
                          "ギャルゲー": "bishoujo_game", "ADV": "bishoujo_game", "RPG": "game",
                          "乙女": "womens_game", "成人乙女": "womens_game",
                          "BL": "womens_game", "女性向け": "womens_game",
                          "音ゲー": "rhythm_game", "成人音ゲー": "bishoujo_game", "シリーズ": "rhythm_game",
                          "キャラゲー": "game", "外伝": "game"})

    def test_a_songs_page_is_no_work_but_for_its_screen_adaptations(self):
        cats = {"歌": ["楽曲 く", "2020年のシングル", "楽曲を原作とする漫画作品", "漫画作品 く", "宮殿を舞台とした作品"],
                "アニメ化": ["楽曲 ち", "2015年の楽曲", "楽曲を原作とする小説", "アニメ作品 ち", "2019年のテレビアニメ"],
                "漫画": ["楽曲を原作とする漫画作品", "漫画作品 ま"],
                "番組": ["アニメ作品 き", "楽曲 き", "1999年のシングル"]}

        def fetch(_url, params):
            titles = params["titles"]
            return {"query": {"pages": [{"title": titles.split("|")[0], "categories": [
                {"title": f"Category:{c}"} for c in cats.get(titles, [])]}]}}

        api = tw.Wikimedia(fetch)
        self.assertIsNone(tw.page_category(api, "歌"))
        self.assertEqual(tw.page_category(api, "アニメ化"), "anime")      # the anime's theme songs are its
        self.assertEqual(tw.page_category(api, "漫画"), "anime")         # the manga itself a work (as anime's)
        self.assertEqual(tw.page_category(api, "番組"), "anime")      # its theme song's categories on the work's page

    def test_a_quoted_name_is_one_name(self):
        lines = ["『歌名甲乙の作品』はアニメ。", "主題歌「歌名甲乙」", "歌名甲乙 (TV size)", "『歌名甲乙 (TV size)』"]
        self.assertEqual(tw.found_in("歌名甲乙", lines), [1, 2, 3])

    def test_a_table_cell_is_one_name(self):
        lines = ["| LIGHTS of SKY || テレビアニメ『作品甲』エンディングテーマ", "| LIGHTS! || テレビアニメ『作品甲』",
                 "| LIGHTS (TV size) || テレビアニメ『作品甲』", '| rowspan="3" |LIGHTS! || 2012年',
                 "| 曲名甲 / LIGHTS! || テレビアニメ『作品甲』"]
        self.assertEqual(tw.found_in("LIGHTS!", lines), [1, 2, 3, 4])
        self.assertEqual(tw.found_in("1/3の歌", ["| 1/3の歌 || テレビアニメ『作品甲』"]), [0])
        # its featured singer's credit aside, as the title's
        self.assertEqual(tw.found_in("曲名甲", ["|曲名甲 feat. 歌手乙（バンド丙）", "「曲名甲 feat. 歌手乙」", "|曲名甲乙"]), [0, 1])

    def test_a_name_is_found_by_its_sounds_within_one_piece(self):
        # not across a quote mark or a cell's bar: アニメ』トロベル read together is no "metrobell"
        self.assertEqual(tw.found_in("metrobell", ["テレビアニメ『トロベル』エンディングテーマ", "メトロベル"]), [1])
        # a short name forgiven its voicing is another word (ニンク, オープニング); written as it is, found
        self.assertEqual(tw.found_in("ニンク", ["テレビアニメ『作品甲』オープニングテーマ", "| ニンク || 2012年"]), [1])
        # a full-width bracket is the name's own where it has the half-width one
        self.assertEqual(tw.found_in("歌名(ダブル レインボウ)", ["=== 歌名（ダブル レインボウ）/曲名甲 ==="]), [0])

    def test_a_name_as_wikipedia_titles_its_page(self):
        self.assertEqual(tw.wiki_spelling("作品名！ソノニ"), "作品名! ソノニ")
        self.assertEqual(tw.wiki_spelling("作品名？？ＢＬＯＯＭ"), "作品名?? BLOOM")
        self.assertEqual(tw.wiki_spelling("作品名！！"), "作品名!!")
        self.assertEqual(tw.wiki_spelling("作品名!サブ"), "作品名!サブ")      # written half-width: as written

    def test_a_compilations_artist_is_no_artist(self):
        self.assertEqual(tw.artist_names("Various Artists"), [])
        self.assertEqual(tw.artist_names("V.A."), [])
        self.assertEqual(tw.artist_names("オムニバス / 歌手甲"), ["歌手甲"])
        _songs, artists, searches = tw.queries("曲名甲", "Various Artists")
        self.assertEqual((artists, searches), ([], ['"曲名甲"']))

    def test_the_work_an_albums_name_starts_with(self):
        self.assertEqual(tw.album_leads("GAMENAME ALL STAR COLLECTION episode II 2", ["曲"])[-3:],
                         ["GAMENAME ALL STAR", "GAMENAME ALL", "GAMENAME"])
        self.assertEqual(tw.album_leads("作品名 うた♪ソロ!06「曲名」", ["曲名"]),
                         ["作品名 うた♪ソロ!06", "作品名 うた♪", "作品名"])      # うた♪ソロ! 06: a series' volume
        self.assertEqual(tw.album_leads("オンゲキ「曲名」", ["曲名"]), ["オンゲキ"])
        self.assertEqual(tw.album_leads("Bootleg! Abc Abc Vol.2", ["曲"]), ["Bootleg! Abc Abc Vol.2", "Bootleg! Abc"])
        self.assertEqual(tw.album_leads("words 5", ["曲"]), ["words 5"])       # a record series' name and volume
        # unspaced: the work's name ends at a mark before a letter, where the script changes, before の
        self.assertEqual(tw.album_leads("サクヒン音楽集『曲集』", ["曲"]), ["サクヒン音楽集", "サクヒン"])
        self.assertEqual(tw.album_leads("サクヒン△8bit アレンジ", ["曲"]),
                         ["サクヒン△8bit アレンジ", "サクヒン△8bit", "サクヒン△"])
        self.assertEqual(tw.album_leads("さくひんのうた", ["曲"]), ["さくひんのうた", "さくひん"])
        self.assertEqual(tw.album_leads("「作品名甲」Music Palette 1", ["曲"]), ["作品名甲"])    # quoted at its start
        self.assertEqual(tw.album_leads("曲名甲!〇!曲名甲!", ["曲名甲!〇!曲名甲! ～Ver.～"]), [])   # the single's own
        self.assertEqual(tw.album_leads("風の歌 / B面", ["曲"])[-1], "風の歌")          # not 風: a word
        self.assertEqual(tw.album_leads("曲名", ["曲名"]), [])          # the single named as its song

    def test_a_full_width_title_read_as_the_page_it_names(self):
        def fetch(_url, params):     # the page's title has a half-width !
            return {"query": {"pages": [{"title": params["titles"], "missing": "！" in params["titles"]}]}}

        api = tw.Wikimedia(fetch)
        self.assertEqual(tw._title_of(api, "輝きの向こう側へ！"), "輝きの向こう側へ!")
        self.assertEqual(tw._title_of(api, "侵略!イカ娘"), "侵略!イカ娘")

    def test_the_work_an_ost_album_names(self):
        self.assertEqual(tw.album_work("나와 호랑이님 Original Sound Track Special Edition"), "나와 호랑이님")
        self.assertEqual(tw.album_work("TVアニメ『ぼっち・ざ・ろっく!』オリジナル・サウンドトラック"), "ぼっち・ざ・ろっく!")
        self.assertEqual(tw.album_work("鬼滅の刃 O.S.T."), "鬼滅の刃")
        self.assertEqual(tw.album_work("Neko Hacker IV: Mirai Post"), "")     # OST a word of its own
        self.assertEqual(tw.album_work("結束バンド"), "")
        self.assertEqual(tw.album_work("曲名 (TVアニメ『作品名 SEASON2』OPテーマ)"), "作品名 SEASON2")
        # a work quoted after a medium or before its songs' words; a song's name quoted is none
        self.assertEqual(tw.album_work("TVアニメ「三ツ星カラーズ」オープニングテーマシングル『カラーズぱわーにおまかせろ！』"),
                         "三ツ星カラーズ")
        self.assertEqual(tw.album_work("OVA「ゆゆ式」キャラクターソングアルバム"), "ゆゆ式")
        self.assertEqual(tw.album_work("「ノーゲーム・ノーライフ」コンプリートソングス「NO SONG NO LIFE」"), "ノーゲーム・ノーライフ")
        self.assertEqual(tw.album_work("けいおん!はいれぞ!「Come with Me!!」セット"), "")

    def test_a_korean_work_from_its_ost_album_where_no_page_names_the_song(self):
        # a Korean light novel's OST: neither Wikipedia names the song; Japanese Wikipedia has no page of the work,
        # the Korean one's categories make it a work, its Wikidata item gives its names
        def fetch(url, params):
            korean = url == tw.WIKIPEDIA_KO
            if params.get("generator") == "search":
                return {"query": {"pages": []}}
            if params.get("prop") == "categories":
                cats = ["2010년 소설", "대한민국의 라이트 노벨"] if korean else None
                return {"query": {"pages": [{"title": params["titles"], "categories": [
                    {"title": f"분류:{c}"} for c in cats]} if cats else {"title": params["titles"], "missing": True}]}}
            if "pageprops" in params.get("prop", ""):
                item = "Q12589593" if korean and params["titles"] == "나와 호랑이님" else None
                return {"query": {"pages": [{"pageprops": {"wikibase_item": item} if item else {},
                                             "missing": item is None and "ppprop" in params}]}}
            if params.get("action") == "wbgetentities":
                return {"entities": {"Q12589593": {"labels": {"ko": {"value": "나와 호랑이님"},
                                                              "en": {"value": "Me and the tiger"}}, "claims": {}}}}
            return {}

        found = tw.search(tw.Wikimedia(fetch), "호랑풍류가", "나래", "나와 호랑이님 Original Sound Track Special Edition")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].sure)
        self.assertEqual((found[0].work.title("ko-KR"), found[0].work.title("en-US"), found[0].role),
                         ("나와 호랑이님", "Me and the tiger", tieup.UNSPECIFIED))
        self.assertEqual(found[0].source, "https://ko.wikipedia.org/wiki/%EB%82%98%EC%99%80_%ED%98%B8%EB%9E%91%EC%9D%B4%EB%8B%98")
        # an album not an OST's, or naming no work found: nothing
        self.assertEqual(tw.search(tw.Wikimedia(fetch), "호랑풍류가", "나래", "나래 1st Album"), [])

    @staticmethod
    def _pages(texts: dict, hits: dict, works: dict):
        """A fetch answering from pages' texts (``texts``), searches' hits by query (``hits``, the song's own pages
        by the pageprops query), and the works' pages' categories (``works``)."""
        def fetch(_url, params):
            if params.get("generator") == "search":
                return {"query": {"pages": [{"title": t, "index": i} for i, t in enumerate(hits.get(params["gsrsearch"], []))]}}
            if params.get("ppprop"):
                return {"query": {"pages": [{"title": t} if t in texts else {"title": t, "missing": True}
                                            for t in params["titles"].split("|")]}}
            if params.get("action") == "parse":
                return {"parse": {"wikitext": texts.get(params["page"], "")}}
            if params.get("prop") == "categories":
                cats = works.get(params["titles"])
                return {"query": {"pages": [{"title": params["titles"], "categories": [
                    {"title": f"Category:{c}"} for c in cats]} if cats else {"title": params["titles"], "missing": True}]}}
            if "pageprops" in params.get("prop", ""):
                return {"query": {"pages": [{"pageprops": {}}]}}
            return {}
        return fetch

    def test_a_search_gives_its_pages_texts(self):
        # one request: the search's pages come with their wikitext (in the search's order, not the answer's), none
        # asked for alone; a page the answer holds no text for is asked for alone
        text = "結束バンドの楽曲。\n* 「ドッペルゲンガー」 - アニメ「[[ぼっち・ざ・ろっく!]]」オープニングテーマ\n"
        calls = []
        base = self._pages({"別のページ": "別のページ。"}, {}, {"ぼっち・ざ・ろっく!": ["アニメ作品 ほ"]})

        def fetch(url, params):
            calls.append(params)
            if params.get("generator") == "search":
                self.assertEqual((params["prop"], params["rvprop"], params["gsrlimit"]),
                                 ("revisions", "content", str(tw.PAGES_MAX)))
                return {"query": {"pages": [
                    {"title": "別のページ", "index": 2},
                    {"title": "結束バンド", "index": 1, "revisions": [{"slots": {"main": {"content": text}}}]}]}}
            return base(url, params)
        self.assertEqual(tw.search_pages(tw.Wikimedia(fetch), '"ドッペルゲンガー"'),
                         [("結束バンド", text), ("別のページ", None)])
        calls.clear()
        found = tw.search(tw.Wikimedia(fetch), "ドッペルゲンガー", "結束バンド")
        self.assertEqual([(c.work.title("ja-JP"), c.role) for c in found], [("ぼっち・ざ・ろっく!", "opening")])
        self.assertEqual([p["page"] for p in calls if p.get("action") == "parse"], ["別のページ"])

    def test_a_page_of_the_songs_name_that_is_not_the_songs(self):
        # ドッペルゲンガー, the folklore, names a work of its own: not the song's page where it names no artist
        texts = {"ドッペルゲンガー": "ドッペルゲンガーは…。テレビドラマ「[[ウルトラQ]]」主題歌にも。\n",
                 "結束バンド": "結束バンドの楽曲。\n* 「ドッペルゲンガー」 - アニメ「[[ぼっち・ざ・ろっく!]]」オープニングテーマ\n"}
        fetch = self._pages(texts, {'"ドッペルゲンガー" 結束バンド': ["結束バンド"]},
                            {"ぼっち・ざ・ろっく!": ["アニメ作品 ほ"], "ウルトラQ": ["1966年のテレビドラマ"]})
        found = tw.search(tw.Wikimedia(fetch), "ドッペルゲンガー", "結束バンド")
        self.assertEqual([(c.work.title("ja-JP"), c.role) for c in found if c.sure], [("ぼっち・ざ・ろっく!", "opening")])
        self.assertNotIn("ウルトラQ", [c.work.title("ja-JP") for c in found])
        # "曲名 (曲)": another artist's song of the name (再生 (曲), Perfume's) where it names none of the artists
        texts = {"再生 (曲)": "『再生』は、[[Perfume]]の楽曲。映画『[[屍人荘の殺人]]』主題歌。\n"}
        fetch = self._pages(texts, {}, {"屍人荘の殺人": ["2019年の映画"]})
        self.assertEqual(tw.search(tw.Wikimedia(fetch), "再生", "ナナツカゼ"), [])
        self.assertEqual([c.work.title("ja-JP") for c in tw.search(tw.Wikimedia(fetch), "再生", "Perfume") if c.sure],
                         ["屍人荘の殺人"])

    def test_the_own_page_states_its_tie_up_first(self):
        # the lead says what the song is used in; a section further down names another work's opening and ending
        # (the staff who made them), twice: a suggestion only, the work named first the sure one
        texts = {"空の歌": "『空の歌』は、[[歌手]]の楽曲。テレビアニメ『[[作品A]]』のエンディングテーマ。\n"
                          "== エンディング映像 ==\n映像はテレビアニメ『[[作品B]]』のオープニングと『[[作品B]]』の"
                          "エンディングを手掛けた監督が担当した。\n"}
        fetch = self._pages(texts, {}, {"作品A": ["アニメ作品 さ"], "作品B": ["アニメ作品 さ"]})
        found = tw.search(tw.Wikimedia(fetch), "空の歌", "歌手")
        self.assertEqual([(c.work.title("ja-JP"), c.role) for c in found if c.sure], [("作品A", "ending")])
        self.assertIn("作品B", [c.work.title("ja-JP") for c in found])
        # a lead naming no work: its first section's, though a later one names a work of a category further to the
        # front (a song's own 2D idol anime first, another anime's ending in its video's section after)
        texts = {"空の歌": "『空の歌』は、[[歌手]]によるシングル。\n== 背景 ==\nテレビアニメ『[[作品A]]』の"
                          "エンディングテーマ。\n== エンディング映像 ==\n映像はテレビアニメ『[[作品B]]』の"
                          "エンディングを手掛けた絵師が描いた。\n"}
        fetch = self._pages(texts, {}, {"作品A": ["アイドルを題材としたアニメ作品", "アニメ作品 さ"],
                                        "作品B": ["アニメ作品 さ"]})
        self.assertEqual([(c.work.title("ja-JP"), c.role) for c in tw.search(tw.Wikimedia(fetch), "空の歌", "歌手")
                          if c.sure], [("作品A", "ending")])

    def test_a_search_giving_the_pages_read_reads_on(self):
        # both searches give the same first three pages, none saying anything: the second reads the fourth, the
        # work's page listing the song (みらくりえーしょん on ラブライブ!蓮ノ空女学院スクールアイドルクラブ)
        texts = {"作品": "== 楽曲 ==\n* とびうお\n** 歌：歌手\n"}
        first = ["編曲家", "ライブ", "アルバム", "作品"]
        fetch = self._pages(texts, {'"とびうお"': first, '"とびうお" 歌手': first}, {"作品": ["アニメ作品 さ"]})
        found = tw.search(tw.Wikimedia(fetch), "とびうお", "歌手")
        self.assertEqual([(c.work.title("ja-JP"), c.sure) for c in found], [("作品", True)])

    def test_a_remix_read_on_pages_naming_the_original_artists(self):
        # a DJ's bootleg's artist field is the DJ's: the original singer's page, naming no DJ, read where nothing else
        # said anything; a song's own artist still needed where it is no remix
        texts = {"声優A": "* 「とげとげ」 - テレビアニメ「[[作品]]」エンディングテーマ\n"}
        fetch = self._pages(texts, {'"とげとげ"': ["声優A"]}, {"作品": ["アニメ作品 さ"]})
        found = tw.search(tw.Wikimedia(fetch), "とげとげ (DJ Bootleg)", "DJ")
        self.assertEqual([(c.work.title("ja-JP"), c.role, c.sure) for c in found], [("作品", "ending", True)])
        self.assertEqual(tw.search(tw.Wikimedia(fetch), "とげとげ", "別の歌手"), [])

    def test_a_name_of_a_letter_only_quoted_or_alone(self):
        page = ("* 「ワンルームシュガーライフ」 - テレビアニメ「[[ハッピーシュガーライフ]]」オープニングテーマ\n"
                "* 「ぴ」 - テレビアニメ「[[生徒会にも穴はある!]]」エンディングテーマ\n")
        got = {w for w, *_ in tw.mentions(page, "ぴ", False)}
        self.assertEqual(got, {"生徒会にも穴はある!"})      # not ハッピー's ピ

    def test_a_double_a_sides_page_its_song_redirects_to(self):
        texts = {"Jumping!!/Your Voice": "テレビアニメ『[[きんいろモザイク]]』のオープニングテーマ。\n"}

        def fetch(_url, params):
            if params.get("ppprop"):        # Jumping!! redirects to the single's page
                return {"query": {"pages": [{"title": "Jumping!!/Your Voice"}]}}
            if params.get("action") == "parse":
                return {"parse": {"wikitext": texts.get(params["page"], "")}}
            if params.get("generator") == "search":
                return {"query": {"pages": []}}
            if params.get("prop") == "categories":
                cats = ["アニメ作品 き"] if params["titles"] == "きんいろモザイク" else None
                return {"query": {"pages": [{"title": params["titles"], "categories": [
                    {"title": f"Category:{c}"} for c in cats]} if cats else {"title": params["titles"], "missing": True}]}}
            return {"query": {"pages": [{"pageprops": {}}]}}

        found = tw.search(tw.Wikimedia(fetch), "Jumping!! (DJ Bootleg)", "")
        self.assertEqual([(c.work.title("ja-JP"), c.role, c.sure) for c in found], [("きんいろモザイク", "opening", True)])

    def test_the_nearest_work_where_no_works_page_names_the_song(self):
        # only a fictional unit's page lists the song: the work its Pathnav places it under (いきづらい部! under
        # イキヅライブ! LOVELIVE! BLUEBIRD, a work by its subject alone), else the unit itself; a person's page never
        unit = "{{Pathnav|シリーズ|作品X|frame=1}}\n架空のユニット。\n== 楽曲 ==\n* 「曲A」\n** 歌：ユニット\n"
        cats = {"ユニット": ["架空の音楽グループ", "声優ユニット"], "作品X": ["アイドルを題材とした作品"],
                "シリーズ": ["アニメ作品 し"], "作家": ["日本のライトノベル作家", "存命人物"]}
        writer = "作家。\n== 作品 ==\n* 「曲A」（ユニット）\n"
        fetch = self._pages({"ユニット": unit, "作家": writer}, {'"曲A"': ["作家", "ユニット"]}, cats)
        found = tw.search(tw.Wikimedia(fetch), "曲A", "ユニット")
        self.assertEqual([(c.work.title("ja-JP"), c.work.category, c.role, c.sure) for c in found],
                         [("作品X", "idol_2d", "unspecified", True)])
        fetch = self._pages({"ユニット": unit.split("\n", 1)[1]}, {'"曲A"': ["ユニット"]}, cats)
        self.assertEqual([(c.work.title("ja-JP"), c.work.category, c.sure)
                          for c in tw.search(tw.Wikimedia(fetch), "曲A", "ユニット")],
                         [("ユニット", "media_mix", True)])
        # a real voice actors' unit (声優ユニット alone, DIALOGUE+) is no work
        cats["ユニット"] = ["声優ユニット"]
        self.assertEqual(tw.search(tw.Wikimedia(fetch), "曲A", "ユニット"), [])

    def test_a_song_or_record_is_no_work_by_its_subject(self):
        cats = {"曲": ["2020年のシングル", "宇宙を題材とした作品"], "番組": ["日本のテレビ番組", "喫茶店を舞台とした作品"]}

        def fetch(_url, params):
            titles = params["titles"]
            return {"query": {"pages": [{"title": titles, "categories": [
                {"title": f"Category:{c}"} for c in cats.get(titles, [])]}]}}

        api = tw.Wikimedia(fetch)
        self.assertIsNone(tw.page_category(api, "曲"))
        self.assertEqual(tw.page_category(api, "番組"), "other")

    def test_the_work_an_album_names_over_a_search_pages_other_work(self):
        # a voice actor's page found by the song's name says another work; the album names the song's
        texts = {"声優": "声優。\n* 「上野☆ダイヤモンド」 - テレビアニメ「[[別の作品]]」エンディングテーマ\n"}
        fetch = self._pages(texts, {'"上野☆ダイヤモンド"': ["声優"]},
                            {"別の作品": ["アニメ作品 へ"], "三ツ星カラーズ": ["アニメ作品 み"]})
        found = tw.search(tw.Wikimedia(fetch), "上野☆ダイヤモンド", "声優",
                          "TVアニメ「三ツ星カラーズ」オープニングテーマシングル")
        self.assertEqual([(c.work.title("ja-JP"), c.sure) for c in found], [("三ツ星カラーズ", True), ("別の作品", False)])

    def test_a_track_given_the_work_its_album_shares(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = LibraryDB(str(Path(tmp) / "library.db"))
            db.connect()
            album = {name: str(uuid4()) for name in ("a", "b", "c", "lone")}
            for name, uid in album.items():
                db.upsert(TrackRow(uid=uid, path=f"{name}.wav", title=name, album="Set" if name != "lone" else "",
                                   added_ts=1))
            mixed = [str(uuid4()) for _ in range(4)]
            for i, uid in enumerate(mixed):
                db.upsert(TrackRow(uid=uid, path=f"m{i}.wav", title=f"m{i}", album="Various", added_ts=1))
            db.conn.commit()
            work = tieup.Work("", "anime", [("ja-JP", "作品")])
            other = tieup.Work("", "anime", [("ja-JP", "別作品")])
            with db.conn:
                tieups.save_tieup(db.conn, album["a"], tieup.TieUp(work, "insert"))
                tieups.save_tieup(db.conn, album["b"], tieup.TieUp(work, tieup.UNSPECIFIED))
                tieups.save_tieup(db.conn, mixed[0], tieup.TieUp(work, "opening"))
                tieups.save_tieup(db.conn, mixed[1], tieup.TieUp(other, "opening"))
                self.assertTrue(tieups.tag_by_album(db.conn, album["c"]))         # two of its album, one work
                self.assertFalse(tieups.tag_by_album(db.conn, album["c"]))        # it has one now
                self.assertFalse(tieups.tag_by_album(db.conn, album["lone"]))     # no album
                self.assertFalse(tieups.tag_by_album(db.conn, mixed[2]))          # several works' songs
            self.assertEqual([(t.work.id, t.role) for t in tieups.track_tieups(db.conn, album["c"])],
                             [(work.id, tieup.UNSPECIFIED)])
            db.close()


    def test_a_works_date_from_its_item(self):
        """The earliest of its start time and publication date, each as precise as Wikidata gives it."""
        D = tieup.WorkDate

        def claim(time, precision=11):
            return {"mainsnak": {"datavalue": {"value": {"time": time, "precision": precision}}}}
        entity = {"claims": {"P580": [claim("+2019-04-05T00:00:00Z"), claim("+2021-10-01T00:00:00Z")],
                             "P577": [claim("+2018-12-00T00:00:00Z", 10), claim("+1500-00-00T00:00:00Z", 7)]}}
        self.assertEqual(tw._work_date(entity), D(2018, 12))
        year_only = {"claims": {"P577": [claim("+2019-00-00T00:00:00Z", 9), claim("+2019-04-05T00:00:00Z")]}}
        self.assertEqual(tw._work_date(year_only), D(2019, 4, 5))       # the same year known to the day
        self.assertIsNone(tw._work_date({"claims": {}}))
        self.assertIsNone(tw._work_date({}))

    def test_a_works_date_from_its_pages(self):
        """Read in its page and its anime's own article as the theme song table reads them (work_dates), their texts
        and its item asked in one request; its item's date only where they say nothing."""
        texts = {"作品X": "{{Infobox animanga/Manga\n| 開始日 = 2017年1月1日\n}}\n[[Category:2017年の漫画]]",
                 "作品X (アニメ)": "{{Infobox animanga/TVAnime\n| 放送開始 = 2019年4月5日\n}}\n"
                                 "[[Category:2019年のテレビアニメ]]",
                 "作品Y": "作品Y。"}
        claim = {"mainsnak": {"datavalue": {"value": {"time": "+2017-01-01T00:00:00Z", "precision": 11}}}}
        calls = []

        def fetch(_url, params):
            calls.append(params)
            if params.get("action") == "wbgetentities":
                return {"entities": {i: {"labels": {}, "claims": {"P577": [claim]}} for i in params["ids"].split("|")}}
            pages = []
            for t in params["titles"].split("|"):
                if t not in texts:
                    pages.append({"title": t, "missing": True})
                    continue
                p = {"title": t, "pageprops": {"wikibase_item": "Q" + str(len(t))}}
                if "revisions" in params.get("prop", ""):
                    p["revisions"] = [{"slots": {"main": {"content": texts[t]}}}]
                pages.append(p)
            return {"query": {"pages": pages}}
        api = tw._Memo(tw.Wikimedia(fetch))
        with mock.patch.object(tw, "MIN_INTERVAL_SEC", 0):
            tw.prefetch_names(api, ["作品X", "作品Y"], ["anime", "anime"])
            x, y = tw._work_names(api, "作品X", "anime"), tw._work_names(api, "作品Y", "anime")
        self.assertEqual(x.date, tieup.WorkDate(2019, 4, 5))       # its TV anime's, not the manga's (Wikidata's)
        self.assertEqual(y.date, tieup.WorkDate(2017, 1, 1))       # its item's
        self.assertEqual(sum(1 for c in calls if c.get("action") == "query"), 1)
        # a work whose date is known already (the table's): no text asked
        calls.clear()
        api = tw._Memo(tw.Wikimedia(fetch))
        with mock.patch.object(tw, "MIN_INTERVAL_SEC", 0):
            tw.prefetch_names(api, ["作品X"], [None])
            self.assertIsNone(tw._work_names(api, "作品X", "anime", dated=False).date)
        self.assertFalse(any("revisions" in c.get("prop", "") for c in calls))

if __name__ == "__main__":
    unittest.main()
