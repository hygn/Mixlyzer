"""Tie-ups found on the web, from Wikimedia: what Japanese Wikipedia says a song is used in, and the work's names in
other languages from Wikidata (core.tieups.domain). Off unless Settings > Library turns it on (it sends a track's title
and artist to Wikipedia and Wikidata), and asked only for a new track left without tie-ups (core.workflows.tieup_web)
or from the Edit tab ("Find on the Web").

What matters is the work (the IP a song comes from); its role is a bonus, "not specified" where the pages do not
agree on one. How a tie-up is read (Wikipedia: CC BY-SA, only facts are kept, the work's page as its reference;
Wikidata: CC0):
  1. The song's own Japanese Wikipedia page, else Japanese Wikipedia searched for the song's names (in quotes), with
     its artists (the voice actors a character credit names too), then its album; the first pages read.
  2. On a page, each mention of the song, with the lines describing it, read for a work and a role, as Japanese
     articles write them: テレビアニメ「[[作品]]」オープニングテーマ, 『作品』第2期エンディング, ゲーム「…」挿入歌 ... (the
     medium before the work gives its category, a number after the role its number, 第1話 - 第12話 its detail; a work
     inside the work, 作中作『…』, is not one). A work's page, or its discography page (作品のディスコグラフィ), listing
     the song is that work, the role the one it is listed under or none. The song's own page is read whole.
  3. The work's page (the link in the mention, else its title) gives its Wikidata item: its labels and aliases in
     Japanese, Korean, English and Chinese become its titles and other names, each language an ll-RR tag. A page is
     a work's only by its Wikipedia categories (page_category: not a singer's, a group's or an album's), and a 2D
     idol's by them too.
  4. The sure candidate (written by itself: core.workflows.tieup_web, and the one the Edit tab's Find on the Web
     checks) is, of the works whose pages are works', the one the song's own page names most, or the one the
     searches' pages name most (the searches go on until two agree): a tag a little wrong now and then is better
     than none. Its role the one named most, else none. The others are suggestions the Edit tab shows.
  5. Where no page says anything of the song, the work its OST album names (album_work), by its Japanese Wikipedia
     page, else its Korean one (a Korean work: 나와 호랑이님): sure, the role not specified.
Requests go one at a time, at most one a second, with the User-Agent Wikimedia asks for and, to Wikipedia, maxlag (a
refusal asked again after the wait it names; still refused, the lookup fails: Busy); answers are kept for CACHE_DAYS
(cache/tieup_web.db), so a song is not asked for twice.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

from core.search import reading, titles
from system.resource_paths import resource_path

from core.tieups import domain as tieup, work_dates

USER_AGENT = "Mixlyzer (https://github.com/hygn/Mixlyzer) tie-up lookup"
WIKIPEDIA = "https://ja.wikipedia.org/w/api.php"
WIKIPEDIA_KO = "https://ko.wikipedia.org/w/api.php"     # an OST album's Korean work only (_album_work)
WIKIDATA = "https://www.wikidata.org/w/api.php"
PAGES_READ = 3          # each search's first pages not read yet, read
PAGES_MAX = 8           # pages read at most for a song
READER_ON_OWN = False   # the reader also where the song's own page names a work (its searches: 3 requests more)
MIN_INTERVAL_SEC = 1.0  # between two requests
TIMEOUT_SEC = 10.0
MAX_ANSWER_BYTES = 32 * 1024 * 1024     # an answer's size (a page's wikitext is 2 MiB at most, a few per answer)
MARKUP_PASSES = 40      # the nesting of templates taken out of a page (_plain)
MAX_PAGE_CHARS = 1024 * 1024            # of a page's wikitext, read (_plain)
MAXLAG_SEC = 5          # asked of Wikipedia's requests: refused while its servers lag more (maxlag)
MAXLAG_TRIES = 3        # a refused request asked again after the wait it names, then the lookup fails
MAXLAG_WAIT_SEC = (5.0, 30.0)   # the wait between, at least and at most
CACHE_DAYS = 30
CACHE_NAME = os.path.join("cache", "tieup_web.db")
RULES = 29         # how pages are read and a tie-up picked: raise it when they change (the answers kept asked again)
# Wikidata's language codes -> ll-RR tags (others are not taken)
WIKIDATA_LANGS = {"ja": "ja-JP", "ko": "ko-KR", "en": "en-US", "zh-cn": "zh-CN", "zh-hans": "zh-CN", "zh": "zh-CN",
                  "zh-tw": "zh-TW", "zh-hant": "zh-TW", "zh-hk": "zh-HK"}
# the role words of Japanese articles -> (role, its number when the word says it)
ROLE_WORDS = (
    ("オープニングテーマ", "opening"), ("オープニング", "opening"), ("OP", "opening"),
    ("エンディングテーマ", "ending"), ("エンディング", "ending"), ("ED", "ending"),
    ("挿入歌", "insert"), ("劇中歌", "insert"), ("キャラクターソング", "character_song"),
    ("キャラソン", "character_song"), ("ユニットソング", "unit_song"), ("ユニット曲", "unit_song"),
    ("イメージソング", "image_song"), ("イメージテーマ", "image_song"), ("主題歌", "theme"), ("テーマソング", "theme"),
    ("テーマ曲", "theme"), ("CMソング", "theme"),
)
# a work inside the work (作中作『…』, 劇中アニメ「…」): not one of its own
_FICTION = re.compile(r"作中|劇中劇|劇中アニメ|劇中ゲーム|劇中ドラマ")
# a work's page by its Wikipedia categories: the works' indexes (アニメ作品 あ, 漫画作品 ゆ), a year's works (2019年の
# コンピュータゲーム), a company's works (アニプレックスのアニメ作品), a medium's (Android用ゲームソフト); else a franchise's
# own category (アイドルマスター) on a page that is no person's, group's or record's. Only such a work is tagged by
# itself (a singer, an album or an article's plain words never are).
_WORK_CATEGORY = re.compile(r"^(?:アニメ作品|漫画作品) |^\d{4}年の(?:テレビアニメ|アニメ映画|Webアニメ|OVA|漫画|小説|"
                            r"コンピュータゲーム|アーケードゲーム|アダルトゲーム|映画|テレビドラマ|ゲーム)$|ゲームソフト$|"
                            r"オンラインゲーム$|"
                            # a game by its genre or its kind (青い涙: 美少女ゲーム, 恋愛アドベンチャーゲーム; テニスの
                            # 王子様's game: アニメのキャラクターゲーム)
                            r"^美少女ゲーム$|アドベンチャーゲーム$|キャラクターゲーム$|"
                            r"の(?:アニメ|漫画|映画)作品$|メディアミックス作品$|"
                            # a series of a medium (最遊記シリーズ: アニメ番組のシリーズ), a decade's card game
                            # (カードファイト!! ヴァンガード: 2010年代のトレーディングカードゲーム)
                            r"^アニメ番組のシリーズ$|^\d{4}年代のトレーディングカードゲーム$|"
                            # a work by its subject or setting (アイドルを題材とした作品: イキヅライブ! LOVELIVE!
                            # BLUEBIRD has no category of a medium)
                            r"を(?:題材|舞台)とした作品$|"
                            # a light novel's (日本のライトノベル, KADOKAWAのライトノベル, 未完のライトノベル, the works
                            # made from one), never its writers', labels, prizes, magazines or lists (日本のライトノベル作家)
                            r"ライトノベル$|ライトノベルを原作とする|ライトノベルを題材とした作品$|ライトノベルのキャラクターゲーム$")
# a real person's page (its categories: alive, born, died): never a work, whatever its other categories say (a writer
# in 日本のライトノベル作家 had been taken for a work and given a song her works list named)
_SUBJECT_CATEGORY = re.compile(r"を(?:題材|舞台)とした作品$")
_PERSON_CATEGORY = re.compile(r"^存命人物$|^\d{4}年生$|^\d{4}年没$|^没年不明$|^生年不明$")
# a song's or a single's own page with its adaptations (the songs' index or a year's singles, and 楽曲を原作とする…):
# the song, where its adaptations are print only (a novel's, a manga's: no theme songs of their own; グッバイ宣言,
# another song's tie-up is never it); one adapted for the screen, a game or the stage is that work's page too, its
# theme songs tied up to it (厨病激発ボーイ's anime). A work's page holding its theme song's categories (a song with
# no page of its own) is the work's still
_SONG_PAGE_CATEGORY = re.compile(r"^楽曲 \S+$|^\d{4}年の(?:シングル|楽曲)$")
_MUSICAL_MEDIUM = re.compile(r"アニメ|映画|ドラマ|ゲーム|舞台|ミュージカル")
_NOT_WORK_CATEGORY = re.compile(r"存命人物|\d{4}年生$|没年|音楽グループ|アルバム|シングル|アーティスト|ディスコグラフィ|"
                                r"歌手$|楽曲$|ユニット$")
# a franchise's own category by its categories (アイドルマスター's: アイドルを題材とした作品, メディアミックス作品)
_FRANCHISE_PARENT = re.compile(r"^メディアミックス作品$|を題材とした作品$")
# a virtual idol's categories, and the ones a franchise's category also holds pages of that are no project's: its
# concerts and events, its companies, its characters (a game's virtual idol: リッジレーサー's 永瀬麗子, ナムコキャラクター),
# its lists. Checked on the members of Category:バーチャルアイドル and Category:アイドルマスター (2026-10-30): of 85,
# the projects taken are vα-liv and アイカツアカデミー! (and works their own categories make works)
_VIRTUAL_IDOL = re.compile(r"^バーチャルアイドル$|^バーチャルYouTuber$")
_NOT_PROJECT = re.compile(r"コンサート|ライブ|イベント|ツアー|公演|フェスティバル|企業|会社|登場人物|キャラクター|一覧")
# its categories' words -> the work's category (the first found; a manga's or a novel's songs are its anime's)
CATEGORY_WORDS = (("アニメ", "anime"), ("ゲーム", "game"), ("映画", "movie"), ("ドラマ", "drama"), ("漫画", "anime"),
                  ("小説", "anime"), ("ライトノベル", "anime"), ("メディアミックス", "media_mix"))
# a game for women (女性向けゲーム: an otome game, a BL game, adult or not, or a character game for women): a
# women-oriented game; else one of the bishōjo game's kind, adult or all-ages (an eroge, a romance adventure or
# simulation, a gal game of the kind: an adventure, a novel, a raising simulation): a bishōjo game; a gal game of
# another genre is a game (ブルーアーカイブ, a simulation RPG; 駅メモ!, a location game; Wikipedia files both under
# ギャルゲー for their girls), and a novel game alone is none (a horror or a suspense novel game is one)
# a rhythm game (音楽ゲーム, its series, a dance game) where it is the work itself: not a media mix's, a character's
# or another series' game (バンドリ! ガールズバンドパーティ!: アニメのキャラクターゲーム; ペルソナ4 ダンシング・オールナイト
# in ペルソナシリーズ), nor a fan game (東方Projectの二次創作ゲーム)
_RHYTHM_CATEGORY = re.compile(r"^音楽ゲーム(?:のシリーズ)?$|^リズムゲーム$|^ダンスゲーム$")
_NOT_MAIN_GAME = re.compile(r"キャラクターゲーム$|スピンオフ作品$|^メディアミックス作品$|二次創作ゲーム$")
_SERIES_CATEGORY = re.compile(r"シリーズ$|のゲーム$")
_WOMENS_CATEGORY = re.compile(r"^(?:女性向けゲーム|乙女ゲーム|ボーイズラブゲーム)$|^BLゲーム")
_BISHOUJO_CATEGORY = re.compile(r"アダルトゲーム$|^美少女ゲーム$|^恋愛(?:アドベンチャー|シミュレーション)ゲーム$")
_GAL_GAME_CATEGORY = re.compile(r"^ギャルゲー$")
_OTHER_GENRE_CATEGORY = re.compile(r"RPG|ロールプレイング|アクションゲーム|シューティングゲーム|ソーシャルゲーム|位置情報ゲーム|"
                                   r"カードバトルゲーム|格闘ゲーム|ウォー・シミュレーションゲーム")
# a Korean Wikipedia page's categories as the Japanese ones above (an OST album's Korean work: _album_work)
_KO_WORK_CATEGORY = re.compile(r"^\d{4}년\s*(?:텔레비전 애니메이션|애니메이션|만화|웹툰|소설|비디오 게임|게임|영화|"
                               r"텔레비전 드라마|드라마)$|라이트 노벨$|웹툰$|비디오 게임$|모바일 게임$|"
                               r"(?:애니메이션|만화) 작품$")
_KO_NOT_WORK_CATEGORY = re.compile(r"살아있는 사람|\d{4}년 출생|\d{4}년 사망|음악 그룹|음반|싱글|가수$|노래$|음악가$")
KO_CATEGORY_WORDS = (("애니메이션", "anime"), ("게임", "game"), ("영화", "movie"), ("드라마", "drama"), ("만화", "anime"),
                     ("웹툰", "anime"), ("소설", "anime"), ("라이트 노벨", "anime"))
# an OST album's word for its soundtrack: the work named before it (album_work); OST a word of its own (not Post)
_OST = re.compile(r"(?<![A-Za-z])O\.?S\.?T\.?(?![A-Za-z])|Original\s+Sound\s*Tracks?|Original\s+Soundtracks?|"
                  r"(?<![A-Za-z])Soundtracks?(?![A-Za-z])|(?:オリジナル[・･]?)?サウンドトラック|サントラ|"
                  r"(?:오리지널\s*)?사운드\s*트랙", re.IGNORECASE)
# a work's discography page: the work's own page title before it; or its songs' page named by the work in quotes,
# 「けいおん!」イメージソング, TVアニメ『作品』キャラクターソング
_LISTING = re.compile(r"(.+?)の(?:ディスコグラフィ|楽曲一覧|楽曲|音楽作品|キャラクターソング(?:一覧)?|主題歌(?:一覧)?)\Z|"
                      r"(?:TVアニメ|テレビアニメ|アニメ|劇場版)?\s*[「『]([^」』]{1,200})[」』]\s*(?:の)?"
                      r"(?:イメージソング|キャラクターソング|キャラクターCD|キャラソン|劇中歌|挿入歌)")
# the medium before a work -> its category
MEDIUM_WORDS = (
    ("テレビアニメ", "anime"), ("TVアニメ", "anime"), ("アニメ", "anime"), ("劇場版", "movie"), ("映画", "movie"),
    ("ゲーム", "game"), ("アプリ", "game"), ("ドラマ", "drama"), ("CM", "commercial"),
    ("メディアミックス", "media_mix"), ("プロジェクト", "media_mix"),
)


def _word(w: str) -> str:
    """A role's or a medium's word as a whole word: Latin letters not inside a Latin word (TOP100 has no OP, a
    CMS no CM), kana not the start of a longer katakana word (アニメーション is no アニメ)."""
    if w.isascii():
        return rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])"
    return rf"{re.escape(w)}(?![ァ-ヺー])" if re.search(r"[ァ-ヺー]$", w) else re.escape(w)


_ROLE_RE = "|".join(_word(w) for w, _r in ROLE_WORDS)
_MEDIUM_RE = "|".join(_word(w) for w, _c in MEDIUM_WORDS)
# a tie-up as written: (medium …)「work」 … role(number)
_MENTION = re.compile(rf"(?:(?P<medium>{_MEDIUM_RE})[^「『。\n]{{0,8}})?[「『](?P<work>[^」』\n]{{1,80}})[」』]"
                      rf"[^。\n「『]{{0,12}}?(?P<role>{_ROLE_RE})(?P<seq>[0-9０-９]?)")
# a work named by its medium alone: (medium …)「work」, with no role (○○のメディアミックスプロジェクト『作品』にて誕生):
# read on the song's own page only (elsewhere it is any page's prose)
_WORK_NAMED = re.compile(rf"(?P<medium>{_MEDIUM_RE})[^「『。\n]{{0,8}}[「『](?P<work>[^」』\n]{{1,80}})[」』]")
# an album naming its work in quotes: after a medium (TVアニメ「X」…, OVA「X」…) or before its songs' words (「X」キャラクター
# ソング…, 「X」コンプリートソングス, 「X」主題歌)
_ALBUM_WORK = re.compile(rf"(?:{_MEDIUM_RE}|OVA|OAD)\s*[「『](?P<after_medium>[^」』]{{1,200}})[」』]|"
                         r"[「『](?P<before_songs>[^」』]{1,200})[」』]\s*(?:キャラクターソング|キャラソン|コンプリートソングス|"
                         r"主題歌|オープニング|エンディング|挿入歌|イメージソング)")
# a work's Wikidata classes (P31) -> its category, where the article named no medium; a page whose item has none of
# them is not a work (a singer, a group, an album). A manga's or a novel's songs are its anime's.
WIKIDATA_CLASSES = {"Q63952888": "anime", "Q1107": "anime", "Q220898": "anime", "Q20650540": "anime",
                    "Q1047299": "anime", "Q21198342": "anime", "Q8274": "anime", "Q865484": "anime",
                    "Q104213567": "anime", "Q747381": "anime", "Q7889": "game", "Q7058673": "game",
                    "Q11424": "movie", "Q5398426": "drama", "Q196600": "media_mix"}
_EPISODES = re.compile(r"第\s*\d+\s*話\s*[-–〜～]\s*第?\s*\d+\s*話")   # a range only: 第1話 alone may be "from"
# a sure candidate's order: categories of works a song is made for first, roles as a work credits them
CATEGORY_ORDER = ("anime", "game", "rhythm_game", "bishoujo_game", "womens_game", "idol_2d", "drama", "movie",
                  "media_mix", "other", "commercial")
ROLE_ORDER = ("opening", "ending", "theme", "insert", "character_song", "unit_song", "image_song")
# the role words found in a text: a Latin abbreviation only as a word of its own (OP, not POP's)
_ROLE_FIND = re.compile("|".join(
    (rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])" if w.isascii() else re.escape(w))
    for w, _r in sorted(ROLE_WORDS, key=lambda wr: -len(wr[0]))))
_ROLE_OF = dict(ROLE_WORDS)
SPECIFIC_ROLES = ("opening", "ending", "insert")


def roles_in(text: str) -> list[tuple[int, str]]:
    """The role words of a text, (where, role), in order."""
    return [(m.start(), _ROLE_OF[m.group(0)]) for m in _ROLE_FIND.finditer(text or "")]


def album_role(album: str, songs: list[str]) -> str:
    """The role an album's name gives its track: a character song album's tracks are character songs; an opening,
    ending or insert song only on the song's own single (its name in the album's: the other tracks of an opening's
    single are not the opening); else not specified."""
    found = {r for _at, r in roles_in(album)}
    if "character_song" in found:
        return "character_song"
    specific = found & set(SPECIFIC_ROLES)
    key = reading.fine_key(album or "")
    if len(specific) == 1 and any(len(reading.fine_key(s)) >= 2 and reading.fine_key(s) in key for s in songs):
        return specific.pop()
    return tieup.UNSPECIFIED
# each span of a length a page's own markup has (a title 255 bytes): a page of openings without their ends is read
# in a time that grows with its length, not its square
_LINK = re.compile(r"\[\[([^\[\]|#]{1,300})(?:#[^\]|]{0,300})?(?:\|([^\]]{0,1000}))?\]\]")
_MARKUP = re.compile(r"'{2,}|<ref[^>]{0,300}/>|<ref[^>]{0,300}>.{0,2000}?</ref>|<[^>]{1,2000}>|\{\{[^{}]*\}\}")


@dataclass
class Candidate:
    work: tieup.Work                    # its titles, other names, category, the work's page as its reference
    role: str
    seq: int = 0
    detail: str = ""
    source: str = ""                    # the page the tie-up was read on
    mentions: int = 1
    sure: bool = False

    def as_tieup(self) -> tieup.TieUp:
        return tieup.TieUp(self.work, self.role, self.seq, self.detail)


class Busy(RuntimeError):
    """Wikimedia still refused a request after MAXLAG_TRIES (maxlag): the lookup fails, so nothing is kept and the
    song is asked for again another time (a request's answer taken as empty, a work kept without its names in other
    languages for CACHE_DAYS)."""


def _maxlag(answer) -> Optional[dict]:
    error = answer.get("error") if isinstance(answer, dict) else None
    return error if isinstance(error, dict) and error.get("code") == "maxlag" else None


class Wikimedia:
    """Wikipedia and Wikidata over HTTP: one request at a time, MIN_INTERVAL_SEC apart; ``fetch`` (url, params) ->
    JSON stands in for the network in tests."""

    def __init__(self, fetch: Optional[Callable[[str, dict], dict]] = None):
        self._fetch = fetch or self._http
        self._lock = threading.Lock()
        self._last = 0.0

    def _http(self, url: str, params: dict) -> dict:
        # maxlag asked of Wikipedia only: Wikidata's counts its query service's lag in (what an edit costs there, not
        # a read), often over MAXLAG_SEC for long: every lookup failed while it lasted
        lag = {} if url == WIKIDATA else {"maxlag": str(MAXLAG_SEC)}
        query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2", **lag})
        req = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
                raw = resp.read(MAX_ANSWER_BYTES + 1)
            if len(raw) > MAX_ANSWER_BYTES:
                raise ValueError(f"an answer over {MAX_ANSWER_BYTES} bytes")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:     # a maxlag refusal may come as a 503 with its JSON
            try:
                answer = json.load(exc)
            except ValueError:
                raise exc from None
            if not _maxlag(answer):
                raise
            answer["error"]["retry_after"] = exc.headers.get("Retry-After")
            return answer

    def get(self, url: str, **params) -> dict:
        with self._lock:
            for attempt in range(MAXLAG_TRIES):
                wait = self._last + MIN_INTERVAL_SEC - time.monotonic()
                if wait > 0 and self._fetch is self._http:
                    time.sleep(wait)
                try:
                    answer = self._fetch(url, params)
                finally:
                    self._last = time.monotonic()
                lag = _maxlag(answer)
                if lag is None:
                    return answer
                if attempt + 1 < MAXLAG_TRIES and self._fetch is self._http:
                    try:
                        named = float(lag.get("retry_after") or lag.get("lag") or 0)
                    except (TypeError, ValueError):
                        named = 0.0
                    time.sleep(min(max(named, MAXLAG_WAIT_SEC[0]), MAXLAG_WAIT_SEC[1]))
            raise Busy(f"Wikimedia lags ({lag.get('info', 'maxlag')}): asked again another time")


_SHARED: Optional[Wikimedia] = None


def shared() -> Wikimedia:
    """The process's one Wikimedia client (its requests spaced across every lookup of the process)."""
    global _SHARED
    if _SHARED is None:
        _SHARED = Wikimedia()
    return _SHARED


def _plain(text: str) -> tuple[str, dict[str, str]]:
    """Wikitext as read: links as their labels (label -> page kept), templates, references and markup out."""
    pages: dict[str, str] = {}

    def link(m: re.Match) -> str:
        page, label = m.group(1).strip(), (m.group(2) or m.group(1)).strip()
        pages.setdefault(label, page)
        return label

    text = text[:MAX_PAGE_CHARS]
    for _ in range(MARKUP_PASSES):     # nested templates from the inside out
        previous, text = text, _MARKUP.sub("", text)
        if previous == text:
            break
    return _LINK.sub(link, text), pages


def _category(medium: Optional[str]) -> str:
    return next((c for w, c in MEDIUM_WORDS if w == medium), "other")


def _role(word: str) -> str:
    return next(r for w, r in ROLE_WORDS if w == word)


# a version note at the title's end (core.search.titles' words): "(TV size)", "(Instrumental)", "(Club remix)",
# "(ふたりば～じょん)", "[MR]", "(伴奏)", or between dashes or wave dashes: "-TV size-", "～TV size～"; a release's code in
# square brackets, capitals only: "M@STERPIECE [ORT]"
_NOTE_WORDS = titles.NOTE_WORDS
_VERSION_NOTE = re.compile(rf"\s*[\(（\[【][^)）\]】]*?(?:{_NOTE_WORDS})[^)）\]】]*[\)）\]】]\s*$|"
                           rf"(?:\s+[-‐－]|\s*[～〜~])[^-‐－～〜~]*?(?:{_NOTE_WORDS})[^-‐－～〜~]*[-‐－～〜~]\s*$|"
                           r"\s+\[(?-i:[A-Z0-9]{2,6})\]\s*$",
                           re.IGNORECASE)
# a title's own words on its tie-up at its end: "(アニメ幼女社長R EDテーマ)", " - TV애니메이션 『유루캠프』 ED테마", and
# the work a cover album names a song's origin by, "(from 侵略!イカ娘)", "(『作品』より)"
_TIEUP_WORDS = r"テーマ|主題歌|挿入歌|(?<![A-Za-z])(?:OP|ED)(?![A-Za-z])|오프닝|엔딩|테마|삽입곡|주제가|주제곡"
_TIEUP_NOTE = re.compile(rf"\s*[\(（][^)）]*?(?:{_TIEUP_WORDS})[^)）]*[\)）]\s*$|\s+-\s+[^-]*?(?:{_TIEUP_WORDS})[^-]*$|"
                         r"\s*[\(（\[【]\s*(?i:from)\s+[^)）\]】]+[\)）\]】]\s*$|"
                         r"\s*[\(（\[【][^)）\]】]*[「『][^」』]+[」』]\s*より\s*[\)）\]】]\s*$")
# a version made of another's song, whose artist field is not the song's artists: a remix, a DJ's bootleg, a cover;
# an album of covers, its singers not the songs' (歌ってみた, a tribute)
_REMIX = re.compile(r"(?<![A-Za-z])(?:remix|mix|bootleg|flip|rework|refix|edit|cover|arrange)(?![A-Za-z])",
                    re.IGNORECASE)
_COVER_ALBUM = re.compile(r"歌ってみた|トリビュート|カバー|(?<![A-Za-z])(?:tribute|covers?)(?![A-Za-z])|커버|트리뷰트",
                          re.IGNORECASE)


def credit_untold(title: str, artists: list[str], album: str = "") -> bool:
    """The track's credit cannot name the song's singers: it names no one (Various Artists), or the track is a remix's,
    a DJ's bootleg's or a cover's ("曲 (DJ Bootleg)", a cover album's): its remixer or its singer, whom the original's
    sources do not name. Where none of them names the credit, the song is taken by its name alone (the web's pages,
    the table's rows)."""
    return (not artists or bool(_REMIX.search(title or "") and not _REMIX.search(song_title(title or "")[0]))
            or bool(_COVER_ALBUM.search(album or "")))
# its Korean translation in a parenthesis at its end, after a title in another script: "ツナグ、ソラモヨウ (이어진 하늘 모양)",
# "最高(さあ行こう！) (최고(자, 가자)!)"; its romanization after a Japanese title: "ちょちょちょ!… (Cho Cho Cho! …)"
_HANGUL = re.compile(r"[가-힣]")
_JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")
_ROMAN = re.compile(r"[A-Za-z][A-Za-z\s!?.,'’&\-]*")
# a mark a title is decorated with (♥, ☆, ♪), not a letter of it
_MARK = re.compile(r"[\u2600-\u27bf\u2b50\u2661-\u2667]")
# an instrumental's word after the title with no bracket: "… Inst", "… off vocal"
_BARE_INSTRUMENTAL = re.compile(rf"\s+(?:{titles.INSTRUMENTAL_WORDS})\s*$", re.IGNORECASE)
_CREDIT_WORD = re.compile(r"(?:feat\.|ft\.|feat\s|featuring\s|prod\.|prod\s)\s*", re.IGNORECASE)
_FEAT = re.compile(r"(?:\s+|\s*[\(（]\s*)(?:feat\.|ft\.|feat\s|featuring\s|prod\.|prod\s)\s*(?P<who>[^)）]+)[\)）]?\s*$",
                   re.IGNORECASE)
_ARTIST_SPLIT = re.compile(r"\s+from\s+|\s+meets\s+|\s+\+\s+|\s*(?:featuring|feat\.?|ft\.|&|＆|×|/|／|,|、)\s*",
                           re.IGNORECASE)
# a middle dot is a name's own between two katakana words, a foreign or a character's full name ("リリー・ベイカー",
# "アフィリア・サーガ"), or more with a "the" ("アフター・ザ・レイン"), and between single letters ("M・A・O"); else it
# lists names ("シャミ子・桃・リリス・ミカン")
_DOT = re.compile(r"\s*[・･]\s*")
_KATAKANA_WORD = re.compile(r"[ァ-ヺー]+")
_LETTER = re.compile(r"[^\W\d_]")
# an "&" between two single letters and a "/" between numbers are a name's own: "M&M", "22/7"
_INSIDE_NAME = re.compile(r"(?<![^\W_])[^\W_][&＆][^\W_](?![^\W_])|(?<![^\W_])\d+[/／]\d+(?![^\W_])")
# a part kept whole while the others split: its place in the text (private use characters, in no artist field)
_SAVED = re.compile("(\\d+)")
# the names artist_names keeps whole, with a separator in them ("Wake Up, Girls!") or under 3 letters ("μ's"): the
# shipped list and the user's beside it (core.controls.shortcuts' convention), one name a line, a note after a tab,
# "#" a comment
NAMES_FILE = "assets/artists/default_artist_names.tsv"
USER_NAMES_FILE = "assets/artists/artist_names.tsv"
# a credit after a bracketed name: "SawanoHiroyuki[nZk]:Aimer" (not every colon: "Re:vale" is one name)
_COLON_CREDIT = re.compile(r"(?<=[\]】)）])\s*[:：]\s*")
# a character's credit: "キャラA(CV.声優A)", "キャラB(CV:声優B)", "キャラC(cv.声優C)"
_VOICE = re.compile(r"(?P<who>[^\s(（\[【\]】&＆/／,、]*)\s*[\(（]\s*(?:CV|C\.V\.|声)\s*[.:：．・]?\s*(?P<cast>[^)）]+)[\)）]",
                    re.IGNORECASE)
# a name's parenthesis without "CV": its voice actor or its members, "シャロ(内田真礼)", "ゆいかおり(小倉唯&石原夏織)"
_MEMBERS = re.compile(r"[\(（](?P<who>[^)）]+)[\)）]")
# the voice actors after the characters, "Unit(キャラA・キャラB)/CV:声優A・声優B": the mark left out
_CV_MARK = re.compile(r"^(?:CV|C\.V\.)\s*[.:：．]?\s*|^声\s*[:：]\s*", re.IGNORECASE)


def title_note(title: str) -> str:
    """The words on its tie-up a title ends with ("(アニメ幼女社長R EDテーマ)"), "" for none."""
    m = _TIEUP_NOTE.search(_VERSION_NOTE.sub("", title.strip()))
    return m.group(0) if m else ""


def song_title(title: str) -> tuple[str, list[str]]:
    """The song's name as an article writes it, and the artists the title credits: a version note at its end
    ("(TV size)", "(Instrumental)") and a "feat. …" left out (that artist kept)."""
    featured: list[str] = []
    previous = None
    while previous != title:
        previous = title
        title = _VERSION_NOTE.sub("", title)
        title = _TIEUP_NOTE.sub("", title)
        title = _BARE_INSTRUMENTAL.sub("", title) if _BARE_INSTRUMENTAL.sub("", title).strip() else title
        start = _last_parenthesis(title)
        if start is not None and start > 0:
            inside, before = title[start + 1:-1].strip(), title[:start].rstrip()
            credit = _CREDIT_WORD.match(inside)     # "(feat. キャラ (CV:声優))", a parenthesis of its own inside
            if credit:
                featured.append(inside[credit.end():].strip())
                title = before
                continue
            if ((_HANGUL.search(inside) and not _HANGUL.search(before))
                    or (_ROMAN.fullmatch(inside) and _JAPANESE.search(before))):
                title = before
        m = _FEAT.search(title)
        if m and m.start() > 0:     # unbracketed, the credit runs to the end: "feat.キャラ(CV:声優)"
            bracketed = re.match(r"\s*[\(（]", m.group(0))
            featured.append((m.group("who") if bracketed else title[m.start("who"):]).strip())
            title = title[:m.start()]
    return title.strip(), featured


def _last_parenthesis(title: str) -> Optional[int]:
    """Where the parenthesis closing the title opens, the ones inside it counted: "a (b (c))" -> 2; None for none."""
    title = title.rstrip()
    if not title.endswith((")", "）")):
        return None
    depth = 0
    for i in range(len(title) - 1, -1, -1):
        depth += title[i] in ")）"
        depth -= title[i] in "(（"
        if depth == 0:
            return i if i > 0 else None
    return None


def artist_names(artist: str, featured: list[str] = ()) -> list[str]:
    """The names an artist field holds ("A from B", "A feat. B", "A & B"), with the title's featured artists: an
    article may credit any of them. A character's credit, "Unit[キャラA(CV.声優A)&…]", gives the unit, then the
    voice actors (their pages list the songs they sang), then the characters. A parenthesis without "CV" gives its
    names after the one before it: "シャロ(内田真礼)" its voice actor, "ゆいかおり(小倉唯&石原夏織)" its members."""
    names, cast, characters, saved = [], [], [], []
    for part in [artist, *featured]:
        part = _COLON_CREDIT.sub(" / ", _keep_names(part or "", saved))
        for m in _VOICE.finditer(part):
            cast += _split(m.group("cast"))
            characters += _split(m.group("who"))
        rest = _VOICE.sub(" / ", part)
        for m in _MEMBERS.finditer(rest):
            if not re.search(_NOTE_WORDS, m.group("who"), re.IGNORECASE):
                cast += _split(m.group("who"))
        rest = re.sub(r"[\[\]【】]", " / ", _MEMBERS.sub(" / ", rest))
        names += _split(rest)
    names = [_CV_MARK.sub("", _SAVED.sub(lambda m: saved[int(m.group(1))], n).strip())
             for n in names + cast + characters if n and n.strip()]
    short = _kept_folded(kept_names())
    return [n for n in dict.fromkeys(names) if (len(reading.fine_key(n)) >= 3 or n.casefold() in short)
            and not _COMPILATION.match(n.strip())]


# a compilation's artist field: no artist (an article never credits it; a search with it finds anything)
_COMPILATION = re.compile(r"^(?:Various Artists?|V\.?\s?A\.?|オムニバス|ヴァリアス・?アーティスト|"
                          r"(?:여러|다양한)\s?아티스트)$", re.IGNORECASE)


@lru_cache(maxsize=1)
def kept_names() -> tuple[str, ...]:
    """The names kept whole (NAMES_FILE, then USER_NAMES_FILE), the longest first."""
    names: dict[str, None] = {}
    for path in (NAMES_FILE, USER_NAMES_FILE):
        try:
            text = resource_path(path).read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            name = line.split("\t", 1)[0].strip()
            if name and not name.startswith("#"):
                names.setdefault(name)
    return tuple(sorted(names, key=len, reverse=True))


def _keep_names(text: str, saved: list[str]) -> str:
    """``text`` with each kept name holding a separator, and each separator inside a name ("M&M", "22/7"), saved
    (``saved``) and put as its place (_SAVED): no split reaches them. A kept name as a whole word only."""
    def save(m: re.Match) -> str:
        saved.append(m.group(0))
        return f"{len(saved) - 1}"

    for pattern in _kept_patterns(kept_names()):
        text = pattern.sub(save, text)
    return _INSIDE_NAME.sub(save, text)


@lru_cache(maxsize=1)
def _kept_folded(names: tuple[str, ...]) -> frozenset[str]:
    return frozenset(k.casefold() for k in names)


@lru_cache(maxsize=1)
def _kept_patterns(names: tuple[str, ...]) -> tuple[re.Pattern, ...]:
    """The kept names holding a separator, each as a whole word (_keep_names), compiled once per list."""
    return tuple(re.compile(rf"(?<![^\W_]){re.escape(name)}(?![^\W_])", re.IGNORECASE) for name in names
                 if _ARTIST_SPLIT.search(name) or _DOT.search(name) or _COLON_CREDIT.search(name) or "(" in name)


def _split(text: str) -> list[str]:
    """``text``'s names at the separators; a middle dot splits only a list (_DOT)."""
    out = []
    for part in _ARTIST_SPLIT.split(text):
        words = _DOT.split(part)
        katakana = all(_KATAKANA_WORD.fullmatch(w) for w in words)
        if len(words) == 1 or (katakana and (len(words) == 2 or "ザ" in words[1:-1])) or \
                all(len(w) == 1 and _LETTER.fullmatch(w) for w in words):
            out.append(part)
        else:
            out += words
    return out


def _role_in(label: str) -> Optional[tuple[str, int]]:
    """The role a heading or a label names (its number when it says one), or None."""
    for word, role in ROLE_WORDS:
        at = label.find(word)
        if at >= 0:
            digits = re.match(r"\s*([0-9０-９])", label[at + len(word):])
            seq = int(digits.group(1).translate(str.maketrans("０１２３４５６７８９", "0123456789"))) if digits else 0
            return role, seq
    return None


def listed_work(page: str) -> str:
    """The work a page is, where it lists a song: its title, a discography page's work (作品のディスコグラフィ:
    作品), a songs' page's quoted work (「けいおん!」イメージソング: けいおん!)."""
    title = re.sub(r"\s*\([^)]*\)$", "", page)
    m = _LISTING.match(title)
    return (m.group(1) or m.group(2)) if m else title


def found_in(name: str, texts: list[str], similar: bool = True) -> list[int]:
    """The texts naming ``name`` as the library's search finds a title (core.search.reading.find): its letters contained,
    its sounds contained (最高潮! / 最高潮！, ヴァ / バ), or with ``similar`` nearly contained (one sound off per
    reading.SIMILAR_EVERY letters: a long vowel, a small kana, a typing slip)."""
    q_fine, q_norm = reading.fine_key(name), reading.normalize(name)
    keys = [(reading.fine_key(t), reading.normalize(t)) for t in texts]
    found = reading.find([(q_fine, q_norm)], keys, similar=similar)
    return sorted(i for i in found if not _inside_longer_name(name, texts[i])
                  and (name in texts[i] or _by_sounds(name, q_fine, q_norm, texts[i], similar)))


# the marks a name ends at (one the name itself has aside: 1/3の純情な感情, 「」 inside none)
_NAME_ENDS = "「」『』“”\"（）()【】［］[]〈〉《》|、。，,／/：:；;　\n"


def _ends_not_in(name: str, marks: str) -> str:
    """The ``marks`` ``name`` has not, a full-width one as its half-width (二重の虹(ダブル レインボウ) has （）)."""
    folded = unicodedata.normalize("NFKC", name)
    return "".join(c for c in marks if unicodedata.normalize("NFKC", c) not in folded)


def _pieces(name: str, text: str) -> list[str]:
    """``text`` cut at the marks a name ends at that ``name`` has not."""
    marks = _ends_not_in(name, _NAME_ENDS)
    return [p for p in re.split("[" + re.escape(marks) + "]", text) if p.strip()] if marks else [text]


def _by_sounds(name: str, q_fine: str, q_norm: str, text: str, similar: bool) -> bool:
    """``name`` found in ``text`` by its sounds alone: in one piece of it (a name is not written across a quote mark,
    a bracket or a cell's bar: アニメ』トロベル read together is no "metrobell"; the reading search's measures are
    a title's against a title's, and a whole line gives chance matches by its length), where a sound starts, not
    inside one (えがお is not in 鴨居つばめ's …me|kao…); its sounds as the search forgives them (the normalized key:
    voicing, ヴァ / バ; or nearly, one sound off) only for a name of reading.SIMILAR_MIN letters on, a shorter one so
    forgiven being another word (ニンク is not オープニング's)."""
    long = len(q_norm) >= reading.SIMILAR_MIN
    for piece in _pieces(name, text):
        p_fine, p_norm = reading.fine_key(piece), reading.normalize(piece)
        if _at_sound(q_fine, p_fine) or (long and _at_sound(q_norm, p_norm)):
            return True
        if similar and long and reading.rank([(q_fine, q_norm)], [(p_fine, p_norm)], similar=True).get(0) \
                == reading.TIER["similar"]:
            return True
    return False


def _at_sound(sub: str, s: str) -> bool:
    """``sub`` within the romanized ``s`` where a sound starts: after a vowel, a mark, ん before a consonant, or the
    same consonant (っ), never after another consonant (inside k|ya, me|kao)."""
    if not sub:
        return False
    at = s.find(sub)
    while at >= 0:
        prev = s[at - 1] if at else ""
        if (not prev or not prev.isalpha() or prev in "aeiou" or (prev == "n" and sub[0] not in "aeiouy")
                or (prev == sub[0] and prev not in "aeiou")):
            return True
        at = s.find(sub, at + 1)
    return False


_QUOTE = re.compile(r"[「『]([^「」『』\n]*)[」』]")
_KATAKANA = re.compile(r"[ァ-ヺー]")
_LATIN = re.compile(r"[A-Za-z]")


def _cells(name: str, text: str) -> list[tuple[int, int]]:
    """A table row's cells in ``text`` (its line ``| a || b`` / ``! a !! b``; a cell's attributes before its own bar
    left out), each cut at a list's separators the name has not (``曲A / 曲B``): (start, end)."""
    stripped = text.lstrip()
    if stripped[:1] not in ("|", "!"):
        return []
    sep = "||" if stripped[0] == "|" else "!!"
    out, at = [], len(text) - len(stripped) + 1
    for cell in stripped[1:].split(sep):
        start = at
        bar = cell.find("|")
        if bar >= 0 and "=" in cell[:bar]:          # rowspan="3" |2012年
            start += bar + 1
        seps = _ends_not_in(name, "/／、，")
        for m in re.finditer(rf"[^{re.escape(seps)}]+" if seps else r".+", text[start:at + len(cell)]):
            out.append((start + m.start(), start + m.end()))
        at += len(cell) + len(sep)
    return out


def _inside_longer_name(name: str, text: str) -> bool:
    """Every place ``name`` is written in ``text`` is inside a longer name: a longer quoted one or a table cell's (a
    quoted name or a cell is one name: 「AB」 is not the song B, nor a cell LIGHTS of SKY the song LIGHTS!; its version
    note and its "feat. …" aside, 『曲 (TV size)』, | 曲 feat. 歌手 ||), or a longer word of the letters it starts or ends with, katakana or Latin (a katakana
    word runs on unspaced: ヒカリ is not a song in ミナヒカリ, a character's name; a Latin word ends at a letter
    that is not one). A name not written as it is, its letters without its marks at either end (LIGHTS! as LIGHTS)."""
    written = name if name in text else re.sub(r"^[\W_]+|[\W_]+$", "", name)
    if not written or written not in text:
        return False
    key = reading.fine_key(name)

    def named(a: int, b: int) -> bool:
        """The quote's or cell's name is the song's, cleaned as its title is (song_title: a "feat. …", a version or
        tie-up note at its end; any parenthesis at its end too, 『曲 (TV size)』, 曲（作詞）)."""
        inner, before = text[a:b], None
        while inner != before:
            before = inner
            inner = re.sub(r"\s*[(（][^)）]*[)）]\s*$", "", song_title(inner)[0])
        return reading.fine_key(inner) == key
    quotes = [(m.start(1), m.end(1)) for m in _QUOTE.finditer(text)]
    own = [s for s in quotes if named(*s)]
    longer = [s for s in quotes + _cells(name, text) if not named(*s)]

    def runs_on(letter: str, at: int) -> bool:
        if not 0 <= at < len(text):
            return False
        return any(r.match(letter) and r.match(text[at]) for r in (_KATAKANA, _LATIN))
    at = text.find(written)
    while at >= 0:
        end = at + len(written)
        if any(a <= at and end <= b for a, b in own):
            return False
        if not any(a <= at and end <= b for a, b in longer) and not runs_on(written[0], at - 1) \
                and not runs_on(written[-1], end):
            return False
        at = text.find(written, at + 1)
    return True


def _mark(line: str) -> str:
    return re.match(r"[#*:;]*", line.strip()).group(0)


def _entry(lines: list[str], i: int) -> list[str]:
    """The line naming the song and the lines describing it: a table cell's row (its next cells, to |-), a list
    item's or a label's deeper lines (# song / #: …, ; 「song」 / : …), a heading's paragraph (=== song === / text);
    a line of running text alone (the next line is another paragraph, another song's)."""
    first = lines[i].strip()
    mark = _mark(first)
    base = mark[:-1] if mark.endswith(";") else mark
    out = [lines[i]]
    for line in lines[i + 1:i + (8 if first.startswith(("|", "!")) else 5)]:
        text = line.strip()
        if first.startswith(("|", "!")):
            if text.startswith(("|-", "|}", "{|")):
                break
            out.append(line)
            continue
        if first.startswith("="):
            if text.startswith("=") or _mark(text):
                break
            if text:
                out.append(line)
            continue
        m = _mark(text)
        if not text or not (m.startswith(base) and len(m) > len(base) and not m.endswith(";")
                            and (mark.endswith(";") or len(m) > len(mark))):
            break
        out.append(line)
    if first.startswith(("|", "!")):
        out += _spanned(lines, i)
    return out


_ROWSPAN = re.compile(r'^\s*[|!]?\s*[^|]*?rowspan\s*=\s*"?(\d+)"?[^|]*\|(?!\|)(.*)$')


def _spanned(lines: list[str], i: int) -> list[str]:
    """The cells of the rows above a table row's that span down over it (rowspan="6"|テレビアニメ『…』挿入歌 written
    once for six songs): its row's cells as much as its own."""
    out, rows_back = [], 0
    for back in range(i - 1, max(-1, i - 80), -1):
        text = lines[back].strip()
        if text.startswith(("{|", "|}")):
            break
        if text.startswith("|-"):
            rows_back += 1
            continue
        if not text.startswith(("|", "!")):
            continue
        for cell in re.split(r"\|\||!!", text):
            m = _ROWSPAN.match(cell)
            if m and int(m.group(1)) > rows_back and m.group(2).strip():
                out.append("|" + m.group(2).strip())
    return out


def _listed_role(lines: list[str], i: int, entry: list[str], song: str = "") -> Optional[tuple[str, int]]:
    """The role a work's page lists the song under: before the song on its line, else in the lines describing it
    (": …のオープニングテーマ。"; not a work inside the work's, nor another song's: 「最高！」は…), else in the heading
    or label above it."""
    line = lines[i]
    before = line[:line.find("「")] if "「" in line else ""
    label = _role_in(before) if before.strip() else None
    for after in entry[1:]:
        if label is not None:
            break
        role_at = re.search(_ROLE_RE, after)
        if not _FICTION.search(after) and not (song and role_at and _other_songs_mention(after, role_at.start(), song)):
            label = _role_in(after)
    for back in range(i - 1, max(-1, i - 7), -1):
        if label is not None:
            break
        prev = lines[back].strip()
        if prev.startswith(("=", ";")) and "「" not in prev:
            label = _role_in(prev)
    return label


_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")


def _other_songs_mention(window: str, at: int, song: str) -> bool:
    """A tie-up stated of another song: its sentence names a song before it that is not ``song`` (a double A-side's
    「最高！」は…『作品』オープニングテーマ, read where 二重の虹 is named)."""
    start = window.rfind("。", 0, at) + 1
    before = window[start:at]
    m = re.search(r"[「『]([^」』\n]{1,80})[」』]\s*(?:は|が|も)", before)
    return m is not None and not (found_in(song, [m.group(1)]) or found_in(m.group(1), [song]))


def _other_song_after(window: str, end: int, song: str) -> bool:
    """A tie-up stated of another song: the role is followed by that song's quoted name (a song's page:
    『作品』第2期…オープニングテーマ「前の曲」以来, the earlier song's). A name a role follows is another work's (a track
    list's lines run together: …エンディングテーマ「催し」テーマソング)."""
    m = re.match(r"\s*[「『]([^」』\n]{1,80})[」』]", window[end:])
    return (m is not None and not _WORK_ROLE.match(window, end + m.end())
            and not (found_in(song, [m.group(1)]) or found_in(m.group(1), [song])))


_WORK_ROLE = re.compile(r"\s*(?:の)?\s*\w{0,4}(?:テーマ|主題歌|挿入歌|イメージソング|CMソング|応援ソング|タイアップ)")


def _without_other_tracks(lines: list[str], song: str) -> list[str]:
    """A song's own page without its other tracks' items in its track lists (# ミライボタン, #: …エンディングテーマ):
    a single's coupling song's tie-up is its own."""
    out, skip = [], None        # skip: the mark of the other track's item being skipped
    for line in lines:
        mark = _mark(line)
        if skip is not None:
            if mark.startswith(skip) and len(mark) > len(skip):
                continue        # its description
            skip = None
        if mark.endswith("#"):
            title = re.sub(r"\s*\[[\d:]+\]\s*$", "", line.strip()[len(mark):]).strip()
            if title and not (found_in(song, [title]) or found_in(title, [song])):
                skip = mark
                continue
        out.append(line)
    return out


def _without_covers(lines: list[str]) -> list[str]:
    """A song's own page without its covers' section (== カバー ==): a work there is the cover's (カバー by a game's
    character, in the game), not the song's."""
    out, skip = [], 0          # skip: the level of the covers' heading being skipped (0: none)
    for line in lines:
        m = _HEADING.match(line.strip())
        if m:
            level = len(m.group(1))
            if skip and level <= skip:
                skip = 0
            if not skip and "カバー" in m.group(2):
                skip = level
        if not skip:
            out.append(line)
    return out


def mentions(wikitext: str, song: str, whole: bool, page: str = "") -> list[tuple[str, str, str, int, str, str]]:
    """The tie-ups a page states for the song, in the order it states them: (work, its page, role, number, detail,
    category), each once. ``whole``:
    every line (the song's own page; there a work named by its medium alone, メディアミックスプロジェクト『…』, too,
    with no role), else each line naming the song with the lines describing it (`_entry`).
    ``page``: the page read, the work (`listed_work`) where it lists the song without naming a work: under the role
    of its line, its description or its heading / label, else with none (tieup.UNSPECIFIED; the caller checks the
    page is a work)."""
    text, pages = _plain(wikitext)
    lines = text.split("\n")
    key = reading.fine_key(song)
    at = found_in(song, lines) if key and not whole else []
    if len(key) <= 2:       # a name of a letter or two is in any line (ハッピー's ピ for ぴ): only quoted, or alone
        quoted = re.compile(rf"[「『\"“]\s*{re.escape(song)}\s*[」』\"”]")
        at = [i for i in at if quoted.search(lines[i]) or reading.fine_key(lines[i].strip(" #*:;|")) == key]
    entries = [(-1, _without_other_tracks(_without_covers(lines), song))] if whole else \
        [(i, _entry(lines, i)) for i in at]
    found: dict[tuple, tuple] = {}
    stated_at: dict[tuple, tuple] = {}     # where each is stated first: its entry, its place in it
    work = listed_work(page) if page and not whole else ""
    work_page = page if work == re.sub(r"\s*\([^)]*\)$", "", page) else work
    for i, entry in entries:
        window = " ".join(entry)
        stated = False
        for m in _MENTION.finditer(window):
            name = m.group("work").strip()
            if not name or reading.fine_key(name) == key or (found_in(song, [name]) and found_in(name, [song])):
                continue                                          # the song itself, quoted
            if _FICTION.search(window[max(0, m.start("work") - 8):m.start("work")]):
                continue
            if _other_songs_mention(window, m.start(), song) or _other_song_after(window, m.end(), song):
                continue
            seq = int(m.group("seq").translate(str.maketrans("０１２３４５６７８９", "0123456789")) or 0)
            role = _role(m.group("role"))
            after = window[m.end():m.end() + 40].split("。")[0]     # the same sentence's episodes only
            episodes = _EPISODES.search(after)
            found.setdefault((name, role, seq), (name, pages.get(name, name), role, seq,
                                                 episodes.group(0) if episodes else "", _category(m.group("medium"))))
            stated_at.setdefault((name, role, seq), (i, m.start()))
            stated = True
        for m in _WORK_NAMED.finditer(window) if whole else ():    # the song's own page: its work without a role
            name = m.group("work").strip()
            if (not name or reading.fine_key(name) == key or any(k[0] == name for k in found)
                    or _FICTION.search(window[max(0, m.start("work") - 8):m.start("work")])
                    or _other_songs_mention(window, m.start(), song)):
                continue
            found[(name, tieup.UNSPECIFIED, 0)] = (name, pages.get(name, name), tieup.UNSPECIFIED, 0, "",
                                                   _category(m.group("medium")))
            stated_at.setdefault((name, tieup.UNSPECIFIED, 0), (i, m.start()))
        if work and not stated:      # listed here without a work named: this page's work
            role, seq = _listed_role(lines, i, entry, song) or (tieup.UNSPECIFIED, 0)
            found.setdefault((work, role, seq), (work, work_page, role, seq, "", "other"))
            stated_at.setdefault((work, role, seq), (i, len(window)))
    return [found[k] for k in sorted(found, key=lambda k: stated_at[k])]


class _Memo:
    """A search's requests answered once each (a page's item is asked for by the work check and by its names)."""

    def __init__(self, api: Wikimedia):
        self._api = api
        self._answers: dict[tuple, dict] = {}

    def get(self, url: str, **params) -> dict:
        key = (url, *sorted(params.items()))
        if key not in self._answers:
            self._answers[key] = self._api.get(url, **params)
        return self._answers[key]

    def has(self, url: str, params: dict) -> bool:
        return (url, *sorted(params.items())) in self._answers

    def seed(self, url: str, params: dict, answer: dict) -> None:
        """The answer a request would get, known from another (prefetch_categories)."""
        self._answers.setdefault((url, *sorted(params.items())), answer)


def _entity(api, page: str, wiki: str = WIKIPEDIA) -> tuple[Optional[str], dict]:
    """A Wikipedia page's (Japanese, or ``wiki``'s) Wikidata item and its labels, aliases and claims; (None, {})
    where it has none."""
    try:
        info = api.get(wiki, **_pageprops_params([page]))
        item = (info.get("query", {}).get("pages") or [{}])[0].get("pageprops", {}).get("wikibase_item")
        if not item:
            return None, {}
        data = api.get(WIKIDATA, **_entities_params([item]))
        return item, data.get("entities", {}).get(item, {})
    except Busy:
        raise           # the lookup fails: not kept without the work's names
    except Exception:
        return None, {}


def _categories_params(titles: list[str]) -> dict:
    return {"action": "query", "prop": "categories", "titles": "|".join(titles), "cllimit": "max",
            "clshow": "!hidden", "redirects": "1"}


def _categories(api, titles: list[str], wiki: str = WIKIPEDIA) -> tuple[list[dict], list[str]]:
    """The pages (titles, at most 50) as the API gives them, and the categories they are in (no hidden ones)."""
    out = api.get(wiki, **_categories_params(titles))
    pages = out.get("query", {}).get("pages") or []
    return pages, [c.get("title", "").split(":", 1)[-1] for p in pages for c in p.get("categories", [])]


def _pageprops_params(titles: list[str]) -> dict:
    return {"action": "query", "prop": "pageprops", "titles": "|".join(titles), "redirects": "1"}


def _text_params(titles: list[str]) -> dict:
    return {"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "titles": "|".join(titles),
            "redirects": "1"}


def _both_params(titles: list[str]) -> dict:
    """The pages' Wikidata items and their texts in one request: its answer is each title's _pageprops_params and
    _text_params answer (_seed_pages)."""
    return {**_text_params(titles), "prop": "pageprops|revisions"}


def _entities_params(ids: list[str]) -> dict:
    return {"action": "wbgetentities", "ids": "|".join(ids), "props": "labels|aliases|claims",
            "languages": "|".join(WIKIDATA_LANGS)}


def _batch_categories(api, titles: list[str], params_of=None) -> dict[str, dict]:
    """Each title's page as a lone request would give it (its redirect followed; its categories, or what
    ``params_of`` asks), asked 50 titles a request (the API's continuation followed: categories are counted over
    the 50)."""
    params_of = params_of or _categories_params
    out: dict[str, dict] = {}
    for start in range(0, len(titles), 50):
        chunk = titles[start:start + 50]
        entries: dict[str, dict] = {}
        moved: dict[str, str] = {}
        params = params_of(chunk)
        for _ in range(20):
            ans = api.get(WIKIPEDIA, **params)
            q = ans.get("query", {})
            for m in q.get("normalized", []) + q.get("redirects", []):
                moved[m.get("from", "")] = m.get("to", "")
            for page in q.get("pages") or []:
                e = entries.setdefault(page.get("title", ""), {})
                for k, v in page.items():       # a page's text may come in a later answer than its first mention
                    if k == "categories":
                        e.setdefault(k, []).extend(v)
                    elif k == "revisions" and not e.get(k):
                        e[k] = v
                    else:
                        e.setdefault(k, v)
            more = ans.get("continue")
            if not more:
                break
            params = {**params_of(chunk), **more}
        for t in chunk:
            at, seen = t, set()
            while at in moved and at not in seen:
                seen.add(at)
                at = moved[at]
            if at in entries:
                out[t] = entries[at]
    return out


ENTITIES_PER_REQUEST = 10      # Wikidata items with their claims: a large answer each


def _seed_pages(api: "_Memo", items: list[str], texts: list[str] = ()) -> None:
    """The answers for these titles not asked yet, 50 titles a request: their Wikidata items (``items``: a work's
    page, _pageprops_params), their texts too (``texts``: a work's page and its adaptations', _text_params), both
    from one request where a title asks both."""
    texts = [t for t in dict.fromkeys(texts) if t and "|" not in t and not api.has(WIKIPEDIA, _text_params([t]))]
    items = [t for t in dict.fromkeys(items) if t and "|" not in t and t not in texts
             and not api.has(WIKIPEDIA, _pageprops_params([t]))]
    for title, entry in _batch_categories(api, texts, _both_params).items():
        api.seed(WIKIPEDIA, _text_params([title]), {"query": {"pages": [entry]}})
        api.seed(WIKIPEDIA, _pageprops_params([title]), {"query": {"pages": [entry]}})
    for title, entry in _batch_categories(api, items, _pageprops_params).items():
        api.seed(WIKIPEDIA, _pageprops_params([title]), {"query": {"pages": [entry]}})


def prefetch_names(api: "_Memo", pages: list[str], categories: Optional[list[Optional[str]]] = None) -> None:
    """_work_names' requests for these works' pages answered ahead, 50 pages a request: their Wikidata items, with
    their texts and their adaptations' (work_dates.companions) where ``categories`` (beside ``pages``) gives the
    work's category (None: its date known, no text asked); the items ENTITIES_PER_REQUEST a request (each work's
    names otherwise two requests, a second apart)."""
    pairs = [(p, categories[i] if categories else None) for i, p in enumerate(pages) if p and "|" not in p]
    pages = list(dict.fromkeys(p for p, _c in pairs))
    _seed_pages(api, pages, [t for p, c in dict.fromkeys(pairs) if c for t in [p] + work_dates.companions(p, c)])
    items = []
    for title in pages:
        info = api.get(WIKIPEDIA, **_pageprops_params([title]))
        item = (info.get("query", {}).get("pages") or [{}])[0].get("pageprops", {}).get("wikibase_item")
        if item and not api.has(WIKIDATA, _entities_params([item])):
            items.append(item)
    items = list(dict.fromkeys(items))
    for start in range(0, len(items), ENTITIES_PER_REQUEST):
        chunk = items[start:start + ENTITIES_PER_REQUEST]
        found = api.get(WIKIDATA, **_entities_params(chunk)).get("entities", {})
        for item in chunk:
            if item in found:
                api.seed(WIKIDATA, _entities_params([item]), {"entities": {item: found[item]}})


def prefetch_categories(api: "_Memo", pages: list[str]) -> None:
    """page_category's requests for these pages answered ahead, 50 titles a request: each page's categories and its
    categories' own, as page_category asks them one by one (a song's candidate works: 31 on average, two requests
    each, a second apart). A page the answers do not hold is asked alone as before."""
    pages = [p for p in dict.fromkeys(pages) if p and ("|" not in p)]
    own = _batch_categories(api, [p for p in pages if not api.has(WIKIPEDIA, _categories_params([p]))])
    for title, entry in own.items():
        api.seed(WIKIPEDIA, _categories_params([title]), {"query": {"pages": [entry]}})
    parents_of: dict[str, list[str]] = {}
    for title in pages:
        pages_, cats = _categories(api, [title])
        info = pages_[0] if pages_ else {}
        if cats and info and not info.get("missing") and "invalid" not in info:
            parents_of[title] = [f"Category:{c}" for c in cats[:50]]
    wanted = [c for cs in parents_of.values() for c in cs]
    above = _batch_categories(api, [c for c in dict.fromkeys(wanted)
                                    if not api.has(WIKIPEDIA, _categories_params([c]))])
    for c, entry in above.items():
        api.seed(WIKIPEDIA, _categories_params([c]), {"query": {"pages": [entry]}})
    for cs in parents_of.values():
        if not api.has(WIKIPEDIA, _categories_params(cs)) and all(c in above or api.has(WIKIPEDIA, _categories_params([c]))
                                                                 for c in cs):
            entries = [api.get(WIKIPEDIA, **_categories_params([c])).get("query", {}).get("pages", [{}])[0]
                       for c in cs]
            api.seed(WIKIPEDIA, _categories_params(cs), {"query": {"pages": entries}})


def _not_a_work(api, page: str) -> bool:
    """A page that is a person's, a group's or a record's by its categories (_NOT_WORK_CATEGORY)."""
    try:
        return any(_NOT_WORK_CATEGORY.search(c) for c in _categories(api, [page])[1])
    except Busy:
        raise
    except Exception:
        return False


def wiki_spelling(name: str) -> str:
    """``name`` as Japanese Wikipedia titles a page (記事名の付け方): NFKC (full-width letters half-width), and where
    it had a full-width ! or ?, a space after them where a letter follows (…舞い降りた！プレシャス・フレンズ, the page
    …舞い降りた! プレシャス・フレンズ). No request."""
    nfkc = unicodedata.normalize("NFKC", name)
    if re.search(r"[！？]", name):
        nfkc = re.sub(r"([!?]+)(?=[^\s!?」』)）\]】])", r"\1 ", nfkc)
    return nfkc


def _title_of(api, page: str) -> str:
    """A work's page as Wikipedia titles it: a 『title』 written with full-width letters where the page's title has
    them half-width (『THE IDOLM@STER MOVIE 輝きの向こう側へ！』, the page …へ!) is the NFKC spelling where the one
    written has no page (wiki_spelling)."""
    nfkc = wiki_spelling(page)
    if nfkc == page:
        return page
    try:
        pages = api.get(WIKIPEDIA, action="query", titles=page, redirects="1").get("query", {}).get("pages") or [{}]
    except Busy:
        raise
    except Exception:
        return page
    return nfkc if pages[0].get("missing") else page


def _franchise_category(api, title: str) -> bool:
    """Category:``title`` is a franchise's: a category above it is a work's (_FRANCHISE_PARENT, _WORK_CATEGORY)."""
    try:
        above = _categories(api, [f"Category:{title}"])[1]
    except Busy:
        raise
    except Exception:
        return False
    return any(_FRANCHISE_PARENT.search(c) or _WORK_CATEGORY.search(c) for c in above)


def page_category(api, page: str) -> Optional[str]:
    """The category of the work a Japanese Wikipedia page is, by its Wikipedia categories and theirs, or None: not a
    work's page (a person's, a group's, a record's, or no page). A work (_WORK_CATEGORY, or its franchise's own
    category) about idols (アイドルを題材とした…, on it or on its categories: アイドルマスター's is) is a 2D idol, and so
    is a fictional idol group (架空の音楽グループ with idols in its name or categories: a school idol club); a
    fictional band with no idols is its work's, not a work."""
    try:
        pages, cats = _categories(api, [page])
        info = pages[0] if pages else {}
        if not info or info.get("missing") or "invalid" in info:
            return None
        parents = _categories(api, [f"Category:{c}" for c in cats[:50]])[1] if cats else []
    except Busy:
        raise
    except Exception:
        return None
    if any(_PERSON_CATEGORY.search(c) for c in cats) or (
            any(_SONG_PAGE_CATEGORY.search(c) for c in cats) and any("楽曲を原作とする" in c for c in cats)
            and not any(_MUSICAL_MEDIUM.search(c) for c in cats
                        if _WORK_CATEGORY.search(c) and not _SUBJECT_CATEGORY.search(c))):
        return None
    title = re.sub(r"\s*\([^)]*\)$", "", info.get("title", page))
    if info.get("title", page) in cats:     # its own category named with its note (ポケットモンスター (アニメ))
        title = info.get("title", page)
    works = [c for c in cats if _WORK_CATEGORY.search(c)]
    not_work = any(_NOT_WORK_CATEGORY.search(c) for c in cats)
    if not_work:      # a song's, a record's or a group's page is no work by its subject or setting (アポロ (曲))
        works = [c for c in works if not _SUBJECT_CATEGORY.search(c)]
    # a page in a category of its own name is a franchise's only where that category is a work's (メディアミックス
    # 作品, …を題材とした作品, a work category above it): most pages of a topic have one (人口 in Category:人口, a
    # language's), and a song's short title found in them (A・I) made them works
    franchise = title in cats and not not_work and (bool(works) or _franchise_category(api, title))
    idols = any("アイドルを題材とした" in c for c in cats + parents)
    fictional_idols = (any(re.search(r"架空の(?:音楽グループ|アイドル)", c) for c in cats)
                       and (idols or "アイドル" in title or any("アイドル" in c for c in cats + parents)))
    # a franchise's virtual idols (vα-liv in アイドルマスター): a project of the franchise, as its fictional idol group
    # is; not a page the franchise's category also holds for its concerts, companies, characters (_NOT_PROJECT), nor
    # a virtual idol of no franchise (a performer)
    sub_project = (not not_work and not any(_NOT_PROJECT.search(c) for c in cats)
                   and any(_FRANCHISE_PARENT.search(p) or _WORK_CATEGORY.search(p) for p in parents)
                   and (any(_VIRTUAL_IDOL.search(c) for c in cats) or "架空の芸能人" in parents))
    fictional_idols = fictional_idols or sub_project
    if not works and not franchise and not fictional_idols:
        return None
    if idols or fictional_idols:
        return "idol_2d"
    # a character game's medium is the game (アニメのキャラクターゲーム); a franchise's own page with no work category
    # of its own takes its category's (ポケットモンスター (アニメ): Category:ポケットモンスター (アニメ) is an anime's)
    named = works or ([p for p in parents if _WORK_CATEGORY.search(p) and not _FRANCHISE_PARENT.search(p)]
                      if franchise else [])
    words = re.sub(r"\S*キャラクターゲーム", "ゲーム", " ".join(named))
    category = next((c for w, c in CATEGORY_WORDS if w in words), "media_mix" if not works else "other")
    # a game's page only: one with its anime on the page stays an anime; a franchise's by its category's (Rance)
    kinds = cats + (named if not works else [])
    if category != "game":
        return category
    if any(_WOMENS_CATEGORY.search(c) for c in kinds):
        return "womens_game"
    if any(_BISHOUJO_CATEGORY.search(c) for c in kinds) or (
            any(_GAL_GAME_CATEGORY.search(c) for c in kinds) and not any(_OTHER_GENRE_CATEGORY.search(c) for c in kinds)):
        return "bishoujo_game"
    # a rhythm game by its own category or its series' (SOUND VOLTEX in BEMANIシリーズ, under 音楽ゲーム)
    if any(_RHYTHM_CATEGORY.search(c) for c in kinds + parents) and _main_game(api, kinds):
        return "rhythm_game"
    return category


def _main_game(api, cats: list[str]) -> bool:
    """Whether a game is a work of its own: no character's, spin-off's, media mix's or fan game's, nor in a series
    whose own category is no rhythm game's (_NOT_MAIN_GAME, _SERIES_CATEGORY)."""
    if any(_NOT_MAIN_GAME.search(c) for c in cats):
        return False
    try:
        for c in cats:
            if _SERIES_CATEGORY.search(c) and not _RHYTHM_CATEGORY.search(c) and not any(
                    _RHYTHM_CATEGORY.search(p) for p in _categories(api, [f"Category:{c}"])[1]):
                return False
    except Busy:
        raise
    except Exception:       # its series not known: a game (page_category's own reads failing are no work)
        return False
    return True


def _work_class(entity: dict) -> Optional[str]:
    """The category of a work's item (WIKIDATA_CLASSES), or None: not a work."""
    classes = [c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
               for c in entity.get("claims", {}).get("P31", [])]
    return next((WIKIDATA_CLASSES[q] for q in classes if q in WIKIDATA_CLASSES), None)


# a work's Wikidata dates: start time (P580: a series' first broadcast), publication date (P577: a film's, a game's
# release); the earliest of the two, each as precise as Wikidata gives it (precision 9 a year, 10 its month, 11 its
# day; less precise ones left out)
WORK_DATES = ("P580", "P577")


def _work_date(entity: dict) -> Optional[tieup.WorkDate]:
    """The date a work's item says it began (WORK_DATES), or None: the earliest (WorkDate.order)."""
    dates = []
    for prop in WORK_DATES:
        for claim in entity.get("claims", {}).get(prop, []):
            value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
            m = re.match(r"\+(\d{4})-(\d{2})-(\d{2})T", str(value.get("time", ""))) if isinstance(value, dict) else None
            precision = int(value.get("precision", 0)) if m else 0
            if precision < 9:
                continue
            year, month, day = (int(g) for g in m.groups())
            try:
                dates.append(tieup.WorkDate(year, month if precision >= 10 else None,
                                            day if precision >= 11 else None))
            except ValueError:
                continue
    return min(dates, key=tieup.WorkDate.order) if dates else None


def page_date(api, page: str, category: str) -> Optional[tieup.WorkDate]:
    """When the work of a Japanese Wikipedia page first aired or came out, read in its page and its adaptations'
    (work_dates: as the theme song table reads them), their texts asked together (one request, none where
    prefetch_names asked them); None where they do not say."""
    titles = [page] + work_dates.companions(page, category)
    try:
        if hasattr(api, "seed"):
            _seed_pages(api, [page], titles)
        texts, seen = [], set()
        for t in titles:
            if hasattr(api, "has") and not api.has(WIKIPEDIA, _text_params([t])):
                continue        # not in the answer (an invalid title): never asked alone
            entry = (api.get(WIKIPEDIA, **_text_params([t])).get("query", {}).get("pages") or [{}])[0]
            content = ((entry.get("revisions") or [{}])[0].get("slots", {}).get("main", {}).get("content")
                       if not entry.get("missing") else None)
            if isinstance(content, str) and entry.get("title") not in seen:      # an adaptation's own page only
                seen.add(entry.get("title"))
                texts.append(content[:MAX_PAGE_CHARS])
    except Busy:
        raise
    except Exception:
        return None
    return work_dates.date_of(texts, category) if texts else None


def _work_names(api, page: str, category: str, wiki: str = WIKIPEDIA, lang: str = "ja-JP",
                dated: bool = True) -> tieup.Work:
    """The work of a Wikipedia page (Japanese, or ``wiki``'s in ``lang``): its Wikidata item's labels and aliases as
    titles and other names (the page's title first, in its language), the page as its reference; its date (where
    ``dated``) read in its Japanese pages (page_date), else its item's (_work_date)."""
    page = page.replace("_", " ")       # a link's spelling: Wikipedia's titles have spaces (Work_Name! -> Work Name!)
    w = tieup.Work("", category, [(lang, re.sub(r"\s*\([^)]*\)$", "", page))], [],
                   [("Wikipedia", wiki.replace("/w/api.php", "/wiki/") + urllib.parse.quote(page.replace(" ", "_")))])
    read_text = dated and wiki == WIKIPEDIA
    if read_text and not hasattr(api, "seed"):
        api = _Memo(api)        # the page's item and text, and its adaptations' texts: one request
    w.date = page_date(api, page, category) if read_text else None
    item, entity = _entity(api, page, wiki)
    if not item:
        return w
    if w.category == "other":
        w.category = _work_class(entity) or "other"
        if read_text and w.category != "other":
            w.date = page_date(api, page, w.category)
    w.date = (w.date or _work_date(entity)) if dated else None
    seen = {reading.fine_key(t) for _l, t in w.titles}
    for code, label in entity.get("labels", {}).items():
        lang = WIKIDATA_LANGS.get(code)
        if lang and reading.fine_key(label["value"]) not in seen and lang not in {l for l, _t in w.titles}:
            w.titles.append((lang, label["value"]))
            seen.add(reading.fine_key(label["value"]))
    for code, aliases in entity.get("aliases", {}).items():
        lang = WIKIDATA_LANGS.get(code)
        for alias in aliases if lang else ():
            if reading.fine_key(alias["value"]) not in seen:
                w.aliases.append(("synonym", lang, alias["value"]))
                seen.add(reading.fine_key(alias["value"]))
    w.urls.append(("Wikidata", f"https://www.wikidata.org/wiki/{item}"))
    return w


def album_work(album: str) -> str:
    """The work an album names: an OST's ("나와 호랑이님 Original Sound Track", "TVアニメ『X』オリジナルサウンドトラック":
    the quoted name before the soundtrack's word, else all before it), or one quoted after a medium or before its songs'
    words (TVアニメ「三ツ星カラーズ」オープニングテーマシングル, OVA「ゆゆ式」キャラクターソングアルバム,
    「ノーゲーム・ノーライフ」コンプリートソングス); "" for another album (けいおん!はいれぞ!「Come with Me!!」セット:
    a song's name quoted)."""
    m = _OST.search(album)
    if not m:
        named = _ALBUM_WORK.search(album)
        return (named.group("after_medium") or named.group("before_songs")).strip() if named else ""
    before = album[:m.start()]
    quoted = re.findall(r"[『「《〈]([^』」》〉]+)[』」》〉]", before)
    return (quoted[-1] if quoted else before).strip(" -‐－:：(（[【")


# where an unspaced album name may end its work's name and go on with what the album is (作品名音楽集,
# 作品名△8bit アレンジアルバム, さくひんのうた, 作品名??Selection of …, バンド名LIVE-…): a
# space; after marks (△, ??, ♪) before a letter; between Latin letters or digits and Japanese, katakana and kanji;
# before の (the work's …)
_LEAD_END = re.compile(r"\s+|(?<=[^\w\sー・･])(?=\w)|(?<=[A-Za-z0-9])(?=[^\x00-\x7f\s])|"
                       r"(?<=[^\x00-\x7f\s])(?=[A-Za-z0-9])|(?<=[ァ-ヺー])(?=[一-龯])|(?<=[一-龯])(?=[ァ-ヺ])|(?=の)")
LEADS_MAX = 12
VOLUME = re.compile(r"\s*(?:vol(?:ume)?\.?\s*|no\.?\s*|#)?(?:\d+|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ]+|[IVX]+)\s*", re.I)


def album_leads(album: str, songs: list[str]) -> list[str]:
    """The names an album's name may start with, its work's (GAMENAME ALL COLLECTION, 作品名 うた♪ソロ!06
    「…」, 作品名音楽集, 「作品名」Music Palette): a name quoted at its very start, else its
    start before a quote or bracket, cut where a name may end (_LEAD_END), the longest first (the work's whole name
    before a shorter one inside it), LEADS_MAX of them; none from a single's name, the song's own (one starting the other: 曲名甲!〇!曲名甲!
    for its ～Ver.～; 曲名甲 is the song's start, no work's); not a name of under 3 letters (風: a word), nor a
    lone capitalised word (Bootleg!: a word, not a title), nor one followed by a volume's number alone (colors 5:
    a record series' own name; a work's records say what they are, 作品名 CHARACTER SONG CD Lv.1)."""
    album = (album or "").strip()
    keys = {reading.fine_key(s) for s in songs}
    quoted = re.match(r"[「『]([^」』]+)[」』]", album)
    if quoted:
        name = quoted.group(1).strip()
        return [name] if len(re.sub(r"\W", "", name)) >= 3 and reading.fine_key(name) not in keys else []
    head = re.split(r"[「『【\[〈《(（]", album, maxsplit=1)[0].strip()
    album_key = reading.fine_key(head)
    whole = {k for k in keys if not any(o != k and o.startswith(k) for o in keys)}   # not one cut from another
    if album_key and any(k and (album_key.startswith(k) or k.startswith(album_key)) for k in whole):
        return []
    ends = sorted({m.start() for m in _LEAD_END.finditer(head) if m.start() > 0} | {len(head)}, reverse=True)
    out = []
    for end in ends:
        name = head[:end].strip(" -‐－:：/／~〜～")
        if len(re.sub(r"\W", "", name)) < 3 or len(reading.fine_key(name)) < 3 or name in out \
                or re.fullmatch(r"[A-Z][a-z]+[!?.]?", name) or VOLUME.fullmatch(head[end:]):
            continue
        out.append(name)
    return out[:LEADS_MAX]


def _ko_page_category(api, page: str) -> Optional[str]:
    """The category of the work a Korean Wikipedia page is, by its categories (_KO_WORK_CATEGORY: 2010년 소설,
    대한민국의 라이트 노벨, …), or None: not a work's page (a person's, a group's, a record's, or no page)."""
    try:
        pages, cats = _categories(api, [page], WIKIPEDIA_KO)
    except Busy:
        raise
    except Exception:
        return None
    info = pages[0] if pages else {}
    if not info or info.get("missing") or "invalid" in info or any(_KO_NOT_WORK_CATEGORY.search(c) for c in cats):
        return None
    words = " ".join(c for c in cats if _KO_WORK_CATEGORY.search(c))
    return next((c for w, c in KO_CATEGORY_WORDS if w in words), "other") if words else None


def _album_work(api, album: str, songs: list[str]) -> Optional[Candidate]:
    """The work an OST album names, where no page said anything of the song: its Japanese Wikipedia page where that
    is a work's, else its Korean one (a Korean work, Japanese Wikipedia has none of: 나와 호랑이님); the role the
    album's name states (album_role), sure (the album says it)."""
    name = album_work(album)
    if len(reading.fine_key(name)) >= 2:
        for wiki, lang, category_of in ((WIKIPEDIA, "ja-JP", page_category),
                                        (WIKIPEDIA_KO, "ko-KR", _ko_page_category)):
            for title in _spellings(name) if wiki == WIKIPEDIA else [name]:
                category = category_of(api, title)
                if category is not None:
                    work = _work_names(api, title, category, wiki, lang)
                    return Candidate(work, album_role(album, songs), source=work.urls[0][1], sure=True)
    for lead in album_leads(album, songs):         # else the work its name starts with
        for title in _spellings(lead):
            category = page_category(api, title)
            if category is not None:
                work = _work_names(api, title, category)
                return Candidate(work, album_role(album, songs), source=work.urls[0][1], sure=True)
    return None


def _spellings(name: str) -> list[str]:
    """A name as written, then as Japanese Wikipedia would title it where that differs (wiki_spelling)."""
    return list(dict.fromkeys([name, wiki_spelling(name)]))


def album_names(album: str, songs: list[str]) -> list[str]:
    """The pages the album's name may name a work by (album_work, album_leads), each as written and as Wikipedia
    titles it: their categories asked together (prefetch_categories)."""
    return [t for n in ([album_work(album)] if album_work(album) else []) + album_leads(album, songs)
            for t in _spellings(n)]


def _own_pages(api, songs: list[str], artists: list[str]) -> tuple[list[str], "_Reading"]:
    """The song's own pages (Japanese Wikipedia titles a song "曲名", "曲名 (曲)", "曲名 (歌手の曲)", "曲名
    (シングル)": its lead says what the song is used in), read."""
    keys = {reading.fine_key(s) for s in songs}
    names = [n for s in songs for n in (s, f"{s} (曲)", f"{s} (シングル)", *(f"{s} ({a}の曲)" for a in artists[:2]))]
    own_pages = []
    for start in range(0, len(names), 40):     # the API takes 50 titles a request
        pages = api.get(WIKIPEDIA, action="query", titles="|".join(names[start:start + 40]), redirects="1",
                        prop="pageprops", ppprop="disambiguation").get("query", {}).get("pages", [])
        # the song's page, or a double A-side's its name redirects to (Jumping!!/Your Voice)
        own_pages += [p["title"] for p in pages if not p.get("missing")
                      and "disambiguation" not in p.get("pageprops", {})
                      and any(reading.fine_key(part) in keys for part in
                              re.split(r"\s*[/／]\s*", re.sub(r"\s*\([^)]*\)$", "", p["title"])))]
    read = _Reading()
    for page in own_pages:
        # a page titled as the song alone may be something else of that name (ドッペルゲンガー, the folklore), and
        # "曲名 (曲)" another artist's song of that name (再生 (曲), Perfume's): the song's own only where it names an
        # artist ("曲名 (歌手の曲)" is the artist's by its title)
        read.page(api, page, songs, named_by=None if re.search(r"の曲\)$", page) else artists)
    return own_pages, read


def reader_pages(api, title: str, artist: str = "", album: str = "") -> tuple[list, list[str]]:
    """The pages the tie-up reader reads for a song, as search gives them (its own pages and every search's first
    pages, READER_ON_OWN aside), and the song's names: the reader's training reads the same (training.tieup_reader)."""
    songs, artists, searches = queries(title, artist, album)
    if not songs:
        return [], []
    api = _Memo(api)
    own_pages, read = _own_pages(api, songs, artists)
    searched = {query: search_pages(api, query) for query in searches}
    return _reader_pages(api, read, own_pages, searches, searched, artists), songs


def search(api: Wikimedia, title: str, artist: str = "", album: str = "") -> list[Candidate]:
    """The tie-ups Wikimedia gives for a song, the most mentioned first; a sure one marked (see the module)."""
    songs, artists, searches = queries(title, artist, album)
    if not songs:
        return []
    api = _Memo(api)
    own_pages, read = _own_pages(api, songs, artists)
    own = bool(read.found)
    # the reader's pages: every search's first pages (one request each, their texts with them), whatever the rules
    # read of them; none where the song's own page names a work (READER_ON_OWN off: its lead states the tie-up)
    own_sure = own and bool(read.works_pages(api))      # _sure then has a work
    searched = {query: search_pages(api, query) for query in searches} if READER_ON_OWN or not own_sure else {}
    # the reader reads them (no request), then the categories the rules and the reader ask of the pages found and of
    # the works the reader's spans name are asked together
    reader = _model_read(api, read, own_pages, searches, searched, songs, artists, album) \
        if READER_ON_OWN or not own_sure else None
    if hasattr(api, "seed"):
        from core.tieups import chooser
        prefetch_categories(api, [t for hits in searched.values() for t, _x in hits]
                            + [listed_work(t) for hits in searched.values() for t, _x in hits] + own_pages
                            + (chooser.spans(reader[1]) if reader else [])
                            + album_names(album, songs))
    model = _model_pick(api, reader, songs, album) if reader else None
    # else the search's pages, query after query (the song's names alone, with an artist, the album), until two of
    # them agree on one work or PAGES_MAX are read; each search's first pages not read by an earlier one (a search
    # giving the same first pages as the one before reads on, みらくりえーしょん's work page its fourth)
    for query in searches if not own else ():
        hits = search_pages(api, query)
        for page_title, wikitext in [h for h in hits if h[0] not in read.read][:PAGES_READ]:
            if len(read.read) < PAGES_MAX:
                read.page(api, page_title, songs, artists, wikitext=wikitext)
        if _agreed(read, read.works_pages(api), make=False, agreed=True) is not None or len(read.read) >= PAGES_MAX:
            break
    # a credit not naming the song's singers (credit_untold: a remix's, a bootleg's, a cover's, none): where none of
    # the search's pages said anything, the ones naming no artist are read all the same
    if not read.found and credit_untold(title, artists, album):
        for page in read.skipped:
            read.read.discard(page)
            read.page(api, page, songs, [])
    if not read.works_pages(api):   # no work's page says anything of the song: the work its OST album names, if any,
        found = (_album_work(api, album, songs) or (_picked(api, model) if model is not None and model.sure else None)
                 or _approximate(api, read))      # else the reader's work, else the nearest the pages give
        if found is not None or not read.found:
            return [found] if found is not None else []
    if hasattr(api, "seed"):              # the works' names asked together
        sure_model = model is not None and model.sure
        prefetch_names(api, [read.work_pages[k] for k in read.found] + ([_resolved(api, model.work)] if sure_model else []),
                       [c.work.category for c in read.found.values()] + (["other"] if sure_model else []))
    for key, c in read.found.items():     # a 2D idol, else the medium the mention named, else Wikidata's class,
        page = read.work_pages[key]       # else the page's categories
        c.work = _work_names(api, page, c.work.category)
        if c.work.category == "other" or read.category(api, page) == "idol_2d":
            named_as = c.work.category
            c.work.category = read.category(api, page) or "other"
            if c.work.category != named_as:      # its date read as that medium's
                c.work.date = page_date(api, page, c.work.category) or c.work.date
    works = read.works_pages(api)
    sure = _sure(read, works) if own else _agreed(read, works)
    # the title's own words on its tie-up ("(アニメ幼女社長R EDテーマ)") name the work: the found work they name (the
    # longest name: 幼女社長R, not 幼女社長) is the sure one
    note = reading.fine_key(title_note(title))
    named_in_title = sorted(((max(len(reading.fine_key(t)) for _l, t in c.work.titles), k) for k, c in read.found.items()
                             if c.work.titles and k[0] in works
                             and any(len(reading.fine_key(t)) >= 2 and reading.fine_key(t) in note
                                     for _l, t in c.work.titles)), reverse=True) if note else []
    # else the work its OST album names, found too ("TVアニメ『X』オリジナルサウンドトラック"), its role where one is
    named_by_album = reading.fine_key(album_work(album))
    by_album = sorted((k[1] == tieup.UNSPECIFIED, -c.mentions, k) for k, c in read.found.items()
                      if named_by_album and k[0] in works
                      and any(reading.fine_key(t) == named_by_album for _l, t in c.work.titles))
    # else the album naming a work none of the searches' pages named (TVアニメ「X」オープニングテーマシングル: a voice
    # actor's page found by the song's name may say another work): the album's, sure, the pages' works suggestions
    album_found = _album_work(api, album, songs) if (named_by_album or album_leads(album, songs)) and not own \
        and not named_in_title and not by_album else None
    # else the reader's work (core.tieups.chooser) where it is sure: the rules' candidate of that work where they found
    # it (its role), else its own
    model_found = None
    if named_in_title:
        sure = named_in_title[0][1]
    elif by_album:
        sure = by_album[0][2]
    elif album_found is not None:
        sure = None
    elif model is not None and model.sure and not (sure is not None and _reader_agrees(api, model, sure)):
        # the reader's work, unless the reader reads the rules' sure work alike (a tie it would break by the order it
        # read them in: the rules' reading decides it)
        page = _resolved(api, model.work)
        key = reading.fine_key(re.sub(r"\s*\([^)]*\)$", "", page))
        if any(k[0] == key for k in read.found):
            sure = (_sure if own else _agreed)(read, {key})
        else:
            model_found, sure = _picked(api, model), None
    if sure is not None:
        read.found[sure].sure = True
    # a work with a role found is not suggested again without one; nor a page a person's, a group's or a record's
    # (a song quoted by its title: メンフィス・カルトの「9mm」, its page a band's)
    named = {k[0] for k in read.found if k[1] != tieup.UNSPECIFIED}
    out = [c for k, c in read.found.items() if (c.sure or k[1] != tieup.UNSPECIFIED or k[0] not in named)
           and (c.sure or not _not_a_work(api, read.work_pages[k]))]
    first = [c for c in (album_found, model_found) if c is not None]
    return first + sorted(out, key=lambda c: (not c.sure, -c.mentions))


def song_names(title: str) -> list[str]:
    """The names a song's title gives, as an article or the theme song table may write it (the lookup's and the
    table's one reading of a title): the title without a "feat. …" or a version note, the title as it is, without a
    subtitle after 〜 / ~ / -; each of a title and its translation or romanization side by side ("ヒトリゴト /
    Hitorigoto"; a double A-side written without the spaces, "曲A/曲B", is one title); the original after a Korean
    title ("사랑은 심술꾸러기네요 (恋はあまのじゃくですわ)") or the name in letters after a Japanese one ("チャオチャオ (Ciao
    Ciao)"); each without the marks it is decorated with, which a tag may leave out (Honey♥Come!!)."""
    title = title.strip()
    cleaned = song_title(title)[0]
    names = [cleaned, title]
    sub = re.split(r"\s*[〜～~]|\s+-\s+", cleaned)[0]
    if sub.count("(") + sub.count("（") <= sub.count(")") + sub.count("）"):     # not cut inside a note
        names.append(sub)
    parts = re.split(r"\s+[/／]\s+", cleaned)
    if len(parts) > 1:
        names += [song_title(part)[0] for part in parts]
    start = _last_parenthesis(title)
    if start is not None:
        inside, before = title[start + 1:-1].strip(), title[:start]
        credit = _CREDIT_WORD.match(inside) or titles.NOTE.search(inside)       # "(Prod. X)", "(TV size)": no name
        if not credit and ((_HANGUL.search(before) and _JAPANESE.search(inside))
                           or (_ROMAN.fullmatch(inside) and _JAPANESE.search(before))):
            names.append(song_title(inside)[0])
    names += [_MARK.sub(" ", n) for n in names if _MARK.search(n)]
    return [n for n in dict.fromkeys(re.sub(r"\s+", " ", n).strip() for n in names) if len(reading.fine_key(n)) >= 2]


def queries(title: str, artist: str = "", album: str = "") -> tuple[list[str], list[str], list[str]]:
    """What a song is looked up by: (its names, song_names; the artists the fields credit; the searches, in turn:
    each name quoted alone, with each artist, then the album's name when it is not the song's)."""
    songs = song_names(title)
    artists = artist_names(artist, song_title(title.strip())[1])
    searches = [f'"{s}"' for s in songs[:2]] + [f'"{songs[0]}" {a}' for a in artists[:2]] if songs else []
    album_name, _ = song_title(album.strip())
    if album_name and reading.fine_key(album_name) not in {reading.fine_key(s) for s in songs}:
        searches.append(f'"{album_name}"')
    return songs, artists, list(dict.fromkeys(searches))


# a category of a work's own (BanG Dream!のバンド, …の楽曲, …の登場人物): the work's name before it
_OWN_CATEGORY = re.compile(r"の(?:バンド|楽曲|キャラクター|登場人物|音楽グループ|ユニット|アルバム|シングル|ラジオ番組)$")
# a page that is a project itself though no work's by its categories: a fictional group, a media mix (いきづらい部!, a
# fictional group no work's page names); not a voice actors' unit alone, a real one (DIALOGUE+)
_PATHNAV = re.compile(r"\{\{\s*Pathnav\s*\|([^{}]*)\}\}", re.I)
_PROJECT_CATEGORY = re.compile(r"架空の(?:音楽グループ|アイドル|バンド)|メディアミックス")


def _approximate(api, read: "_Reading") -> Optional[Candidate]:
    """Where no work's page says anything of the song and its album names none: the nearest work the pages it was
    found on give, sure, its role not specified (a tag a little off is better than none where the web has so little):
    the first of them, in the order read, that is a work's page, or placed under one by its {{Pathnav}} (the nearest:
    いきづらい部! under イキヅライブ! LOVELIVE! BLUEBIRD), or whose own category is a work's (夢限大みゅーたいぷ in
    BanG Dream!のバンド: BanG Dream!), or that is a project itself (_PROJECT_CATEGORY). A person's page never
    (page_category)."""
    for page in read.song_pages:
        try:
            category = read.category(api, page)
            if category is not None:
                return _approximated(api, page, category, page)
            cats = _categories(api, [page])[1]
            if any(_PERSON_CATEGORY.search(c) for c in cats):
                continue
            for above in reversed(read.pathnav.get(page, [])):     # the nearest work its page is placed under
                category = read.category(api, above)
                if category is not None:
                    return _approximated(api, above, category, page)
            for c in cats:
                work = _OWN_CATEGORY.sub("", c)
                if work != c and work != page:
                    category = read.category(api, work)
                    if category is not None:
                        return _approximated(api, work, category, page)
            if any(_PROJECT_CATEGORY.search(c) for c in cats):
                idols = any("アイドル" in c for c in cats)
                return _approximated(api, page, "idol_2d" if idols else "media_mix", page)
        except Busy:
            raise
        except Exception:
            continue
    return None


def _resolved(api, name: str) -> str:
    """A page's title as Wikipedia has it (a redirect followed)."""
    try:
        pages = _categories(api, [name])[0]
    except Busy:
        raise
    except Exception:
        return name
    return (pages[0] if pages else {}).get("title", name)


def _model_read(api, read: "_Reading", own_pages: list[str], searches: list[str], searched: dict,
                songs: list[str], artists: list[str], album: str):
    """The tie-up reader's reading (core.tieups.chooser) of the song's own pages and every search's: (pages,
    examples), or None (the model not to be read: the rules alone then)."""
    from core.tieups import chooser
    pages = _reader_pages(api, read, own_pages, searches, searched, artists)
    try:
        return pages, chooser.read(pages, songs, album)
    except Exception as exc:      # the model's file missing or unreadable: the rules alone
        print(f"[Tie-ups] the tie-up reader failed: {exc}")
        return None


def _reader_pages(api, read: "_Reading", own_pages: list[str], searches: list[str], searched: dict,
                  artists: list[str]) -> list:
    """The pages the reader reads (chooser.Page): the song's own pages, then every search's first pages."""
    from core.tieups import chooser

    def named(text: str) -> bool:
        return bool(artists) and any(found_in(a, [text], similar=False) for a in artists)

    pages, seen = [], set()
    for title in own_pages:
        text = read.texts.get(title, "")
        if text and title not in seen:
            seen.add(title)
            pages.append(chooser.Page(title, text, read.own_pages.get(title, False), named(text)))
    for query in searches:
        for title, text in searched.get(query, []):
            if title in seen:
                continue
            seen.add(title)
            if text is None:
                text = read.texts.get(title)
            if text is None:
                text = api.get(WIKIPEDIA, action="parse", page=title, prop="wikitext",
                               redirects="1").get("parse", {}).get("wikitext", "")
            if text:
                pages.append(chooser.Page(title, text, False, named(text)))
    return pages


def _model_pick(api, reader: tuple, songs: list[str], album: str):
    """The reader's pick of its candidate works (their categories asked), or None (no work)."""
    from core.tieups import chooser
    pages, examples = reader
    try:
        return chooser.choose(api, pages, songs, album, examples=examples)
    except Busy:
        raise
    except Exception as exc:
        print(f"[Tie-ups] the tie-up reader failed: {exc}")
        return None


def _reader_agrees(api, pick, key: tuple) -> bool:
    """Whether the reader reads the rules' sure work (its key) as surely as its own pick (a tie)."""
    return any(reading.fine_key(re.sub(r"\s*\([^)]*\)$", "", _resolved(api, w))) == key[0]
               for w in pick.ties)


def _picked(api, pick) -> Optional[Candidate]:
    """The reader's sure work as a candidate, with the role its sentence states (chooser.role_of)."""
    page = _resolved(api, pick.work)
    category = page_category(api, page)
    if category is None:
        return None
    source = pick.source or page
    return Candidate(_work_names(api, page, category), pick.role, 0, "",
                     "https://ja.wikipedia.org/wiki/" + urllib.parse.quote(source.replace(" ", "_")), 1, True)


def _approximated(api, work_page: str, category: str, found_on: str) -> Candidate:
    return Candidate(_work_names(api, work_page, category), tieup.UNSPECIFIED, 0, "",
                     "https://ja.wikipedia.org/wiki/" + urllib.parse.quote(found_on.replace(" ", "_")), 1, True)


def _works(read: "_Reading", eligible: set[str]) -> dict[str, list[tuple]]:
    """The candidates by their work (its page's key), of the works a tag may be taken from (``eligible``)."""
    works: dict[str, list[tuple]] = {}
    for key in read.found:
        if key[0] in eligible:
            works.setdefault(key[0], []).append(key)
    return works


def _without_role(read: "_Reading", keys: list[tuple], make: bool = True) -> tuple:
    """The work of these candidates with no role: its candidate, made from theirs where none was found (``make``)."""
    key = (keys[0][0], tieup.UNSPECIFIED, 0)
    if make and key not in read.found:
        c = read.found[keys[0]]
        read.found[key] = Candidate(c.work, tieup.UNSPECIFIED, 0, "", c.source,
                                    len(set().union(*(read.stated_on[k] for k in keys))))
        read.work_pages[key] = read.work_pages[keys[0]]
        read.stated_on[key] = set().union(*(read.stated_on[k] for k in keys))
    return key


def _category_rank(read: "_Reading", keys: list[tuple]) -> int:
    category = read.found[keys[0]].work.category
    return -CATEGORY_ORDER.index(category) if category in CATEGORY_ORDER else -len(CATEGORY_ORDER)


def search_pages(api, query: str) -> list[tuple[str, Optional[str]]]:
    """A search's first PAGES_MAX pages in its order, each with its wikitext: one request (the search as the
    generator of a query for the pages' text). A page the answer holds no text for (an answer over the API's size
    limit continues elsewhere) comes with None: its text is then asked for alone."""
    pages = api.get(WIKIPEDIA, action="query", generator="search", gsrsearch=query, gsrlimit=str(PAGES_MAX),
                    gsrnamespace="0", prop="revisions", rvprop="content",
                    rvslots="main").get("query", {}).get("pages", [])
    out = []
    for p in sorted((p for p in pages if p.get("title")), key=lambda p: p.get("index", 0)):
        revs = p.get("revisions") or [{}]
        content = revs[0].get("slots", {}).get("main", {}).get("content")
        out.append((p["title"], content if isinstance(content, str) else None))
    return out


def _agreed(read: "_Reading", eligible: set[str], make: bool = True, agreed: bool = False) -> Optional[tuple]:
    """The work the search's pages name most, of the ones whose pages are works' (``eligible``; each page one naming
    an artist; ties: the category nearer the front of CATEGORY_ORDER, then the one found first): whatever was found
    gives a tag, as the Edit tab's Find on the Web checks it (a tag a little wrong now and then is better than none:
    the user corrects it). Its role the one more of its pages name than any other, else none (the work is what
    matters). ``agreed``: only a work two pages name, more than any other (the searches go on until one is)."""
    works = _works(read, eligible)
    pages = {w: set().union(*(read.stated_on[k] for k in keys)) for w, keys in works.items()}
    best = sorted(pages, key=lambda w: (len(pages[w]), _category_rank(read, works[w])), reverse=True)
    if not best:
        return None
    if agreed and (len(pages[best[0]]) < 2 or (len(best) > 1 and len(pages[best[1]]) == len(pages[best[0]]))):
        return None
    keys = works[best[0]]
    roles = sorted((k for k in keys if k[1] != tieup.UNSPECIFIED), key=lambda k: len(read.stated_on[k]), reverse=True)
    if roles and (len(roles) == 1 or len(read.stated_on[roles[0]]) > len(read.stated_on[roles[1]])):
        return roles[0]
    return _without_role(read, keys, make)


def _sure(read: "_Reading", eligible: set[str]) -> Optional[tuple]:
    """The work of a song's own page to take: of the ones whose pages are works' (``eligible``), the one it names
    first (a work its page: the names linking one page are one work; a song's page states its tie-up before anything
    else, in its lead or first section: another work further down is one its staff made, its video's, a cover's;
    one song's video section named the anime its illustrator had made an ending of), with the role it
    names first by ROLE_ORDER (an own page's lead names the song's main role), else none."""
    works = _works(read, eligible)
    best = sorted(works, key=lambda w: min(read.first.get(k, (len(read.read), 0)) for k in works[w]))
    if not best:
        return None
    keys = works[best[0]]
    roles = [k for k in keys if k[1] in ROLE_ORDER]
    if roles:
        return min(roles, key=lambda k: ROLE_ORDER.index(k[1]))
    named = [k for k in keys if k[1] != tieup.UNSPECIFIED]
    return named[0] if len(named) == 1 else _without_role(read, keys)


class _Reading:
    """What the pages read so far state: key (the work's page, role, number) -> candidate, its work's page, the pages
    stating it (a candidate's mentions)."""

    def __init__(self):
        self.found: dict[tuple, Candidate] = {}
        self.work_pages: dict[tuple, str] = {}
        self.stated_on: dict[tuple, set[str]] = {}
        self.read: set[str] = set()
        self.skipped: list[str] = []                    # the searches' pages naming no artist
        self.classes: dict[str, Optional[str]] = {}     # a page -> its work's category, or None: not a work's
        self.first: dict[tuple, tuple] = {}             # the song's own pages: where each key is stated first
        self.song_pages: list[str] = []                 # the pages the song was found on, in the order read
        self.pathnav: dict[str, list[str]] = {}         # a page -> the pages its {{Pathnav}} places it under
        self.texts: dict[str, str] = {}                 # a page read -> its wikitext (the reader's, core.tieups.chooser)
        self.own_pages: dict[str, bool] = {}            # the song's own pages read -> named one of its artists

    def category(self, api, page: str) -> Optional[str]:
        if page not in self.classes:
            self.classes[page] = page_category(api, page)
        return self.classes[page]

    def works_pages(self, api) -> set[str]:
        """The works found whose pages are works' (page_category): the ones a tag is taken from."""
        return {k[0] for k in self.found if self.category(api, self.work_pages[k]) is not None}

    def page(self, api, page: str, songs: list[str], artists: Optional[list[str]] = None,
             named_by: Optional[list[str]] = None, wikitext: Optional[str] = None) -> None:
        """One page read. ``artists``: a page a search found, read only where it names one of the artists (each
        mention of the song, and a work page listing it under a role; [] read all the same); else the song's own
        page, read whole, where it names one of ``named_by`` when given. ``wikitext``: the page's text the search
        gave with it (else asked for)."""
        if page in self.read:
            return
        self.read.add(page)
        if wikitext is None:
            parsed = api.get(WIKIPEDIA, action="parse", page=page, prop="wikitext", redirects="1").get("parse", {})
            wikitext = parsed.get("wikitext", "")
        self.texts[page] = wikitext
        # its letters or its sounds only: one sound off is found anywhere in a whole page
        names = artists if artists is not None else named_by
        named = not names or any(found_in(a, [wikitext], similar=False) for a in names)
        if artists is None:
            self.own_pages[page] = named
        if not named:
            if artists:
                self.skipped.append(page)
            return
        own = artists is None
        nav = _PATHNAV.search(wikitext[:5000])
        self.pathnav[page] = [t.strip() for t in nav.group(1).split("|") if t.strip() and "=" not in t] if nav else []
        for song in songs:
            for at, (work, work_page, role, seq, detail, category) in enumerate(mentions(wikitext, song, own,
                                                                                         "" if own else page)):
                if page not in self.song_pages:
                    self.song_pages.append(page)
                if work_page in (page, listed_work(page)):
                    # the page listing the song: a work only where its page is one (not a singer's, an album's)
                    category = self.category(api, work_page)
                    if category is None:
                        continue
                else:
                    work_page = _title_of(api, work_page)
                # a work is its page: the names linking one page, and the page listing the song itself, are one
                key = (reading.fine_key(re.sub(r"\s*\([^)]*\)$", "", work_page)), role, seq)
                if key not in self.found:
                    self.found[key] = Candidate(tieup.Work("", category, [("ja-JP", work)]), role, seq, detail,
                                                "https://ja.wikipedia.org/wiki/" + urllib.parse.quote(page.replace(" ", "_")),
                                                mentions=0)
                    self.work_pages[key] = work_page
                if own:
                    self.first[key] = min(self.first.get(key, (len(self.read), at)), (len(self.read), at))
                if page not in self.stated_on.setdefault(key, set()):
                    self.stated_on[key].add(page)
                    self.found[key].mentions += 1


# ---- the answers kept ----

def _cache(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS web_query (query_key TEXT PRIMARY KEY, fetched_at REAL, result_json TEXT)")
    return con


def _to_json(cands: list[Candidate]) -> str:
    return json.dumps([asdict(c) for c in cands], ensure_ascii=False)


def _from_json(text: str) -> list[Candidate]:
    out = []
    for d in json.loads(text):
        w = d.pop("work")
        out.append(Candidate(tieup.Work(w["id"], w["category"], [tuple(t) for t in w["titles"]],
                                        [tuple(a) for a in w["aliases"]], [tuple(u) for u in w["urls"]],
                                        tieup.WorkDate(**w["date"]) if w.get("date") else None), **d))
    return out


def lookup(api: Wikimedia, title: str, artist: str = "", cache_path: str = CACHE_NAME,
           album: str = "") -> list[Candidate]:
    """`search`, its answer kept for CACHE_DAYS."""
    key = "\0".join((f"wikimedia{RULES}", reading.fine_key(title), reading.fine_key(artist), reading.fine_key(album)))
    con = _cache(cache_path)
    try:
        row = con.execute("SELECT fetched_at, result_json FROM web_query WHERE query_key=?", (key,)).fetchone()
        if row is not None and time.time() - row[0] < CACHE_DAYS * 86400:
            return _from_json(row[1])
        found = search(api, title, artist, album)
        with con:
            con.execute("INSERT OR REPLACE INTO web_query VALUES (?, ?, ?)", (key, time.time(), _to_json(found)))
        return found
    finally:
        con.close()


def clear_cache(cache_path: str = CACHE_NAME) -> int:
    """Every answer kept deleted, so each song is asked of Wikimedia again (Settings > Library's Clear Web Lookup
    Cache); how many there were. A lookup writing meanwhile is waited for."""
    if not os.path.isfile(cache_path):
        return 0
    con = _cache(cache_path)
    try:
        with con:
            count = con.execute("DELETE FROM web_query").rowcount
        con.execute("VACUUM")
        return max(0, count)
    finally:
        con.close()


def copy_cache(target: str, cache_path: str = CACHE_NAME) -> None:
    """A consistent copy of the answers kept, written to ``target`` (a library package's: SQLite's backup API, while
    a lookup may write); nothing written where there are none."""
    if not os.path.isfile(cache_path):
        return
    src = sqlite3.connect(f"file:{os.path.abspath(cache_path)}?mode=ro", uri=True, timeout=30)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def restore_cache(source: str, cache_path: str = CACHE_NAME) -> None:
    """The answers kept replaced by those of ``source`` (a library package's copy): its table's rows read (nothing
    else of a file that may come from elsewhere) and written in one transaction, a lookup meanwhile waiting."""
    src = sqlite3.connect(f"file:{os.path.abspath(source)}?mode=ro", uri=True)
    try:
        src.execute("PRAGMA trusted_schema=OFF")
        rows = src.execute("SELECT query_key, fetched_at, result_json FROM web_query").fetchall()
    finally:
        src.close()
    con = _cache(cache_path)
    try:
        with con:
            con.execute("DELETE FROM web_query")
            con.executemany("INSERT OR REPLACE INTO web_query VALUES (?, ?, ?)",
                            [(str(k), float(t or 0.0), str(j)) for k, t, j in rows])
    finally:
        con.close()


# (what is found goes into the library through its owner: core.library.jobs.add_found_tieups)

def sure_of(api: Wikimedia, song: tuple[str, str, str], cache_path: str = CACHE_NAME) -> Optional[Candidate]:
    """The sure tie-up Wikimedia has for a song ((title, artist, album): core.library.jobs.song_of), or None: the
    network only, no library."""
    title, artist, album = song
    return next((c for c in lookup(api, title, artist, cache_path, album) if c.sure), None)

