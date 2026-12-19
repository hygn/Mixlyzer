"""When a work first aired or came out, read in Japanese Wikipedia's wikitext: its pages' infoboxes (each medium's
template and the field its start is written in) and its medium's year categories (Category:2009年のテレビアニメ), which
its editors file a work under for each year it aired or came out in. The theme song table is made with it from the
dump (training/theme_songs.py) and the web lookup reads it on the pages it asks for (core.tieups.web): one reading of
the pages for both. No request here."""
from __future__ import annotations

import re
from typing import Optional

from core.tieups.domain import WorkDate

# a page's categories as written in it: [[Category:…]] (the ones a template adds are not in the text)
CAT = re.compile(r"\[\[\s*(?:Category|カテゴリ)\s*:\s*([^\]|]+)", re.I)

# each medium's infoboxes (Japanese Wikipedia's templates, their names case folded) and the fields its start is
# written in
_TV_ANIME = {"infobox animanga/tvanime": ("放送開始",)}
_OVA = {"infobox animanga/ova": ("発売日", "開始")}
_ANIME_FILM = {"infobox animanga/movie": ("封切日",)}
_FILM = {"infobox film": ("公開", "公開日"), "infobox 中華圏の映画": ("公開日", "公開")}
_GAME = {"コンピュータゲーム": ("Date",), "infobox animanga/game": ("発売日",)}
_TV = {"基礎情報 テレビ番組": ("放送期間", "放送期間1", "放送開始日"), "infobox animanga/tvdrama": ("放送開始",),
       "infobox television": ("first_aired",)}
# a work's category -> its own medium's infoboxes, and others that may be its own (an anime's film written with Infobox
# Film, an old TV anime with the TV programme's) or another medium's (a live-action film or drama of the same story):
# those only where the medium's year categories confirm them (work_date)
_ANIME = {**_TV_ANIME, **_OVA, **_ANIME_FILM}
_ANY = {**_ANIME, **_FILM, **_GAME, **_TV}
MEDIA = {"anime": (_ANIME, {**_FILM, **_TV}), "movie": ({**_FILM, **_ANIME_FILM}, {}), "game": (_GAME, {}),
         "rhythm_game": (_GAME, {}), "bishoujo_game": (_GAME, {}), "womens_game": (_GAME, {}), "drama": (_TV, {}),
         "idol_2d": (_ANY, {}), "media_mix": (_ANY, {}), "commercial": (_ANY, {}), "other": (_ANY, {})}
# the year categories of each medium (Category:2009年のテレビアニメ): Wikipedia's editors file a work under each year of
# its medium it aired or came out in
_YEAR_WORDS = {"anime": "テレビアニメ|OVA|アニメ映画|ウェブアニメ", "movie": "映画|アニメ映画",
               "game": "コンピュータゲーム|アーケードゲーム|パソコンゲーム|アダルトゲーム", "drama": "テレビドラマ"}
# a game's kinds (core.tieups.web.page_category) read as games
_GAME_KINDS = ("rhythm_game", "bishoujo_game", "womens_game")
_YEAR_WORDS.update({kind: _YEAR_WORDS["game"] for kind in _GAME_KINDS})
YEAR_CATEGORY = {c: re.compile(rf"^(\d{{4}})年の(?:{w})$") for c, w in _YEAR_WORDS.items()}
YEAR_CATEGORY_ANY = re.compile(rf"^(\d{{4}})年の(?:{'|'.join(_YEAR_WORDS.values())})$")
_DATE = re.compile(r"(\d{4})\s*年\s*(?:(\d{1,2})\s*月\s*(?:(\d{1,2})\s*日)?)?|(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
# {{Start date|2014|6|22}}, {{Film date|2016|8|26|...}}, {{Release date|...}}: the date as written
_DATE_TEMPLATE = re.compile(r"\{\{\s*(?:start date(?: and age)?|film date|release date|video game release)\s*"
                            r"\|(?:[a-z]+=[^|}]*\|)*\s*(\d{4})\s*(?:\|\s*(\d{1,2})\s*(?:\|\s*(\d{1,2}))?)?", re.I)
_NOT_TEXT = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", re.S)


def templates(text: str) -> list[tuple[str, dict[str, str]]]:
    """The page's templates, outermost only: (name, its named parameters), the parameters split at the template's own
    bars (not a link's or an inner template's)."""
    out = []
    i, n = 0, len(text)
    while (i := text.find("{{", i)) >= 0:
        depth, j = 0, i
        while j < n:
            if text.startswith("{{", j):
                depth, j = depth + 1, j + 2
            elif text.startswith("}}", j):
                depth, j = depth - 1, j + 2
                if depth == 0:
                    break
            else:
                j += 1
        parts, cur, d = [], [], 0
        body, k = text[i + 2:j - 2], 0
        while k < len(body):
            two = body[k:k + 2]
            if two in ("{{", "[["):
                d, k = d + 1, k + 2
                cur.append(two)
            elif two in ("}}", "]]"):
                d, k = d - 1, k + 2
                cur.append(two)
            elif body[k] == "|" and d == 0:
                parts.append("".join(cur))
                cur, k = [], k + 1
            else:
                cur.append(body[k])
                k += 1
        parts.append("".join(cur))
        params = {}
        for p in parts[1:]:
            if "=" in p:
                key, value = p.split("=", 1)
                params[key.strip()] = value.strip()
        out.append((re.sub(r"<!--.*?-->", "", parts[0], flags=re.S).strip(), params))
        i = j
    return out


def dates_in(value: str) -> list[WorkDate]:
    """Every date a field's value writes (2009年4月3日, [[2016年]][[8月26日]], 2009年4月, 2015-09-03, {{Start date|…}}),
    each as precise as written; references and comments left out."""
    text = _NOT_TEXT.sub("", value)
    found = [g for g in _DATE_TEMPLATE.findall(text)]
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", _DATE_TEMPLATE.sub(" ", text))
    for m in _DATE.finditer(text):
        found.append(m.groups()[:3] if m.group(1) else m.groups()[3:])
    out = []
    for y, mo, d in found:
        try:
            date = WorkDate(int(y), int(mo) if mo else None, int(d) if d and mo else None)
        except ValueError:
            continue
        if 1900 <= date.year <= 2100:
            out.append(date)
    return out


# a work's adaptations in articles of their own, named by Wikipedia's convention: the title and the medium in brackets
# (ぼっち・ざ・ろっく! (アニメ), ラブライブ! (テレビアニメ)); read with the work's own page
_COMPANIONS = {"anime": ("アニメ", "テレビアニメ", "アニメ映画", "OVA"), "movie": ("映画", "アニメ映画"),
               "game": ("ゲーム", "コンピュータゲーム"), "drama": ("テレビドラマ", "ドラマ")}
_COMPANIONS.update({kind: _COMPANIONS["game"] for kind in _GAME_KINDS})
_COMPANIONS_ANY = tuple(dict.fromkeys(m for ms in _COMPANIONS.values() for m in ms))
_SOURCE_BRACKETS = ("漫画", "小説", "ライトノベル")      # a source's page sharing the work's name with its adaptations

# the categories that span media (a franchise, a 2D idol project): their year categories may file one medium of the
# work only (蓮ノ空: its TV anime's year, not its film's earlier one), so its infoboxes' earliest date is taken with
# them
_MANY_MEDIA = ("idol_2d", "media_mix", "commercial", "other")


def companions(title: str, category: str) -> list[str]:
    """The pages of the work's adaptations to read with its own page (_COMPANIONS), by its category: named after its
    title without its source's bracket (日常 (漫画) -> 日常 (アニメ): the name it shares with its adaptations); none
    for a page another bracket sets apart (幽☆遊☆白書 (映画): the film's own; 学校の怪談 (…の漫画): another work of
    the name)."""
    m = re.search(r"\s*\(([^()]*)\)$", title)
    if m and m.group(1).strip() not in _SOURCE_BRACKETS:
        return []
    base = title[:m.start()] if m else title
    return [f"{base} ({medium})" for medium in _COMPANIONS.get(category, _COMPANIONS_ANY)]


def date_of(texts: list[str], category: str) -> Optional[WorkDate]:
    """When the work of these pages (its own page first, then its companions') first aired or came out, by its
    category (MEDIA). Where its medium's year categories file it (YEAR_CATEGORY), their first year is its year, and
    the earliest infobox date of that year its date (a series' first season, a game's first platform; the year alone
    where no infobox has one); else the earliest date its own medium's infoboxes give; else None. A category spanning
    media (_MANY_MEDIA) takes its infoboxes' earliest date where it is earlier."""
    boxes = [(" ".join(name.split()).casefold(), params) for t in texts for name, params in templates(t[:300000])]
    own, others = MEDIA.get(category, MEDIA["other"])

    def found(media: dict) -> list[WorkDate]:
        return [d for name, params in boxes for field in media.get(name, ()) for d in dates_in(params.get(field, ""))]
    years = YEAR_CATEGORY.get(category, YEAR_CATEGORY_ANY)
    filed = [int(m.group(1)) for t in texts for c in CAT.findall(t) if (m := years.match(c.strip()))]
    dates = found(own)
    if filed:
        first = min(filed)
        same = [d for d in dates + found(others) if d.year == first]
        date = min(same, key=WorkDate.order) if same else WorkDate(first)
        if category in _MANY_MEDIA and dates and min(dates, key=WorkDate.order).year < first:
            return min(dates, key=WorkDate.order)
        return date
    return min(dates, key=WorkDate.order) if dates else None
