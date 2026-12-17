"""The tie-up chooser: the work a song is used in, read by the tie-up reader (core.tieups.reader) from the pages the
web lookup gives (core.tieups.web: the song's own pages, every search's pages) and chosen among the candidates by a
logistic regression whose every weight has the sign its reason gives (assets/weights/default_tieup_chooser.json,
fitted by training/tieup_chooser.py; CC BY-SA 4.0: assets/tieups/NOTICE.txt).

  candidates  every 「…」 / 『…』 quoted name and every linked name on each page (the song's own pages whole, a search's
              page in the lines within WINDOW of a line naming the song), with its sentence and heading; a search's
              page listing the song as itself (a work's page, web.listed_work); the work the album's name gives
  sentences   the candidates by sentence (a sentence's names its spans), a heading quoting a work as a sentence of its
              own; a search's page only where it names one of the song's artists, and only its sentences in the
              song's entries (web._entry); OWN_MAX sentences of an own page
  scores      each span read by the reader (its name masked: the sentence's form is read, never which work it is)
  works       by their name's key; a name scored 0.5 or more that is no work's page standing for the work its own
              category is one of (BanG Dream!のバンド); only works' pages (web.page_category)
  features    p_max (the best sentence's score) +, pages (each page's best summed) +, art_pages (the same over the
              pages naming the artist) +, own_p (the best on the song's own page) +, own_order (its place among the
              own page's works) -, album (the album names it) +, dist (lines from the song's) -, standalone (the song
              quoted alone in that sentence) +, the best span's form (no sign)
  pick        the most probable work; sure at the fitted threshold (the rules' precision on the library)
"""
from __future__ import annotations

import json
import math
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from core.search import reading
from core.tieups import domain
from core.tieups import reader as span_reader
from core.tieups import web
from core.tieups.domain import UNSPECIFIED
from system.model_files import resolve_model

MODEL = "assets/weights/tieup_chooser.json"
SENT_MAX, WINDOW, OWN_MAX = 220, 3, 200
QUOTED = re.compile(r"[「『]([^」』\n]{1,80})[」』]")
HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
SENTENCE_END = re.compile(r"[。\n]")
KINDS = ["page", "heading", "work_q", "song_q", "link", "album"]
FEATURES = ["p_max", "pages", "art_pages", "own_p", "own_order", "album", "dist", "standalone"] + \
           [f"kind_{k}" for k in KINDS]
OWN_CATEGORY = re.compile(r"の(?:バンド|楽曲|キャラクター|登場人物|音楽グループ|ユニット|アルバム|シングル|ラジオ番組)$")
_lock = threading.Lock()
_weights: Optional[dict] = None


@dataclass(frozen=True)
class Page:
    title: str
    wikitext: str
    own: bool                # the song's own page (read whole)
    artist_named: bool       # names one of the song's artists


@dataclass(frozen=True)
class Pick:
    work: str                # the work's page
    p: float
    sure: bool
    source: str              # the page its best sentence is on ("": the album's name)
    role: str = "unspecified"   # the role that sentence states (role_of)
    ties: tuple[str, ...] = ()    # the works the reader is as sure of as of this one (read alike: no order to them)


def weights() -> dict:
    global _weights
    with _lock:
        if _weights is None:
            with open(resolve_model(MODEL), encoding="utf-8") as f:
                w = json.load(f)
            n = len(FEATURES)
            if w.get("features") != FEATURES or any(len(w[k]) != n for k in ("mean", "scale", "weights")):
                raise ValueError("tie-up chooser: the weights do not name this chooser's features")
            _weights = w
        return _weights


def _sentence_at(text: str, start: int, end: int) -> tuple[str, int, int]:
    """The sentence (between 。 or line ends) holding text[start:end], and the span's place in it."""
    a = max((m.end() for m in SENTENCE_END.finditer(text, 0, start)), default=0)
    m = SENTENCE_END.search(text, end)
    b = m.start() if m else len(text)
    return text[a:b], start - a, end - a


def page_candidates(wikitext: str, songs: list[str], own: bool, page: str) -> list[dict]:
    """Every quoted or linked name on the page, with its sentence, its headings and its distance in lines from the
    nearest line naming the song (-1: none); a search's page listing the song, the page itself."""
    text, links = web._plain(wikitext)
    lines = text.split("\n")
    song_lines = sorted({i for s in songs for i in web.found_in(s, lines)})
    song_keys = {reading.fine_key(s) for s in songs}
    heads: list[tuple[int, str]] = []
    heading_of, offsets, pos = {}, [], 0
    for i, ln in enumerate(lines):
        m = HEADING.match(ln.strip())
        if m:
            lvl = len(m.group(1))
            heads = [h for h in heads if h[0] < lvl] + [(lvl, m.group(2))]
        heading_of[i] = " > ".join(h[1] for h in heads)
        offsets.append(pos)
        pos += len(ln) + 1

    def dist(i: int) -> int:
        return min((abs(i - j) for j in song_lines), default=-1)

    out = []
    if not own and song_lines:
        i = song_lines[0]
        sent, _a, _b = _sentence_at(text, offsets[i], offsets[i] + len(lines[i]))
        out.append({"name": web.listed_work(page) or re.sub(r"\s*\([^)]*\)$", "", page), "kind": "page",
                    "link": page, "line": i, "heading": heading_of[i], "sentence": sent[:400], "s0": 0, "s1": 0,
                    "dist": 0})
    link_res = [(label, re.compile(re.escape(label))) for label in links if len(label) >= 2]
    for i, ln in enumerate(lines):
        if not ln.strip() or HEADING.match(ln.strip()):
            continue
        spans = [(m.start(1), m.end(1), m.group(1).strip(), "quoted") for m in QUOTED.finditer(ln)]
        for label, rx in link_res:
            if label in ln:
                for m in rx.finditer(ln):
                    if not any(a <= m.start() < b for a, b, _n, _k in spans):
                        spans.append((m.start(), m.end(), label, "link"))
        for a, b, name, kind in spans:
            key = reading.fine_key(name)
            if not key or key in song_keys or re.fullmatch(r"\d+年?|\d+月\d+日", name):
                continue
            sent, sa, sb = _sentence_at(text, offsets[i] + a, offsets[i] + b)
            out.append({"name": name, "kind": kind, "link": links.get(name, ""), "line": i,
                        "heading": heading_of[i], "sentence": sent[:400], "s0": sa, "s1": sb, "dist": dist(i)})
    return out


def sentences(pages: list[Page], songs: list[str], album: str, artist_check: bool = True) -> list[dict]:
    """The sentences the reader scores, each with its spans (the candidates' places and names): a search's page's
    only where it names one of the song's artists (``artist_check``; the reader's training reads them all and the
    chooser's fit only these, ``artist_checked``) and the sentence is in the lines describing the song."""
    rows = []
    for page in pages:
        for c in page_candidates(page.wikitext, songs, page.own, page.title):
            rows.append({"page": page.title, "own": page.own, "artist_named": page.artist_named, **c})
    named = web.album_work(album)
    if len(reading.fine_key(named)) >= 2:
        rows.append({"page": "", "own": False, "artist_named": False, "name": named, "kind": "album", "link": "",
                     "line": -1, "heading": "", "sentence": album, "s0": 0, "s1": 0, "dist": 0})
    groups: dict[tuple, dict] = {}
    per_page: dict[str, int] = defaultdict(int)
    song_keys = {reading.fine_key(s) for s in songs}
    for r in rows:
        kind = r["kind"]
        if r["dist"] == 0 and kind != "album" and r["heading"]:
            # the heading the song is under quoting a work: a sentence of its own
            hd = r["heading"][-80:]
            hs = [(m.start(1), m.end(1), m.group(1).strip()) for m in QUOTED.finditer(hd)]
            hs = [h for h in hs if reading.fine_key(h[2]) and reading.fine_key(h[2]) not in song_keys]
            if hs:
                htext = (hd + " ⁂ " + r["sentence"])[:SENT_MAX]
                hg = (r["page"], "heading", r["line"], htext)
                if hg not in groups:
                    groups[hg] = {"page": r["page"], "own": r["own"], "artist_named": r["artist_named"],
                                  "kind": "heading", "dist": 0, "heading": r["heading"][-60:], "text": htext,
                                  "spans": [{"s0": a, "s1": b, "work": nm, "name": nm} for a, b, nm in hs
                                            if b <= SENT_MAX]}
        if kind in ("page", "album") or r["own"]:
            d = 0
        else:
            d = r["dist"]
            if d < 0 or d > WINDOW:
                continue
        if kind == "page":
            text, s0, s1 = r["name"] + " ⁂ " + r["sentence"], 0, len(r["name"])
        elif kind == "album":
            text = r["sentence"]
            s0 = text.find(r["name"])
            s0, s1 = (s0, s0 + len(r["name"])) if s0 >= 0 else (0, 0)
            if s1 == 0:
                text, s0, s1 = r["name"] + " ⁂ " + r["sentence"], 0, len(r["name"])
        else:
            text, s0, s1 = r["sentence"], r["s0"], r["s1"]
        if s1 > SENT_MAX:
            cut = max(0, s0 - SENT_MAX // 2)
            text, s0, s1 = text[cut:cut + SENT_MAX], s0 - cut, s1 - cut
        text = text[:SENT_MAX]
        if s1 > len(text) or s1 <= s0:
            continue
        if kind not in ("page", "album") and web._other_songs_mention(text, s0, songs[0]):
            continue        # a work its sentence states of another song (「カップリング曲」は…『作品』…)
        k = (r["page"], kind if kind in ("page", "album") else "", r["line"], text)
        if k not in groups:
            if r["own"] and kind not in ("page", "album"):
                if per_page[r["page"]] >= OWN_MAX:
                    continue
                per_page[r["page"]] += 1
            groups[k] = {"page": r["page"], "own": r["own"], "artist_named": r["artist_named"], "kind": kind,
                         "dist": d, "heading": r["heading"][-60:], "text": text, "spans": []}
        groups[k]["spans"].append({"s0": s0, "s1": s1, "work": r["link"] or r["name"], "name": r["name"]})

    texts = {p.title: p.wikitext for p in pages}
    entries: dict[str, list[str]] = {}

    def entry_lines(page: str) -> list[str]:
        if page not in entries:
            lines = web._plain(texts.get(page, ""))[0].split("\n")
            out = []
            for s in songs:
                key = reading.fine_key(s)
                at = web.found_in(s, lines) if key else []
                if len(key) <= 2:
                    quoted = re.compile(rf"[「『\"“]\s*{re.escape(s)}\s*[」』\"”]")
                    at = [i for i in at if quoted.search(lines[i])
                          or reading.fine_key(lines[i].strip(" #*:;|")) == key]
                for i in at:
                    out += web._entry(lines, i)
            entries[page] = out
        return entries[page]

    def allowed(x: dict) -> bool:
        if x["own"] or x["kind"] == "album":
            return True
        if artist_check and not x["artist_named"]:
            return False      # a search's page naming none of the song's artists: another song of that name
        text = x["text"].split(" ⁂ ", 1)[-1] if x["kind"] in ("page", "heading") else x["text"]
        return any(text[:60] in ln for ln in entry_lines(x["page"]))

    return [x for x in groups.values() if allowed(x)]


def artist_checked(x: dict) -> bool:
    """A sentence sentences() keeps with its artist check (the song's own page's, the album's, or a page naming an
    artist)."""
    return bool(x["own"] or x["kind"] == "album" or x["artist_named"])


def score(examples: list[dict], song: str) -> None:
    """Each span's probability (``p`` of each sentence, one per span)."""
    model = span_reader.reader()
    for x in examples:
        ids, spans = model.encode(context(x), song, x["heading"], x["text"],
                                  [(sp["s0"], sp["s1"]) for sp in x["spans"]])
        x["p"] = model.score(ids, spans)


def context(x: dict) -> list[str]:
    """A sentence's context tokens: the song's own page or a search's, the artist named, its form, its distance
    from the song's line (the reader's training encodes the same: training.tieup_reader)."""
    return ["<cls>", "<own>" if x["own"] else "<search>", "<art>" if x["artist_named"] or x["own"] else "<noart>",
            f"<k:{x['kind'] if x['kind'] in ('page', 'album', 'link') else 'quoted'}>", f"<d{min(int(x['dist']), 3)}>"]


def _key(name: str) -> str:
    return domain.name_key(re.sub(r"\s*\([^)]*\)$", "", name or ""))


def _form(x: dict, sp: dict) -> str:
    if x["kind"] in ("page", "heading", "album", "link"):
        return x["kind"]
    before = x["text"][sp["s0"] - 1] if sp["s0"] > 0 else ""
    return "work_q" if before == "『" else "song_q" if before == "「" else "link"


def _standalone(x: dict, song: str) -> bool:
    t = x["text"].split(" ⁂ ", 1)[-1]
    return bool(re.search(rf"[「『]\s*{re.escape(song)}\s*[」』]", t)) or t.strip(" #*:;|") == song


def works(api, examples: list[dict], song: str, labels: bool = False) -> list[tuple]:
    """The candidate works (their pages works' by page_category): (features, name, the best sentence's page, the role
    it states), and with ``labels`` (the training's) whether any of the work's spans is labelled right."""
    category: dict[str, Optional[str]] = {}

    def cat(name: str) -> Optional[str]:
        if name not in category:
            category[name] = web.page_category(api, name)
        return category[name]

    parents: dict[str, str] = {}

    def parent(name: str) -> str:
        """A page no work's (a fictional band, a unit, a web radio) stands for the work its own category is one of."""
        if cat(name):
            return name
        if name not in parents:
            parents[name] = name
            try:
                _pages, cs = web._categories(api, [name])
            except web.Busy:
                raise
            except Exception:
                cs = []
            for c in cs:
                w = OWN_CATEGORY.sub("", c)
                if w != name and w != c and cat(w):
                    parents[name] = w
                    break
        return parents[name]

    if hasattr(api, "seed"):
        web.prefetch_categories(api, spans(examples))       # none asked where the caller prefetched them
    found: dict[str, dict] = {}
    own_seen: list[str] = []
    for x in examples:
        for sp, p in zip(x["spans"], x["p"]):
            name = parent(sp["work"]) if p >= 0.5 else sp["work"]
            k = _key(name)
            if not k:
                continue
            w = found.setdefault(k, {"spans": [], "name": name})
            w["spans"].append((p, x, sp))
            if x["own"] and k not in own_seen:
                own_seen.append(k)
    kept = [k for k in found if cat(found[k]["name"])]
    own_rank = {k: i for i, k in enumerate([k for k in own_seen if k in kept])}
    out = []
    for k in kept:
        w = found[k]
        p, x, sp = max(w["spans"], key=lambda v: v[0])
        per_page: dict[str, tuple[float, bool]] = {}
        for q, y, _s in w["spans"]:
            old = per_page.get(y["page"], (0.0, False))
            per_page[y["page"]] = (max(old[0], q), y["own"] or y["artist_named"])
        f = {"p_max": p,
             "pages": sum(q for q, _a in per_page.values()),
             "art_pages": sum(q for q, a in per_page.values() if a),
             "own_p": max([q for q, y, _s in w["spans"] if y["own"]], default=0.0),
             "own_order": own_rank.get(k, 10),
             "album": float(any(y["kind"] == "album" for _q, y, _s in w["spans"])),
             "dist": float(x["dist"]),
             "standalone": float(_standalone(x, song))}
        form = _form(x, sp)
        for kind in KINDS:
            f[f"kind_{kind}"] = float(form == kind)
        out.append(([float(f[n]) for n in FEATURES], w["name"], x["page"], role_of(x, sp, song))
                   + ((any(s.get("label") for _q, _y, s in w["spans"]),) if labels else ()))
    return out


def _one(roles) -> str:
    found = {r for _at, r in roles}
    return found.pop() if len(found) == 1 else UNSPECIFIED


def role_of(x: dict, sp: dict, song: str) -> str:
    """The role the best sentence states for the work, never guessed (else not specified): the album's
    (web.album_role); a work quoted in a sentence, the role words after it up to the next work quoted ("『A』オープ
    ニングテーマ、『B』挿入歌"), else the one role its heading names; the work's own page, the one role the song's
    sentence names, else its heading's."""
    text = x["text"]
    if x["kind"] == "album":
        return web.album_role(text, [song])
    if x["kind"] == "page":
        role = _one(web.roles_in(text.split(" ⁂ ", 1)[-1]))
        return role if role != UNSPECIFIED else _one(web.roles_in(x["heading"]))
    after = min([o["s0"] for o in x["spans"] if o["s0"] >= sp["s1"]] + [len(text)])
    found = web.roles_in(text[sp["s1"]:after])
    if found:
        return found[0][1]
    return _one(web.roles_in(x["heading"]))


def probability(features: list[float]) -> float:
    w = weights()
    z = w["bias"] + sum((v - m) / s * c for v, m, s, c in zip(features, w["mean"], w["scale"], w["weights"]))
    return 1.0 / (1.0 + math.exp(-z))


def read(pages: list[Page], songs: list[str], album: str) -> list[dict]:
    """The pages' sentences naming the song, each candidate span scored by the reader: no request (the caller
    prefetches the spans' works with its own pages', ``spans``)."""
    if not songs:
        return []
    examples = sentences(pages, songs, album)
    score(examples, songs[0])
    return examples


def spans(examples: list[dict]) -> list[str]:
    """The works the read sentences' spans name."""
    return [sp["work"] for x in examples for sp in x["spans"]]


def choose(api, pages: list[Page], songs: list[str], album: str, examples: Optional[list[dict]] = None
           ) -> Optional[Pick]:
    """The most probable work of the song's candidates, or None (no candidate a work's); ``examples``: the pages
    already read (``read``)."""
    if not songs:
        return None
    song = songs[0]
    if examples is None:
        examples = read(pages, songs, album)
    rows = works(api, examples, song)
    if not rows:
        return None
    # sure only where the reader read a sentence as the song's tie-up (p_max, its best span): the chooser weighs the
    # works the reader read, it does not make one of a sentence the reader read as none (a work named beside the song)
    scored = sorted(((probability(f), name, page, role, f[0] >= 0.5) for f, name, page, role in rows),
                    key=lambda v: -v[0])
    p, name, source, role, read_as = scored[0]
    sure = weights()["sure"]
    return Pick(name, p, p >= sure and read_as, source, role,
                tuple(n for q, n, _pg, _r, r_as in scored[1:] if r_as and abs(q - p) < 1e-6))
