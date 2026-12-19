"""Readings for search: a track is found by how its title / artist / album sound, in any script --
あのね by "anone", "ano ne" or 아노네; 東京 by "tokyo" or 도쿄; 사랑해 by "saranghae".

Three layers:
1. Readings (``readings``): each script by its own reader into romaji -- the intermediate
   representation, stored in the library (up to READING_SLOTS (7) per text, the user's own too) and
   editable. Han characters are ambiguous, so a text of Han without kana gets one reading per
   language (the languages of Settings > Search, for the library and for a query); the same
   reading twice is kept once.
     Japanese          Sudachi (SudachiDict core) reads each word; kana become wapuro romaji
                       (toukyou, shi, tsu; っ doubles the next consonant, ー repeats the vowel);
                       the particles は / へ / を read wa / e / o. A noun the dictionary also
                       reads otherwise as the same part of speech (明日 asu / ashita, 私 watakushi /
                       watashi; a common noun of two characters or more, a pronoun) gives up to JAPANESE_ALTERNATIVES more Japanese readings, each with
                       one such noun read otherwise (the first other reading of each, then the second).
     Mandarin          pypinyin (by word: 重庆 chong qing), tones dropped, ü as u.
     Taiwan Mandarin   the Mandarin reading with Taiwan's where Unihan's kMandarin differs
                       (assets/readings/unihan_taiwan_mandarin.tsv: 乾 gan, 万 mo).
     Cantonese         pycantonese's tables (rime-cantonese, HKCanCor; assets/readings/cantonese_*.tsv,
                       build/cantonese.py) Jyutping by word, tones dropped; a form they lack (会, 学:
                       Japanese new / simplified) read as its Unihan variant
                       (assets/readings/unihan_cantonese_variants.tsv: 會, 學); the words are the
                       longest of the word table from the left (not its segmenter model: 160 MB).
     Korean Hanja      Unihan kHangul (assets/readings/unihan_korean.tsv; the standard reading),
                       spelled as a word: the initial sound law on its first syllable (李 이, 女 여,
                       樂 낙), 렬 / 률 as 열 / 율 after a vowel or ㄴ (比率 비율), 不 as 부 before
                       ㄷ / ㅈ (不適合 부적합); then as Hangul (千本桜 cheonbonaeng).
     Sino-Vietnamese   Unihan kVietnamese (assets/readings/unihan_vietnamese.tsv: of several the
                       one closest to the Chinese readings -- Unihan mixes in Nom readings, so
                       some are not Sino-Vietnamese, 女 nua), diacritics dropped.
                       A character missing from these two tables is read in Mandarin, which shares
                       its Middle Chinese origin (愛 ai). Japanese new forms read via their old ones.
     Hangul            Revised Romanization (the official standard) with its sound changes:
                       liaison (읽어 ilgeo), nasalization (독립 dongnip), ㄹ as ㄴ (종로 jongno),
                       lateralization (신라 silla), aspiration (좋다 jota), palatalization (같이 gachi).
     other             Latin letters and digits kept as written, other scripts by anyascii
                       (Москва Moskva).
     English           a text's English words spelled from their sounds (CMU Pronouncing Dictionary)
                       as Japanese and as Korean spell a loanword (Brave bureibu, 브레이브), two more
                       readings after the others: a Latin title found by its katakana or Hangul.
   A reading is a proxy of how the text sounds: its symbols are left out (Re:ゼロ Re zero, † read
   + by anyascii, 、。!), an apostrophe inside a word joins it (Don't Dont).
2. Normalization (``normalize``): romaji into a search form where spellings of one sound
   agree: shi = si, tsu = tu = 츠 (cheu), long vowels and doubled letters collapsed (toukyou =
   tokyo, kitto = kito), voicing ignored (k g / s z j ch ts / t d / h f b p v: Korean spells
   Japanese k and g alike, rendaku), l = r. Hangul in a query is read twice: as Korean (사회 by
   社会's Korean Hanja reading) and with Korean's spelling of foreign words (ㅓ o, ㅡ u, ㅐ e), as
   a Korean writes a Japanese title.
3. Matching (``find``, ``rank``): the query's forms against each reading's: contained exactly, or --
   from SIMILAR_MIN letters on -- nearly (RapidFuzz partial ratio, about one sound in five
   off), so a similar pronunciation is found too. ``rank`` says how well (MATCH_TIERS): the
   whole reading, its start, within it; as written, as normalized, nearly.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from functools import lru_cache
from typing import Callable, Iterable

from anyascii import anyascii
from rapidfuzz import fuzz, process

from system.i18n import tr, tr_mark

READING_SLOTS = 7  # readings stored per text (language readings and the user's own)
JAPANESE_ALTERNATIVES = 2   # Japanese readings with a noun's other readings (module notes), at most
# a reading's source -> its name (translated where shown)
SOURCES = {"ja": tr_mark("Japanese"), "zh": tr_mark("Mandarin"), "zh-tw": tr_mark("Taiwan Mandarin"),
           "yue": tr_mark("Cantonese"), "ko-hanja": tr_mark("Korean Hanja"), "vi": tr_mark("Sino-Vietnamese"),
           "ko": tr_mark("Korean"), "text": tr_mark("as written"), "user": tr_mark("set by the user"),
           "en-ja": tr_mark("English as Japanese spells it"), "en-ko": tr_mark("English as Korean spells it")}
# the readings of Han without kana, in slot order (Taiwan Mandarin only where it differs from Mandarin)
HAN_LANGUAGES = ("ja", "zh", "yue", "ko-hanja", "vi", "zh-tw")
EXACT_MIN = 3     # a shorter normalized query would match nearly every track
SIMILAR_MIN = 6   # similar matching from this many letters of the normalized query on (5 found 26 more tracks)
SIMILAR_EVERY = 5  # one sound off allowed per this many letters

# ---- kana ----

_KANA_DIGRAPHS = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho", "しぇ": "she", "じゃ": "ja", "じゅ": "ju", "じょ": "jo",
    "じぇ": "je", "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "ちぇ": "che", "ぢゃ": "ja", "ぢゅ": "ju",
    "ぢょ": "jo", "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo", "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo", "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo", "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    # sounds written with small vowels (mostly loanwords)
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "ふゅ": "fyu", "てぃ": "ti", "でぃ": "di",
    "とぅ": "tu", "どぅ": "du", "てゅ": "tyu", "でゅ": "dyu", "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
    "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo", "ゔゅ": "vyu", "つぁ": "tsa", "つぃ": "tsi",
    "つぇ": "tse", "つぉ": "tso", "いぇ": "ye", "くぁ": "kwa", "くぃ": "kwi", "くぇ": "kwe", "くぉ": "kwo",
    "ぐぁ": "gwa", "すぃ": "si", "ずぃ": "zi",
}
_KANA = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko", "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so", "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to", "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho", "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo", "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n", "ゔ": "vu",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa",
    "ゕ": "ka", "ゖ": "ke",
}
_VOWELS = "aeiou"


def _to_hiragana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:          # katakana -> hiragana
            out.append(chr(code - 0x60))
        elif ch in "ヷヸヹヺ":
            out.append({"ヷ": "ゔぁ", "ヸ": "ゔぃ", "ヹ": "ゔぇ", "ヺ": "ゔぉ"}[ch])
        else:
            out.append(ch)
    return "".join(out)


def kana_to_romaji(text: str) -> str:
    """Hiragana / katakana as wapuro romaji; anything else is kept."""
    s = _to_hiragana(text)
    out: list[str] = []
    double_next = False
    i = 0
    while i < len(s):
        pair, ch = s[i:i + 2], s[i]
        if ch == "っ":
            double_next = True
            i += 1
            continue
        if ch == "ー":
            last = next((c for c in reversed("".join(out)) if c.isalpha()), "")
            if last in _VOWELS:
                out.append(last)
            i += 1
            continue
        if pair in _KANA_DIGRAPHS:
            syl, i = _KANA_DIGRAPHS[pair], i + 2
        elif ch in _KANA:
            syl, i = _KANA[ch], i + 1
        else:
            syl, i = ch, i + 1
        if double_next and syl[:1].isalpha() and syl[0] not in _VOWELS:
            syl = ("t" + syl) if syl.startswith("ch") else (syl[0] + syl)
        elif double_next:
            out.append("xtu")        # っ before a vowel or a symbol: no consonant to double
        double_next = False
        out.append(syl)
    if double_next:
        out.append("xtu")            # っ at the end (せーのっ, ハイっ): kept, as wapuro's small tsu
    return "".join(out)


# ---- hangul: Revised Romanization with its sound changes ----

_INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_MEDIALS = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi",
            "yu", "eu", "ui", "i"]
_FINALS = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ",
           "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
_RR_INITIAL = {"ㄱ": "g", "ㄲ": "kk", "ㄴ": "n", "ㄷ": "d", "ㄸ": "tt", "ㄹ": "r", "ㅁ": "m", "ㅂ": "b", "ㅃ": "pp",
               "ㅅ": "s", "ㅆ": "ss", "ㅇ": "", "ㅈ": "j", "ㅉ": "jj", "ㅊ": "ch", "ㅋ": "k", "ㅌ": "t", "ㅍ": "p", "ㅎ": "h"}
# a final before a consonant or at the end: its representative sound
_RR_FINAL = {"": "", "ㄴ": "n", "ㄵ": "n", "ㄶ": "n", "ㄹ": "l", "ㄼ": "l", "ㄽ": "l", "ㄾ": "l", "ㅀ": "l",
             "ㅁ": "m", "ㄻ": "m", "ㅇ": "ng", **{f: "k" for f in "ㄱㄲㅋㄳㄺ"}, **{f: "t" for f in "ㄷㅅㅆㅈㅊㅌㅎ"},
             **{f: "p" for f in "ㅂㅍㄿㅄ"}}
_SPLIT = {"ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"), "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"),
          "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("ㄹ", "ㅎ"),
          "ㅄ": ("ㅂ", "ㅅ")}
_ASPIRATED = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅈ": "ㅊ", "ㅂ": "ㅍ"}
_K_FINALS, _T_FINALS, _P_FINALS = set("ㄱㄲㅋㄳㄺ"), set("ㄷㅅㅆㅈㅊㅌㅎ"), set("ㅂㅍㄼㄿㅄ")
# Korean's spelling of foreign words: a query's Hangul read as a Korean writes a Japanese title
_KOREAN_SPELLING = [("yeo", "yo"), ("yae", "ye"), ("wae", "we"), ("eo", "o"), ("eu", "u"), ("ae", "e"),
                    ("oe", "e"), ("ui", "i")]


def _korean_word(word: str) -> str:
    """One word of Hangul syllables in Revised Romanization, its sound changes applied."""
    syl = []
    for ch in word:
        code = ord(ch) - 0xAC00
        syl.append([_INITIALS[code // 588], _MEDIALS[(code % 588) // 28], _FINALS[code % 28]])
    for a, b in zip(syl, syl[1:]):
        fin, ini = a[2], b[0]
        if not fin:
            continue
        if fin in ("ㅎ", "ㄶ", "ㅀ"):                 # ㅎ: aspirates the next, or is silent
            rest = {"ㅎ": "", "ㄶ": "ㄴ", "ㅀ": "ㄹ"}[fin]
            if ini in _ASPIRATED:
                b[0], a[2] = _ASPIRATED[ini], rest
                continue
            a[2] = "ㄴ" if (fin == "ㅎ" and ini == "ㄴ") else rest
            fin = a[2]
            if not fin:
                continue
        elif ini == "ㅎ" and (fin in _ASPIRATED or fin in ("ㄺ", "ㄼ", "ㄵ")):   # aspiration: 축하 chuka
            keep, base = ("", fin) if fin in _ASPIRATED else _SPLIT[fin]
            b[0], a[2] = ("ㅊ" if base == "ㄷ" and b[1] == "i" else _ASPIRATED[base]), keep
            continue
        if ini == "ㅇ" and b[1] == "i" and fin in ("ㄷ", "ㅌ", "ㄾ"):     # palatalization: 같이 gachi
            b[0], a[2] = ("ㅈ" if fin == "ㄷ" else "ㅊ"), ("ㄹ" if fin == "ㄾ" else "")
            continue
        if ini == "ㅇ":                                                  # liaison: 읽어 ilgeo
            if fin != "ㅇ":
                a[2], b[0] = _SPLIT.get(fin, ("", fin))
            continue
        if ini == "ㄹ" and fin not in ("ㄹ", "ㄴ"):                       # ㄹ as ㄴ: 종로 jongno
            b[0] = ini = "ㄴ"
        if fin == "ㄴ" and ini == "ㄹ":                                    # lateralization: 신라 silla
            a[2] = "ㄹ"
        elif fin in ("ㄹ", "ㅀ", "ㄾ") and ini == "ㄴ":                   # 설날 seollal
            b[0] = "ㄹ"
        elif ini in ("ㄴ", "ㅁ"):                                          # nasalization: 독립 dongnip
            a[2] = "ㅇ" if fin in _K_FINALS else "ㄴ" if fin in _T_FINALS else "ㅁ" if fin in _P_FINALS else fin
    out = []
    for k, (ini, med, fin) in enumerate(syl):
        initial = "l" if (ini == "ㄹ" and k and syl[k - 1][2] == "ㄹ") else _RR_INITIAL[ini]
        out.append(initial + med + _RR_FINAL[fin])
    return "".join(out)


def korean_to_roman(text: str, *, foreign_spelling: bool = False) -> str:
    """Hangul in Revised Romanization (other characters by anyascii); ``foreign_spelling``: its
    vowels as Korean spells foreign words (ㅓ o, ㅡ u, ㅐ e), for a query."""
    out = re.sub(r"[가-힣]+", lambda m: _korean_word(m.group(0)), text)
    out = "".join(c if c.isascii() else anyascii(c) for c in out)
    if foreign_spelling:
        for old, new in _KOREAN_SPELLING:
            out = out.replace(old, new)
    return out


# ---- the 2-set (Dubeolsik) Korean keyboard: a query typed without the 한/영 key ----

_DUBEOLSIK = {"q": "ㅂ", "w": "ㅈ", "e": "ㄷ", "r": "ㄱ", "t": "ㅅ", "y": "ㅛ", "u": "ㅕ", "i": "ㅑ", "o": "ㅐ", "p": "ㅔ",
              "a": "ㅁ", "s": "ㄴ", "d": "ㅇ", "f": "ㄹ", "g": "ㅎ", "h": "ㅗ", "j": "ㅓ", "k": "ㅏ", "l": "ㅣ",
              "z": "ㅋ", "x": "ㅌ", "c": "ㅊ", "v": "ㅍ", "b": "ㅠ", "n": "ㅜ", "m": "ㅡ",
              "Q": "ㅃ", "W": "ㅉ", "E": "ㄸ", "R": "ㄲ", "T": "ㅆ", "O": "ㅒ", "P": "ㅖ"}   # with Shift
_DUBEOLSIK_KEYS = {jamo: key for key, jamo in _DUBEOLSIK.items()}
_MEDIAL_JAMO = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_VOWEL_PAIRS = {("ㅗ", "ㅏ"): "ㅘ", ("ㅗ", "ㅐ"): "ㅙ", ("ㅗ", "ㅣ"): "ㅚ", ("ㅜ", "ㅓ"): "ㅝ", ("ㅜ", "ㅔ"): "ㅞ",
                ("ㅜ", "ㅣ"): "ㅟ", ("ㅡ", "ㅣ"): "ㅢ"}
_FINAL_PAIRS = {parts: final for final, parts in _SPLIT.items()}
_JAMO_PARTS = {**{v: k for k, v in _VOWEL_PAIRS.items()}, **_SPLIT}   # compound jamo -> the keys' jamo
LAYOUT_MIN_SYLLABLES = 2   # fewer: short English words (go 해, dog 앻) would be read as Hangul


def _compose_jamo(jamo: str) -> tuple[str, int, int]:
    """Jamo as the 2-set input method composes them: (text, syllables, loose jamo left over)."""
    out: list[str] = []
    syllables = loose = 0
    ini = med = fin = ""

    def flush() -> None:
        nonlocal ini, med, fin, syllables, loose
        if ini and med:
            out.append(chr(0xAC00 + (_INITIALS.index(ini) * 21 + _MEDIAL_JAMO.index(med)) * 28 + _FINALS.index(fin)))
            syllables += 1
        elif ini or med:
            out.append(ini or med)
            loose += 1
        ini = med = fin = ""

    for j in jamo:
        if j in _MEDIAL_JAMO:
            if ini and med and fin:              # the final starts the next syllable (the second of a pair)
                keep, moved = _SPLIT.get(fin, ("", fin))
                fin = keep
                flush()
                ini, med = moved, j
            elif med and not fin and (med, j) in _VOWEL_PAIRS:
                med = _VOWEL_PAIRS[(med, j)]
            elif ini and not med:
                med = j
            else:
                flush()
                med = j
        elif j in _INITIALS:
            if ini and med and not fin and j in _FINALS and j not in "ㄸㅃㅉ":
                fin = j
            elif ini and med and fin and (fin, j) in _FINAL_PAIRS:
                fin = _FINAL_PAIRS[(fin, j)]
            else:
                flush()
                ini = j
        else:
            flush()
            out.append(j)
    flush()
    return "".join(out), syllables, loose


def keys_to_hangul(text: str) -> str | None:
    """Letters typed on the 2-set keyboard in English mode as the Hangul meant (tkghl 사회), word by
    word: a word is read so when it composes into LAYOUT_MIN_SYLLABLES or more whole syllables
    with no jamo left over (English and romaji mostly do not; dbfndbfl OVA 유루유리 OVA); None when
    no word is. A word in capitals is read as Caps Lock (no Shift)."""
    out, meant = [], False
    for word in re.split(r"(\s+)", str(text or "")):
        if not any(c.isascii() and c.isalpha() for c in word):
            out.append(word)
            continue
        keys = word.lower() if word.upper() == word else word
        hangul, syllables, loose = _compose_jamo("".join(
            _DUBEOLSIK.get(c, _DUBEOLSIK.get(c.lower(), c)) if c.isascii() else c for c in keys))
        ok = syllables >= LAYOUT_MIN_SYLLABLES and not loose
        out.append(hangul if ok else word)
        meant = meant or ok
    return "".join(out) if meant else None


def hangul_to_keys(text: str) -> str | None:
    """Hangul typed on the 2-set keyboard in Korean mode as the letters meant (무ㅐㅜㄷ anone): None
    unless it has loose jamo (a Korean word typed as meant has none)."""
    text = str(text or "")
    if not any(0x3131 <= ord(c) <= 0x318E for c in text):
        return None
    jamo = []
    for c in text:
        code = ord(c) - 0xAC00
        parts = [_INITIALS[code // 588], _MEDIAL_JAMO[(code % 588) // 28], _FINALS[code % 28]] if 0 <= code < 11172 else [c]
        for part in parts:
            jamo.extend(_JAMO_PARTS.get(part, (part,)))
    return "".join(_DUBEOLSIK_KEYS.get(j, j) for j in jamo if j)


# ---- Japanese (Sudachi) ----

_tokenizer = None
_dictionary = None
_tokenizer_lock = threading.RLock()   # the loader is also called with it held
_PARTICLES = {"は": "wa", "へ": "e", "を": "o"}


def _japanese_tokenizer():
    """SudachiDict core, loaded on first use (memory-mapped: about 0.15 s)."""
    global _tokenizer, _dictionary
    with _tokenizer_lock:
        if _tokenizer is None:
            from sudachipy import Dictionary, SplitMode
            _dictionary = Dictionary(dict="core")
            _tokenizer = _dictionary.tokenizer(mode=SplitMode.C)
        return _tokenizer


# a name's variant characters (異体字) as the standard one they are written as where a font or an encoding lacks
# them (髙橋 / 高橋, 山﨑 / 山崎, 𠮷田 / 吉田): one name, so one key (name_key) either way, and read as the standard
# one by the Han readers, and in Japanese where the dictionary does not know the word as written (種﨑 it does). Old forms
# that are characters of their own in names (澤, 櫻, 濱) are not here; NFKC already folds the compatibility ones (隆).
_VARIANTS = str.maketrans({
    "髙": "高", "﨑": "崎", "嵜": "崎", "𠮷": "吉", "德": "徳", "瀨": "瀬", "栁": "柳", "槗": "橋",
    "邉": "邊", "冨": "富", "濵": "濱", "曻": "昇",
})


def fold_variants(text: str) -> str:
    """``text`` with its variant characters as the standard ones (_VARIANTS)."""
    return str(text or "").translate(_VARIANTS)


def _is_kana(ch: str) -> bool:
    code = ord(ch)
    return 0x3041 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF


def _is_kanji(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x3134F or ch in "々〆ヶ")     # 0x20000: the extensions beyond the BMP (𠮷)


def _is_hangul(ch: str) -> bool:
    code = ord(ch)
    return 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F


def _script(ch: str) -> str:
    if _is_kana(ch) or _is_kanji(ch):
        return "ja"
    if _is_hangul(ch):
        return "ko"
    return "other"


# the words read otherwise too: a pronoun (私 watakushi / watashi) and a common noun of two characters or more (明日 asu /
# ashita); a one-character noun's other readings are its readings in compounds (夜 yo, 日 nichi, 桜 ou), one of which the
# dictionary picked in its context; a verb's are rare ones; a name's many (長江 nagae / choukou): its reading is the
# user's to set
def _read_otherwise(surface: str, pos) -> bool:
    if not any(_is_kanji(c) for c in surface):
        return False
    return pos[0] == "代名詞" or (pos[0] == "名詞" and pos[1] == "普通名詞" and len(surface) >= 2)


@lru_cache(maxsize=1 << 12)   # a text is read again for each of its other readings
def _japanese_tokens(text: str) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    """(surface, reading, part of speech, the other readings) of each word: the other readings a common noun or a
    pronoun with Han has as the same part of speech in the dictionary (none sounding as its reading does: 心 kokoro's
    gokoro)."""
    with _tokenizer_lock:   # a tokenizer is not for several threads at once
        out = []
        for m in _japanese_tokenizer().tokenize(text):
            surface, reading, pos = m.surface(), m.reading_form(), m.part_of_speech()
            others: list[str] = []
            if _read_otherwise(surface, pos):
                heard = {normalize(kana_to_romaji(reading))}
                for entry in _dictionary.lookup(surface):
                    other = entry.reading_form()
                    if entry.surface() != surface or entry.part_of_speech()[:2] != pos[:2] \
                            or not (other and all(_is_kana(c) for c in other)):
                        continue
                    sound = normalize(kana_to_romaji(other))
                    if sound not in heard:
                        heard.add(sound)
                        others.append(other)
            out.append((surface, reading, pos[0], tuple(others)))
        return tuple(out)


def _read_japanese(text: str, alternative: tuple[int, int] | None = None) -> str:
    """``text``'s Japanese reading; ``alternative`` (i, n): its i-th noun read otherwise (_japanese_tokens) in its
    n-th other reading (from 1), the rest as they are."""
    words = []
    tokens = _japanese_tokens(text)
    # a variant character the dictionary does not know in its word (髙橋) read as its standard one; a word it knows
    # with it (種﨑) kept as written
    if any(not (reading and all(_is_kana(c) for c in reading)) and fold_variants(surface) != surface
           for surface, reading, _pos, _others in tokens):
        tokens = _japanese_tokens(fold_variants(text))
    if alternative:
        which, n = alternative
        nouns = [k for k, (*_word, others) in enumerate(tokens) if others]
        if which < len(nouns) and n <= len(tokens[nouns[which]][3]):
            surface, _reading, pos, others = tokens[nouns[which]]
            tokens = tokens[:nouns[which]] + ((surface, others[n - 1], pos, others),) + tokens[nouns[which] + 1:]
    before = ""
    for surface, reading, pos, _others in tokens:
        # a particle follows a word; a prefix binds to the word after it, so a particle after one is a word the
        # dictionary does not know split in two (おはロック: お + は): read as written
        if pos == "助詞" and surface in _PARTICLES and before != "接頭辞":
            words.append(_PARTICLES[surface])
        elif reading and all(_is_kana(c) for c in reading):
            words.append(kana_to_romaji(reading))
        else:   # unknown to the dictionary: kana by the table, the rest (hanzi: pinyin) by anyascii
            words.append("".join(kana_to_romaji(c) if _is_kana(c) else anyascii(c).lower() for c in surface))
        before = pos
    return " ".join(w for w in words if w.strip())


# ---- Chinese ----

_taiwan: dict[str, tuple[str, str]] | None = None


def _toneless(syllable: str) -> str:
    s = unicodedata.normalize("NFD", syllable)
    return "".join(c for c in s if not unicodedata.combining(c)).replace("ü", "u")


def _taiwan_readings() -> dict[str, tuple[str, str]]:
    """Han character -> (mainland, Taiwan) Mandarin, where they differ (Unihan kMandarin)."""
    global _taiwan
    if _taiwan is None:
        from system.resource_paths import resource_path
        table = {}
        for line in resource_path("assets/readings/unihan_taiwan_mandarin.tsv").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                ch, cn, tw = line.split("\t")
                table[ch] = (cn, tw)
        _taiwan = table
    return _taiwan


def _read_mandarin(text: str, *, taiwan: bool) -> str:
    from pypinyin import Style, lazy_pinyin
    syllables = lazy_pinyin(text, style=Style.TONE, errors=lambda chars: [anyascii(c).lower() for c in chars])
    out = []
    for ch, syllable in zip(text, syllables) if len(syllables) == len(text) else ():
        plain = _toneless(syllable)
        if taiwan and ch in _taiwan_readings() and _taiwan_readings()[ch][0] == plain:
            plain = _taiwan_readings()[ch][1]
        out.append(plain)
    if len(syllables) != len(text):   # pypinyin kept a non-Han run together
        out = [_toneless(x) for x in syllables]
    return " ".join(x for x in out if x.strip())


_cantonese_table: tuple[dict, int] | None = None


def _cantonese_words() -> tuple[dict, int]:
    """The word table pycantonese's characters_to_jyutping reads (rime-cantonese's and HKCanCor's words, written
    out by build/cantonese.py: pycantonese builds it by parsing the corpus, a second and about 180 MB) and its
    longest word."""
    global _cantonese_table
    if _cantonese_table is None:
        words = _readings_table("cantonese_words")
        _cantonese_table = (words, max(map(len, words)))
    return _cantonese_table


def _cantonese_split(text: str) -> list[str]:
    """``text`` cut into the longest words of the word table from the left (a character alone where none starts).
    pycantonese's segmenter model reads the same words in a text of Han only (the library's titles, artists and
    albums alike) and takes 160 MB of memory."""
    words, longest = _cantonese_words()
    out, i = [], 0
    while i < len(text):
        n = next((n for n in range(min(longest, len(text) - i), 1, -1) if text[i:i + n] in words), 1)
        out.append(text[i:i + n])
        i += n
    return out


def _jyutping(word: str) -> str | None:
    """A word's Jyutping as pycantonese's characters_to_jyutping reads it: the word's own, else each character's,
    None where a character has none."""
    words, _longest = _cantonese_words()
    if word in words:
        return words[word]
    chars = _readings_table("cantonese_chars")
    parts = [chars.get(c) for c in word]
    return None if None in parts else " ".join(parts)


def _read_cantonese(text: str) -> str:
    def spelled(chars: str, reading: str | None) -> str:
        return re.sub(r"\d", "", reading) if reading else " ".join(anyascii(c).lower() for c in chars)

    # forms pycantonese lacks (会, 学: Japanese new / simplified) as their Unihan variants, before the words are
    # cut, so a word written with them is found (学生 as 學生, hok saang)
    variants = _readings_table("unihan_cantonese_variants")
    text = "".join(variants.get(c, c) for c in text)
    words = _cantonese_split(text)
    return " ".join(x for x in (spelled(word, _jyutping(word)) for word in words) if x.strip())


_tables: dict[str, dict[str, str]] = {}


def _readings_table(name: str) -> dict[str, str]:
    """Han character (or word) -> reading, from assets/readings/<name>.tsv (Unihan's, the Cantonese ones)."""
    if name not in _tables:
        from system.resource_paths import resource_path
        text = resource_path(f"assets/readings/{name}.tsv").read_text(encoding="utf-8")
        _tables[name] = dict(line.split("\t")[:2] for line in text.splitlines() if line and not line.startswith("#"))
    return _tables[name]


_Y_VOWELS = (2, 3, 6, 7, 12, 17, 20)   # ㅑ ㅒ ㅕ ㅖ ㅛ ㅠ ㅣ


def _sino_korean_word(chars: str, table: dict[str, str]) -> str:
    """Han characters (each in ``table``: one Hangul syllable) as the Hangul of one Sino-Korean
    word, spelled as Korean spells it: the initial sound law on its first syllable (李 이, 女 여,
    樂 낙), 렬 / 률 as 열 / 율 after a vowel or ㄴ (比率 비율, 旋律 선율), 不 as 부 before ㄷ / ㅈ
    (不足 부족, 不適合 부적합)."""
    syl = [[code // 588, (code % 588) // 28, code % 28] for code in (ord(table[ch]) - 0xAC00 for ch in chars)]
    for k in range(len(syl) - 1):
        if chars[k] == "不" and syl[k + 1][0] in (3, 12):       # ㄷ ㅈ
            syl[k][2] = 0
    for k in range(1, len(syl)):
        if syl[k][0] == 5 and syl[k][1] in (6, 17) and syl[k][2] == 8 and syl[k - 1][2] in (0, 4):   # 렬 률
            syl[k][0] = 11
    ini, med, _fin = syl[0]
    if ini == 5:                                   # ㄹ
        syl[0][0] = 11 if med in _Y_VOWELS else 2
    elif ini == 2 and med in _Y_VOWELS:            # ㄴ
        syl[0][0] = 11
    return "".join(chr(0xAC00 + ini * 588 + med * 28 + fin) for ini, med, fin in syl)


def _read_korean_hanja(text: str) -> str:
    table = _readings_table("unihan_korean")
    out, word = [], ""
    for ch in text:
        if ch in table:
            word += ch
            continue
        if word:
            out.append(korean_to_roman(_sino_korean_word(word, table)))
            word = ""
        out.append(_read_mandarin(ch, taiwan=False))
    if word:
        out.append(korean_to_roman(_sino_korean_word(word, table)))
    return " ".join(x for x in out if x.strip())


# Han mixed with other characters is found by its Korean Hanja reading too: beside Latin letters or
# Hangul all of it (Han without kana is read in every language), beside kana -- read in Japanese
# with it -- a run of several Han characters, mostly a Sino-Japanese word (異世界生活, 社会不適合者);
# a shorter one there is mostly a native word read with its kana (君, 夜, 始める), left in Japanese.
# How many (Settings > Search; 0: none so read):
HAN_RUN_MIN = 3
HAN_RUN_LEAST = 2


@lru_cache(maxsize=16)
def _han_run(least: int) -> re.Pattern:
    return re.compile(r"[㐀-䶿一-鿿豈-﫿]{%d,}" % max(HAN_RUN_LEAST, least))


def _read_japanese_korean_hanja(run: str, han_run: int) -> str:
    """Japanese text with its runs of ``han_run`` or more Han characters in Korean Hanja, the
    rest in Japanese (Re:ゼロから始める異世界生活 zero kara hajimeru isegyesaenghwal)."""
    out, pos = [], 0
    for m in _han_run(han_run).finditer(run):
        if m.start() > pos:
            out.append(_read_japanese(run[pos:m.start()]))
        out.append(_read_korean_hanja(fold_variants(m.group(0))))
        pos = m.end()
    if pos < len(run):
        out.append(_read_japanese(run[pos:]))
    return " ".join(x for x in out if x.strip())


def _read_vietnamese(text: str) -> str:
    table = _readings_table("unihan_vietnamese")
    return " ".join(anyascii(table[ch]).lower() if ch in table else _read_mandarin(ch, taiwan=False)
                    for ch in text if ch.strip())


# ---- English: a Latin title found by its katakana or Hangul (Brave Shine by ブレイブシャイン, 브레이브 샤인) ----
# Each English word of the CMU Pronouncing Dictionary (assets/readings/cmudict.tsv) spelled from its sounds as each
# language spells a loanword; a word not in it, a letter alone and two capitals (CV, DJ, TV: abbreviations) are left
# as written. Japanese: a consonant without a vowel after it takes one of its own (u; o after t / d, i after ch / j),
# r after a vowel lengthens it (star スター), k / g before the vowel of cat palatal (キャ). Korean, read as a query's
# Hangul is with Korean's spelling of foreign words (ㅓ o, ㅡ u: in Revised Romanization its many 브 / 트 / 스 made
# short queries' eu / eo found in most English titles): p / t / k after a short vowel close its syllable (cat 캣),
# another consonant without a vowel takes ㅡ (brave 브레이브; ch j sh ㅣ), l closes the syllable before it too (fly
# 플라이), r after a vowel is silent (heart 하트). Letters are not spelled by their names (the CV of every character
# song's credit, siibii, was found by short queries' isi).
_EN_VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
_EN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

_JA_VOWEL = {"AA": "a", "AE": "a", "AH": "a", "AO": "oo", "AW": "au", "AY": "ai", "EH": "e", "ER": "aa", "EY": "ei",
             "IH": "i", "IY": "ii", "OW": "oo", "OY": "oi", "UH": "u", "UW": "uu"}
_JA_R_VOWEL = {"AA": "aa", "AO": "oo", "EH": "ea", "IH": "ia", "UH": "ua", "AY": "aia"}   # vowel + r: star, care
_JA_CONSONANT = {"B": "b", "CH": "ch", "D": "d", "DH": "z", "F": "f", "G": "g", "HH": "h", "JH": "j", "K": "k",
                 "L": "r", "M": "m", "N": "n", "NG": "n", "P": "p", "R": "r", "S": "s", "SH": "sh", "T": "t",
                 "TH": "s", "V": "b", "W": "w", "Y": "y", "Z": "z", "ZH": "j"}
_JA_LONE = {"T": "to", "D": "do", "CH": "chi", "JH": "ji", "SH": "shu", "ZH": "ju", "N": "n", "NG": "ngu"}

_KO_EN_VOWEL = {"AA": "ㅏ", "AE": "ㅐ", "AH": "ㅓ", "AO": "ㅗ", "AW": "ㅏㅜ", "AY": "ㅏㅣ", "EH": "ㅔ", "ER": "ㅓ",
                "EY": "ㅔㅣ", "IH": "ㅣ", "IY": "ㅣ", "OW": "ㅗ", "OY": "ㅗㅣ", "UH": "ㅜ", "UW": "ㅜ"}
_KO_EN_SHORT = frozenset(("AA", "AE", "AH", "EH", "IH", "UH"))    # p t k after them close the syllable
_KO_EN_CONSONANT = {"B": "ㅂ", "CH": "ㅊ", "D": "ㄷ", "DH": "ㄷ", "F": "ㅍ", "G": "ㄱ", "HH": "ㅎ", "JH": "ㅈ", "K": "ㅋ",
                    "L": "ㄹ", "M": "ㅁ", "N": "ㄴ", "P": "ㅍ", "R": "ㄹ", "S": "ㅅ", "SH": "ㅅ", "T": "ㅌ", "TH": "ㅅ",
                    "V": "ㅂ", "W": "ㅇ", "Y": "ㅇ", "Z": "ㅈ", "ZH": "ㅈ"}
_KO_EN_FINAL = {"M": "ㅁ", "N": "ㄴ", "NG": "ㅇ", "L": "ㄹ"}
_KO_EN_STOP = {"P": "ㅂ", "T": "ㅅ", "K": "ㄱ"}
_KO_Y_MEDIAL = {"ㅏ": "ㅑ", "ㅐ": "ㅒ", "ㅓ": "ㅕ", "ㅔ": "ㅖ", "ㅗ": "ㅛ", "ㅜ": "ㅠ", "ㅣ": "ㅣ"}
_KO_W_MEDIAL = {"ㅏ": "ㅘ", "ㅐ": "ㅙ", "ㅓ": "ㅝ", "ㅔ": "ㅞ", "ㅗ": "ㅝ", "ㅜ": "ㅜ", "ㅣ": "ㅟ"}
_KO_MEDIAL_JAMO = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"


def _english_table() -> dict[str, str]:
    """English word (lower case, its apostrophe ') -> its phones (ARPAbet, no stress), from assets/readings/cmudict.tsv."""
    if "cmudict" not in _tables:
        from system.resource_paths import resource_path
        text = resource_path("assets/readings/cmudict.tsv").read_text(encoding="utf-8")
        _tables["cmudict"] = dict(line.split("\t", 1) for line in text.splitlines() if line and not line.startswith("#"))
    return _tables["cmudict"]


def _r_colored(phones: list[str], i: int) -> bool:
    """Whether the vowel at ``i`` is followed by an r that no vowel follows (star, heart)."""
    return i + 1 < len(phones) and phones[i + 1] == "R" and (i + 2 == len(phones) or phones[i + 2] not in _EN_VOWELS)


def _onset(phones: list[str], i: int) -> tuple[str, int]:
    """The glide (Y, W: music, queen) after the consonant at ``i`` before a vowel, and the vowel's index (-1: none)."""
    j = i + 1
    if phones[i] not in ("W", "Y") and j + 1 < len(phones) and phones[j] in ("W", "Y") and phones[j + 1] in _EN_VOWELS:
        return phones[j], j + 1
    return "", (j if j < len(phones) and phones[j] in _EN_VOWELS else -1)


def english_japanese(phones: list[str]) -> str:
    """An English word's phones as Japanese spells it, in wapuro romaji (brave bureibu, music myuujiku)."""
    out, i = [], 0
    while i < len(phones):
        p = phones[i]
        if p in _EN_VOWELS:
            colored = _r_colored(phones, i) and p in _JA_R_VOWEL
            out.append(_JA_R_VOWEL[p] if colored else _JA_VOWEL[p])
            i += 2 if colored else 1
            continue
        glide, v = _onset(phones, i)
        if v >= 0 and p == "NG":                                  # ng before a vowel: ン and the g row (singer
            out.append("n")                                       # シンガー)
            p = "G"
        if v >= 0:
            vowel = _JA_R_VOWEL[phones[v]] if _r_colored(phones, v) and phones[v] in _JA_R_VOWEL else _JA_VOWEL[phones[v]]
            onset = _JA_CONSONANT[p] + {"Y": "y", "W": "u"}.get(glide, "")
            if p == "W" and vowel[0] != "a":
                onset = "u"                                      # ウィ ウェ ウォ
            elif p == "Y" and vowel[0] in "ie":
                onset = "i" if vowel[0] == "e" else ""           # イェ, イー
            elif p in ("K", "G") and phones[v] == "AE" and not glide:
                onset += "y"                                     # cat キャ
            out.append(onset + vowel)
            i = v + (2 if _r_colored(phones, v) and phones[v] in _JA_R_VOWEL else 1)
            continue
        after = phones[i + 1] if i + 1 < len(phones) else ""
        if (p == "M" and after in ("B", "P")) or (p == "NG" and after in ("G", "K")):
            out.append("n")
        elif p != "R":                                           # r without a vowel: the vowel's length
            out.append(_JA_LONE.get(p, _JA_CONSONANT[p] + "u"))
        i += 1
    return "".join(out)


def english_hangul(phones: list[str]) -> str:
    """An English word's phones as Korean spells it, in Hangul (brave 브레이브, cat 캣, fly 플라이)."""
    syl: list[list[str]] = []      # [initial, medial, final]
    short = False                  # the last syllable's vowel short (a p t k after it closes it)

    def vowel(initial: str, glide: str, v: int) -> int:
        nonlocal short
        medials = _KO_EN_VOWEL[phones[v]]
        first = medials[0]
        if glide == "Y" or initial == "SH":
            first = _KO_Y_MEDIAL[first]
        elif glide == "W":
            first = _KO_W_MEDIAL[first]
        syl.append([_KO_EN_CONSONANT[initial] if initial else "ㅇ", first, ""])
        syl.extend(["ㅇ", m, ""] for m in medials[1:])                           # a diphthong's second part
        colored = _r_colored(phones, v)
        short = phones[v] in _KO_EN_SHORT and len(medials) == 1 and not colored
        return v + (2 if colored else 1)

    i = 0
    while i < len(phones):
        p = phones[i]
        if p in _EN_VOWELS:
            i = vowel("", "", i)
            continue
        glide, v = _onset(phones, i)
        if v >= 0 and p != "NG":                                   # ng never begins a syllable: singer 싱어
            if p == "L" and syl and not syl[-1][2]:
                syl[-1][2] = "ㄹ"                                                # l closes the syllable before it
            i = vowel(p, glide if p not in ("W", "Y") else p, v)
            continue
        after = phones[i + 1] if i + 1 < len(phones) else ""
        if p in _KO_EN_FINAL and syl and not syl[-1][2]:
            syl[-1][2] = _KO_EN_FINAL[p]
        elif p in _KO_EN_STOP and syl and not syl[-1][2] and short and after not in ("L", "R", "M", "N", "Y", "W"):
            syl[-1][2] = _KO_EN_STOP[p]
        elif p not in ("R", "W", "Y", "NG"):
            syl.append([_KO_EN_CONSONANT[p], "ㅣ" if p in ("CH", "JH", "ZH", "SH") else "ㅡ", ""])
        short = False
        i += 1
    return "".join(chr(0xAC00 + (_INITIALS.index(a) * 21 + _KO_MEDIAL_JAMO.index(b)) * 28 + _FINALS.index(c))
                   for a, b, c in syl)


def _english(text: str, spelling: str) -> str:
    """Latin text with its English words spelled as ``spelling`` ("ja" or "ko") spells them, in romaji."""
    table = _english_table()

    def word(m: re.Match) -> str:
        w = m.group(0)
        phones = table.get(w.lower().replace("’", "'"))
        if not phones or (len(w) <= 2 and w.isupper() and w != "I") or (len(w) == 1 and w != "I"):
            return w
        if spelling == "ja":
            return english_japanese(phones.split())
        return korean_to_roman(english_hangul(phones.split()), foreign_spelling=True)
    return _EN_WORD.sub(word, text)


def warm_up(progress: Callable[[float, str], None] | None = None) -> None:
    """Load the readers (Sudachi, pypinyin, the Cantonese and Unihan tables: about 0.45 s; the app does
    it while starting), so the first reading or search does not wait; ``progress(fraction done,
    reader)`` before each (by its usual share of the time)."""
    steps = [(tr("Japanese (SudachiDict)"), 0.18, _japanese_tokenizer),
             (tr("Mandarin (pypinyin)"), 0.56, lambda: _read_mandarin("中", taiwan=True)),
             (tr("Cantonese (rime-cantonese, HKCanCor)"), 0.24, lambda: _read_cantonese("中")),
             (tr("Korean Hanja (Unihan)"), 0.01, lambda: _readings_table("unihan_korean")),
             (tr("Sino-Vietnamese (Unihan)"), 0.01, lambda: _readings_table("unihan_vietnamese"))]
    done = 0.0
    for name, share, load in steps:
        if progress is not None:
            progress(done, name)
        load()
        done += share


def _romanize(text: str, *, han: str, foreign_spelling: bool, han_run: int = 0, english: str = "",
              alternative: tuple[int, int] | None = None) -> str:
    """``text`` in romaji, its Han characters read in ``han`` (one of HAN_LANGUAGES): kana with them
    reads them in Japanese -- in Korean Hanja, a text with kana has its runs of ``han_run`` or
    more Han characters read so and the rest in Japanese; ``english`` ("ja", "ko"): its English
    words as that language spells them; ``alternative``: its Japanese nouns' other readings (_read_japanese)."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    japanese = any(_is_kana(c) for c in text)
    runs: list[list[str]] = []
    for ch in text:
        script = _script(ch)
        if runs and runs[-1][0] == script:
            runs[-1][1] += ch
        else:
            runs.append([script, ch])
    parts = []
    for script, run in runs:
        if script == "ja" and han == "ko-hanja" and japanese and han_run:
            parts.append(_read_japanese_korean_hanja(run, han_run))
        elif script == "ja" and (han == "ja" or any(_is_kana(c) for c in run)):
            parts.append(_read_japanese(run, alternative))
        elif script == "ja" and han == "yue":
            parts.append(_read_cantonese(fold_variants(run)))
        elif script == "ja" and han == "ko-hanja":
            parts.append(_read_korean_hanja(fold_variants(run)))
        elif script == "ja" and han == "vi":
            parts.append(_read_vietnamese(fold_variants(run)))
        elif script == "ja":
            parts.append(_read_mandarin(fold_variants(run), taiwan=han == "zh-tw"))
        elif script == "ko":
            parts.append(korean_to_roman(run, foreign_spelling=foreign_spelling))
        elif english:
            parts.append(_english(anyascii(run), english))
        else:
            parts.append(anyascii(run))
    # runs of different scripts meet without a space: keep the words apart
    out = ""
    for part in parts:
        if out and part and not out[-1].isspace() and not part[0].isspace():
            out += " "
        out += part
    # a reading is how the text sounds: its symbols left out († read + by anyascii, 、。 , ., Re: zero, 1/6), an
    # apostrophe inside a word joining it (Don't dont)
    return _NOT_SOUND.sub(" ", _APOSTROPHE.sub("", out)).strip()


_APOSTROPHE = re.compile(r"(?<=[A-Za-z])['’](?=[A-Za-z])")
_NOT_SOUND = re.compile(r"[^A-Za-z0-9]+")


def han_languages(selection: Iterable[str] | None = None) -> list[str]:
    """The HAN_LANGUAGES in ``selection`` (the search settings), in slot order; all for None or
    none known."""
    chosen = set(selection) if selection is not None else set(HAN_LANGUAGES)
    return [lang for lang in HAN_LANGUAGES if lang in chosen] or list(HAN_LANGUAGES)


def _languages(text: str, han: Iterable[str] | None = None, han_run: int = 0) -> list[str]:
    """The readings a text gets: one per language ``han`` (han_languages) for Han without kana;
    Japanese for kana, and Korean Hanja too (when in ``han``) for its runs of ``han_run`` (0:
    none) or more Han characters; else one."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    if any(_is_kanji(c) for c in text) and not any(_is_kana(c) for c in text):
        return han_languages(han)
    if any(_is_kana(c) for c in text):
        korean = han_run and "ko-hanja" in han_languages(han) and _han_run(han_run).search(text)
        return ["ja"] + (["ko-hanja"] if korean else [])
    return ["ko"] if any(_is_hangul(c) for c in text) else ["text"]


def readings(text: str, languages: Iterable[str] | None = None, *,
             han_run: int = HAN_RUN_MIN) -> list[tuple[str, str]]:
    """Layer 1: the readings of ``text`` as (reading, source) -- source a SOURCES key -- each once,
    at most READING_SLOTS; none for an empty text. Han without kana is read in ``languages``
    (the stored languages of the search settings; all by default); beside kana, its runs of
    ``han_run`` or more Han characters in Korean Hanja too (0: not). A text with English words is read
    with them as Japanese and as Korean spell them too (its first reading so), after the others."""
    out: list[tuple[str, str]] = []
    for lang in _languages(text, languages, han_run):
        han = lang if lang in HAN_LANGUAGES else "ja"
        reading = _romanize(text, han=han, foreign_spelling=False, han_run=han_run)
        if reading and reading not in [r for r, _src in out]:
            out.append((reading, lang))
        if lang == "ja" and reading:
            out += _japanese_alternatives(text, reading, han_run, [r for r, _src in out])
    if out and re.search(r"[A-Za-z]", unicodedata.normalize("NFKC", str(text or ""))):
        lang = out[0][1]
        for spelling in ("ja", "ko"):
            reading = _romanize(text, han=lang if lang in HAN_LANGUAGES else "ja", foreign_spelling=False,
                                han_run=han_run, english=spelling)
            if reading and reading not in [r for r, _src in out]:
                out.append((reading, f"en-{spelling}"))
    return out[:READING_SLOTS]


def _japanese_alternatives(text: str, first: str, han_run: int, taken: list[str]) -> list[tuple[str, str]]:
    """Up to JAPANESE_ALTERNATIVES readings of ``text`` (its Japanese reading ``first``) with one noun read otherwise:
    each noun's first other reading, then each one's second, ..., none of ``taken``."""
    out: list[tuple[str, str]] = []
    for n in range(1, 4):
        for which in range(8):
            reading = _romanize(text, han="ja", foreign_spelling=False, han_run=han_run, alternative=(which, n))
            if reading == first:
                break       # no such noun, or none with an n-th other reading from here
            if reading and reading not in taken and reading not in [r for r, _src in out]:
                out.append((reading, "ja"))
                if len(out) == JAPANESE_ALTERNATIVES:
                    return out
    return out


def read(text: str) -> str:
    """The first reading of ``text`` (Japanese for Han), "" for none."""
    found = readings(text)
    return found[0][0] if found else ""


# ---- normalization ----

_NORMALIZE_STEPS = [(re.compile(pattern), repl) for pattern, repl in [
    (r"[tc]ch", "ch"), (r"(?:ch|sh|zh|ts|dz|j|z|c(?=[eiy]))", "s"),   # s z j sh ch zh ts as one; っち: tchi = cchi
    (r"c|q|g|x", "k"), (r"d", "t"), (r"[fbpv]", "h"), (r"l", "r"),
    (r"(?<=s)y", ""),                                            # sha = sya = sa
    (r"m(?=h)", "n"),                                            # shimbun = shinbun
    (r"ou|oo", "o"), (r"uu", "u"), (r"ei|ee", "e"), (r"aa", "a"), (r"ii", "i"),
    (r"wo", "o"),
    (r"([a-z])\1+", r"\1"),                                      # doubled letters: っ, long vowels
]]
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")


def fine_key(romaji: str) -> str:
    """The romaji lower-cased, letters and digits only."""
    return _NOT_ALNUM.sub("", anyascii(unicodedata.normalize("NFKC", str(romaji or ""))).lower())


def normalize(romaji: str) -> str:
    """Layer 2: the search form of romaji, in which spellings of one sound agree (module notes)."""
    s = fine_key(romaji)
    for pattern, repl in _NORMALIZE_STEPS:
        s = pattern.sub(repl, s)
    return s


@lru_cache(maxsize=1 << 18)
def keys(reading: str) -> tuple[str, str]:
    """(fine, normalized) keys of a stored reading (kept: every library reload asks for the same again)."""
    return fine_key(reading), normalize(reading)


def query_keys(query: str, languages: Iterable[str] | None = None, *, hangul_korean: bool = True,
               hangul_foreign: bool = True, keyboard: bool = True,
               han_run: int = HAN_RUN_MIN) -> list[tuple[str, str]]:
    """(fine, normalized) keys of a search query, one pair per reading, read like a title (its Han
    in ``languages``, all by default; ``han_run`` as for ``readings``); its Hangul, for the
    normalized key, as Korean (``hangul_korean``: a Korean title, a Sino-Korean reading) and with
    Korean's spelling of foreign words (``hangul_foreign``: a Japanese title). With ``keyboard``, a
    query typed on the 2-set keyboard without the 한/영 key is also read as what was meant
    (``keys_to_hangul``, ``hangul_to_keys``)."""
    spellings: tuple[bool, ...] = (False,)
    if any(_is_hangul(c) for c in str(query or "")):
        spellings = tuple(f for f, on in ((False, hangul_korean), (True, hangul_foreign)) if on) or (False,)
    out = []
    for lang in _languages(query, languages, han_run):
        han = lang if lang in HAN_LANGUAGES else "ja"
        fine = fine_key(_romanize(query, han=han, foreign_spelling=False, han_run=han_run))
        for foreign in spellings:
            pair = (fine, normalize(_romanize(query, han=han, foreign_spelling=foreign, han_run=han_run)))
            if pair not in out:
                out.append(pair)
    if keyboard:
        for meant in (keys_to_hangul(query), hangul_to_keys(query)):
            if meant:
                out += [pair for pair in query_keys(meant, languages, hangul_korean=hangul_korean,
                                                    hangul_foreign=hangul_foreign, keyboard=False,
                                                    han_run=han_run) if pair not in out]
    return out


# ---- initials (초성): a Korean's search by each syllable's first consonant ----
# A query of consonant jamo alone (ㄷㅅㅁㄴ: a 2-set keyboard's mistyped query has its vowels too) is matched against
# each text's initials: its Hangul's, its Han characters' Korean Hanja reading's (where a text of Han is read so), its
# Japanese reading's as Korean spells Japanese (senbon sakura 센본사쿠라 ㅅㅂㅅㅋㄹ). A plain consonant, its aspirated
# and its tense one are one (Korean spells Japanese k as ㄱ or ㅋ: 가 / 카); つ is ㅅ or ㅈ (쓰 / 츠).
_CONSONANT_JAMO = frozenset("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
_FOLD_INITIAL = str.maketrans("ㄲㅋㄸㅌㅃㅍㅆㅉㅊ", "ㄱㄱㄷㄷㅂㅂㅅㅈㅈ")
_TSU = "ㆆ"    # つ: matched by ㅅ and ㅈ (an obsolete jamo nobody types)
_BREAK = "|"   # between parts no query runs across (Hangul and Latin, two Japanese readings' halves)
INITIALS_MIN = 2   # a single consonant would match nearly every track
# a Japanese reading's syllables (wapuro romaji, kana_to_romaji): ん before a consonant, っ (a doubled consonant), an
# onset and its vowel
_JA_SYLLABLE = re.compile(r"(?P<small>xtu)|(?P<moraic>n)(?![aeiouy])|(?P<double>[bcdfghjkmprstvwz])(?=(?P=double))|t(?=ch)|"
                          r"(?P<onset>ky|gy|kw|gw|sh|ch|ts|ny|hy|by|py|my|ry|ty|dy|fy|vy|[kgsztdnhbpmyrwfjv])?"
                          r"(?P<vowel>[aeiou])|(?P<lone>[bcdfghjkmpqrstvwxz])|(?P<other>[^a-z ])|(?P<space> )")
# a consonant with no vowel after it (a Latin name's: ClariS's c and s) is its own syllable, as Japanese and Korean
# take a foreign word in: u after it (o after t, d: ク, ス, ト), Korean ㅡ (크, 스, 트)
_LONE_VOWEL = {"t": "o", "d": "o"}
_JA_ONSET = {"k": "ㄱ", "g": "ㄱ", "ky": "ㄱ", "gy": "ㄱ", "kw": "ㄱ", "gw": "ㄱ", "s": "ㅅ", "sh": "ㅅ", "z": "ㅈ",
             "j": "ㅈ", "ch": "ㅈ", "ts": _TSU, "t": "ㄷ", "ty": "ㄷ", "d": "ㄷ", "dy": "ㄷ", "n": "ㄴ", "ny": "ㄴ",
             "h": "ㅎ", "hy": "ㅎ", "f": "ㅎ", "fy": "ㅎ", "b": "ㅂ", "by": "ㅂ", "v": "ㅂ", "vy": "ㅂ", "p": "ㅂ",
             "py": "ㅂ", "m": "ㅁ", "my": "ㅁ", "y": "ㅇ", "r": "ㄹ", "ry": "ㄹ", "w": "ㅇ"}
# a long vowel, which Korean leaves out (とうきょう 도쿄, テーゼ 테제); ちいかわ 치이카와 keeps it: both are kept
_JA_LONG = frozenset({("o", "u"), ("u", "u"), ("o", "o"), ("a", "a"), ("e", "e"), ("i", "i")})


_KOREAN_OR_HAN = re.compile(r"[가-힣㐀-䶿一-鿿豈-﫿]")
_INITIALS_RUNS = re.compile(r"[가-힣]+|[㐀-䶿一-鿿豈-﫿]+|\s+|[^가-힣㐀-䶿一-鿿豈-﫿\s]+")


def _joined(parts: list[str]) -> str:
    return re.sub(rf"\{_BREAK}+", _BREAK, "".join(parts)).strip(_BREAK)


@lru_cache(maxsize=1 << 18)
def text_initials(text: str) -> str:
    """The initials of a text's Hangul and of its Han characters' Korean Hanja reading (all of them in a text
    without kana, else its runs of HAN_RUN_MIN or more, as ``readings`` reads them); other letters break it."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    if not _KOREAN_OR_HAN.search(text):
        return ""
    kana = any(_is_kana(c) for c in text)
    table = _readings_table("unihan_korean")
    least = HAN_RUN_MIN if kana else 1
    parts: list[str] = []
    for run in _INITIALS_RUNS.findall(text):
        if "가" <= run[0] <= "힣":
            parts.append("".join(_INITIALS[(ord(c) - 0xAC00) // 588] for c in run))
        elif _is_kanji(run[0]) and len(run) >= least:
            # the characters the table reads, as words (a character it lacks breaks them)
            for word in "".join(c if c in table else "\n" for c in fold_variants(run)).split("\n"):
                if word:
                    parts.append("".join(_INITIALS[(ord(s) - 0xAC00) // 588] for s in _sino_korean_word(word, table)))
                parts.append(_BREAK)
        elif not run.isspace():
            parts.append(_BREAK)
    return _joined(parts).translate(_FOLD_INITIAL)


@lru_cache(maxsize=1 << 18)
def japanese_initials(romaji: str) -> tuple[str, ...]:
    """The initials of a Japanese reading (wapuro romaji) as Korean spells it: its long vowels left out, and kept
    (one when they agree)."""
    short, full = [], []
    previous = ""
    for m in _JA_SYLLABLE.finditer(str(romaji or "").lower()):
        if m.group("vowel"):
            onset = m.group("onset")
            initial = _JA_ONSET[onset] if onset else "ㅇ"
            full.append(initial)
            if onset or (previous, m.group("vowel")) not in _JA_LONG:
                short.append(initial)
            previous = m.group("vowel")
        elif m.group("other"):
            short.append(_BREAK)
            full.append(_BREAK)
            previous = ""
        elif m.group("space"):
            previous = ""     # a word's first vowel is no long vowel
    return tuple(dict.fromkeys(k for k in (_joined(short), _joined(full)) if k))


def initials_keys(text: str, japanese: Iterable[str] = ()) -> tuple[str, ...]:
    """A field's initials (text_initials), with its Japanese readings' (japanese_initials), each once."""
    keys = [text_initials(text)] + [k for r in japanese for k in japanese_initials(r)]
    return tuple(dict.fromkeys(k for k in keys if len(k.replace(_BREAK, "")) >= INITIALS_MIN))


@lru_cache(maxsize=1 << 18)   # a library's values (every column of 10,000 tracks): a search's next keys hit it
def as_written(text: str) -> str:
    """``text`` as the search without readings compares it: NFKC, case folded, without the characters a keyboard does
    not type (a symbol or a punctuation mark outside ASCII: ♡ ☆ 〜 ・), on both sides, so 恋♡カナ is found by 恋カナ.
    Letters, digits and marks of any script stay (an IME types them), and ASCII as it is."""
    if text.isascii():
        return text.lower()
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold()
                   if ch.isascii() or ch.isalnum() or unicodedata.category(ch)[0] == "M")


def is_initials_query(query: str) -> bool:
    """A query of consonant jamo alone (spaces aside), INITIALS_MIN or more."""
    letters = re.sub(r"\s+", "", str(query or ""))
    return len(letters) >= INITIALS_MIN and all(c in _CONSONANT_JAMO for c in letters)


INITIALS_KEYS_MIN = 3   # typed without 한/영: fewer would match English words' letters too often (sa ㄴㅁ)


def keys_to_initials(text: str) -> str | None:
    """Letters typed on the 2-set keyboard in English mode for an initials query (etas ㄷㅅㅁㄴ): every letter a
    consonant's key, INITIALS_KEYS_MIN or more (spaces aside); a word in capitals read as Caps Lock (no Shift).
    None otherwise. An English word can be one too (draft ㅇㄱㅁㄹㅅ): its tracks are found besides, not instead."""
    letters = re.sub(r"\s+", "", str(text or ""))
    if len(letters) < INITIALS_KEYS_MIN or not (letters.isascii() and letters.isalpha()):
        return None
    keys = letters.lower() if letters.upper() == letters else letters
    jamo = "".join(_DUBEOLSIK.get(c, _DUBEOLSIK.get(c.lower(), "")) for c in keys)
    return jamo if len(jamo) == len(keys) and all(c in _CONSONANT_JAMO for c in jamo) else None


def initials_pattern(query: str) -> re.Pattern:
    """The pattern of an initials query (is_initials_query) searched in initials keys (ㅅ and ㅈ also take つ)."""
    out = []
    for c in re.sub(r"\s+", "", query).translate(_FOLD_INITIAL):
        out.append(f"[{c}{_TSU}]" if c in "ㅅㅈ" else re.escape(c))
    return re.compile("".join(out))


# ---- sort by reading (Settings > Search, Sort Names): ABC, 가나다, 五十音 ----
# A field's sort key (sort_key), every script in one order by sound: ABC its first reading's romaji; 가나다 its
# Hangul, a Japanese text by its Japanese reading as Korean spells it (Han without one by its Korean Hanja reading),
# any other by its reading so spelled; 五十音 its Japanese reading, else its reading's syllables read as romaji. Digits
# (no reading) first, symbols left out.
NAME_SORTS = ("text", "abc", "hangul", "gojuon")

# a Japanese syllable (onset, vowel) -> its kana as (row, vowel) pairs in 50音 order (rows: あかさたなはまやらわ, ん
# last; voiced ones in their plain row): きゃ き + や, ふぁ ふ + あ
_GOJUON_ROW = {"": 0, "k": 1, "g": 1, "kw": 1, "gw": 1, "s": 2, "sh": 2, "z": 2, "j": 2, "t": 3, "ch": 3, "ts": 3,
               "d": 3, "ty": 3, "dy": 3, "n": 4, "ny": 4, "h": 5, "f": 5, "fy": 5, "b": 5, "p": 5, "v": 0, "vy": 0,
               "m": 6, "y": 7, "r": 8, "w": 9, "ky": 1, "gy": 1, "hy": 5, "by": 5, "py": 5, "my": 6, "ry": 8}
_GOJUON_VOICED = {"g": 1, "gw": 1, "gy": 1, "z": 1, "j": 1, "d": 1, "dy": 1, "b": 1, "by": 1, "v": 1, "vy": 1,
                  "p": 2, "py": 2}
# (row, vowel) -> its plain kana, which Unicode orders as 50音 does (row 10: ん); the y and w rows' missing ones as
# the one before them, so the order holds
_GOJUON_KANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもややゆゆよらりるれろわわわわをん"
_V = "aiueo"


def _kana_of(onset: str, vowel: str) -> list[tuple[int, int]]:
    row, v = _GOJUON_ROW[onset], _V.index(vowel)
    if onset in ("ky", "gy", "ny", "hy", "by", "py", "my", "ry", "fy", "vy"):    # き + ゃ
        return [(row, 1), (7, v)]
    if onset in ("sh", "ch", "j"):                 # し ち じ, + ゃ ゅ ょ / ぇ
        return [(row, 1)] + ([] if vowel == "i" else [(0, 3)] if vowel == "e" else [(7, v)])
    if onset == "ts":                              # つ, + ぁ ぃ ぇ ぉ
        return [(3, 2)] + ([] if vowel == "u" else [(0, v)])
    if onset in ("f", "kw", "gw") and vowel != "u" or onset == "v" and vowel != "u":   # ふぁ くぁ ゔぁ
        return [(row if onset != "v" else 0, 2), (0, v)]
    if onset in ("ty", "dy"):                      # てゅ
        return [(3, 3), (7, v)]
    if onset in ("t", "d") and vowel in "iu":      # てぃ とぅ (ち つ are ch ts)
        return [(3, 3 if vowel == "i" else 4), (0, v)]
    if onset == "w" and vowel in "iue":            # うぃ うぇ
        return [(0, 2), (0, v)]
    if onset == "y" and vowel in "ie":             # いぇ
        return [(0, 1), (0, v)]
    if onset in ("s", "z") and vowel == "i":       # すぃ
        return [(2, 2), (0, 1)]
    return [(row, v)]


@lru_cache(maxsize=1 << 18)
def gojuon_key(romaji: str) -> str:
    """A Japanese reading (wapuro romaji) as a key sorting in 50音 order: its kana without their voiced marks, full
    size (っ as つ, ゃ as や, a long vowel as its vowel: ー's place), then after a space the voiced marks breaking ties
    (0 none, 1 ゛, 2 ゜: か before が): senbon sakura "せんほんさくら 0010000"."""
    kana, marks = [], []
    for m in _JA_SYLLABLE.finditer(str(romaji or "").lower()):
        if m.group("vowel") or m.group("lone"):
            if m.group("vowel"):
                onset, vowel = m.group("onset") or "", m.group("vowel")
            else:
                onset = m.group("lone")
                vowel = _LONE_VOWEL.get(onset, "u")
            for row, v in _kana_of(onset if onset in _GOJUON_ROW else "k", vowel):
                kana.append(_GOJUON_KANA[row * 5 + v])
            marks.append(str(_GOJUON_VOICED.get(onset, 0)))
        elif m.group("moraic"):
            kana.append("ん")
        elif m.group("double") or m.group("small") or m.group(0) == "t":
            kana.append("つ")
        elif m.group("other") and m.group("other").isalnum():     # a digit; a symbol left out
            kana.append(m.group("other"))
    return "".join(kana) + " " + "".join(marks)


# a Japanese syllable's Hangul as Korean fans spell Japanese: か た ち aspirated wherever they are (君 키미, 恋 코이,
# not the loanword rule's word-initial 기미 / 고이); つ 츠 (初音 하츠네, not 쓰); ん and っ the syllable before's ㄴ / ㅅ;
# long vowels left out
_KO_ONSET = {"k": "ㅋ", "g": "ㄱ", "s": "ㅅ", "z": "ㅈ", "j": "ㅈ", "t": "ㅌ", "d": "ㄷ", "ch": "ㅊ", "ts": "ㅊ",
             "n": "ㄴ", "h": "ㅎ", "f": "ㅎ", "b": "ㅂ", "v": "ㅂ", "p": "ㅍ", "m": "ㅁ", "r": "ㄹ", "y": "ㅇ",
             "w": "ㅇ", "": "ㅇ", "sh": "ㅅ", "ky": "ㅋ", "gy": "ㄱ", "ny": "ㄴ", "hy": "ㅎ", "by": "ㅂ", "py": "ㅍ",
             "my": "ㅁ", "ry": "ㄹ", "ty": "ㅌ", "dy": "ㄷ", "kw": "ㅋ", "gw": "ㄱ", "fy": "ㅎ", "vy": "ㅂ"}
_KO_VOWEL = {"a": "ㅏ", "i": "ㅣ", "u": "ㅜ", "e": "ㅔ", "o": "ㅗ"}
_KO_Y_VOWEL = {"a": "ㅑ", "i": "ㅣ", "u": "ㅠ", "e": "ㅖ", "o": "ㅛ"}
_KO_W_VOWEL = {"a": "ㅘ", "i": "ㅟ", "u": "ㅜ", "e": "ㅞ", "o": "ㅗ"}    # わ 와, を 오, うぃ 위
_JAMO_INITIAL = {j: k for k, j in enumerate(_INITIALS)}
_JAMO_MEDIAL = {j: k for k, j in enumerate("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")}


# a place's name keeps the loanword rule's spelling Korean knows it by (東京 도쿄, 京都 교토, 松山 마쓰야마): its first
# syllable's か た ち plain, its つ 쓰
_KO_PLACE_INITIAL = {"k": "ㄱ", "ky": "ㄱ", "kw": "ㄱ", "t": "ㄷ", "ty": "ㄷ", "ch": "ㅈ"}


_CONTENT = {"名詞", "動詞", "形容詞", "形状詞", "副詞", "感動詞", "代名詞", "接尾辞", "接頭辞"}


def common_word(text: str) -> bool:
    """The text is a word of the dictionaries, as many songs are named: one English word (the CMU Pronouncing
    Dictionary's: Hello, Thanks), or Japanese the dictionary knows all of with one content word at most (ありがとう,
    さくら, あのね: あの + ね); not a coined name (ぽぷぽぷリン, 雨はやまない: two, A&Z: a letter it does not know)."""
    text = unicodedata.normalize("NFKC", str(text or "")).strip()
    letters = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text)).strip()     # A&Z: two letters, no word
    if not letters:
        return False
    if letters.isascii():
        words = letters.lower().split()
        return len(words) == 1 and words[0] in _english_table()
    words = [m for m in _japanese_tokenizer().tokenize(letters) if m.part_of_speech()[0] not in ("補助記号", "空白")]
    if not words or any(m.is_oov() for m in words):
        return False
    return sum(m.part_of_speech()[0] in _CONTENT for m in words) <= 1


def place_names(text: str) -> frozenset[str]:
    """The words of a Japanese text that are places' names (Sudachi: 固有名詞 地名), as its reading writes them
    (kana_to_romaji: toukyou)."""
    if not any(_is_kanji(c) or _is_kana(c) for c in str(text or "")):
        return frozenset()
    with _tokenizer_lock:
        morphemes = [(m.reading_form(), m.part_of_speech()) for m in _japanese_tokenizer().tokenize(str(text))]
    return frozenset(kana_to_romaji(reading) for reading, pos in morphemes if pos[1:3] == ("固有名詞", "地名"))


@lru_cache(maxsize=1 << 18)
def japanese_to_hangul(romaji: str, places: frozenset = frozenset()) -> str:
    """A Japanese reading (wapuro romaji) in Hangul as Korean fans spell Japanese: senbon sakura 센본 사쿠라, kimi
    키미 (the 가나다순 key of a Japanese text); its words in ``places`` (place_names) as the loanword rule spells
    them: toukyou 도쿄."""
    out: list[list[int]] = []     # syllables as [initial, medial, final]
    text: list = []
    previous = ""
    romaji = str(romaji or "").lower()
    place_spans = [w.span() for w in re.finditer(r"\S+", romaji) if w.group() in places]
    for m in _JA_SYLLABLE.finditer(romaji):
        if m.group("vowel"):
            onset, vowel = m.group("onset") or "", m.group("vowel")
            if not onset and (previous, vowel) in _JA_LONG:
                previous = vowel
                continue
            initial = _KO_ONSET[onset]
            if any(start <= m.start() < end for start, end in place_spans):
                initial = "ㅆ" if onset == "ts" else initial
                if any(start == m.start() for start, _end in place_spans):
                    initial = _KO_PLACE_INITIAL.get(onset, initial)
            if onset in ("ky", "gy", "ny", "hy", "by", "py", "my", "ry", "ty", "dy", "fy", "vy", "y", "sh"):
                medial = _KO_Y_VOWEL[vowel]
            elif onset in ("kw", "gw", "w"):
                medial = _KO_W_VOWEL[vowel]
            elif vowel == "u" and onset in ("s", "z", "ts"):
                medial = "ㅡ"       # す 스, ず 즈, つ 츠
            else:
                medial = _KO_VOWEL[vowel]
            syllable = [_JAMO_INITIAL[initial], _JAMO_MEDIAL[medial], 0]
            out.append(syllable)
            text.append(syllable)
            previous = vowel
        elif m.group("lone"):       # 크, 스, 트
            initial = _KO_ONSET.get(m.group("lone"), "ㅋ")
            syllable = [_JAMO_INITIAL[initial], _JAMO_MEDIAL["ㅡ"], 0]
            out.append(syllable)
            text.append(syllable)
            previous = ""
        elif m.group("moraic") or m.group("double") or m.group("small") or m.group(0) == "t":
            if out and out[-1][2] == 0:
                out[-1][2] = 4 if m.group("moraic") else 19      # ㄴ / ㅅ
        elif m.group("space"):
            text.append(" ")
            previous = ""
        elif m.group("other"):
            text.append(m.group("other"))
            previous = ""
    return "".join(c if isinstance(c, str) else chr(0xAC00 + c[0] * 588 + c[1] * 28 + c[2]) for c in text)


def _korean_hanja_hangul(text: str) -> str:
    """Han characters as their Korean Hanja reading's Hangul, words as ``_read_korean_hanja`` spells them; other
    characters kept."""
    table = _readings_table("unihan_korean")
    out, word = [], ""
    for ch in fold_variants(text) + "\x00":
        if ch in table:
            word += ch
            continue
        if word:
            out.append(_sino_korean_word(word, table))
            word = ""
        out.append(ch)
    return "".join(out)[:-1]


def _first_script(text: str) -> str:
    for c in text:
        if c.isalpha():
            if "가" <= c <= "힣" or "ㄱ" <= c <= "ㆎ":
                return "ko"
            if _is_kana(c) or _is_kanji(c):
                return "ja"
            return "latin" if "LATIN" in unicodedata.name(c, "") else "other"
        if c.isdigit():
            return "digit"
    return "none"


# a reading not in wapuro romaji (a Latin name's letters, Revised Romanization) read as romaji the way Japanese
# takes a foreign word in, by its spelling: ClariS kurarisu (クラリス), Fly furai... its consonants with no vowel
# after them their own syllables (_LONE_VOWEL)
_LATIN_STEPS = [(re.compile(pattern), repl) for pattern, repl in (
    (r"ph", "f"), (r"th", "s"), (r"ck", "k"), (r"qu", "kw"), (r"q", "k"), (r"x", "ks"), (r"c(?=[eiy])", "s"),
    (r"c", "k"), (r"l", "r"), (r"y(?![aeiou])", "i"),
    (r"([bdfghjmnrsvwz])\1+", r"\1"))]     # a doubled letter one (Girl's rl, Summit's mm), but tt pp kk: ッ
# a word in capitals of two letters at most is spelled (DJ ディージェー, TV, R アール): the letters' names in Japanese
_LETTER_NAMES = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "ee", "bii", "shii", "dii", "ii", "efu", "jii", "eichi", "ai", "jee", "kee", "eru", "emu", "enu", "oo", "pii",
    "kyuu", "aaru", "esu", "tii", "yuu", "bui", "daburyuu", "ekkusu", "wai", "zetto")))
_WORDS = {"the": "za"}
# a word in wapuro romaji (a Japanese reading's): its syllables alone
_WAPURO_WORD = re.compile(r"(?:xtu|n(?![aeiouy])|(?P<d>[bcdfghjkmprstvwz])(?=(?P=d))|t(?=ch)|"
                          r"(?:ky|gy|kw|gw|sh|ch|ts|ny|hy|by|py|my|ry|ty|dy|fy|vy|[kgsztdnhbpmyrwfjv])?[aeiou])+")


def _latin_as_romaji(text: str) -> str:
    s = anyascii(str(text or "")).lower()
    for pattern, repl in _LATIN_STEPS:
        s = pattern.sub(repl, s)
    return s


def _as_romaji(reading: str) -> str:
    """A reading as romaji word by word: a word of wapuro syllables as it is (a Japanese reading's), a short word in
    capitals spelled, another word read by its spelling (_latin_as_romaji: Remix remiksu, Cafe kafe)."""
    words = []
    for word in anyascii(str(reading or "")).split():
        if word.islower() and _WAPURO_WORD.fullmatch(word):
            words.append(word)
        elif word.isascii() and word.isalpha() and word.isupper() and len(word) <= 2:
            words.append("".join(_LETTER_NAMES[c] for c in word))
        else:
            words.append(_WORDS.get(word.lower()) or _latin_as_romaji(word))
    return " ".join(words)


def _hangul_with_latin(text: str) -> str:
    """Hangul text with its Latin words spelled in Hangul as Korean spells their reading (그녀도 여친 Season 2 ...
    시손 2), the 가나다 key of a Korean name."""
    return re.sub(r"[A-Za-z]+", lambda m: japanese_to_hangul(_as_romaji(m.group(0))), text)


def _sortable(text: str) -> str:
    """Letters and digits alone, case folded: symbols and spaces sort nowhere (†吸tie Ladies† by 吸tie...)."""
    return "".join(c for c in text.casefold() if c.isalnum())


@lru_cache(maxsize=1 << 18)
def _sort_key(text: str, first: str, japanese: str, order: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip()
    if order == "abc":
        return _sortable(first or text)
    # one order by sound, whatever the script: a Latin or Hangul name by its reading's syllables too (Aimer among
    # the あ, by its letters as romaji); digits, which have no reading here, first
    if order == "gojuon":
        return gojuon_key(_as_romaji(japanese or first or text))
    script = _first_script(text)
    if script == "ko":
        return _sortable(_hangul_with_latin(text))
    if script == "ja" and not japanese:
        return _sortable(_korean_hanja_hangul(text))
    return _sortable(japanese_to_hangul(_as_romaji(japanese or first or text),
                                        place_names(text) if japanese else frozenset()))


def sort_key(text: str, readings: Iterable[str], japanese: Iterable[str], order: str) -> str | None:
    """A field's key sorting it by its reading in ``order`` (NAME_SORTS: abc, hangul, gojuon; module notes above);
    ``readings`` its readings, ``japanese`` its Japanese ones (the first of each used). None for "text" (the text's
    own order)."""
    if order not in ("abc", "hangul", "gojuon"):
        return None
    return _sort_key(str(text or ""), next(iter(readings), ""), next(iter(japanese), ""), order)


# a field's stored keys (library.db track_name_keys): made when its readings are written, again when NAME_KEYS_RULES
# changes (raise it with any change to how initials_keys or sort_key make them)
NAME_KEYS_RULES = 6
JAPANESE_SOURCES = ("ja", "user")    # the readings read as Japanese for the keys: Japanese's, and the user's own


def name_keys(text: str, first: str, japanese: list[str]) -> tuple[tuple[str, ...], dict[str, str]]:
    """A name's 초성 keys and its sort keys in each order of NAME_SORTS but "text": ``first`` its first reading,
    ``japanese`` its Japanese ones (a field's: JAPANESE_SOURCES')."""
    return (initials_keys(text, japanese),
            {order: sort_key(text, [first] if first else [], japanese, order) for order in NAME_SORTS[1:]})


# ---- matching ----

def _similar_cutoff(n: int) -> float:
    """RapidFuzz partial ratio a query of ``n`` normalized letters needs: one sound off per
    SIMILAR_EVERY letters (a substitution costs one of n)."""
    return 100.0 * (1.0 - max(1, n // SIMILAR_EVERY) / n)


# how well a query is found in a reading (rank), best last: nearly (a similar pronunciation); its normalized key within
# the reading's, at its start; its fine key within, at its start (as read beats a sound alike); the whole reading
# normalized, as read (a name found whole beats one it begins)
MATCH_TIERS = ("similar", "normalized", "normalized start", "within", "start", "normalized whole", "whole")
TIER = {name: n for n, name in enumerate(MATCH_TIERS)}


def matches(query: list[tuple[str, str]], reading_keys: tuple[str, str]) -> bool:
    """Whether a query (``query_keys``) is found in one reading (its ``keys``)."""
    return bool(find(query, [reading_keys]))


def find(query: list[tuple[str, str]], readings_keys: list[tuple[str, str]], *, similar: bool = True) -> set[int]:
    """Layer 3: the indices of the readings (``keys``) a query (``query_keys``: any of its readings)
    is found in: its fine key contained, its normalized key contained (EXACT_MIN letters on), or --
    with ``similar`` (the fuzzy search) -- nearly contained (SIMILAR_MIN letters on: a similar
    pronunciation)."""
    return set(rank(query, readings_keys, similar=similar))


def _tier(q_fine: str, q_norm: str, fine: str, norm: str) -> int:
    """How well one query reading is found in one reading (TIER), -1 for not exactly."""
    if q_fine and q_fine in fine:
        return TIER["whole"] if q_fine == fine else TIER["start"] if fine.startswith(q_fine) else TIER["within"]
    if len(q_norm) >= EXACT_MIN and q_norm in norm:
        return TIER["normalized whole"] if q_norm == norm else \
            TIER["normalized start"] if norm.startswith(q_norm) else TIER["normalized"]
    return -1


def rank(query: list[tuple[str, str]], readings_keys: list[tuple[str, str]], *,
         similar: bool = True) -> dict[int, int]:
    """``find``'s readings, each with how well the query is found in it (TIER: its best of the query's readings)."""
    found: dict[int, int] = {}
    norms = [norm for _fine, norm in readings_keys]
    for q_fine, q_norm in query:
        for i, (fine, norm) in enumerate(readings_keys):
            tier = _tier(q_fine, q_norm, fine, norm)
            if tier > found.get(i, -1):
                found[i] = tier
        if similar and len(q_norm) >= SIMILAR_MIN:
            # the query within a reading: partial_ratio would find a shorter reading within the
            # query instead (zaq in sahoebujeokapja), so the readings shorter than the query by
            # more than the sounds it may be off are left out
            least = len(q_norm) - max(1, len(q_norm) // SIMILAR_EVERY)
            hits = process.extract(q_norm, {i: norm for i, norm in enumerate(norms) if len(norm) >= least},
                                   scorer=fuzz.partial_ratio, score_cutoff=_similar_cutoff(len(q_norm)), limit=None)
            for _choice, _score, index in hits:
                found.setdefault(index, TIER["similar"])
    return found
