"""A track file's tags as the library reads them: title / artist / album / comment (and where the file holds each, so
the Sync tab writes them back there), the standard fields (album artist, track and disc, date, genre, ...), and its
cover picture. This app's own reader for the formats it knows
(core.tags.writer), FFmpeg's for the others (analyzer.audio.decoder)."""
import os
import struct
from pathlib import Path
from typing import Optional

from PySide6 import QtGui

from analyzer.audio.decoder import COVER_MAX_BYTES, read_cover, read_metadata
from core.library.records import STANDARD_COLUMNS
from core.tags.genres import genre_name
from core.tags.writer import (READ_FIELDS, TEXT_FIELDS, TagWriteError, read_fields, read_picture, tag_format,
                              tag_sources, tag_text)


_RIFF_INFO_FIELDS = {
    b"INAM": "title",
    b"IART": "artist",
    b"IPRD": "album",
    b"ICMT": "comment",
}


def _utf8_wav_info(path: str) -> dict[str, str]:
    """Read UTF-8 RIFF INFO tags without applying the Windows ANSI code page.

    Readers such as MediaInfo interpret RIFF INFO text using the active Windows code page.
    Recordings written by rekordbox/PioneerDJ contain UTF-8 here, which turns
    Japanese text into mojibake on a Korean Windows installation.
    """
    if Path(path).suffix.lower() not in (".wav", ".wave"):
        return {}
    result: dict[str, str] = {}
    try:
        with open(path, "rb") as stream:
            header = stream.read(12)
            if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
                return result
            riff_end = min(
                os.fstat(stream.fileno()).st_size,
                8 + struct.unpack("<I", header[4:8])[0],
            )
            while stream.tell() + 8 <= riff_end:
                chunk_id = stream.read(4)
                size_data = stream.read(4)
                if len(size_data) != 4:
                    break
                chunk_size = struct.unpack("<I", size_data)[0]
                chunk_start = stream.tell()
                chunk_end = chunk_start + chunk_size
                if chunk_end > riff_end:
                    break
                if chunk_id == b"LIST" and chunk_size >= 4 and stream.read(4) == b"INFO":
                    while stream.tell() + 8 <= chunk_end:
                        info_id = stream.read(4)
                        info_size_data = stream.read(4)
                        if len(info_size_data) != 4:
                            break
                        info_size = struct.unpack("<I", info_size_data)[0]
                        info_end = stream.tell() + info_size
                        if info_end > chunk_end:
                            break
                        raw = stream.read(info_size).rstrip(b"\x00")
                        field = _RIFF_INFO_FIELDS.get(info_id)
                        if field and raw:
                            try:
                                value = tag_text(raw.decode("utf-8-sig"))   # as written, spaces included
                            except UnicodeDecodeError:
                                value = ""
                            if value:
                                result[field] = value
                        stream.seek(info_end + (info_size & 1))
                stream.seek(chunk_end + (chunk_size & 1))
    except (OSError, struct.error):
        return {}
    return result


# FFmpeg's keys (lower case) of each field, the first holding a value taken: its generic names, and the names of
# the formats it passes through as they are (Vorbis comments: TOTALTRACKS, LABEL, ...; ID3's TSRC)
_FFMPEG_KEYS = {"title": ("title",), "artist": ("artist",), "album": ("album",), "comment": ("comment",),
                "album_artist": ("album_artist", "albumartist", "album artist"), "track": ("track",),
                "track_total": ("tracktotal", "totaltracks"), "disc": ("disc",),
                "disc_total": ("disctotal", "totaldiscs"), "date": ("date", "year"), "genre": ("genre",),
                "composer": ("composer",), "grouping": ("grouping",),
                "label": ("label", "publisher", "organization"), "remixer": ("remixer",),
                "description": ("description",), "isrc": ("isrc", "tsrc")}


def _file_fields(path: str) -> dict[str, str]:
    """The fields (``READ_FIELDS``) as the file holds them: this app's own reader for the formats it knows
    (core.tags.writer), else FFmpeg's (Ogg, Opus, WMA ...); no native tag library parses the file (an outside file:
    a crafted tag cannot reach memory-unsafe code beyond FFmpeg, which decodes it anyway). Each value as written
    (``tag_text``); a field read from its own keys only, never another field's."""
    if tag_format(path) is not None:
        try:
            return read_fields(path)
        except TagWriteError:
            pass   # damaged for this reader: as FFmpeg reads it
    meta = read_metadata(path)
    out = {}
    for field, keys in _FFMPEG_KEYS.items():
        value = next((tag_text(meta[k]) for k in keys if tag_text(meta.get(k))), "")
        if value:
            out[field] = genre_name(value) if field == "genre" else value
    return out


def extract_tags(path: str) -> dict[str, str]:
    """The file's fields (``READ_FIELDS`` -> text, "" for none); the title its file name when it has none."""
    title = os.path.splitext(os.path.basename(path))[0]
    try:
        wav_info = _utf8_wav_info(path)
        fields = _file_fields(path)
    except Exception:
        wav_info, fields = {}, {}
    return {f: wav_info.get(f) or fields.get(f) or (title if f == "title" else "") for f in READ_FIELDS}


_NUMBER_MAX = 9999


def _number(text: str) -> Optional[int]:
    """A track or disc number as written ("3", "03", " 3 "): None for none or another text ("A1", a side's)."""
    text = text.strip()
    if not text.isdecimal() or not text.isascii():
        return None
    value = int(text)
    return value if 0 < value <= _NUMBER_MAX else None


def _numbers(text: str, total_text: str) -> tuple[Optional[int], Optional[int]]:
    """(number, total) of "3/12" or "3" with its total in its own field."""
    number, _slash, total = text.partition("/")
    return _number(number), _number(total) if total else _number(total_text)


def standard_columns(tags: dict) -> dict:
    """``extract_tags``' standard fields as the library's columns (``STANDARD_COLUMNS``): the numbers parsed (None:
    none), the texts as read ("" none)."""
    track_no, track_total = _numbers(tags.get("track", ""), tags.get("track_total", ""))
    disc_no, disc_total = _numbers(tags.get("disc", ""), tags.get("disc_total", ""))
    out = {"track_no": track_no, "track_total": track_total, "disc_no": disc_no, "disc_total": disc_total}
    for column in STANDARD_COLUMNS:
        out.setdefault(column, tags.get(column, ""))
    return out


def read_tag_sources(path: str, tags: dict) -> dict:
    """Where the file holds the values read (``extract_tags``' ``tags``): field -> tag_writer spellings ({}: a file
    whose tags are not written)."""
    read = {field: tags.get(field, "") for field in TEXT_FIELDS}
    try:
        return tag_sources(path, read) if tag_format(path) is not None else {}
    except TagWriteError:
        return {}


def read_file_tags(path: str) -> tuple[dict, dict]:
    """The file's tags as the library keeps them, as an analysis reads them: (title, artist, album, comment and the
    standard columns -> value; where the file holds the four texts, ``read_tag_sources``). OSError: the file is not
    there."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    tags = extract_tags(path)
    columns = {field: tags[field] for field in TEXT_FIELDS}
    columns.update(standard_columns(tags))
    return columns, read_tag_sources(path, tags)


# the picture formats a cover is read in (by its first bytes): named to Qt, so no other image reader sees it
_COVER_FORMATS = ((b"\xff\xd8\xff", "JPEG"), (b"\x89PNG\r\n\x1a\n", "PNG"), (b"GIF8", "GIF"), (b"BM", "BMP"))


def cover_data(path) -> Optional[tuple[bytes, str]]:
    """The file's cover picture as stored (its bytes and their format: JPEG, PNG, GIF, BMP or WebP), None when it has
    none: read as the tags are (``_file_fields``), this app's reader first, else FFmpeg's."""
    if not path:
        return None
    try:
        data = read_picture(path)
    except TagWriteError:
        data = read_cover(str(path))
    except OSError:
        return None
    if not data or len(data) > COVER_MAX_BYTES:
        return None
    fmt = next((name for magic, name in _COVER_FORMATS if data.startswith(magic)), None)
    if fmt is None and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        fmt = "WEBP"
    return (bytes(data), fmt) if fmt is not None else None


def getAlbumArt(path) -> Optional[QtGui.QImage]:
    """The file's cover picture (cover_data's, decoded), None when it has none."""
    cover = cover_data(path)
    if cover is None:
        return None
    img = QtGui.QImage.fromData(*cover)
    return None if img.isNull() else img
