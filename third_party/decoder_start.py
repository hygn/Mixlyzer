"""Where a lossy file's audio starts for FFmpeg (Mixlyzer's times), read from the file's own headers: what its start
holds that another decoder may play where FFmpeg drops it. The DJ programs' offsets are built on it
(third_party.serato's, third_party.rekordbox's time_offset).

- MP3: a first frame that is a Xing / Info frame (no audio: FFmpeg plays none of it) and, after it, a LAME tag of an
  encoder FFmpeg takes the delay from (LAME, Lavf, Lavc): FFmpeg then drops the encoder delay the tag gives and its
  decoder's own 529 samples; without one it drops nothing.
- MP4: the audio track's edit list (its first edit's media time): FFmpeg drops the samples before it (an AAC's
  priming); its sample entry's codec (mp4a, alac ...)."""
from __future__ import annotations

import struct
from dataclasses import dataclass

FFMPEG_MP3_DECODER_DELAY = 529
_MP3_TAGS = (b"LAME", b"Lavf", b"Lavc")
_MP3_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}
_MOOV_MAX = 64 << 20        # a moov box larger than this is not read (a track's is some KB to a few MB)


@dataclass(frozen=True)
class Mp3Start:
    sample_rate: int = 0            # the first frame's (0: no MPEG audio frame found)
    frame_samples: int = 1152       # a frame's samples (MPEG-1 1152, MPEG-2 / 2.5 576)
    info_frame: bool = False        # the first frame a Xing / Info frame
    dropped: int = 0                # samples FFmpeg drops at the start (a LAME tag's delay + 529; 0 without one)


@dataclass(frozen=True)
class Mp4Start:
    codec: bytes = b""              # the audio track's sample entry (b"mp4a", b"alac" ...; b"": none found)
    timescale: int = 0              # its media timescale (an audio track's: its sample rate)
    dropped: int = 0                # samples FFmpeg drops at the start (the edit list's media time; 0 without one)


def mp3_start(path) -> Mp3Start:
    """The MP3's start as FFmpeg reads it (Mp3Start(): no frame found, or the file not read)."""
    try:
        with open(path, "rb") as f:
            head = f.read(10)
            offset = 0
            while len(head) == 10 and head[:3] == b"ID3":
                size = ((head[6] & 0x7F) << 21) | ((head[7] & 0x7F) << 14) | ((head[8] & 0x7F) << 7) | (head[9] & 0x7F)
                offset += 10 + size + (10 if head[5] & 0x10 else 0)
                f.seek(offset)
                head = f.read(10)
            f.seek(offset)
            data = f.read(4096)
    except OSError:
        return Mp3Start()
    for i in range(len(data) - 3):
        if data[i] != 0xFF or data[i + 1] & 0xE0 != 0xE0:
            continue
        version, layer, rate = (data[i + 1] >> 3) & 3, (data[i + 1] >> 1) & 3, (data[i + 2] >> 2) & 3
        if version == 1 or layer != 1 or rate == 3:        # reserved version, not layer III, reserved rate
            continue
        mpeg1, mono = version == 3, (data[i + 3] >> 6) == 3
        sample_rate = _MP3_RATES[version][rate]
        frame_samples = 1152 if mpeg1 else 576
        at = i + 4 + ((17 if mono else 32) if mpeg1 else (9 if mono else 17))
        if data[at:at + 4] not in (b"Xing", b"Info") or at + 8 > len(data):
            return Mp3Start(sample_rate, frame_samples)
        flags = struct.unpack(">I", data[at + 4:at + 8])[0]
        at += 8 + 4 * bool(flags & 1) + 4 * bool(flags & 2) + 100 * bool(flags & 4) + 4 * bool(flags & 8)
        dropped = 0
        if data[at:at + 4] in _MP3_TAGS and at + 24 <= len(data):
            dropped = (int.from_bytes(data[at + 21:at + 24], "big") >> 12) + FFMPEG_MP3_DECODER_DELAY
        return Mp3Start(sample_rate, frame_samples, True, dropped)
    return Mp3Start()


def _boxes(data: bytes, start: int, end: int):
    """(kind, payload start, end) of each box in data[start:end]."""
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack(">I4s", data[i:i + 8])
        head = 8
        if size == 1:
            if i + 16 > end:
                return
            size, head = struct.unpack(">Q", data[i + 8:i + 16])[0], 16
        elif size == 0:
            size = end - i
        if size < head:
            return
        yield kind, i + head, min(i + size, end)
        i += size


def _moov(path) -> bytes:
    """The file's moov box (b"": none, larger than _MOOV_MAX, or the file not read)."""
    try:
        with open(path, "rb") as f:
            while True:
                head = f.read(8)
                if len(head) < 8:
                    return b""
                size, kind = struct.unpack(">I4s", head)
                skip = size - 8
                if size == 1:
                    big = f.read(8)
                    if len(big) < 8:
                        return b""
                    skip = struct.unpack(">Q", big)[0] - 16
                elif size == 0:
                    skip = -1
                if kind == b"moov":
                    if skip > _MOOV_MAX:
                        return b""
                    return f.read(skip) if skip >= 0 else f.read(_MOOV_MAX)
                if skip < 0:
                    return b""
                f.seek(skip, 1)
    except OSError:
        return b""


def mp4_start(path) -> Mp4Start:
    """The MP4's audio track's start as FFmpeg reads it (Mp4Start(): no audio track, or the file not read)."""
    moov = _moov(path)
    try:
        for kind, s, e in _boxes(moov, 0, len(moov)):
            if kind != b"trak":
                continue
            media_time, timescale, codec, audio = 0, 0, b"", False
            for k2, s2, e2 in _boxes(moov, s, e):
                if k2 == b"edts":
                    for k3, s3, _e3 in _boxes(moov, s2, e2):
                        if k3 == b"elst" and struct.unpack(">I", moov[s3 + 4:s3 + 8])[0]:
                            media_time = (struct.unpack(">q", moov[s3 + 16:s3 + 24])[0] if moov[s3] == 1
                                          else struct.unpack(">i", moov[s3 + 12:s3 + 16])[0])
                elif k2 == b"mdia":
                    for k3, s3, e3 in _boxes(moov, s2, e2):
                        if k3 == b"mdhd":
                            at = s3 + (20 if moov[s3] == 1 else 12)
                            timescale = struct.unpack(">I", moov[at:at + 4])[0]
                        elif k3 == b"hdlr":
                            audio = moov[s3 + 8:s3 + 12] == b"soun"
                        elif k3 == b"minf":
                            codec = _sample_entry(moov, s3, e3)
            if audio:
                return Mp4Start(codec, timescale, max(0, int(media_time)))
    except (struct.error, IndexError):
        pass
    return Mp4Start()


def _sample_entry(moov: bytes, start: int, end: int) -> bytes:
    """The first sample entry's kind in minf/stbl/stsd (b"": none)."""
    for kind, s, e in _boxes(moov, start, end):
        if kind == b"stbl":
            for k2, s2, _e2 in _boxes(moov, s, e):
                if k2 == b"stsd":
                    return moov[s2 + 12:s2 + 16]
    return b""
