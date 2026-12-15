"""A track's audio as the analyses read it: decoded by FFmpeg, at the rate asked for. FFmpeg alone opens the file:
one it does not decode is refused (DECODE_FAILED), never handed to another library's reader."""
from pathlib import Path

import numpy as np

from analyzer.audio.decoder import decode_to_memmap
from analyzer.audio.resample import resample_audio
from analyzer.errors import DECODE_FAILED, AnalysisError


def fast_load(path: str, target_sr, stereo: bool = False) -> np.ndarray:
    """Decode audio to float32. Mono ``(N,)`` by default, stereo ``(N, 2)`` when
    ``stereo=True`` (channel-duplicated if the source is mono)."""
    path = Path(path)
    sr_req = int(target_sr) if target_sr else 44100
    ch = 2 if stereo else 1
    try:
        pcm = decode_to_memmap(path.as_posix(), sr_req, ch=ch)
    except Exception as exc:
        raise AnalysisError(DECODE_FAILED, path=str(path)) from exc
    arr = np.array(pcm, dtype=np.float32, copy=False)
    y = arr.reshape(-1, 2) if stereo else arr.reshape(-1)
    sr = sr_req
    if target_sr and sr != target_sr:
        y = resample_audio(
            y,
            sr,
            target_sr,
            axis=0 if stereo else -1,
            quality="HQ",
        )
    return np.ascontiguousarray(y, dtype=np.float32)
