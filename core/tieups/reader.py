"""The tie-up reader: a small character-level transformer reading a sentence of a Wikipedia page and scoring each
name in it (a span) for whether the sentence states that the song is used in that work. NumPy inference of the model
training/tieup_reader.py trains (pretrained on Japanese Wikipedia's music, anime and game articles and the Media Arts
Database's records, fine-tuned on the library's tie-ups) and exports to assets/weights/default_tieup_span.npz
(CC BY-SA 4.0: assets/tieups/NOTICE.txt).

The input, one sentence: the context tokens (the song's own page or a search's, an artist named on the page or not,
the span's form, its distance in lines from the song's line), the song's name, the heading the sentence is under, the
sentence; the spans' characters replaced by <mask> (the model reads the sentence's form, never which work a name is).
The model: token and position embeddings, pre-norm encoder layers (multi-head self-attention, a GELU feed-forward),
a final norm; a span's score from its first and last positions, their mean and the first token's, through a
two-layer head, a sigmoid. float32 throughout, as trained."""
from __future__ import annotations

import math
import threading
from typing import Optional

import numpy as np

from system.model_files import resolve_model

MODEL = "assets/weights/tieup_span.npz"
SONG_MAX, HEAD_MAX, TEXT_MAX = 30, 30, 220
_lock = threading.Lock()
_reader: Optional["Reader"] = None


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _erf(x: np.ndarray) -> np.ndarray:
    """erf by Abramowitz and Stegun 7.1.26 (error under 1.5e-7, float32's own precision), in float64."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-a * a)
    return s * y


def _gelu(x: np.ndarray) -> np.ndarray:
    """The exact GELU (PyTorch's default): x * Phi(x)."""
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + _erf(x64 / math.sqrt(2.0)))).astype(np.float32)


def encode_ids(idx: dict[str, int], mask: bool, ctx: list[str], song: str, heading: str, text: str,
               spans: list[tuple[int, int]]) -> tuple[list[int], list[tuple[int, int]]]:
    """Reader.encode with a vocabulary's ``idx`` (token -> id) and its ``mask`` (the spans' characters hidden, their
    length kept): the training encodes as the app reads (training.tieup_reader)."""
    unk = idx["<unk>"]
    ids = [idx[t] for t in ctx]
    ids += [idx.get(c, unk) for c in song[:SONG_MAX]] + [idx["<sep>"]]
    ids += [idx.get(c, unk) for c in heading[:HEAD_MAX]] + [idx["<sep>"]]
    base = len(ids)
    ids += [idx.get(c, unk) for c in text[:TEXT_MAX]]
    at = [(base + s0, base + min(s1, TEXT_MAX) - 1) for s0, s1 in spans]
    if mask:
        for a, b in at:
            ids[a:b + 1] = [idx["<mask>"]] * (b + 1 - a)
    return ids, at


class Reader:
    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as z:
            self.w = {k: z[k] for k in z.files}
        self.vocab = [str(t) for t in self.w.pop("vocab")]
        self.idx = {t: i for i, t in enumerate(self.vocab)}
        self.heads = int(self.w.pop("heads"))
        self.layers = int(self.w.pop("layers"))
        self.mask = bool(self.w.pop("mask"))
        self.max_len = self.w["pos"].shape[0]
        d = self.w["emb"].shape[1]
        if d % self.heads or self.w["emb"].shape[0] != len(self.vocab):
            raise ValueError("tie-up reader: the model's shapes do not agree")
        for k, v in self.w.items():
            if v.dtype != np.float32 or not np.all(np.isfinite(v)):
                raise ValueError(f"tie-up reader: {k} is not finite float32")

    def encode(self, ctx: list[str], song: str, heading: str, text: str,
               spans: list[tuple[int, int]]) -> tuple[list[int], list[tuple[int, int]]]:
        """The tokens and the spans' positions (first, last) of one sentence; ``spans`` as character offsets in
        ``text`` (start, end exclusive)."""
        return encode_ids(self.idx, self.mask, ctx, song, heading, text, spans)

    def score(self, ids: list[int], spans: list[tuple[int, int]]) -> list[float]:
        """Each span's probability."""
        if not spans:
            return []
        w = self.w
        n = len(ids)
        if n > self.max_len:
            raise ValueError("tie-up reader: a sentence longer than the model reads")
        x = w["emb"][np.asarray(ids)] + w["pos"][:n]
        d = x.shape[1]
        hd = d // self.heads
        for i in range(self.layers):
            p = f"l{i}."
            h = _layer_norm(x, w[p + "ln1_w"], w[p + "ln1_b"])
            qkv = h @ w[p + "in_w"].T + w[p + "in_b"]
            q, k, v = (qkv[:, j * d:(j + 1) * d].reshape(n, self.heads, hd).transpose(1, 0, 2) for j in range(3))
            att = (q @ k.transpose(0, 2, 1)) / np.float32(math.sqrt(hd))
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            o = (att @ v).transpose(1, 0, 2).reshape(n, d)
            x = x + (o @ w[p + "out_w"].T + w[p + "out_b"])
            h = _layer_norm(x, w[p + "ln2_w"], w[p + "ln2_b"])
            h = _gelu(h @ w[p + "ff1_w"].T + w[p + "ff1_b"]) @ w[p + "ff2_w"].T + w[p + "ff2_b"]
            x = x + h
        x = _layer_norm(x, w["norm_w"], w["norm_b"])
        c = np.concatenate([np.zeros((1, d), np.float32), np.cumsum(x, 0, dtype=np.float32)])
        feats = np.stack([np.concatenate([x[s], x[e], (c[e + 1] - c[s]) / np.float32(e - s + 1), x[0]])
                          for s, e in spans])
        h = _gelu(feats @ w["head1_w"].T + w["head1_b"])
        z = (h @ w["head2_w"].T + w["head2_b"])[:, 0]
        return [float(v) for v in 1.0 / (1.0 + np.exp(-z.astype(np.float64)))]


def reader() -> Reader:
    """The model, loaded once (the user's retrained file where there is one, else the shipped one)."""
    global _reader
    with _lock:
        if _reader is None:
            _reader = Reader(str(resolve_model(MODEL)))
        return _reader
