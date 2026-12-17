"""The tie-up chooser's weights (core.tieups.chooser: assets/weights/default_tieup_chooser.json) fitted again
(training.tieup_reader's chooser step): each library song's candidate works as the app gathers them
(chooser.works on the sentences the app gives it, chooser.artist_checked; on the reader's out-of-fold scores: a song's
sentences scored by the reader trained without its fold), right where one of the work's spans is labelled right
(training.tieup_data); a logistic regression on the standardized
features, each weight held to the sign its reason gives (SIGNS: more pages naming it, nearer the song's line, ...).
The sure threshold: the lowest probability whose picks above it, out of fold (the chooser fitted without the song's
fold), are right as often as the rules' sure tags are (PRECISION: 318 of 332 on the library, 2026-12).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.tieups import chooser
from training.tieup_data import FOLDS

# the direction each feature's reason gives (+1 more is likelier, -1 less, 0 free): chooser.FEATURES' order
SIGNS = {"p_max": 1, "pages": 1, "art_pages": 1, "own_p": 1, "own_order": -1, "album": 1, "dist": -1,
         "standalone": 1}
PRECISION = 318 / 332
L2 = 1e-3


class SignedLR:
    """Logistic regression whose weights keep the signs the reasons give, on standardized features."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SignedLR":
        from scipy.optimize import minimize
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mean) / self.scale
        n = Z.shape[1]
        signs = [SIGNS.get(f, 0) for f in chooser.FEATURES]
        bounds = [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in signs] + [(None, None)]

        def loss(w):
            z = Z @ w[:n] + w[n]
            p = 1 / (1 + np.exp(-z))
            g = Z.T @ (p - y) / len(y) + 2 * L2 * w[:n]
            return np.mean(np.logaddexp(0, z) - y * z) + L2 * (w[:n] @ w[:n]), np.r_[g, np.mean(p - y)]
        w = minimize(loss, np.zeros(n + 1), jac=True, method="L-BFGS-B", bounds=bounds).x
        self.weights, self.bias = w[:n], float(w[n])
        return self

    def probability(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(((X - self.mean) / self.scale) @ self.weights + self.bias)))


def rows(folder: Path, api) -> dict[str, list[tuple[list[float], bool]]]:
    """Each song's candidate works: (features, right), on the out-of-fold scores."""
    examples = [json.loads(line) for line in open(folder / "examples.jsonl", encoding="utf-8")]
    scores = json.loads((folder / "oof_scores.json").read_text(encoding="utf-8"))
    songs = {s["uid"]: s for s in json.loads((folder / "songs.json").read_text(encoding="utf-8"))}
    by_song: dict[str, list[dict]] = defaultdict(list)
    for i, x in enumerate(examples):
        x["p"] = scores[str(i)]
        by_song[x["uid"]].append(x)
    out = {}
    for uid, xs in by_song.items():
        xs = [x for x in xs if chooser.artist_checked(x)]      # the sentences the app gives the chooser
        if uid in songs and xs:
            out[uid] = [(f, right) for f, _n, _p, _r, right in chooser.works(api, xs, xs[0]["song"], labels=True)]
    return out


def fit(folder: Path, api, output: Path) -> dict:
    """The chooser's weights written to ``output`` (the app's JSON), its out-of-fold picks reported."""
    found = rows(folder, api)
    fold_of = {s["uid"]: s["fold"] for s in json.loads((folder / "songs.json").read_text(encoding="utf-8"))}

    def model_on(uids):
        X = np.array([f for u in uids for f, _y in found[u]], dtype=float)
        y = np.array([r for u in uids for _f, r in found[u]], dtype=float)
        return SignedLR().fit(X, y)
    picks = []      # (probability, right) of each song's best work, out of fold
    for fold in range(FOLDS):
        m = model_on([u for u in found if fold_of[u] != fold])
        for u in (u for u in found if fold_of[u] == fold and found[u]):
            p = m.probability(np.array([f for f, _y in found[u]], dtype=float))
            best = int(np.argmax(p))
            picks.append((float(p[best]), found[u][best][1]))
    picks.sort(reverse=True)
    sure, right = 1.0, 0
    for k, (p, _r) in enumerate(picks, 1):
        right = sum(r for _p, r in picks[:k])
        if right / k >= PRECISION:
            sure = p
    final = model_on(list(found))
    w = {"features": list(chooser.FEATURES), "mean": final.mean.tolist(), "scale": final.scale.tolist(),
         "weights": final.weights.tolist(), "bias": final.bias, "sure": round(sure, 3)}
    output.write_text(json.dumps(w, indent=1), encoding="utf-8")
    above = [r for p, r in picks if p >= sure]
    report = {"songs": len(found), "picks": len(picks), "right": sum(r for _p, r in picks),
              "sure": len(above), "sure_right": sum(above), "threshold": w["sure"]}
    print(f"chooser: {report} -> {output}")
    return report
