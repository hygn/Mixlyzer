"""The tie-up reader (core.tieups.reader, core.tieups.chooser) trained again: its model as PyTorch defines it, its
training's steps, and the export of a checkpoint to the NPZ the app's NumPy inference reads, checked against
PyTorch's own scores. No step sends a request: the pages are the dumps' (training.tieup_wiki).

    uv run --group training python -m training.tieup_reader STEP [options]   (--help: each step's options)

  corpus    the pretraining's text, the dump's topic articles and MADB's records (training.tieup_data)
  pretrain  the encoder by masked characters on it (a checkpoint every 5,000 steps)
  examples  the library's tracks with tie-ups: their pages' sentences, the spans labelled (training.tieup_data)
  train     the reader fine-tuned from the pretraining's step 20,000: 5 folds by song (out-of-fold scores, each
            fold's model kept), then on every example (models/all.pt)
  chooser   the chooser's weights fitted on the out-of-fold scores, its sure threshold (training.tieup_chooser)
  export    a checkpoint to the app's NPZ

The shipped files (assets/weights/default_tieup_span.npz, default_tieup_chooser.json) came from the research runs these
steps reproduce, on the 2026-12 dumps (their pages then partly Wikipedia's answers cached earlier: the chooser's
weights refitted here on the dumps alone came within 0.1 of the shipped ones, its threshold 0.049 for 0.038). A run
writes the user's files (tieup_span.npz, tieup_chooser.json), never a shipped one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SPECIAL = ["<pad>", "<unk>", "<cls>", "<sep>", "<mask>", "<own>", "<search>", "<art>", "<noart>",
           "<k:quoted>", "<k:link>", "<k:page>", "<k:album>", "<d0>", "<d1>", "<d2>", "<d3>"]
D_MODEL, LAYERS, HEADS, FF, MAX_LEN, DROPOUT = 256, 4, 4, 1024, 320, 0.1


def encoder(n_vocab: int, max_len: int = MAX_LEN):
    """The model: token and position embeddings, pre-norm encoder layers, a final norm, the span head over a span's
    first and last positions, their mean and the first token's."""
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_vocab, D_MODEL, padding_idx=0)
            self.pos = nn.Embedding(max_len, D_MODEL)
            layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, FF, DROPOUT, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, LAYERS)
            self.norm = nn.LayerNorm(D_MODEL)
            self.head = nn.Sequential(nn.Linear(4 * D_MODEL, D_MODEL), nn.GELU(), nn.Dropout(DROPOUT),
                                      nn.Linear(D_MODEL, 1))

        def forward(self, ids, pad, span_b, span_s, span_e):
            pos = torch.arange(ids.shape[1], device=ids.device)
            h = self.norm(self.enc(self.emb(ids) + self.pos(pos)[None], src_key_padding_mask=pad))
            hs, he = h[span_b, span_s], h[span_b, span_e]
            c = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(1)], 1)
            hm = (c[span_b, span_e + 1] - c[span_b, span_s]) / (span_e - span_s + 1).unsqueeze(-1).float()
            return self.head(torch.cat([hs, he, hm, h[span_b, 0]], -1)).squeeze(-1)

    return Encoder()


def load(checkpoint: str | Path):
    """A checkpoint's model (eval mode) and the checkpoint."""
    import torch
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model = encoder(len(ck["vocab"]), ck["max_len"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def arrays(model, ck: dict) -> dict[str, np.ndarray]:
    """The model's weights as the app's NPZ names them (core.tieups.reader)."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    out = {"emb": sd["emb.weight"], "pos": sd["pos.weight"], "norm_w": sd["norm.weight"], "norm_b": sd["norm.bias"],
           "head1_w": sd["head.0.weight"], "head1_b": sd["head.0.bias"],
           "head2_w": sd["head.3.weight"], "head2_b": sd["head.3.bias"]}
    for i in range(LAYERS):
        p = f"enc.layers.{i}."
        for ours, theirs in (("in_w", "self_attn.in_proj_weight"), ("in_b", "self_attn.in_proj_bias"),
                             ("out_w", "self_attn.out_proj.weight"), ("out_b", "self_attn.out_proj.bias"),
                             ("ln1_w", "norm1.weight"), ("ln1_b", "norm1.bias"),
                             ("ln2_w", "norm2.weight"), ("ln2_b", "norm2.bias"),
                             ("ff1_w", "linear1.weight"), ("ff1_b", "linear1.bias"),
                             ("ff2_w", "linear2.weight"), ("ff2_b", "linear2.bias")):
            out[f"l{i}.{ours}"] = sd[p + theirs]
    out["vocab"] = np.array(ck["vocab"], dtype=str)
    out["heads"] = np.array(HEADS)
    out["layers"] = np.array(LAYERS)
    out["mask"] = np.array(bool(ck.get("mask")))
    return out


def torch_scores(model, ids: list[int], spans: list[tuple[int, int]]) -> list[float]:
    import torch
    t = torch.tensor([ids])
    n = len(spans)
    with torch.no_grad():
        p = torch.sigmoid(model(t, t == 0, torch.zeros(n, dtype=torch.long), torch.tensor([s for s, _ in spans]),
                                torch.tensor([e for _, e in spans])))
    return p.tolist()


CHECK_TOLERANCE = 1e-4      # the largest difference of a span's probability the export may make


def check(model, path: str | Path, samples: list[tuple[list[int], list[tuple[int, int]]]]) -> float:
    """The largest difference between PyTorch's scores and the app's NumPy inference reading the export, on
    ``samples`` (token ids and spans); over CHECK_TOLERANCE refused."""
    from core.tieups.reader import Reader
    app = Reader(str(path))
    worst = 0.0
    for ids, spans in samples:
        a = torch_scores(model, ids, spans)
        b = app.score(ids, spans)
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
    if worst > CHECK_TOLERANCE:
        raise ValueError(f"the export's scores differ from PyTorch's by {worst:.2e}")
    return worst


def random_samples(n_vocab: int, count: int = 20, seed: int = 0) -> list:
    """Made-up inputs of the lengths the app reads (the context, the song, the heading, a sentence; a few spans)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        n = int(rng.integers(20, MAX_LEN))
        ids = [2] + rng.integers(5, n_vocab, n - 1).tolist()
        spans = []
        for _s in range(int(rng.integers(1, 5))):
            a = int(rng.integers(1, n - 1))
            spans.append((a, int(rng.integers(a, min(n, a + 20)))))
        out.append((ids, spans))
    return out


def export(checkpoint: str | Path, output: str | Path) -> float:
    model, ck = load(checkpoint)
    np.savez(str(output), **arrays(model, ck))
    return check(model, output, random_samples(len(ck["vocab"])))


# ---- the pretraining: masked characters on the corpus (training.tieup_data.corpus)

PRETRAIN_SEQ, PRETRAIN_BATCH, PRETRAIN_SAVE, VOCAB_MIN = 256, 128, 5000, 30


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def corpus_ids(folder: Path) -> tuple[list[str], np.ndarray]:
    """The corpus as character ids (uint16, a paragraph's end <sep>) and the vocabulary: the corpus's characters seen
    VOCAB_MIN times at least, after SPECIAL; made once, kept beside the corpus (vocab.json, corpus_ids.u16)."""
    from collections import Counter
    import json
    vocab_file, ids_file = folder / "vocab.json", folder / "corpus_ids.u16"
    if not ids_file.exists():
        counts: Counter = Counter()
        with open(folder / "corpus.txt", encoding="utf-8") as f:
            while chunk := f.read(1 << 24):
                counts.update(chunk)
        counts.pop("\n", None)
        vocab = SPECIAL + sorted(ch for ch, c in counts.items() if c >= VOCAB_MIN and ch not in SPECIAL)
        lut = np.full(0x110000, SPECIAL.index("<unk>"), dtype=np.uint16)      # code point -> id
        for i, ch in enumerate(vocab[len(SPECIAL):], len(SPECIAL)):
            lut[ord(ch)] = i
        lut[ord("\n")] = SPECIAL.index("<sep>")
        tmp = ids_file.with_suffix(".tmp")
        with open(folder / "corpus.txt", encoding="utf-8") as f, open(tmp, "wb") as out:
            while chunk := f.read(1 << 24):
                out.write(lut[np.frombuffer(chunk.encode("utf-32-le"), dtype=np.uint32)].tobytes())
        vocab_file.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ids_file)
    vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
    return vocab, np.memmap(ids_file, dtype=np.uint16, mode="r")


def pretrain(folder: Path, steps: int = 60000) -> None:
    """The encoder pretrained by masked characters: spans of 1-5 characters (a name learnt whole), about 15 % of
    them; 80 % <mask>, 10 % another character, 10 % kept. A checkpoint every PRETRAIN_SAVE steps in
    ``folder``/pretrain (the shipped reader starts from step 20,000 of a 60,000 steps' schedule)."""
    import time
    import torch
    from torch import nn
    import torch.nn.functional as F
    vocab, data = corpus_ids(folder)
    out = folder / "pretrain"
    out.mkdir(exist_ok=True)
    dev = _device()
    mask_id, cls_id, n_special = vocab.index("<mask>"), vocab.index("<cls>"), len(SPECIAL)
    print(f"vocab {len(vocab)}, corpus {len(data) / 1e6:.0f} M characters, steps {steps}, {dev}", flush=True)
    torch.manual_seed(0)
    enc = encoder(len(vocab))
    for m in enc.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    class MLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = enc
            self.transform = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.GELU(), nn.LayerNorm(D_MODEL))
            self.bias = nn.Parameter(torch.zeros(len(vocab)))

        def forward(self, ids, pad, where):
            e = self.encoder
            pos = torch.arange(ids.shape[1], device=ids.device)
            h = e.norm(e.enc(e.emb(ids) + e.pos(pos)[None], src_key_padding_mask=pad))
            return self.transform(h[where]) @ e.emb.weight.T + self.bias      # tied to the embedding

    rng = np.random.default_rng(0)

    def batch():
        starts = rng.integers(0, len(data) - PRETRAIN_SEQ, PRETRAIN_BATCH)
        x = np.stack([data[a:a + PRETRAIN_SEQ - 1] for a in starts]).astype(np.int64)
        x = np.concatenate([np.full((PRETRAIN_BATCH, 1), cls_id), x], 1)
        n_spans = int(0.15 * PRETRAIN_SEQ / 3)
        at = rng.integers(1, PRETRAIN_SEQ - 5, (PRETRAIN_BATCH, n_spans))
        lengths = rng.integers(1, 6, (PRETRAIN_BATCH, n_spans))
        pos = np.arange(PRETRAIN_SEQ)[None, None, :]
        masked = ((pos >= at[..., None]) & (pos < (at + lengths)[..., None])).any(1)
        y = np.where(masked, x, -100)
        r = rng.random(x.shape)
        x = np.where(masked & (r < 0.8), mask_id, x)
        x = np.where(masked & (r >= 0.8) & (r < 0.9), rng.integers(n_special, len(vocab), x.shape), x)
        return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)

    model = MLM().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    t0, run = time.monotonic(), 0.0
    for step in range(1, steps + 1):
        x, y = batch()
        where = y != -100
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            logits = model(x, x == 0, where)
        loss = F.cross_entropy(logits.float(), y[where])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0:
            el = time.monotonic() - t0
            print(f"step {step} loss {run:.3f} ({el:.0f} s, eta {el / step * (steps - step) / 60:.0f} min)", flush=True)
        if step % PRETRAIN_SAVE == 0 or step == steps:
            body = {k: v for k, v in enc.state_dict().items() if not k.startswith("head.")}
            torch.save({"encoder": body, "vocab": vocab, "step": step}, out / f"step{step:06d}.pt")


# ---- the reader's training on the examples (training.tieup_data.examples)

EPOCHS, BATCH, BODY_LR, HEAD_LR, SCRATCH_LR = 5, 64, 1e-4, 3e-4, 3e-4
MASK = True      # the spans' names hidden (their length kept): whether a sentence states this song's tie-up does
                 # not depend on which work it is, and a name seen in training is no evidence


def read_examples(path: Path) -> list[dict]:
    import json
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def finetune(examples: list[dict], start: Path | None, train_on: list[int], epochs: int = EPOCHS,
             seed: int = 0):
    """The reader trained on the examples ``train_on`` (indexes), from a pretrained checkpoint (``start``: its
    encoder, a new head) or from nothing (the examples' characters seen twice its vocabulary): (model, vocab,
    max_len). Each span a binary target (right or not), positives weighted by sqrt(negatives / positives)."""
    import math
    import random
    import time
    from collections import Counter
    import torch
    from torch import nn
    import torch.nn.functional as F
    from core.tieups import chooser
    from core.tieups.reader import encode_ids
    torch.manual_seed(seed)
    random.seed(seed)
    dev = _device()
    init = torch.load(str(start), map_location="cpu", weights_only=True) if start else None
    if init:
        vocab = init["vocab"]
    else:
        counts = Counter(ch for x in examples for ch in x["song"][:30] + x["heading"][:30] + x["text"])
        vocab = SPECIAL + sorted(ch for ch, c in counts.items() if c >= 2)
    idx = {t: i for i, t in enumerate(vocab)}
    enc = [encode_ids(idx, MASK, chooser.context(x), x["song"], x["heading"], x["text"],
                      [(sp["s0"], sp["s1"]) for sp in x["spans"]]) for x in examples]
    max_len = MAX_LEN if init else max(len(e[0]) for e in enc) + 1
    model = encoder(len(vocab), max_len)
    if init:
        missing, unexpected = model.load_state_dict(dict(init["encoder"]), strict=False)
        if unexpected or not all(k.startswith("head.") for k in missing):
            raise ValueError(f"{start} is not this encoder's pretraining ({missing}, {unexpected})")
    model = model.to(dev)
    lr = BODY_LR if init else SCRATCH_LR

    def batches(items, size, shuffle):
        items = sorted(items, key=lambda j: len(enc[j][0]))     # similar lengths together: less padding
        chunks = [items[i:i + size] for i in range(0, len(items), size)]
        if shuffle:
            random.shuffle(chunks)
        for chunk in chunks:
            n = max(len(enc[j][0]) for j in chunk)
            ids = torch.zeros(len(chunk), n, dtype=torch.long)
            sb, ss, se, y = [], [], [], []
            for b, j in enumerate(chunk):
                toks, spans = enc[j]
                ids[b, :len(toks)] = torch.tensor(toks)
                for (s0, s1), sp in zip(spans, examples[j]["spans"]):
                    sb.append(b), ss.append(s0), se.append(s1), y.append(float(sp["label"]))
            yield (chunk, ids.to(dev), (ids == 0).to(dev), torch.tensor(sb, device=dev),
                   torch.tensor(ss, device=dev), torch.tensor(se, device=dev), torch.tensor(y, device=dev))

    n_pos = sum(sp["label"] for i in train_on for sp in examples[i]["spans"])
    n_all = sum(len(examples[i]["spans"]) for i in train_on)
    pw = torch.tensor(math.sqrt((n_all - n_pos) / max(n_pos, 1)), device=dev)
    head = [p for n, p in model.named_parameters() if n.startswith("head.")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": HEAD_LR}], weight_decay=0.01)
    steps = epochs * math.ceil(len(train_on) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, HEAD_LR], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    t0 = time.monotonic()
    for ep in range(epochs):
        model.train()
        total = 0.0
        for _c, ids, pad, sb, ss, se, y in batches(train_on, BATCH, True):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                logit = model(ids, pad, sb, ss, se)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"  epoch {ep + 1}/{epochs}: loss {total:.1f} ({time.monotonic() - t0:.0f} s)", flush=True)
    model.eval()

    def scores(items: list[int]) -> dict[int, list[float]]:
        out: dict[int, list[float]] = {}
        with torch.no_grad():
            for chunk, ids, pad, sb, ss, se, _y in batches(items, 128, False):
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    p = torch.sigmoid(model(ids, pad, sb, ss, se).float()).tolist()
                k = 0
                for j in chunk:
                    n = len(examples[j]["spans"])
                    out[j] = p[k:k + n]
                    k += n
        return out
    model.scores = scores
    return model.cpu() if dev == "cpu" else model, vocab, max_len


def save(model, vocab: list[str], max_len: int, path: Path, **info) -> None:
    import torch
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": vocab, "max_len": max_len,
                "mask": MASK, **info}, str(path))


def folds(examples: list[dict], start: Path | None, folder: Path, epochs: int = EPOCHS) -> dict[int, list[float]]:
    """The examples' out-of-fold scores (each fold's by the model trained on the others; the chooser is fitted on
    them: training.tieup_chooser), each fold's model kept."""
    import json
    from training.tieup_data import FOLDS
    out: dict[int, list[float]] = {}
    (folder / "models").mkdir(exist_ok=True)
    for fold in range(FOLDS):
        print(f"fold {fold + 1} / {FOLDS}", flush=True)
        train_on = [i for i, x in enumerate(examples) if x["fold"] != fold]
        model, vocab, max_len = finetune(examples, start, train_on, epochs)
        out.update(model.scores([i for i, x in enumerate(examples) if x["fold"] == fold]))
        save(model, vocab, max_len, folder / "models" / f"fold{fold}.pt", fold=fold, start=str(start or ""))
    (folder / "oof_scores.json").write_text(json.dumps({str(k): v for k, v in out.items()}), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    """The steps, each run alone (``python -m training.tieup_reader STEP``); --dir their folder (big: put it on a
    disk with room, the corpus and its ids some GB)."""
    import argparse
    from system.model_files import is_shipped
    from system.resource_paths import project_root
    from core.tieups.reader import MODEL
    from training import tieup_data
    ap = argparse.ArgumentParser(prog="python -m training.tieup_reader", description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("corpus", "pretrain", "examples", "train", "chooser", "export"))
    ap.add_argument("--dir", type=Path, default=project_root() / "featurecache" / "tieup",
                    help="the steps' folder (default featurecache/tieup)")
    ap.add_argument("--dump", type=Path, help="corpus: jawiki-…-pages-articles.xml.bz2")
    ap.add_argument("--madb", type=Path, help="corpus: the Media Arts Database's madb_*.json folder (optional)")
    ap.add_argument("--steps", type=int, default=60000, help="pretrain: the schedule's steps")
    ap.add_argument("--store", type=Path, help="examples, chooser: the dump's page store (training/theme_songs.py store)")
    ap.add_argument("--index", type=Path, help="examples, chooser: the search index (training.tieup_wiki index)")
    ap.add_argument("--library", help="examples: the library's folder (default config.json's)")
    ap.add_argument("--start", type=Path, help="train: the pretraining's checkpoint (default pretrain/step020000.pt; "
                                               "'none': from nothing)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--checkpoint", type=Path, help="export: the checkpoint (default models/all.pt)")
    ap.add_argument("--output", type=Path, help="chooser, export: the file written (default the user's model)")
    args = ap.parse_args(argv)
    folder = args.dir
    folder.mkdir(parents=True, exist_ok=True)

    def output(default: str) -> Path:
        out = args.output or project_root() / default
        if is_shipped(out):
            raise SystemExit(f"{out} is a shipped model: the training never writes one (copy the output over it "
                             "when it is to be shipped)")
        if out.is_file():
            from training.__main__ import backup
            print(f"the existing {out.name} copied to {backup(out)}")
        return out

    def wiki():
        from training.tieup_wiki import LocalWikimedia
        if not (args.store and args.index):
            raise SystemExit("--store and --index name the dumps the pages are read from (no request is sent)")
        return LocalWikimedia(args.store, args.index).api()

    if args.step == "corpus":
        if not args.dump:
            raise SystemExit("--dump names the pages-articles dump")
        tieup_data.corpus(args.dump, folder / "corpus.txt", args.madb)
    elif args.step == "pretrain":
        pretrain(folder, args.steps)
    elif args.step == "examples":
        import json
        libpath = args.library
        if not libpath:
            from training.__main__ import project_path, read_settings
            libpath = project_path(read_settings().libconfig.libpath).as_posix()
        songs = tieup_data.library_songs(libpath)
        (folder / "songs.json").write_text(json.dumps(songs, ensure_ascii=False), encoding="utf-8")
        tieup_data.examples(songs, wiki(), folder / "examples.jsonl")
    elif args.step == "train":
        start = None if str(args.start) == "none" else (args.start or folder / "pretrain" / "step020000.pt")
        examples = read_examples(folder / "examples.jsonl")
        folds(examples, start, folder, args.epochs)
        print("all the examples", flush=True)
        model, vocab, max_len = finetune(examples, start, list(range(len(examples))), args.epochs)
        save(model, vocab, max_len, folder / "models" / "all.pt", start=str(start or ""))
        print(f"saved {folder / 'models' / 'all.pt'}: export it (the export step), fit the chooser on the "
              "out-of-fold scores (the chooser step)")
    elif args.step == "chooser":
        from training import tieup_chooser
        tieup_chooser.fit(folder, wiki(), output("assets/weights/tieup_chooser.json"))
    elif args.step == "export":
        out = output(MODEL)
        worst = export(args.checkpoint or folder / "models" / "all.pt", out)
        print(f"exported to {out}; largest difference from PyTorch {worst:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
