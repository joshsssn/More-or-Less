"""Score an embedding table on the formula benchmark under the game's ranking rules.

    python bench_rules.py qwen   (cache/emb_fr.npy, centred + PCA 256)
    python bench_rules.py w2v    (cache/w2v/emb_fr.npy, as is and centred)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from common import fold, morph_related  # noqa: E402
from formulas import BENCH  # noqa: E402

CACHE = Path(__file__).resolve().parent.parent / "cache"


def parse(f, index):
    ops, sign = [], 1
    for tok in f.replace(" - ", " @- ").replace(" + ", " @+ ").split(" @"):
        tok = tok.strip()
        if tok[:1] in "+-" and tok[1:2] == " ":
            sign, tok = (1 if tok[0] == "+" else -1), tok[2:]
        ops.append((sign, index[fold(tok)]))
        sign = 1
    return ops


def rank_of(W, folded, is_ent, ops, t, theta, scoped=True, show=0, names=None):
    r = sum(s * W[i] for s, i in ops)
    sc = W @ (r / np.linalg.norm(r))
    if scoped:
        sc[is_ent != is_ent[t]] = -9
    for _, i in ops:
        near = (W @ W[i]) > theta
        near[t] = False
        sc[near] = -9
    cand = np.argsort(-sc)[:800]
    keep = [j for j in cand if j == t or not any(morph_related(folded[j], folded[i]) for _, i in ops)]
    rank = keep.index(t) + 1 if t in keep else int((sc > sc[t]).sum()) + 1
    return (rank, [names[j] for j in keep[:show]]) if show else rank


def bench(W, vocab, valid, label, thetas=(9.0, 0.6, 0.5, 0.4), detail=None):
    names = [w["w"] for w in vocab]
    folded = [fold(n) for n in names]
    index = {f: i for i, f in enumerate(folded) if valid[i]}
    is_ent = np.array([w["kind"] == "ent" for w in vocab])
    W = W.copy()
    W[~valid] = 0
    items, skipped = [], []
    for f, tgt in BENCH:
        try:
            items.append((f, parse(f, index), index[fold(tgt)]))
        except KeyError as e:
            skipped.append(f"{tgt} ({e})")
    print(f"\n== {label} · {len(items)}/{len(BENCH)} formulas usable" + (f" · skipped: {', '.join(skipped)}" if skipped else ""))
    for scoped in (False, True):
        for th in thetas:
            v = np.array([rank_of(W, folded, is_ent, ops, t, th, scoped) for _, ops, t in items])
            ent = np.array([is_ent[t] for _, _, t in items])
            print(f"  {'own category' if scoped else 'whole dict. '} · synonyms {'kept    ' if th > 1 else f'> {th:.2f}  '}| "
                  f"#1 {np.mean(v == 1) * 100:3.0f}% · top 3 {np.mean(v <= 3) * 100:3.0f}% · top 5 {np.mean(v <= 5) * 100:3.0f}% · "
                  f"top 10 {np.mean(v <= 10) * 100:3.0f}% · median #{int(np.median(v))} "
                  f"| names #1 {np.mean(v[ent] == 1) * 100:3.0f}% · words #1 {np.mean(v[~ent] == 1) * 100:3.0f}%")
    if detail is not None:
        for f, ops, t in items:
            rank, top = rank_of(W, folded, is_ent, ops, t, detail, True, show=5, names=names)
            print(f"     #{rank:<5d} {f:50s} = {names[t]:16s} | {', '.join(top)}")
    rng = np.random.default_rng(0)
    def mc(a, b):
        return float(np.mean(np.sum(a[rng.integers(0, len(a), 20000)] * b[rng.integers(0, len(b), 20000)], axis=1)))
    E, L = W[is_ent & valid], W[~is_ent & valid]
    print(f"  mean cosine name-name {mc(E, E):.3f} · word-word {mc(L, L):.3f} · name-word {mc(E, L):.3f}")


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1)


if __name__ == "__main__":
    which = sys.argv[1]
    vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
    if which == "qwen":
        raw = np.load(CACHE / "emb_fr.npy").astype(np.float32)
        valid = np.ones(len(vocab), dtype=bool)
        x = raw - raw.mean(0)
        bench(unit(PCA(256, random_state=0).fit_transform(x)), vocab, valid, "Qwen3-Embedding-4B · centred + PCA 256", detail=0.5)
    else:
        raw = np.load(CACHE / "w2v" / "emb_fr.npy")
        valid = np.linalg.norm(raw, axis=1) > 0
        print(f"{valid.sum()}/{len(vocab)} entries have a Wikipedia2Vec vector")
        bench(unit(raw), vocab, valid, "Wikipedia2Vec · raw", thetas=(9.0, 0.7, 0.6, 0.5))
        c = raw - raw[valid].mean(0)
        bench(unit(c), vocab, valid, "Wikipedia2Vec · centred", thetas=(9.0, 0.7, 0.6, 0.5, 0.4), detail=0.5)
