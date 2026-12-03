"""Look inside Qwen and operate on it.

1. Which layer to read: every saved layer is turned into a 256-d table and scored on the benchmark.
2. Concept erasure (LEACE, Belrose et al. 2023) on the chosen layer: remove, in closed form, the
   linear subspace from which a concept can be predicted, and nothing else.
     - spelling: first letter, word length, bag of letters
     - "this is a name": the name / common-word distinction
   For each operation we report what a linear probe can still read, and the benchmark.

    python spike/qwen_surgery.py layers      # step 1
    python spike/qwen_surgery.py erase L28   # step 2 on a given layer (or "final")

Only formulas.py is used here (the set rules were tuned on). formulas_new.py stays untouched for
the final verdict.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from bench_rules import parse, rank_of, unit  # noqa: E402
from common import fold  # noqa: E402
from formulas import BENCH  # noqa: E402

CACHE = Path(__file__).resolve().parent.parent / "cache"
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
names = [w["w"] for w in vocab]
folded = [fold(n) for n in names]
index = {f: i for i, f in enumerate(folded)}
is_ent = np.array([w["kind"] == "ent" for w in vocab])
items = []
for f, tgt in BENCH:
    try:
        items.append((parse(f, index), index[fold(tgt)]))
    except KeyError:
        pass
ent_item = np.array([is_ent[t] for _, t in items])
common = [i for i in range(len(vocab)) if not is_ent[i]][300:3300]


def table(raw, dim=256):
    x = raw.astype(np.float32)
    x = x - x.mean(0)
    return unit(PCA(dim, random_state=0).fit_transform(x))


def spelling_leak(W):
    """Share of the 10 nearest neighbours that start with the same 3 letters without being family."""
    nb = np.argsort(-(W[common] @ W.T), axis=1)[:, 1:11]
    leak = sum(folded[i][:3] == folded[j][:3] and folded[i][:5] != folded[j][:5] for i, row in zip(common, nb) for j in row)
    return 100 * leak / (len(common) * 10)


def mean_cos(A, B, seed=0):
    r = np.random.default_rng(seed)
    return float(np.mean(np.sum(A[r.integers(0, len(A), 20000)] * B[r.integers(0, len(B), 20000)], axis=1)))


def evaluate(W, label):
    out = {}
    for tag, theta, scoped in (("rules", 0.5, True), ("nomask", 9.0, True), ("whole", 9.0, False)):
        v = np.array([rank_of(W, folded, is_ent, ops, t, theta, scoped) for ops, t in items])
        out[tag] = v
    r = out["rules"]
    print(f"  {label:34s} | game rules: #1 {np.mean(r == 1) * 100:3.0f}% top5 {np.mean(r <= 5) * 100:3.0f}% "
          f"logrank {np.mean(np.log(r)):.2f} | no synonym mask: #1 {np.mean(out['nomask'] == 1) * 100:3.0f}% "
          f"top5 {np.mean(out['nomask'] <= 5) * 100:3.0f}% | whole dict.: #1 {np.mean(out['whole'] == 1) * 100:3.0f}% "
          f"(names {np.mean(out['whole'][ent_item] == 1) * 100:3.0f}%) top5 {np.mean(out['whole'] <= 5) * 100:3.0f}% "
          f"| spelling leak {spelling_leak(W):4.1f}% | cos name-name {mean_cos(W[is_ent], W[is_ent]):.2f}", flush=True)
    return out


def leace(X, Z):
    """Least-squares concept erasure: the smallest change to X after which no linear model can
    predict Z from it. X: n x d, Z: n x k."""
    mu = X.mean(0)
    Xc, Zc = X - mu, Z - Z.mean(0)
    n = len(X)
    sxx = Xc.T @ Xc / n
    vals, vecs = np.linalg.eigh(sxx)
    vals = np.clip(vals, 1e-8, None)
    W = vecs @ np.diag(vals ** -0.5) @ vecs.T      # whitening
    Wi = vecs @ np.diag(vals ** 0.5) @ vecs.T      # its inverse
    A = W @ (Xc.T @ Zc / n)                        # d x k, concept directions in whitened space
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    u = u[:, s > 1e-6 * s.max()]
    P = Wi @ (u @ u.T) @ W
    return (Xc - Xc @ P.T) + mu, u.shape[1]


def probe(W, labels, name):
    """How well a linear probe reads a categorical label, on held-out entries."""
    r = np.random.default_rng(0)
    perm = r.permutation(len(W))
    cut = int(0.8 * len(W))
    clf = LogisticRegression(max_iter=300, C=10.0).fit(W[perm[:cut]], labels[perm[:cut]])
    acc = clf.score(W[perm[cut:]], labels[perm[cut:]])
    base = np.bincount(labels[perm[:cut]]).max() / cut
    return f"{name} {100 * acc:.0f}% (chance {100 * base:.0f}%)"


def concepts():
    letters = "abcdefghijklmnopqrstuvwxyz"
    first = np.array([letters.find(f[:1]) if f[:1] in letters else 26 for f in folded])
    onehot = np.eye(27, dtype=np.float32)[first]
    length = np.array([[min(len(f), 20)] for f in folded], dtype=np.float32)
    bag = np.array([[f.count(c) for c in letters] for f in folded], dtype=np.float32)
    second = np.array([letters.find(f[1:2]) if f[1:2] in letters else 26 for f in folded])
    return first, onehot, length, bag, np.eye(27, dtype=np.float32)[second]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    mode = sys.argv[1]
    print(f"{len(items)} formulas · {is_ent.sum()} names, {(~is_ent).sum()} common words")
    if mode == "layers":
        print("\n== 1. Which layer to read ==")
        files = sorted((CACHE / "layers").glob("L*.npy"), key=lambda p: int(p.stem[1:])) + [CACHE / "layers" / "final.npy"]
        for p in files:
            evaluate(table(np.load(p)), p.stem)
    else:
        layer = sys.argv[2] if len(sys.argv) > 2 else "final"
        W0 = table(np.load(CACHE / "layers" / f"{layer}.npy"))
        first, onehot, length, bag, second = concepts()
        ent_lab = is_ent.astype(int)
        print(f"\n== 2. Concept erasure on layer {layer} (256-d table) ==")
        print("  before:", probe(W0, first, "first letter"), "·", probe(W0, ent_lab, "is a name"))
        evaluate(W0, "untouched")
        ops = {
            "erase first letter": onehot,
            "erase first letter + length": np.hstack([onehot, length]),
            "erase first two letters + length": np.hstack([onehot, second, length]),
            "erase letters (bag) + first + length": np.hstack([onehot, length, bag]),
            "erase 'is a name'": is_ent[:, None].astype(np.float32),
        }
        results = {}
        for label, Z in ops.items():
            X, rank = leace(W0, Z)
            W = unit(X)
            results[label] = W
            print(f"  -- {label}: {rank} directions removed · after:", probe(W, first, "first letter"), "·",
                  probe(W, ent_lab, "is a name"))
            evaluate(W, label)
        both, rank = leace(W0, np.hstack([onehot, length, is_ent[:, None].astype(np.float32)]))
        W = unit(both)
        print(f"  -- erase first letter + length + 'is a name': {rank} directions removed · after:",
              probe(W, first, "first letter"), "·", probe(W, ent_lab, "is a name"))
        evaluate(W, "erase spelling + name")
        results["erase first letter + length + name"] = W
        out = CACHE / "tables"
        out.mkdir(exist_ok=True)
        np.save(out / f"qwen_{layer}_untouched.npy", W0)
        for label, W in results.items():
            np.save(out / f"qwen_{layer}_{label.replace(' ', '_').replace(chr(39), '').replace('+', 'and')}.npy", W)
        print("SURGERY DONE")
