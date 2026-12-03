"""Synonym-mask threshold per table, on formulas.py only (formulas_new.py stays unread).

    python spike/theta_sweep.py A_qwen A_qwen_trained_smoke ...
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from bench_rules import parse, rank_of, unit  # noqa: E402
from common import fold  # noqa: E402
from formulas import BENCH  # noqa: E402

CACHE = Path(__file__).resolve().parent.parent / "cache"
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
folded = [fold(w["w"]) for w in vocab]
index = {f: i for i, f in enumerate(folded)}
is_ent = np.array([w["kind"] == "ent" for w in vocab])
items = []
for f, tgt in BENCH:
    try:
        items.append((parse(f, index), index[fold(tgt)]))
    except KeyError:
        pass
sys.stdout.reconfigure(encoding="utf-8")
THETAS = (9.0, 0.8, 0.7, 0.6, 0.5, 0.4)
print(f"{'table':34s} " + " ".join(f"{'none' if t > 1 else t:>13}" for t in THETAS) + "   (#1 % / top5 %)")
for name in sys.argv[1:]:
    W = unit(np.load(CACHE / "tables" / f"{name}.npy").astype(np.float32))
    cells = []
    for th in THETAS:
        v = np.array([rank_of(W, folded, is_ent, ops, t, th) for ops, t in items])
        cells.append(f"{100 * np.mean(v == 1):5.0f} /{100 * np.mean(v <= 5):4.0f} ")
    r = np.random.default_rng(0)
    L = W[~is_ent]
    nn = np.sort(L[r.integers(0, len(L), 400)] @ L.T, axis=1)[:, -11:-1]
    print(f"{name:34s} " + " ".join(f"{c:>13}" for c in cells) + f"  · mean cosine to 10 nearest words {nn.mean():.2f}")
