"""Model selection without touching the final judge.

    python spike/pick_model.py "A_qwen_trained_s_*"

For each trained table matching the pattern, prints its validation score (held-out definitions)
and its score on formulas.py under the game rules. formulas.py targets were excluded from
training, so it is a legitimate validation set for player-like formulas. formulas_new.py is NOT
read here: it is reserved for the verdict.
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


def bench(W):
    out = {}
    for tag, theta in (("rules", 0.5), ("nomask", 9.0)):
        v = np.array([rank_of(W, folded, is_ent, ops, t, theta) for ops, t in items])
        out[tag] = (np.mean(v == 1), np.mean(v <= 5), np.mean(np.log(v)))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for p in sorted((CACHE / "tables").glob(sys.argv[1] + ".npy")):
        h = json.loads(p.with_name(p.stem + "_history.json").read_text(encoding="utf-8")) if p.with_name(p.stem + "_history.json").exists() else None
        b = bench(unit(np.load(p).astype(np.float32)))
        rows.append((p.stem, h, b))
    for name, h, b in rows:
        pv = (f" pval {100 * h['best']['pval_top1']:4.1f}/{100 * h['best']['pval_top5']:4.1f}" if h and 'pval_top1' in h['best'] else '')
        val = (f"val top1 {100 * h['best']['val_top1']:4.1f}% top5 {100 * h['best']['val_top5']:4.1f}% med #{h['best']['val_median']:<4.0f} "
               f"ep {h['best']['epoch']:<2d} drift {h['best']['drift']:.2f}" + pv) if h else "untrained".ljust(54)
        print(f"{name:42s} | {val} | BENCH rules #1 {100 * b['rules'][0]:3.0f}% top5 {100 * b['rules'][1]:3.0f}% logrank {b['rules'][2]:.2f} "
              f"| no mask #1 {100 * b['nomask'][0]:3.0f}% top5 {100 * b['nomask'][1]:3.0f}%")
