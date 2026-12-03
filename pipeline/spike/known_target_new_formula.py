"""The situation of a real game: the target is one the table was trained on, the formula is not.

Scores tables on the second-wave formulas (written by "a different player") for every target,
under the full game rules. Formulas containing a taboo word of the table under test are counted
apart: the game would refuse them.

    python spike/known_target_new_formula.py shipped_tbl A_qwen_trained_deploy
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spike"))
from bench_rules import rank_of, unit  # noqa: E402
from common import fold, morph_related  # noqa: E402

CACHE = ROOT / "cache"
sys.stdout.reconfigure(encoding="utf-8")
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
names = [w["w"] for w in vocab]
folded = [fold(n) for n in names]
index = {f: i for i, f in enumerate(folded)}
is_ent = np.array([w["kind"] == "ent" for w in vocab])
items = []
for line in (ROOT / "data" / "player_clues_wave2.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    t = index[fold(r["t"])]
    for f in r["f"]:
        ops = [index[fold(w)] for w in f if fold(w) in index]
        if len(ops) >= 2:
            items.append((t, ops))
rng = np.random.default_rng(0)
pick = rng.permutation(len(items))[:int(sys.argv[1])] if sys.argv[1].isdigit() else range(len(items))
tables = sys.argv[2:] if sys.argv[1].isdigit() else sys.argv[1:]
items = [items[i] for i in pick]
print(f"{len(items)} second-wave formulas on {len({t for t, _ in items})} targets")
for name in tables:
    W = unit(np.load(CACHE / "tables" / f"{name}.npy").astype(np.float32))
    taboo_of = {}
    ranks, refused = [], 0
    for t, ops in items:
        if t not in taboo_of:
            order = np.argsort(-(W @ W[t]))[:200]
            taboo_of[t] = set([j for j in order if j != t and not morph_related(folded[j], folded[t])][:5])
        if any(o in taboo_of[t] for o in ops):
            refused += 1
            continue
        ranks.append(rank_of(W, folded, is_ent, [(1, o) for o in ops], t, 0.5))
    v = np.array(ranks)
    print(f"  {name:30s} refused for a taboo word {100 * refused / len(items):4.1f}% · of the accepted: #1 {100 * np.mean(v == 1):5.1f}% · "
          f"top 3 {100 * np.mean(v <= 3):5.1f}% · top 5 (win) {100 * np.mean(v <= 5):5.1f}% · median #{int(np.median(v))} · "
          f"mean log-rank {np.mean(np.log(v)):.2f}", flush=True)
