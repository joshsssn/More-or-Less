"""The game as it is really played: taboo words are refused, so the player must do without them.

For each held-out target, the model-written clue pool is stripped of the target's taboo words
(its 5 nearest non-family neighbours in the table under test), then random 2- and 3-word
formulas are drawn from what is left and ranked under the full game rules.

    python spike/taboo_game.py shipped_tbl A_qwen_trained_q_m_t10
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spike"))
from bench_rules import rank_of, unit  # noqa: E402
from common import fold, morph_related  # noqa: E402

spec = importlib.util.spec_from_file_location("train", ROOT / "05_train_table.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
CACHE = ROOT / "cache"
sys.stdout.reconfigure(encoding="utf-8")
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
names = [w["w"] for w in vocab]
folded = [fold(n) for n in names]
is_ent = np.array([w["kind"] == "ent" for w in vocab])
base = json.loads((CACHE / "defs" / "examples_fr.json").read_text(encoding="utf-8"))["examples"]
split, _ = train.load_split(vocab, base)
ex = json.loads((CACHE / "defs" / "examples_fr_v3.json").read_text(encoding="utf-8"))["examples"]
pools = {e["t"]: e["clues"] for e in ex if e.get("src") == "player-pool" and split.get(e["t"]) in ("val", "test")}
print(f"{len(pools)} held-out targets with a clue pool")
for name in sys.argv[1:]:
    W = unit(np.load(CACHE / "tables" / f"{name}.npy").astype(np.float32))
    rng = random.Random(0)
    stats = {2: [], 3: []}
    banned_share, shown = [], []
    for t, pool in pools.items():
        s = W @ W[t]
        fam = np.array([morph_related(folded[j], folded[t]) for j in np.argsort(-s)[:400]])
        order = [j for j, f in zip(np.argsort(-s)[:400], fam) if not f and j != t]
        taboo = set(order[:5])
        left = [c for c in pool if c not in taboo]
        banned_share.append(1 - len(left) / len(pool))
        if len(shown) < 6:
            shown.append(f"{names[t]}: " + ", ".join(names[j] for j in order[:5]))
        for k in (2, 3):
            if len(left) < k:
                continue
            for _ in range(8):
                ops = [(1, c) for c in rng.sample(left, k)]
                stats[k].append(rank_of(W, folded, is_ent, ops, t, 0.5))
    print(f"\n{name}: {100 * np.mean(banned_share):.0f}% of the natural clue words are taboo")
    for k in (2, 3):
        v = np.array(stats[k])
        print(f"   {k}-word formulas without taboo words: #1 {100 * np.mean(v == 1):4.1f}% · top 5 (win) {100 * np.mean(v <= 5):4.1f}% · "
              f"median #{int(np.median(v))} · mean log-rank {np.mean(np.log(v)):.2f}")
    print("   taboo lists: " + " | ".join(shown))
