"""Held-out player formulas scored under the full game rules (own category, family and
near-synonym masking), for a list of tables.

    python spike/player_rules.py val A_qwen A_qwen_trained_r_v3_w1 ...
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spike"))
from bench_rules import rank_of, unit  # noqa: E402
from common import fold  # noqa: E402

spec = importlib.util.spec_from_file_location("train", ROOT / "05_train_table.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
CACHE = ROOT / "cache"
sys.stdout.reconfigure(encoding="utf-8")
which = sys.argv[1]
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
folded = [fold(w["w"]) for w in vocab]
is_ent = np.array([w["kind"] == "ent" for w in vocab])
base = json.loads((CACHE / "defs" / "examples_fr.json").read_text(encoding="utf-8"))["examples"]
split, _ = train.load_split(vocab, base)
ex = json.loads((CACHE / "defs" / "examples_fr_v3.json").read_text(encoding="utf-8"))["examples"]
held = [e for e in ex if e.get("src") == "player" and split.get(e["t"]) == which]
items = [([(1, c) for c in e["clues"][:4]], e["t"]) for e in held]
print(f"{len(items)} player formulas on {len({t for _, t in items})} held-out '{which}' targets · game rules")
for name in sys.argv[2:]:
    W = unit(np.load(CACHE / "tables" / f"{name}.npy").astype(np.float32))
    out = []
    for theta in (0.5, 0.6, 9.0):
        v = np.array([rank_of(W, folded, is_ent, ops, t, theta) for ops, t in items])
        out.append(f"{100 * np.mean(v == 1):5.1f} /{100 * np.mean(v <= 5):5.1f} / {np.mean(np.log(v)):.2f}")
    print(f"  {name:34s} mask 0.5: {out[0]}   mask 0.6: {out[1]}   no mask: {out[2]}   (#1 % / top5 % / logrank)", flush=True)
