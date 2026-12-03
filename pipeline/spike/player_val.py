"""Score tables on the player-style formulas of held-out targets (validation or test).

    python spike/player_val.py val A_qwen A_qwen_trained_r_v3_w6_l30 ...
Held-out targets never served as training targets; the judge and benchmark targets are excluded.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("train", ROOT / "05_train_table.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
CACHE = ROOT / "cache"
sys.stdout.reconfigure(encoding="utf-8")
which = sys.argv[1]
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
base = json.loads((CACHE / "defs" / "examples_fr.json").read_text(encoding="utf-8"))["examples"]
split, _ = train.load_split(vocab, base)
ex = json.loads((CACHE / "defs" / "examples_fr_v3.json").read_text(encoding="utf-8"))["examples"]
held = [e for e in ex if e.get("src") == "player" and split.get(e["t"]) == which]
dev = "cuda" if torch.cuda.is_available() else "cpu"
is_ent = torch.tensor([w["kind"] == "ent" for w in vocab], device=dev)
pk = train.pack(held)
print(f"{len(held)} player formulas on {len({e['t'] for e in held})} held-out '{which}' targets")
for name in sys.argv[2:]:
    W = np.load(CACHE / "tables" / f"{name}.npy").astype(np.float32)
    E = torch.nn.functional.normalize(torch.tensor(W, device=dev), dim=1)
    r = train.retrieval(E, pk, is_ent, n_clues=4)
    print(f"  {name:34s} #1 {100 * r['top1']:5.1f}%  top5 {100 * r['top5']:5.1f}%  top10 {100 * r['top10']:5.1f}%  median #{r['median']:.0f}  logrank {r['logrank']:.2f}")
