"""Try formulas against the shipped pack, with the engine's rules (taboo words, family masking).

    python playtest.py fr "crevette" "mer + petit + rose" "poisson + rose"
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from common import fold, morph_related

lang, target, *formulas = sys.argv[1:]
data = Path(__file__).resolve().parent.parent / "web" / "public" / "data" / lang
vocab = json.loads(gzip.open(data / "vocab.json.gz").read())
names = vocab["words"]
W = np.frombuffer(gzip.open(data / "vectors.bin.gz").read(), dtype=np.int8).reshape(len(names), -1).astype(np.float32)
W /= np.linalg.norm(W, axis=1, keepdims=True)
folded = [fold(n) for n in names]
index = {f: i for i, f in enumerate(folded)}
t = index[fold(target)]
is_ent = np.zeros(len(names), dtype=bool)
is_ent[vocab.get("entities", [])] = True
outside = is_ent != is_ent[t]
sims_t = W @ W[t]
family = np.array([morph_related(f, folded[t]) for f in folded])
order = np.argsort(-np.where(family, -9, sims_t))
taboo = set(order[: vocab["config"]["ban_k"]].tolist())
print(f"{names[t]} · taboo: {', '.join(names[i] for i in order[:vocab['config']['ban_k']])}")
print("  next neighbours:", ", ".join(names[i] for i in order[vocab["config"]["ban_k"]:vocab["config"]["ban_k"] + 25]))
for f in formulas:
    terms, sign = [], 1
    for tok in f.replace("-", " - ").replace("+", " + ").split():
        if tok in "+-":
            sign = 1 if tok == "+" else -1
            terms.append([sign, []])
        else:
            if not terms:
                terms.append([1, []])
            terms[-1][1].append(tok)
    ops, bad = [], None
    for s, words in terms:
        w = fold(" ".join(words))
        if w not in index:
            bad = f"unknown word: {' '.join(words)}"
            break
        i = index[w]
        if i in taboo or family[i]:
            bad = f"refused: {names[i]}"
            break
        ops.append((s, i))
    if bad:
        print(f"  {f:38s} -> {bad}")
        continue
    r = sum(s * W[i] for s, i in ops)
    s_all = W @ (r / np.linalg.norm(r))
    hide = np.zeros(len(names), dtype=bool)
    for j in np.argsort(-s_all)[:4000]:
        if j != t and any(morph_related(folded[j], folded[i]) for _, i in ops):
            hide[j] = True
    s_all[hide] = -9
    for _, i in ops:  # near-synonyms of a single operand do not count either
        near = (W @ W[i]) > vocab["config"].get("mask_sim", 0.5)
        near[t] = False
        s_all[near] = -9
    s_all[outside] = -9  # the target is ranked among the entries of its own category
    rank = int((s_all > s_all[t]).sum()) + 1
    top = [names[j] for j in np.argsort(-s_all)[:6]]
    print(f"  {f:38s} -> #{rank:<5d} | {', '.join(top)}")
