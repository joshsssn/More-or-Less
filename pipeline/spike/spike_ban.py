"""Calibrage de la zone interdite sur le banc de formules intuitives.

Pour chaque taille de zone K : quelle part des mots qu'un humain utilise spontanément devient
interdite, et les formules qui restent jouables atteignent-elles encore la cible ?
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from common import fold as cfold, morph_related  # noqa: E402
from spike_embed import OUT, build_vocab, fold  # noqa: E402
from spike_variants import BENCH, post  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "q4B-4bit_sense"
words = build_vocab(15000)
names = [w["w"] for w in words]
for _, _, ans in BENCH:
    if fold(ans) not in {fold(n) for n in names}:
        names.append(ans)
idx = {fold(n): i for i, n in enumerate(names)}
cf = [cfold(n) for n in names]
W = post(np.load(OUT / f"var_{tag}_{len(names)}.npy"), 256, 0)

items = []
for pos, neg, ans in BENCH:
    try:
        items.append(([idx[fold(w)] for w in pos], [idx[fold(w)] for w in neg], idx[fold(ans)]))
    except KeyError:
        pass

print("Voisins les plus proches de quelques cibles (ce que la zone interdirait) :")
for t in ["Dark Vador", "vampire", "Tour Eiffel", "volcan", "reine", "Harry Potter", "pirate"]:
    s = W[idx[fold(t)]] @ W.T
    v, i = s.topk(41)
    print(f"  {t} : " + ", ".join(f"{names[j]}" for j in i.tolist()[1:41]))
    print(f"      cos au 10e/20e/40e voisin : {v[10]:.2f} / {v[20]:.2f} / {v[40]:.2f}")

print()
for K in (0, 2, 3, 5, 8, 10, 20, 50):
    n_ops = n_ban = n_morph = playable = wins5 = wins1 = wins10 = 0
    for pos, neg, t in items:
        s_t = W[t] @ W.T
        order = s_t.argsort(descending=True).tolist()
        rank_of = {j: r for r, j in enumerate(order)}  # 0 = la cible elle-même
        ok = True
        for o in pos + neg:
            n_ops += 1
            m = morph_related(cf[o], cf[t])
            if m or rank_of[o] <= K:
                n_ban += 1
                n_morph += m
                ok = False
        if not ok:
            continue
        playable += 1
        r = sum(W[o] for o in pos) - sum(W[o] for o in neg) if neg else sum(W[o] for o in pos)
        s = torch.nn.functional.normalize(r, dim=0) @ W.T
        ids = pos + neg
        s[ids] = -9
        for j in s.topk(300).indices.tolist():
            if j != t and any(morph_related(cf[j], cf[i]) for i in ids):
                s[j] = -9
        rank = int((s > s[t]).sum()) + 1
        wins1 += rank == 1
        wins5 += rank <= 5
        wins10 += rank <= 10
    print(f"K={K:<4d} | opérandes intuitifs interdits : {100 * n_ban / n_ops:4.0f}% (dont famille {100 * n_morph / n_ops:.0f}%) "
          f"| formules encore jouables : {playable}/{len(items)} | parmi elles, cible #1 : {wins1}, top 5 : {wins5}, top 10 : {wins10}")
