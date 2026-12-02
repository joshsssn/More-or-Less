"""Test de faisabilité — étape 2 : l'arithmétique marche-t-elle, et les cibles
sont-elles atteignables malgré la zone d'exclusion ?

Usage : python spike_eval.py [--dim 256] [--drop-top 0]
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent))
from spike_embed import OUT, fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dim", type=int, default=256)
ap.add_argument("--drop-top", type=int, default=0)
ap.add_argument("--pool", type=int, default=10000)
ap.add_argument("--kbans", default="100,200,500")
args = ap.parse_args()

words = json.loads((OUT / "words.json").read_text(encoding="utf-8"))
raw = np.load(OUT / "emb.npy")
N = len(words)
names = [w["w"] for w in words]
folded = [fold(w) for w in names]
idx = {f: i for i, f in enumerate(folded)}
rng = random.Random(0)


def mean_cos(m, n=20000):
    a = np.random.default_rng(0).integers(0, len(m), (n, 2))
    return float(np.mean(np.sum(m[a[:, 0]] * m[a[:, 1]], axis=1)))


print(f"N={N}  dim brute={raw.shape[1]}")
print(f"cosinus moyen entre paires aléatoires (brut)      : {mean_cos(raw):.3f}")
x = raw - raw.mean(0)
p = PCA(n_components=args.dim + args.drop_top, random_state=0).fit(x)
x = p.transform(x)[:, args.drop_top:]
print(f"variance conservée par la PCA {args.dim}D : {p.explained_variance_ratio_[args.drop_top:].sum():.3f}")
x /= np.linalg.norm(x, axis=1, keepdims=True)
# aller-retour int8 comme dans le pack final
q = np.round(127 * x / np.abs(x).max(1, keepdims=True)).astype(np.int8).astype(np.float32)
x = q / np.linalg.norm(q, axis=1, keepdims=True)
print(f"cosinus moyen entre paires aléatoires (post-traité): {mean_cos(x):.3f}")
W = torch.tensor(x, device="cuda")


def ranks(R, t, ops):
    """Rang de la cible t pour chaque ligne de R (opérandes exclus du classement)."""
    out = []
    for s in range(0, len(R), 2048):
        r = torch.nn.functional.normalize(R[s : s + 2048], dim=1)
        o = ops[s : s + 2048]
        sims = r @ W.T
        st = sims[:, t : t + 1]
        cnt = (sims > st).sum(1) - (sims.gather(1, o) > st).sum(1)
        out.append(cnt + 1)
    return torch.cat(out)


def topk(pos, neg, k=8):
    ids = [idx[fold(w)] for w in pos + neg]
    r = sum(W[idx[fold(w)]] for w in pos) - sum(W[idx[fold(w)]] for w in neg)
    s = torch.nn.functional.normalize(r, dim=0) @ W.T
    s[ids] = -9
    v, i = s.topk(k)
    return ", ".join(f"{names[j]} ({a:.2f})" for a, j in zip(v.tolist(), i.tolist()))


print("\n=== A. Analogies / compositions (opérandes exclus) ===")
TESTS = [
    (["roi", "femme"], ["homme"]), (["oncle", "femme"], ["homme"]), (["Paris", "Japon"], ["France"]),
    (["Paris", "Italie"], ["France"]), (["chien", "sauvage"], []), (["cheval", "rayure"], []),
    (["eau", "froid"], []), (["père", "espace", "méchant"], []), (["magie", "homme", "vieux"], []),
    (["sang", "nuit", "dent"], []), (["fer", "Paris", "monument"], []), (["empereur", "France", "guerre"], []),
    (["voiture", "roue"], ["moteur"]), (["médecin", "animal"], []), (["oiseau", "nuit"], []),
    (["bateau", "glace", "naufrage"], []), (["roi", "Égypte"], []), (["souris", "dessin", "oreille"], []),
]
for pos, neg in TESTS:
    try:
        label = " + ".join(pos) + "".join(f" - {n}" for n in neg)
        print(f"  {label:38s} → {topk(pos, neg)}")
    except KeyError as e:
        print("  (mot absent)", e)


def lev(a, b, cap):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def morph_ban(t):
    ft = folded[t]
    tparts = [ft] + [p for p in ft.replace("-", " ").replace("'", " ").split() if len(p) >= 4]
    out = []
    for i, fw in enumerate(folded):
        wparts = [fw] + [p for p in fw.replace("-", " ").replace("'", " ").split() if len(p) >= 4]
        hit = False
        for a in wparts:
            for b in tparts:
                short = min(len(a), len(b))
                if short >= 4 and (a in b or b in a):
                    hit = True
                elif short >= 5 and a[:5] == b[:5]:
                    hit = True
                elif short >= 4:
                    cap = 1 if short <= 5 else 2
                    hit = lev(a, b, cap) <= cap
                if hit:
                    break
            if hit:
                break
        if hit:
            out.append(i)
    return out


ents = [i for i, w in enumerate(words) if w["pos"] == "ENT"]
nouns = [i for i, w in enumerate(words[200:4000], 200) if w["pos"] == "NOM" and len(w["w"]) >= 4]
targets = ents + rng.sample(nouns, 150)
pool_ids = list(range(min(args.pool, N))) + ents
pool_mask = torch.zeros(N, dtype=torch.bool, device="cuda")
pool_mask[pool_ids] = True

print("\n=== B. Similarité de la cible avec son k-ième voisin (médiane sur les cibles) ===")
allsims = W[targets] @ W.T
srt = allsims.sort(dim=1, descending=True).values
for k in (2, 10, 50, 100, 200, 500, 2000):
    print(f"  voisin #{k:<5d}: cos = {srt[:, k].median().item():.3f}")

SHOW = ["Dark Vador", "Harry Potter", "Tour Eiffel", "Napoléon", "Dracula", "Titanic", "Père Noël",
        "sorcier", "vampire", "pirate", "volcan", "Dinosaure", "Japon", "Pikachu"]
show_ids = {idx[fold(s)] for s in SHOW if fold(s) in idx}
targets = list(dict.fromkeys(list(show_ids) + targets))
morph = {t: morph_ban(t) for t in targets}


def combos(c, k, limit):
    c = c[:limit]
    return torch.tensor(list(itertools.combinations(c, k)), device="cuda")


def search(t, kban):
    s = W[t] @ W.T
    banned = torch.zeros(N, dtype=torch.bool, device="cuda")
    banned[s.topk(kban + 1).indices] = True
    banned[morph[t]] = True
    allowed = pool_mask & ~banned
    sa = s.masked_fill(~allowed, -9)
    cand = sa.topk(60).indices.tolist()
    res = {}
    # 1 terme : meilleur rang atteignable avec un seul mot autorisé
    o1 = torch.tensor(cand[:60], device="cuda")[:, None]
    res[1] = (ranks(W[o1[:, 0]], t, o1), o1, None)
    for k, lim in ((2, 60), (3, 30), (4, 18)):
        ops = combos(cand, k, lim)
        res[k] = (ranks(W[ops].sum(1), t, ops), ops, None)
    # a + b - c : meilleures paires, c = mot proche de la somme mais loin de la cible
    r2, o2, _ = res[2]
    best = o2[r2.argsort()[:25]]
    rows, sg = [], []
    for a, b in best.tolist():
        d = (W[a] + W[b]) @ W.T - 2.0 * s
        d = d.masked_fill(~allowed, -9)
        d[[a, b]] = -9
        for c in d.topk(30).indices.tolist():
            rows.append([a, b, c])
    ops = torch.tensor(rows, device="cuda")
    R = W[ops[:, 0]] + W[ops[:, 1]] - W[ops[:, 2]]
    res["2-1"] = (ranks(R, t, ops), ops, "-")
    # densité : triplets aléatoires parmi les 300 mots autorisés les plus proches
    wide = sa.topk(300).indices.tolist()
    ops = torch.tensor([rng.sample(wide, 3) for _ in range(2000)], device="cuda")
    res["rand3"] = (ranks(W[ops].sum(1), t, ops), ops, None)
    return res, (s.topk(kban + 1).values[-1].item(), sa.max().item())


def fmt(ops, minus):
    n = [names[i] for i in ops]
    if minus:
        return f"{n[0]} + {n[1]} - {n[2]}"
    return " + ".join(n)


for kban in [int(k) for k in args.kbans.split(",")]:
    print(f"\n=== C. Atteignabilité avec K_ban = {kban}  ({len(targets)} cibles, opérandes parmi les "
          f"{args.pool} mots les plus fréquents + entités) ===")
    st = {k: [] for k in (1, 2, 3, 4, "2-1", "rand3")}
    win5 = {k: 0 for k in st}
    win1 = {k: 0 for k in st}
    plan_ok = 0
    dens = []
    examples = []
    taus = []
    for t in targets:
        res, (tau, best_allowed) = search(t, kban)
        taus.append((tau, best_allowed))
        for k, (r, ops, minus) in res.items():
            b = r.min().item()
            st[k].append(b)
            win5[k] += b <= 5
            win1[k] += b <= 1
        n10 = sum((res[k][0] <= 10).sum().item() for k in (2, 3, "2-1"))
        plan_ok += n10 >= 5
        dens.append((res["rand3"][0] <= 5).float().mean().item())
        if t in show_ids:
            line = [f"  ▶ {names[t]}  (cos au {kban}e voisin {tau:.2f}, meilleur mot autorisé {best_allowed:.2f})"]
            for k in (1, 2, 3, "2-1", 4):
                r, ops, minus = res[k]
                o = r.argsort()[:3]
                line.append(f"      {str(k):>3} : " + " | ".join(
                    f"{fmt(ops[j].tolist(), minus)} → #{r[j].item()}" for j in o.tolist()))
            line.append(f"      triplets aléatoires (top 300 autorisés) : rang médian #{int(res['rand3'][0].median())}, "
                        f"{100 * dens[-1]:.1f}% dans le top 5")
            examples.append("\n".join(line))
    n = len(targets)
    for k, lab in ((1, "1 mot seul"), (2, "A + B"), ("2-1", "A + B - C"), (3, "A + B + C"), (4, "A + B + C + D")):
        print(f"  {lab:14s}: top 5 pour {100 * win5[k] / n:5.1f}% des cibles | rang #1 pour {100 * win1[k] / n:5.1f}% "
              f"| meilleur rang médian #{int(np.median(st[k]))}")
    print(f"  critère du plan (≥5 formules de 2-3 termes dans le top 10) : {100 * plan_ok / n:.1f}% des cibles")
    print(f"  densité : {100 * np.mean(dens):.2f}% des triplets aléatoires 'plausibles' gagnent (médiane {100 * np.median(dens):.2f}%)")
    print("\n".join(examples))
