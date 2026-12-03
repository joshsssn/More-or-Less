"""Which scoring makes formulas behave the way players expect?

  add        cosine with the sum of the vectors (classic "3CosAdd")
  mul        product of per-word similarities ("3CosMul", Levy & Goldberg 2014): a result must be
             close to EVERY word of the formula, not very close to just one
  +csls      hubness correction: subtract each candidate's mean similarity to its own nearest
             neighbours, so that "magnet" words stop showing up everywhere

Every variant ranks the target within its own category and hides the operands' families.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import fold, morph_related  # noqa: E402

lang = sys.argv[1] if len(sys.argv) > 1 else "fr"
ROOT = Path(__file__).resolve().parent.parent
data = ROOT.parent / "web" / "public" / "data" / lang
vocab = json.loads(gzip.open(data / "vocab.json.gz").read())
names = vocab["words"]
W = np.frombuffer(gzip.open(data / "vectors.bin.gz").read(), dtype=np.int8).reshape(len(names), -1).astype(np.float32)
W /= np.linalg.norm(W, axis=1, keepdims=True)
folded = [fold(n) for n in names]
index = {f: i for i, f in enumerate(folded)}
if "entities" in vocab:
    is_ent = np.zeros(len(names), dtype=bool)
    is_ent[vocab["entities"]] = True
else:
    kind = {fold(w["w"]): w["kind"] for w in json.loads((ROOT / "cache" / f"vocab_{lang}.json").read_text(encoding="utf-8"))}
    is_ent = np.array([kind.get(f, "lex") == "ent" for f in folded])

# hubness: mean similarity of each entry to its 10 nearest neighbours
K = 10
hub = np.empty(len(names), dtype=np.float32)
for s in range(0, len(names), 2000):
    sims = W[s:s + 2000] @ W.T
    hub[s:s + 2000] = np.sort(np.partition(sims, -K - 1, axis=1)[:, -K - 1:], axis=1)[:, :-1].mean(1)
order = np.argsort(-hub)
print("biggest hubs :", ", ".join(f"{names[i]} ({hub[i]:.2f})" for i in order[:14]))
print("smallest hubs:", ", ".join(f"{names[i]} ({hub[i]:.2f})" for i in order[-10:]))

BENCH = [
    ("masque + français + platine + électronique + frère", "Daft Punk"), ("casque + robot + musique + français", "Daft Punk"),
    ("musique + électronique + duo", "Daft Punk"), ("père + espace + méchant", "Dark Vador"), ("sabre + sombre + père", "Dark Vador"),
    ("magie + école + garçon", "Harry Potter"), ("fer + Paris + monument", "Tour Eiffel"), ("empereur + France + guerre", "Napoléon"),
    ("bateau + glace + naufrage", "Titanic"), ("souris + dessin + oreille", "Mickey Mouse"), ("espion + Angleterre + film", "James Bond"),
    ("détective + Londres + pipe", "Sherlock Holmes"), ("jaune + électricité + souris", "Pikachu"), ("plombier + jeu + champignon", "Mario"),
    ("singe + jungle + homme", "Tarzan"), ("ogre + vert + marais", "Shrek"), ("peinture + sourire + musée", "La Joconde"),
    ("pomme + gravité + savant", "Isaac Newton"), ("chauve-souris + héros + nuit", "Batman"), ("araignée + héros", "Spider-Man"),
    ("hiver + cadeau + barbe", "Père Noël"), ("musique + piano + sourd", "Beethoven"), ("roi + soleil + château", "Louis XIV"),
    ("football + argentin + main", "Maradona"), ("physique + relativité + génie", "Albert Einstein"), ("reine + Égypte + serpent", "Cléopâtre"),
    ("gaulois + potion + petit", "Astérix"), ("reporter + chien + aventure", "Tintin"), ("chanteur + rock + français + moto", "Johnny Hallyday"),
    ("roi + femme - homme", "reine"), ("oncle + femme - homme", "tante"), ("montagne + feu", "volcan"), ("cheval + rayure", "zèbre"),
    ("médecin + animal", "vétérinaire"), ("eau + ciel", "pluie"), ("mer + voleur + bateau", "pirate"), ("sang + nuit + dent", "vampire"),
    ("désert + bosse + animal", "chameau"), ("oiseau + nuit", "hibou"), ("guerrier + Japon + sabre", "samouraï"),
    ("reptile + géant + préhistoire", "dinosaure"), ("pain + viande + américain", "hamburger"), ("mer + grand + animal", "baleine"),
    ("mer + petit + rose", "crevette"), ("poisson + rose", "saumon"), ("eau + froid", "glace"), ("nuit + ciel + lumière", "étoile"),
    ("chat + sauvage + rayure", "tigre"), ("neige + maison + glace", "igloo"), ("sport + ballon + pied", "football"),
    ("fruit + jaune + singe", "banane"), ("insecte + miel", "abeille"), ("école + enfant + professeur", "élève"),
    ("voiture + course + rapide", "Formule 1"), ("froid + blanc + hiver", "neige"), ("livre + lieu + silence", "bibliothèque"),
    ("argent + lieu + coffre", "banque"), ("arbre + beaucoup", "forêt"), ("doigt + bijou", "bague"), ("lit + bébé", "berceau"),
]


def parse(f):
    ops, sign = [], 1
    for tok in f.replace(" - ", " @- ").replace(" + ", " @+ ").split(" @"):
        tok = tok.strip()
        if tok[:1] in "+-" and tok[1:2] == " ":
            sign, tok = (1 if tok[0] == "+" else -1), tok[2:]
        ops.append((sign, index[fold(tok)]))
        sign = 1
    return ops


def scores(ops, mode, lam):
    S = np.stack([W @ W[i] for _, i in ops])  # (k, N) per-operand cosines
    sg = np.array([s for s, _ in ops], dtype=np.float32)[:, None]
    if mode == "add":
        r = (sg * np.stack([W[i] for _, i in ops])).sum(0)
        sc = W @ (r / np.linalg.norm(r))
    elif mode == "mul":      # shifted cosines in [0, 1], geometric mean
        P = np.clip((1 + S) / 2, 1e-3, 1)
        sc = np.exp((sg * np.log(P)).sum(0) / len(ops))
    elif mode == "mulr":     # sharper: only positive similarity counts
        P = np.clip(S, 0.02, 1)
        sc = np.exp((sg * np.log(P)).sum(0) / len(ops))
    return sc - lam * hub


def run(f, tgt, mode, lam, show=0):
    ops = parse(f)
    t = index[fold(tgt)]
    sc = scores(ops, mode, lam)
    sc[is_ent != is_ent[t]] = -9
    cand = np.argsort(-sc)[:600]
    keep = [j for j in cand if j == t or not any(morph_related(folded[j], folded[i]) for _, i in ops)]
    rank = keep.index(t) + 1 if t in keep else int((sc > sc[t]).sum()) + 1
    return rank, [names[j] for j in keep[:show]]


def run_mask(f, tgt, theta, show=0):
    """Additive scoring; candidates that are near-synonyms of a single operand do not count."""
    ops = parse(f)
    t = index[fold(tgt)]
    S = np.stack([W @ W[i] for _, i in ops])
    r = sum(sg * W[i] for sg, i in ops)
    sc = W @ (r / np.linalg.norm(r))
    sc[is_ent != is_ent[t]] = -9
    near = (S > theta).any(0)
    near[t] = False
    sc[near] = -9
    cand = np.argsort(-sc)[:600]
    keep = [j for j in cand if j == t or not any(morph_related(folded[j], folded[i]) for _, i in ops)]
    rank = keep.index(t) + 1 if t in keep else int((sc > sc[t]).sum()) + 1
    return rank, [names[j] for j in keep[:show]], int(near.sum())


rows = []
THETAS = [9.0, 0.7, 0.6, 0.5, 0.45, 0.4]
for f, tgt in BENCH:
    try:
        rows.append((f, tgt, [run_mask(f, tgt, th)[0] for th in THETAS]))
    except KeyError:
        pass
print(f"{len(rows)} formulas — hiding near-synonyms of the operands (cosine above the threshold)")
for k, th in enumerate(THETAS):
    v = np.array([r[2][k] for r in rows])
    label = "no masking" if th > 1 else f"cos > {th:.2f}"
    print(f"  {label:11s} | #1 {np.mean(v == 1) * 100:3.0f}% · top 3 {np.mean(v <= 3) * 100:3.0f}% · top 5 {np.mean(v <= 5) * 100:3.0f}% · "
          f"top 10 {np.mean(v <= 10) * 100:3.0f}% · median #{int(np.median(v))} · mean log-rank {np.mean(np.log(v)):.2f}")
print()
for f, tgt in [("mer + grand + animal", "baleine"), ("mer + petit + rose", "crevette"), ("poisson + rose", "saumon"),
               ("sang + nuit + dent", "vampire"), ("masque + français + platine + électronique + frère", "Daft Punk"),
               ("casque + robot + musique + français", "Daft Punk"), ("père + espace + méchant", "Dark Vador"),
               ("eau + froid", "glace"), ("nuit + ciel + lumière", "étoile"), ("roi + femme - homme", "reine"),
               ("fruit + jaune + singe", "banane"), ("mer + voleur + bateau", "pirate")]:
    print(f"  {f}  (expected: {tgt})")
    for th in (9.0, 0.6, 0.5, 0.4):
        try:
            rank, top, hidden = run_mask(f, tgt, th, show=7)
            print(f"      {'none' if th > 1 else th:<5} -> #{rank:<4d} {', '.join(top)}   [{hidden} hidden]")
        except KeyError:
            pass
sys.exit()

VARIANTS = [("add", 0.0), ("add", 0.5), ("add", 1.0), ("mul", 0.0), ("mul", 0.25), ("mul", 0.5), ("mulr", 0.0), ("mulr", 0.5), ("mulr", 1.0)]
rows = []
for f, tgt in BENCH:
    try:
        rows.append((f, tgt, [run(f, tgt, m, l)[0] for m, l in VARIANTS]))
    except KeyError as e:
        print("  missing:", e, "|", f)
print(f"\n{len(rows)} formulas")
for k, (m, l) in enumerate(VARIANTS):
    v = np.array([r[2][k] for r in rows])
    print(f"  {m:5s} hub-penalty {l:4.2f} | #1 {np.mean(v == 1) * 100:3.0f}% · top 3 {np.mean(v <= 3) * 100:3.0f}% · "
          f"top 5 {np.mean(v <= 5) * 100:3.0f}% · top 10 {np.mean(v <= 10) * 100:3.0f}% · median #{int(np.median(v))} · mean log-rank {np.mean(np.log(v)):.2f}")

print("\nWhat the player sees (top 6):")
for f, tgt in [("mer + grand + animal", "baleine"), ("mer + petit + rose", "crevette"), ("poisson + rose", "saumon"),
               ("sang + nuit + dent", "vampire"), ("masque + français + platine + électronique + frère", "Daft Punk"),
               ("père + espace + méchant", "Dark Vador"), ("eau + froid", "glace"), ("nuit + ciel + lumière", "étoile")]:
    print(f"  {f}  (expected: {tgt})")
    for m, l in [("add", 0.0), ("add", 1.0), ("mul", 0.5), ("mulr", 0.5)]:
        try:
            rank, top = run(f, tgt, m, l, show=6)
            print(f"      {m:5s} {l:4.2f} -> #{rank:<4d} {', '.join(top)}")
        except KeyError:
            pass
