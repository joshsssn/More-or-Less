"""Do named entities sit apart from common words, and does removing that offset help?

Runs on a shipped pack. Compares, on intuitive formulas, the rank of the expected answer:
  base      vectors as shipped
  centred   each class (entity / common word) re-centred on its own mean
  ranked-in rank counted among entries of the answer's own class only
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import fold, morph_related  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
data = ROOT.parent / "web" / "public" / "data" / "fr"
vocab = json.loads(gzip.open(data / "vocab.json.gz").read())
names = vocab["words"]
W0 = np.frombuffer(gzip.open(data / "vectors.bin.gz").read(), dtype=np.int8).reshape(len(names), -1).astype(np.float32)
W0 /= np.linalg.norm(W0, axis=1, keepdims=True)
kind = {fold(w["w"]): w["kind"] for w in json.loads((ROOT / "cache" / "vocab_fr.json").read_text(encoding="utf-8"))}
folded = [fold(n) for n in names]
is_ent = np.array([kind.get(f, "ent" if n[:1].isupper() else "lex") == "ent" for f, n in zip(folded, names)])
index = {f: i for i, f in enumerate(folded)}
print(f"{is_ent.sum()} entities, {(~is_ent).sum()} common words")
me, ml = W0[is_ent].mean(0), W0[~is_ent].mean(0)
print(f"cosine between the two class means: {me @ ml / np.linalg.norm(me) / np.linalg.norm(ml):.2f} · "
      f"norms {np.linalg.norm(me):.2f} / {np.linalg.norm(ml):.2f}")
rng = np.random.default_rng(0)
def mc(a, b):
    return float(np.mean(np.sum(a[rng.integers(0, len(a), 20000)] * b[rng.integers(0, len(b), 20000)], axis=1)))
print(f"mean cosine  entity-entity {mc(W0[is_ent], W0[is_ent]):.3f} · word-word {mc(W0[~is_ent], W0[~is_ent]):.3f} · "
      f"entity-word {mc(W0[is_ent], W0[~is_ent]):.3f}")

Wc = W0.copy()
Wc[is_ent] -= me
Wc[~is_ent] -= ml
Wc /= np.linalg.norm(Wc, axis=1, keepdims=True)

BENCH = [
    ("masque + français + platine + électronique + frère", "Daft Punk"),
    ("casque + robot + musique + français", "Daft Punk"), ("musique + électronique + duo", "Daft Punk"),
    ("père + espace + méchant", "Dark Vador"), ("sabre + sombre + père", "Dark Vador"),
    ("magie + école + garçon", "Harry Potter"), ("sorcier + lunettes + cicatrice", "Harry Potter"),
    ("fer + Paris + monument", "Tour Eiffel"), ("empereur + France + guerre", "Napoléon"),
    ("bateau + glace + naufrage", "Titanic"), ("souris + dessin + oreille", "Mickey Mouse"),
    ("espion + Angleterre + film", "James Bond"), ("détective + Londres + pipe", "Sherlock Holmes"),
    ("jaune + électricité + souris", "Pikachu"), ("plombier + jeu + champignon", "Mario"),
    ("singe + jungle + homme", "Tarzan"), ("ogre + vert + marais", "Shrek"), ("peinture + sourire + musée", "La Joconde"),
    ("pomme + gravité + savant", "Isaac Newton"), ("musique + roi + Amérique", "Elvis Presley"),
    ("chauve-souris + héros + nuit", "Batman"), ("araignée + héros", "Spider-Man"), ("hiver + cadeau + barbe", "Père Noël"),
    ("musique + piano + sourd", "Beethoven"), ("roi + soleil + château", "Louis XIV"), ("football + argentin + main", "Maradona"),
    ("physique + relativité + génie", "Albert Einstein"), ("reine + Égypte + serpent", "Cléopâtre"),
    ("gaulois + potion + petit", "Astérix"), ("reporter + chien + aventure", "Tintin"), ("chanteur + rock + français + moto", "Johnny Hallyday"),
    ("roi + femme - homme", "reine"), ("montagne + feu", "volcan"), ("cheval + rayure", "zèbre"), ("médecin + animal", "vétérinaire"),
    ("eau + ciel", "pluie"), ("mer + voleur + bateau", "pirate"), ("sang + nuit + dent", "vampire"), ("désert + bosse + animal", "chameau"),
    ("oiseau + nuit", "hibou"), ("neige + maison + glace", "igloo"), ("guerrier + Japon + sabre", "samouraï"),
    ("reptile + géant + préhistoire", "dinosaure"), ("pain + viande + américain", "hamburger"),
]

def rank(W, formula, target, scope):
    ops, sign = [], 1
    for tok in formula.replace(" - ", " @- ").replace(" + ", " @+ ").split(" @"):
        tok = tok.strip()
        if tok[:1] in "+-" and tok[1:2] == " ":
            sign, tok = (1 if tok[0] == "+" else -1), tok[2:]
        ops.append((sign, index[fold(tok)]))
        sign = 1
    t = index[fold(target)]
    r = sum(s * W[i] for s, i in ops)
    s_all = W @ (r / np.linalg.norm(r))
    st = s_all[t]
    cand = np.where(s_all > st)[0]
    n = 0
    for j in cand:
        if scope is not None and not scope[j]:
            continue
        if any(morph_related(folded[j], folded[i]) for _, i in ops):
            continue
        n += 1
    return n + 1

rows = []
for f, tgt in BENCH:
    try:
        t = index[fold(tgt)]
    except KeyError:
        continue
    try:
        same = is_ent if is_ent[t] else ~is_ent
        rows.append((f, tgt, bool(is_ent[t]), rank(W0, f, tgt, None), rank(Wc, f, tgt, None), rank(W0, f, tgt, same)))
    except KeyError as e:
        print("   missing word", e, "in", f)
print()
for f, tgt, ent, a, b, c in rows:
    print(f"  {f:52s} = {tgt:16s} | base #{a:<5d} centred #{b:<5d} same-class #{c}")
for label, sel in (("ENTITY targets", True), ("WORD targets", False)):
    sub = [r for r in rows if r[2] == sel]
    print(f"\n{label} ({len(sub)} formulas)")
    for name, col in (("base", 3), ("centred", 4), ("same-class", 5)):
        v = np.array([r[col] for r in sub])
        print(f"  {name:11s} #1 {np.mean(v == 1) * 100:3.0f}% · top 3 {np.mean(v <= 3) * 100:3.0f}% · top 10 {np.mean(v <= 10) * 100:3.0f}% · median #{int(np.median(v))}")
