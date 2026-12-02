"""Test de faisabilité — Wikipedia2Vec (mots + entités Wikipédia dans le même espace).

Usage : python spike_w2v.py [--lines 800000] [--ents 20000] [--n 15000]
"""
import argparse
import bz2
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from spike_embed import CACHE, build_vocab, fold  # noqa: E402
from spike_variants import BENCH, evaluate, post  # noqa: E402

SRC = CACHE / "w2v" / "frwiki_300d.txt.bz2"
OUTW = CACHE / "spike_w2v"


def load(max_lines, max_ents, n_words):
    lemmas = {w["w"] for w in build_vocab(n_words) if w["pos"] != "ENT"}
    words, ents, t0 = {}, {}, time.time()
    with bz2.open(SRC, "rt", encoding="utf-8") as f:
        total, dim = map(int, f.readline().split())
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            if i % 20000 == 0:
                print(f"\r  lecture {i}/{max_lines} lignes ({i / max(time.time() - t0, 1e-6):.0f}/s) "
                      f"— {len(words)} mots, {len(ents)} entités ", end="", flush=True)
            tok, rest = line.split(" ", 1)
            if tok.startswith("ENTITY/"):
                title = tok[7:].replace("_", " ")
                if len(ents) >= max_ents or "(" in title or ":" in title or len(title.split()) > 3 \
                        or len(title) < 3 or any(c.isdigit() for c in title):
                    continue
                ents[title] = np.fromstring(rest, dtype=np.float32, sep=" ")
            elif tok in lemmas:
                words[tok] = np.fromstring(rest, dtype=np.float32, sep=" ")
    print()
    return words, ents


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=800000)
    ap.add_argument("--ents", type=int, default=20000)
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    OUTW.mkdir(parents=True, exist_ok=True)
    cache = OUTW / f"raw_{a.lines}_{a.ents}_{a.n}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        names, kinds, raw = list(z["names"]), list(z["kinds"]), z["raw"]
    else:
        words, ents = load(a.lines, a.ents, a.n)
        names, kinds, vecs, seen = [], [], [], {}
        # une entité et un mot de même forme (« Football » / « football ») : on fusionne
        for title, v in ents.items():
            seen[fold(title)] = len(names)
            names.append(title); kinds.append("ENT"); vecs.append(v / np.linalg.norm(v))
        for w, v in words.items():
            v = v / np.linalg.norm(v)
            j = seen.get(fold(w))
            if j is None:
                seen[fold(w)] = len(names)
                names.append(w); kinds.append("MOT"); vecs.append(v)
            else:
                vecs[j] = vecs[j] + v
                names[j] = w if kinds[j] == "ENT" and names[j].lower() == w else names[j]
        raw = np.stack(vecs).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        np.savez(cache, names=np.array(names, dtype=object), kinds=np.array(kinds, dtype=object), raw=raw)
    folded = [fold(n) for n in names]
    idx = {f: i for i, f in enumerate(folded)}
    print(f"{len(names)} entrées ({kinds.count('ENT')} entités)")
    for probe in ["Dark Vador", "Harry Potter", "Tour Eiffel", "Père Noël", "Pikachu", "Mickey Mouse", "Shrek", "reine"]:
        print(f"   {probe:14s}: {'présent' if fold(probe) in idx else 'ABSENT'}")
    common = [i for i, k in enumerate(kinds) if k == "MOT"][300:3300]
    (OUTW / "words.json").write_text(json.dumps(
        [{"w": n, "pos": "ENT" if k == "ENT" else "NOM", "freq": 0.0} for n, k in zip(names, kinds)],
        ensure_ascii=False), encoding="utf-8")
    np.save(OUTW / "emb.npy", raw)

    variants = {"brut": torch.tensor(raw, device="cuda")}
    c = raw - raw.mean(0)
    variants["centré"] = torch.tensor(c / np.linalg.norm(c, axis=1, keepdims=True), device="cuda")
    for drop in (0, 2, 5):
        variants[f"pca256 drop={drop}"] = post(raw, 256, drop)
    for tag, W in variants.items():
        r, rk, leak, fam, miss = evaluate(W, names, folded, idx, common)
        print(f"  w2v {tag:16s} | attendu en #1 : {np.mean(r == 1) * 100:4.0f}% | top 5 : {np.mean(r <= 5) * 100:4.0f}% "
              f"| top 20 : {np.mean(r <= 20) * 100:4.0f}% | rang médian #{int(np.median(r)):<4d} "
              f"| fuite ortho {leak:4.1f}% (famille {fam:4.1f}%) | {len(r)}/{len(BENCH)} formules", flush=True)
        if a.detail and tag in ("brut", "pca256 drop=0"):
            for rank, f, ans, top in sorted(rk):
                print(f"      #{rank:<5d} {f:34s} = {ans:16s} | obtenu : {top}")
        if miss and tag == "brut":
            print("   absents :", sorted(set(miss)))
