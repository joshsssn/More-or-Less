"""Pull the Wikipedia2Vec vectors of our own dictionary entries (words and Wikipedia entities).

    python w2v_align.py fr   ->  cache/w2v/emb_fr.npy (N x 300, zero rows where nothing matched)
"""
import bz2
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import fold  # noqa: E402

lang = sys.argv[1] if len(sys.argv) > 1 else "fr"
CACHE = Path(__file__).resolve().parent.parent / "cache"
vocab = json.loads((CACHE / f"vocab_{lang}.json").read_text(encoding="utf-8"))
want = {fold(w["w"]): i for i, w in enumerate(vocab)}
N = len(vocab)
word_vec, ent_vec = {}, {}
t0 = time.time()
with bz2.open(CACHE / "w2v" / f"{lang}wiki_300d.txt.bz2", "rt", encoding="utf-8") as f:
    total, dim = map(int, f.readline().split())
    for n, line in enumerate(f):
        if n % 100000 == 0:
            print(f"  {n}/{total} lines ({100 * n / total:.0f}%) · {len(word_vec)} words, {len(ent_vec)} entities matched "
                  f"· {time.time() - t0:.0f}s", flush=True)
        tok, rest = line.split(" ", 1)
        if tok.startswith("ENTITY/"):
            key, store = fold(tok[7:].replace("_", " ")), ent_vec
        else:
            key, store = fold(tok), word_vec
        if key in want and key not in store:   # file is sorted by frequency: first hit = most common form
            store[key] = np.fromstring(rest, dtype=np.float32, sep=" ")
emb = np.zeros((N, dim), dtype=np.float32)
src = []
for i, w in enumerate(vocab):
    k = fold(w["w"])
    first, second = (ent_vec, word_vec) if w["kind"] == "ent" else (word_vec, ent_vec)
    v = first.get(k)
    tag = "own"
    if v is None:
        v, tag = second.get(k), "other"
    if v is None:
        tag = "missing"
    else:
        emb[i] = v
    src.append(tag)
np.save(CACHE / "w2v" / f"emb_{lang}.npy", emb)
(CACHE / "w2v" / f"src_{lang}.json").write_text(json.dumps(src), encoding="utf-8")
for kind in ("lex", "ent"):
    idx = [i for i, w in enumerate(vocab) if w["kind"] == kind]
    miss = [vocab[i]["w"] for i in idx if src[i] == "missing"]
    print(f"{kind}: {len(idx)} entries, {len(miss)} missing ({100 * len(miss) / len(idx):.1f}%) · "
          f"{sum(src[i] == 'other' for i in idx)} taken from the other table")
    print("   missing e.g.:", ", ".join(miss[:40]))
cur = [vocab[i]["w"] for i, w in enumerate(vocab) if w.get("curated") and src[i] == "missing"]
print(f"curated icons missing: {len(cur)} ->", ", ".join(cur[:80]))
