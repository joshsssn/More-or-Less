"""Build the three starting tables, all N x 256 with unit rows.

    python spike/make_tables.py cache/tables/<chosen qwen table>.npy

  A_qwen    the Qwen table chosen after looking inside the model
  B_w2v     Wikipedia2Vec, aligned on our dictionary. Entries it lacks (compound words, some icons)
            are filled in by a linear map from the Qwen space, fitted on the entries both know.
  C_fusion  both vectors of each entry side by side, then reduced to 256 dimensions
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent))
from bench_rules import unit  # noqa: E402

CACHE = Path(__file__).resolve().parent.parent / "cache"
T = CACHE / "tables"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1])
    A = unit(np.load(src).astype(np.float32))
    shutil.copy(src, T / "A_qwen.npy")
    vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))

    raw = np.load(CACHE / "w2v" / "emb_fr.npy")
    valid = np.linalg.norm(raw, axis=1) > 0
    w = raw - raw[valid].mean(0)
    w[valid] = unit(w[valid])
    # fill the gaps: predict the Wikipedia2Vec vector of a missing entry from its Qwen vector
    ridge = Ridge(alpha=1.0).fit(A[valid], w[valid])
    held = np.random.default_rng(0).permutation(np.where(valid)[0])[:1500]
    fit = Ridge(alpha=1.0).fit(np.delete(A, held, axis=0)[np.delete(valid, held)], np.delete(w, held, axis=0)[np.delete(valid, held)])
    pred = unit(fit.predict(A[held]))
    print(f"Wikipedia2Vec: {(~valid).sum()} entries missing out of {len(vocab)} · imputation quality on 1,500 known "
          f"entries: mean cosine {float(np.mean(np.sum(pred * w[held], axis=1))):.2f}")
    w[~valid] = unit(ridge.predict(A[~valid]))
    B = unit(PCA(256, random_state=0).fit_transform(w - w.mean(0)))
    np.save(T / "B_w2v.npy", B.astype(np.float32))

    both = np.hstack([A, unit(w)])
    C = unit(PCA(256, random_state=0).fit_transform(both - both.mean(0)))
    np.save(T / "C_fusion.npy", C.astype(np.float32))
    json.dump({"missing_in_w2v": [vocab[i]["w"] for i in np.where(~valid)[0]]},
              open(T / "w2v_missing.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("tables written:", ", ".join(p.name for p in sorted(T.glob("[ABC]_*.npy"))))
