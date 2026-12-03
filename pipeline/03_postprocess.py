"""Step 3 — Turn raw embeddings into the static pack the browser downloads.

    python 03_postprocess.py --lang fr

1. Isotropy: mean-centre, PCA to 256 dimensions, re-normalise. Raw LLM embeddings sit in a narrow
   cone (two random words already have a cosine around 0.4); centring removes that shared
   component so that sums and differences of vectors mean something.
2. Quantisation: each unit vector is scaled by its own peak and stored as int8 (1 byte per
   dimension). The engine re-normalises on load, so dot products stay cosine similarities.
3. Targets: pick concrete, well-known entries, then keep only those a player can actually reach
   under the game rules (taboo words excluded), and derive a par from how dense the solutions are.

Outputs: web/public/data/<lang>/vectors.bin.gz, vocab.json.gz and an entry in manifest.json.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

from common import fold, morph_related

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATA = ROOT.parent / "web" / "public" / "data"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Seeds for a linear "concreteness" probe: targets should be things you can picture.
CONCRETE = {
    "fr": "chien chat cheval oiseau poisson arbre fleur montagne rivière maison château voiture bateau avion "
          "train épée couteau table chaise lit pomme pain fromage gâteau chapeau chaussure robe livre guitare "
          "piano ballon pont tour église forêt plage désert volcan lune soleil étoile roi reine soldat médecin "
          "pirate sorcier dragon robot fusée serpent lion éléphant requin araignée papillon neige pluie feu",
    "en": "dog cat horse bird fish tree flower mountain river house castle car boat plane train sword knife "
          "table chair bed apple bread cheese cake hat shoe dress book guitar piano ball bridge tower church "
          "forest beach desert volcano moon sun star king queen soldier doctor pirate wizard dragon robot "
          "rocket snake lion elephant shark spider butterfly snow rain fire",
}
ABSTRACT = {
    "fr": "chose façon manière raison moment question idée cas fait problème sens point effet rapport situation "
          "possibilité importance conséquence condition mesure niveau type sorte genre partie nombre "
          "résultat principe notion aspect élément facteur tendance contexte domaine démarche attitude "
          "avis opinion intention décision solution différence relation fonction système processus",
    "en": "thing way manner reason moment question idea case fact problem sense point effect report situation "
          "possibility importance consequence condition measure level type sort kind part number result "
          "principle notion aspect element factor tendency context domain approach attitude opinion intention "
          "decision solution difference relation function system process",
}


def log(msg):
    print(msg, flush=True)


def isotropy(m, n=20000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(m), (n, 2))
    return float(np.mean(np.sum(m[idx[:, 0]].astype(np.float32) * m[idx[:, 1]].astype(np.float32), axis=1)))


def ranks(W, R, t, ops, outside, mask_sim):
    """Rank of target `t` for each query row of R, under the rules of the game engine:

    - the target only competes with entries of its own category (`outside` masks the other one);
    - operands never count, and neither do their near-synonyms (cosine above `mask_sim` with a
      single operand), otherwise "sea + big + animal" answers "ocean, large" instead of "whale".
    """
    out = []
    for s in range(0, len(R), 1024):
        r = torch.nn.functional.normalize(R[s:s + 1024], dim=1)
        o = ops[s:s + 1024]
        sims = (r @ W.T).masked_fill(outside, -9.0)
        for k in range(o.shape[1]):
            near = (W[o[:, k]] @ W.T) > mask_sim
            near[:, t] = False
            sims = sims.masked_fill(near, -9.0)
        st = sims[:, t:t + 1]
        out.append((sims > st).sum(1) - (sims.gather(1, o) > st).sum(1) + 1)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["fr", "en"])
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--ban-k", type=int, default=5, help="number of taboo words around each target")
    ap.add_argument("--win-rank", type=int, default=5)
    ap.add_argument("--mask-sim", type=float, default=0.5,
                    help="results this close to a single operand are its near-synonyms and do not count")
    ap.add_argument("--pool", type=int, default=8000, help="operands a player plausibly thinks of")
    ap.add_argument("--nouns", type=int, default=900, help="common nouns kept as target candidates")
    ap.add_argument("--targets-from", default=None, help="vocab.json.gz of a previous pack whose target list is reused")
    ap.add_argument("--table", default=None,
                    help="ready-made N x dim table (e.g. a trained one): skips centring and PCA")
    ap.add_argument("--par-gold", type=float, default=0.17,
                    help="par = fewest words for which this share of plausible formulas reaches rank 1")
    ap.add_argument("--daily-density", type=float, default=0.3,
                    help="share of plausible 3-word formulas that must win for a target to be a daily")
    a = ap.parse_args()
    rng = random.Random(0)

    vocab = json.loads((CACHE / f"vocab_{a.lang}.json").read_text(encoding="utf-8"))
    names = [w["w"] for w in vocab]
    folded = [fold(n) for n in names]
    index = {f: i for i, f in enumerate(folded)}
    N = len(names)
    report = {"lang": a.lang, "entries": N, "dim": a.dim}

    # 1. isotropy --------------------------------------------------------------------------
    if a.table:
        x = np.load(a.table).astype(np.float32)
        assert x.shape == (N, a.dim), f"table {x.shape} does not match the dictionary ({N}, {a.dim})"
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        report["table"] = Path(a.table).name
        log(f"[{a.lang}] {N} entries · using table {Path(a.table).name} as is")
    else:
        raw = np.load(CACHE / f"emb_{a.lang}.npy").astype(np.float32)
        assert raw.shape[0] == N, "embeddings and vocabulary are out of sync: rerun 02_embed.py"
        report["raw_dim"] = int(raw.shape[1])
        report["mean_cosine_raw"] = isotropy(raw)
        x = raw - raw.mean(0)
        pca = PCA(n_components=a.dim, random_state=0).fit(x)
        report["variance_kept"] = float(pca.explained_variance_ratio_.sum())
        x = pca.transform(x)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        log(f"[{a.lang}] {N} entries · mean cosine of random pairs {report['mean_cosine_raw']:.3f} -> "
            f"{isotropy(x):.3f} · PCA keeps {100 * report['variance_kept']:.1f}% of the variance")
    report["mean_cosine_processed"] = isotropy(x)

    # 2. int8 quantisation ------------------------------------------------------------------
    q = np.round(127.0 * x / np.abs(x).max(1, keepdims=True)).astype(np.int8)
    deq = q.astype(np.float32)
    deq /= np.linalg.norm(deq, axis=1, keepdims=True)
    report["quantisation_cosine"] = float(np.mean(np.sum(deq * x, axis=1)))
    log(f"[{a.lang}] int8 quantisation: mean cosine with the float vectors {report['quantisation_cosine']:.5f}")
    W = torch.tensor(deq, device=DEV)  # exactly what the engine will see

    # 3. target candidates ------------------------------------------------------------------
    def seed_vec(text):
        ids = [index[fold(w)] for w in text.split() if fold(w) in index]
        return torch.nn.functional.normalize(W[ids].mean(0), dim=0)

    concreteness = (W @ seed_vec(CONCRETE[a.lang]) - W @ seed_vec(ABSTRACT[a.lang])).cpu().numpy()
    lex_rank, nouns = 0, []
    for i, w in enumerate(vocab):
        if w["kind"] != "lex":
            continue
        lex_rank += 1
        if w["pos"] == "NOM" and 150 <= lex_rank <= 6000 and len(w["w"]) >= 4 and "-" not in w["w"]:
            nouns.append(i)
    nouns = sorted(nouns, key=lambda i: -concreteness[i])[:a.nouns]
    curated = [i for i, w in enumerate(vocab) if w.get("curated")]
    candidates = list(dict.fromkeys(curated + nouns))
    if a.targets_from:
        # keep the target list of an existing pack: it is the list the player-style clues were written for
        import gzip as _gz
        old = json.loads(_gz.open(a.targets_from).read())
        candidates = [index[fold(old["words"][t["id"]])] for t in old["targets"] if fold(old["words"][t["id"]]) in index]
    log(f"[{a.lang}] {len(candidates)} target candidates ({len(curated)} curated icons, {len(nouns)} concrete nouns)")
    log(f"[{a.lang}] most concrete nouns: {', '.join(names[i] for i in nouns[:25])}")

    # 4. reachability and par ----------------------------------------------------------------
    # Names and expressions form a cluster of their own (two random names have a cosine around
    # 0.2, two random words around 0): a target is ranked among the entries of its own category.
    is_ent = torch.tensor([w["kind"] == "ent" for w in vocab], device=DEV)
    report["entities"] = int(is_ent.sum())
    ent_np, x_t = is_ent.cpu().numpy(), deq
    report["mean_cosine_names"] = isotropy(x_t[ent_np], seed=1)
    report["mean_cosine_words"] = isotropy(x_t[~ent_np], seed=2)
    log(f"[{a.lang}] {report['entities']} names and expressions · mean cosine name-name "
        f"{report['mean_cosine_names']:.3f}, word-word {report['mean_cosine_words']:.3f}")

    pool = torch.zeros(N, dtype=torch.bool, device=DEV)
    pool[:min(a.pool, N)] = True
    pool[curated] = True
    targets, t0, last = [], time.time(), 0.0
    stats = {"par": {}, "dropped": 0}
    for n_done, t in enumerate(candidates, 1):
        sims = W[t] @ W.T
        outside = is_ent != is_ent[t]
        family = torch.zeros(N, dtype=torch.bool, device=DEV)
        # cheap prefilter: only words sharing a 4-letter chunk or close in spelling can be family
        family[[j for j in range(N) if morph_related(folded[j], folded[t])]] = True
        free = sims.masked_fill(family, -9)
        taboo = free.topk(a.ban_k).indices
        banned = family.clone()
        banned[taboo] = True
        banned[t] = True
        allowed = pool & ~banned
        sa = sims.masked_fill(~allowed, -9)
        near = sa.topk(40).indices.tolist()
        wide = sa.topk(150).indices.tolist()

        best, example = {}, None
        for k, lim in ((2, 40), (3, 24), (4, 14)):
            ops = torch.tensor(list(itertools.combinations(near[:lim], k)), device=DEV)
            r = ranks(W, W[ops].sum(1), t, ops, outside, a.mask_sim)
            best[k] = int(r.min())
            if example is None and best[k] <= 3:
                # among strong solutions prefer the one built from the most common words
                good = (r <= 3).nonzero().flatten()
                pick = good[ops[good].max(1).values.argmin()]
                example = [[int(i), 1] for i in ops[pick].tolist()]
        density, gold = {}, {}
        for k in (2, 3, 4):
            ops = torch.tensor([rng.sample(wide, k) for _ in range(1500)], device=DEV)
            r = ranks(W, W[ops].sum(1), t, ops, outside, a.mask_sim)
            density[k] = float((r <= a.win_rank).float().mean())
            gold[k] = float((r == 1).float().mean())
        # par: how many words it takes before hitting rank 1 stops being a fluke
        par = next((k for k in (2, 3) if gold[k] >= a.par_gold), 4)
        reachable = min(best.values()) <= 3 and density[4] >= 0.01
        if reachable:
            # a daily target must be forgiving: plenty of plausible formulas win, and it reads well
            daily = density[3] >= a.daily_density and par <= 4 and len(names[t]) <= 22
            targets.append({"id": t, "par": par, "density": round(density[3], 4), "gold": round(gold[3], 4), "daily": daily,
                            "sol": example or []})
            stats["par"][par] = stats["par"].get(par, 0) + 1
        else:
            stats["dropped"] += 1
        if time.time() - last > 5 or n_done == len(candidates):
            last = time.time()
            rate = n_done / (last - t0)
            log(f"[{a.lang}] targets {n_done}/{len(candidates)} ({100 * n_done / len(candidates):.0f}%) · "
                f"{len(targets)} kept · about {(len(candidates) - n_done) / rate / 60:.1f} min left")
    report["targets"] = len(targets)
    report["daily_targets"] = sum(t["daily"] for t in targets)
    dens = np.array([t["density"] for t in targets])
    log(f"[{a.lang}] density of winning triples: quartiles "
        f"{np.percentile(dens, 25):.2f} / {np.percentile(dens, 50):.2f} / {np.percentile(dens, 75):.2f} · "
        f"{report['daily_targets']} targets qualify as daily (density >= {a.daily_density})")
    hard = sorted(targets, key=lambda x: x["density"])[:15]
    log(f"[{a.lang}] hardest kept targets: " + ", ".join(names[x["id"]] for x in hard))
    report["targets_dropped"] = stats["dropped"]
    report["par_distribution"] = {str(k): v for k, v in sorted(stats["par"].items())}
    log(f"[{a.lang}] {len(targets)} reachable targets, par distribution {report['par_distribution']}, "
        f"{stats['dropped']} dropped")
    for tgt in rng.sample(targets, min(12, len(targets))):
        log(f"    {names[tgt['id']]:24s} par {tgt['par']} · density {100 * tgt['density']:.0f}% · e.g. "
            + " + ".join(names[i] for i, _ in tgt["sol"]))

    # 5. write the pack ---------------------------------------------------------------------
    out = DATA / a.lang
    out.mkdir(parents=True, exist_ok=True)
    vec_bytes = q.tobytes()
    config = {"ban_k": a.ban_k, "ban_tau": 1.0, "win_rank": a.win_rank, "min_terms": 2, "max_terms": 6,
              "mask_sim": a.mask_sim}
    vocab_json = json.dumps({"lang": a.lang, "dim": a.dim, "n": N, "words": names, "targets": targets,
                             "entities": [i for i, w in enumerate(vocab) if w["kind"] == "ent"],
                             "config": config}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    build = hashlib.sha256(vec_bytes + vocab_json).hexdigest()[:12]
    for name, payload in (("vectors.bin.gz", vec_bytes), ("vocab.json.gz", vocab_json)):
        with open(out / name, "wb") as f:
            with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0) as g:
                g.write(payload)
    sizes = {n: (out / n).stat().st_size for n in ("vectors.bin.gz", "vocab.json.gz")}
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest[a.lang] = {"build": build, "n": N, "dim": a.dim, "targets": len(targets),
                        "daily": report["daily_targets"],
                        "bytes": sum(sizes.values())}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report["build"] = build
    report["download_bytes"] = sum(sizes.values())
    (CACHE / f"report_{a.lang}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[{a.lang}] pack {build}: vectors {sizes['vectors.bin.gz'] / 1e6:.1f} MB + vocabulary "
        f"{sizes['vocab.json.gz'] / 1e6:.2f} MB -> {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
