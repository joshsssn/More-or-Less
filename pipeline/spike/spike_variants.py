"""Test de faisabilité — étape 3 : comparer des variantes d'embedding sur
(a) un banc de formules intuitives, (b) la fuite orthographique.

Usage : python spike_variants.py --variants plan,fr_def,multi [--model ...] [--n 15000]
Chaque variante est mise en cache dans cache/spike/var_<tag>.npy ; progression dans le terminal.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent))
from spike_embed import OUT, build_vocab, fold  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent.parent))
from common import fold as cfold, morph_related  # noqa: E402

FAMILY = False
POOL = "last"

PLAN = ("Instruct: Represent the core semantic meaning, properties, and cultural "
        "attributes of this concept or entity.\nQuery: {}")
VARIANTS = {
    # prompt imposé par le plan
    "plan": [PLAN],
    # aucun prompt
    "bare": ["{}"],
    "e5": ["query: {}"],
    # consigne explicite : sens, pas orthographe
    "sense": ["Instruct: Given a French word or named entity, represent what it means and what it "
              "is associated with. Ignore its spelling and pronunciation.\nQuery: {}"],
    "sense2": ["Instruct: Given a concept (a French word or a named entity), represent the concept itself: "
               "its meaning, category, typical properties and what people associate with it. The spelling, "
               "letters and sound of the word are irrelevant.\nQuery: {}"],
    "sense_fr": ["Instruct: Étant donné un mot français ou une entité nommée, représente ce qu'il signifie et ce "
                 "à quoi il est associé. Ignore son orthographe et sa prononciation.\nQuery: {}"],
    "assoc": ["Instruct: Given a concept, retrieve the other concepts a person would associate with it (same "
              "theme, attributes, context), regardless of how the words are spelled.\nQuery: {}"],
    "msense": ["Instruct: Given a French word or named entity, represent what it means and what it "
               "is associated with. Ignore its spelling and pronunciation.\nQuery: {}",
               "Instruct: Given a concept (a French word or a named entity), represent the concept itself: "
               "its meaning, category, typical properties and what people associate with it. The spelling, "
               "letters and sound of the word are irrelevant.\nQuery: {}",
               "Instruct: Given a concept, retrieve the other concepts a person would associate with it (same "
               "theme, attributes, context), regardless of how the words are spelled.\nQuery: {}"],
    # mise en contexte définitionnelle en français
    "fr_def": ["Instruct: Represent the meaning of the concept being defined.\n"
               "Query: Définition et signification du concept « {} » : ce que c'est, à quoi cela fait penser."],
    # moyenne de plusieurs formulations (lisse la forme de surface)
    "multi": [PLAN,
              "Instruct: Represent the meaning of the concept being defined.\n"
              "Query: Définition et signification du concept « {} » : ce que c'est, à quoi cela fait penser.",
              "Instruct: Retrieve concepts semantically related to the given concept.\nQuery: le concept de {}",
              "Instruct: Represent the topic and associations of this entry.\nQuery: {} (article d'encyclopédie)"],
}

# (termes positifs, termes négatifs, réponse attendue)
BENCH = [
    (["roi", "femme"], ["homme"], "reine"), (["oncle", "femme"], ["homme"], "tante"),
    (["Paris", "Japon"], ["France"], "Tokyo"), (["Paris", "Italie"], ["France"], "Rome"),
    (["Paris", "Allemagne"], ["France"], "Berlin"), (["père", "femme"], ["homme"], "mère"),
    (["père", "espace", "méchant"], [], "Dark Vador"), (["sang", "nuit", "dent"], [], "vampire"),
    (["magie", "homme", "vieux"], [], "sorcier"), (["magie", "école", "garçon"], [], "Harry Potter"),
    (["fer", "Paris", "monument"], [], "Tour Eiffel"), (["empereur", "France", "guerre"], [], "Napoléon"),
    (["bateau", "glace", "naufrage"], [], "Titanic"), (["médecin", "animal"], [], "vétérinaire"),
    (["souris", "dessin", "oreille"], [], "Mickey Mouse"), (["montagne", "feu"], [], "volcan"),
    (["mer", "voleur", "bateau"], [], "pirate"), (["cheval", "rayure"], [], "zèbre"),
    (["hiver", "cadeau", "barbe"], [], "Père Noël"), (["espion", "Angleterre", "film"], [], "James Bond"),
    (["détective", "Londres", "pipe"], [], "Sherlock Holmes"), (["jaune", "électricité", "souris"], [], "Pikachu"),
    (["reptile", "géant", "préhistoire"], [], "dinosaure"), (["Égypte", "roi", "pyramide"], [], "Pharaon"),
    (["chauve-souris", "héros", "nuit"], [], "Batman"), (["araignée", "héros"], [], "Spider-Man"),
    (["eau", "froid"], [], "glace"), (["eau", "ciel"], [], "pluie"), (["nuit", "ciel", "lumière"], [], "étoile"),
    (["guerrier", "Japon", "sabre"], [], "Samouraï"), (["guerrier", "nord", "bateau"], [], "Viking"),
    (["peinture", "sourire", "Louvre"], [], "Mona Lisa"), (["pomme", "gravité", "savant"], [], "Newton"),
    (["musique", "roi", "Amérique"], [], "Elvis Presley"), (["plombier", "jeu", "champignon"], [], "Mario"),
    (["singe", "jungle", "homme"], [], "Tarzan"), (["ogre", "vert", "marais"], [], "Shrek"),
    (["chat", "sauvage", "rayure"], [], "tigre"), (["pain", "viande", "américain"], [], "hamburger"),
    (["oiseau", "nuit"], [], "hibou"), (["désert", "bosse", "animal"], [], "chameau"),
    (["musique", "piano", "sourd"], [], "Beethoven"), (["neige", "maison", "glace"], [], "igloo"),
    (["sport", "ballon", "pied"], [], "Football"), (["roi", "soleil", "Versailles"], [], "Louis XIV"),
]


@torch.inference_mode()
def embed(model, tok, texts, templates, batch, tag):
    acc = None
    for ti, tpl in enumerate(templates):
        out, t0 = [], time.time()
        for i in range(0, len(texts), batch):
            b = tok([tpl.format(t) for t in texts[i:i + batch]], padding=True, truncation=True,
                    max_length=128, return_tensors="pt").to("cuda")
            hs = model(**b).last_hidden_state.float()
            if POOL == "mean":
                m = b["attention_mask"].unsqueeze(-1).float()
                h = (hs * m).sum(1) / m.sum(1)
            else:
                h = hs[:, -1]
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
            done = min(i + batch, len(texts))
            if (i // batch) % 10 == 0 or done == len(texts):
                rate = done / max(time.time() - t0, 1e-6)
                print(f"\r  [{tag}] formulation {ti + 1}/{len(templates)} : {done}/{len(texts)} "
                      f"({rate:.0f} mots/s, reste ~{(len(texts) - done) / rate:.0f}s)   ", end="", flush=True)
        e = torch.cat(out)
        acc = e if acc is None else acc + e
    print()
    return torch.nn.functional.normalize(acc, dim=-1).numpy().astype(np.float32)


def post(raw, dim, drop):
    x = raw - raw.mean(0)
    x = PCA(n_components=dim + drop, random_state=0).fit_transform(x)[:, drop:]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return torch.tensor(x, device="cuda")


def evaluate(W, names, folded, idx, common):
    N = len(names)
    # (a) banc intuitif : rang de la réponse attendue, opérandes exclus
    rk, miss = [], []
    for pos, neg, ans in BENCH:
        try:
            ids = [idx[fold(w)] for w in pos + neg]
            t = idx[fold(ans)]
        except KeyError as e:
            miss.append(str(e))
            continue
        r = sum(W[idx[fold(w)]] for w in pos) - sum(W[idx[fold(w)]] for w in neg)
        s = torch.nn.functional.normalize(r, dim=0) @ W.T
        s[ids] = -9
        if FAMILY:  # masque aussi les dérivés des opérandes (plombier → plomberie)
            for j in s.topk(400).indices.tolist():
                if j != t and any(morph_related(cfold(names[j]), cfold(names[i])) for i in ids):
                    s[j] = -9
        rk.append((int((s > s[t]).sum()) + 1, " + ".join(pos) + "".join(f" - {n}" for n in neg), ans,
                   ", ".join(names[j] for j in s.topk(4).indices.tolist())))
    r = np.array([x[0] for x in rk])
    # (b) fuite orthographique : part des 10 plus proches voisins partageant les 3 premières
    # lettres mais PAS les 5 premières (donc pas la même famille de mots)
    S = W[common] @ W.T
    nb = S.topk(11).indices[:, 1:].tolist()
    leak = fam = 0
    for i, row in zip(common, nb):
        a = folded[i]
        for j in row:
            b = folded[j]
            if a[:3] == b[:3]:
                if a[:5] == b[:5]:
                    fam += 1
                else:
                    leak += 1
    tot = len(common) * 10
    return r, rk, 100 * leak / tot, 100 * fam / tot, miss


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--variants", default="plan,bare,sense,fr_def,multi")
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--dims", default="256")
    ap.add_argument("--drops", default="0,2,8")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--pool", default="last", choices=["last", "mean"])
    ap.add_argument("--detail", default="")
    a = ap.parse_args()

    globals()["POOL"] = a.pool
    words = build_vocab(a.n)
    names = [w["w"] for w in words]
    for _, _, ans in BENCH:  # s'assurer que les réponses attendues existent
        if fold(ans) not in {fold(n) for n in names}:
            names.append(ans)
    folded = [fold(n) for n in names]
    idx = {f: i for i, f in enumerate(folded)}
    common = list(range(300, 3300))
    mtag = a.model.split("/")[-1].replace("Qwen3-Embedding-", "q") + ("-4bit" if a.four_bit else "")
    print(f"{len(names)} entrées, modèle {a.model}")

    model = tok = None
    results = []
    for v in a.variants.split(","):
        path = OUT / f"var_{mtag}_{v}_{len(names)}.npy"
        if path.exists():
            raw = np.load(path)
        else:
            if model is None:
                from transformers import AutoModel, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
                if a.four_bit:
                    from transformers import BitsAndBytesConfig
                    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                             bnb_4bit_compute_dtype=torch.bfloat16)
                    model = AutoModel.from_pretrained(a.model, quantization_config=cfg, device_map={"": 0}).eval()
                else:
                    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
                print(f"  VRAM utilisée : {torch.cuda.memory_allocated() / 2**30:.2f} Go")
            raw = embed(model, tok, names, VARIANTS[v], a.batch, v)
            assert np.isfinite(raw).all()
            np.save(path, raw)
        for dim in [int(d) for d in a.dims.split(",")]:
            for drop in [int(d) for d in a.drops.split(",")]:
                W = post(raw, dim, drop)
                r, rk, leak, fam, miss = evaluate(W, names, folded, idx, common)
                globals()["FAMILY"] = True
                r2 = evaluate(W, names, folded, idx, common)[0]
                globals()["FAMILY"] = False
                print(f"  {mtag:10s} {v:7s} dim={dim} drop={drop:<2d} | dérivés des opérandes masqués → #1 : "
                      f"{np.mean(r2 == 1) * 100:4.0f}% | top 5 : {np.mean(r2 <= 5) * 100:4.0f}% | top 20 : "
                      f"{np.mean(r2 <= 20) * 100:4.0f}% | rang médian #{int(np.median(r2))}", flush=True)
                results.append((v, dim, drop, r, leak, fam))
                print(f"  {mtag:10s} {v:7s} dim={dim} drop={drop:<2d} | attendu en #1 : {np.mean(r == 1) * 100:4.0f}% "
                      f"| top 5 : {np.mean(r <= 5) * 100:4.0f}% | top 20 : {np.mean(r <= 20) * 100:4.0f}% "
                      f"| rang médian #{int(np.median(r)):<4d} | fuite ortho {leak:4.1f}% (famille {fam:4.1f}%)", flush=True)
                if a.detail and f"{v}:{dim}:{drop}" == a.detail:
                    for rank, f, ans, top in sorted(rk):
                        print(f"      #{rank:<5d} {f:34s} = {ans:16s} | obtenu : {top}")
                if miss:
                    print("   absents :", miss)
