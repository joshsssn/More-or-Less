"""Test de faisabilité — étape 1 : mini-vocabulaire FR + embeddings.

Usage : python spike_embed.py [--model Qwen/Qwen3-Embedding-0.6B] [--n 25000]
Produit cache/spike/words.json et cache/spike/emb.npy
"""
import argparse
import csv
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
OUT = CACHE / "spike"

PROMPT = (
    "Instruct: Represent the core semantic meaning, properties, and cultural "
    "attributes of this concept or entity.\nQuery: {}"
)

ENTITIES = """
Dark Vador|Harry Potter|Tour Eiffel|Napoléon|Japon|Moyen Âge|Sabre laser|Guerre des Étoiles|
Batman|Superman|Spider-Man|Mickey Mouse|Astérix|Tintin|Pikachu|Mario|Zelda|Shrek|Gandalf|
Sherlock Holmes|James Bond|Indiana Jones|Dracula|Frankenstein|Zorro|Robin des Bois|Tarzan|
Le Seigneur des Anneaux|Star Wars|Titanic|Matrix|Jurassic Park|Game of Thrones|Les Simpson|
France|Paris|Londres|Angleterre|Allemagne|Berlin|Italie|Rome|Espagne|Madrid|Chine|Pékin|Tokyo|
États-Unis|New York|Russie|Moscou|Égypte|Brésil|Inde|Australie|Canada|Mexique|Afrique|Europe|
Asie|Amérique|Antarctique|Hollywood|Las Vegas|Venise|Athènes|Grèce|Sahara|Amazonie|Himalaya|
Everest|Atlantique|Pacifique|Méditerranée|Seine|Nil|Lune|Mars|Jupiter|Saturne|Soleil|Voie lactée|
Jules César|Cléopâtre|Louis XIV|Jeanne d'Arc|Charlemagne|Einstein|Léonard de Vinci|Mozart|
Beethoven|Picasso|Van Gogh|Shakespeare|Victor Hugo|Molière|Marie Curie|Newton|Darwin|Galilée|
Christophe Colomb|Gandhi|Elvis Presley|Michael Jackson|Les Beatles|Charlie Chaplin|Walt Disney|
Révolution française|Première Guerre mondiale|Seconde Guerre mondiale|Renaissance|Préhistoire|
Empire romain|Antiquité|Guerre froide|Jeux olympiques|Coupe du monde|Tour de France|
Père Noël|Noël|Halloween|Pâques|Jésus|Bouddha|Zeus|Thor|Hercule|Pharaon|Viking|Samouraï|Ninja|
Google|Internet|Facebook|YouTube|Apple|Microsoft|Nintendo|Lego|Coca-Cola|McDonald's|Ferrari|
Mona Lisa|Statue de la Liberté|Big Ben|Colisée|Pyramide de Gizeh|Grande Muraille de Chine|
Arc de Triomphe|Château de Versailles|Notre-Dame de Paris|Mont Blanc|Louvre|Pokémon|Minecraft|
Football|Rugby|Tennis|Basket-ball|Formule 1|Rock and roll|Jazz|Hip-hop|Bande dessinée|
Science-fiction|Intelligence artificielle|Trou noir|Big Bang|Dinosaure|Tyrannosaure|ADN
""".replace("\n", "").split("|")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("œ", "oe").replace("æ", "ae"))
    return "".join(c for c in s if not unicodedata.combining(c))


def build_vocab(n: int):
    freq, pos = {}, {}
    with open(CACHE / "Lexique383.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cg = row["cgram"]
            if cg not in ("NOM", "ADJ", "VER"):
                continue
            lem = row["lemme"]
            if len(lem) < 3 or not lem.isalpha():
                continue
            fr = float(row["freqlemfilms2"] or 0) + float(row["freqlemlivres"] or 0)
            key = (lem, cg)
            freq[key] = max(freq.get(key, 0.0), fr)
    best = {}
    for (lem, cg), fr in freq.items():
        if lem not in best or fr > best[lem][0]:
            best[lem] = (fr, cg)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:n]
    words = [{"w": w, "pos": cg, "freq": fr} for w, (fr, cg) in ranked]
    seen = {fold(x["w"]) for x in words}
    for e in ENTITIES:
        e = e.strip()
        if e and fold(e) not in seen:
            seen.add(fold(e))
            words.append({"w": e, "pos": "ENT", "freq": 0.0})
    return words


@torch.inference_mode()
def embed(texts, model_name, batch_size):
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).cuda().eval()
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = [PROMPT.format(t) for t in texts[i : i + batch_size]]
        b = tok(chunk, padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda")
        h = model(**b).last_hidden_state[:, -1].float()
        h = torch.nn.functional.normalize(h, dim=-1)
        out.append(h.cpu().numpy())
        if (i // batch_size) % 40 == 0:
            print(f"  {i}/{len(texts)}", flush=True)
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--n", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    words = build_vocab(a.n)
    print(len(words), "entrées ;", sum(w["pos"] == "ENT" for w in words), "entités")
    (OUT / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    emb = embed([w["w"] for w in words], a.model, a.batch)
    assert np.isfinite(emb).all(), "NaN dans les embeddings (fp16 ?)"
    np.save(OUT / "emb.npy", emb)
    print("ok", emb.shape)
