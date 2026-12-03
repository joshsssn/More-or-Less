"""Step 4 — Training data for the specialised embedding table: "clue words -> target" examples.

    python 04_build_definitions.py

For every dictionary entry we look for a short definition and keep the words of that definition
that are themselves in the dictionary:

    baleine: "Très grand mammifère marin..."   ->   grand + mammifère + marin  ->  baleine

- common words: French Wiktionary (dump cache/defs/frwiktionary.xml.bz2)
- names and expressions: first sentences of the French Wikipedia article (API, cached)

Output: cache/defs/examples_fr.json. Progress is printed one line every few seconds.
"""
import bz2
import csv
import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

from common import fold, morph_related

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DEFS = CACHE / "defs"
UA = {"User-Agent": "more-or-less-definitions/0.1 (educational word game)"}
MAX_SENSES = 5

# Words that show up in definitions without saying anything about the thing defined.
BOILERPLATE = set("""être avoir faire pouvoir aller dire devoir vouloir venir mettre prendre donner rendre servir
permettre appeler nommer désigner employer utiliser consister former constituer exister trouver situer relatif
propre action fait état manière façon sorte espèce type genre forme partie ensemble chose personne quelque
certain autre même tout plusieurs divers particulier général généralement souvent notamment principal
principalement également ainsi dont celui celle ceux lequel laquelle synonyme variante terme mot nom sens
usage figuré familier populaire vieilli rare anglais français france né mort premier second deuxième nouveau
ancien grand petit autre connu célèbre considérer devenir""".split())


def clean_wikitext(s: str) -> str:
    s = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>|<!--.*?-->", " ", s, flags=re.S)
    for _ in range(4):  # templates can be nested
        def keep(m):
            parts = m.group(1).split("|")
            name = parts[0].strip().lower()
            args = [p for p in parts[1:] if "=" not in p and p.strip() not in ("fr", "")]
            if name in ("lien", "l", "w", "ws", "pc", "petites capitales", "nom w pc"):
                return " ".join(args[:2])
            if name in ("lexique", "info lex"):  # domain labels are good clues: zoologie, musique...
                return " ".join(args)
            return " "
        s2 = re.sub(r"\{\{([^{}]*)\}\}", keep, s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"'{2,}|<[^>]+>", " ", s)
    return html.unescape(re.sub(r"\s+", " ", s)).strip()


def wiktionary(wanted):
    """Definitions of the wanted titles, from the French sections of the dump."""
    cache = DEFS / "wiktionary_fr_v2.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    out, title, keep, buf = {}, None, False, []
    t0, last, pages = time.time(), 0.0, 0
    path = DEFS / "frwiktionary.xml.bz2"
    size = path.stat().st_size
    with open(path, "rb") as raw, bz2.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("    <title>"):
                title = html.unescape(line[11:line.index("</title>")])
                keep = title in wanted
                buf = []
                pages += 1
                if time.time() - last > 5:
                    last = time.time()
                    frac = raw.tell() / size
                    eta = (last - t0) / max(frac, 1e-6) * (1 - frac) / 60
                    print(f"wiktionary {100 * frac:.1f}%  {pages} pages read · {len(out)}/{len(wanted)} entries found · "
                          f"about {eta:.1f} min left", flush=True)
            elif keep:
                buf.append(line)
                if "</text>" in line:
                    page = "".join(buf)
                    senses, related = french_senses(page), french_related(page)
                    if senses or related:
                        out[title] = {"senses": senses, "related": related}
                    keep = False
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def french_senses(text: str):
    m = re.search(r"==\s*\{\{langue\|fr\}\}\s*==(.*?)(?===\s*\{\{langue\||\Z)", text, flags=re.S)
    if not m:
        return []
    senses, skip = [], False
    for line in m.group(1).split("\n"):
        if line.startswith("==="):
            # inflected forms ("pluriel de...") carry no meaning of their own
            skip = "flexion" in line or not re.search(r"\{\{S\|(nom|adjectif|verbe|nom propre|locution)", line)
        elif not skip and re.match(r"#{1,2} ?[^#*:]", line):
            d = clean_wikitext(html.unescape(line.lstrip("# ")))
            if len(d) > 8:
                senses.append(d)
                if len(senses) >= MAX_SENSES:
                    break
    return senses


RELATED = ("synonymes", "quasi-synonymes", "hyperonymes", "hyponymes", "holonymes", "méronymes",
           "vocabulaire", "apparentés")


def french_related(text: str):
    """Words the dictionary lists as related in meaning: synonyms, broader and narrower terms,
    and the "related vocabulary" section. They are associations a player could think of."""
    m = re.search(r"==\s*\{\{langue\|fr\}\}\s*==(.*?)(?===\s*\{\{langue\||\Z)", text, flags=re.S)
    if not m:
        return []
    out, on = [], False
    for line in m.group(1).splitlines():
        if line.startswith("=="):
            on = any(f"S|{r}" in line for r in RELATED)
        elif on and line.startswith("*"):
            w = clean_wikitext(html.unescape(line.lstrip("* :")))
            w = re.sub(r"\(.*?\)", " ", w).strip(" ,;.")
            if 1 < len(w) < 40 and w not in out:
                out.append(w)
                if len(out) >= 30:
                    break
    return out


def wikipedia(titles, cache_name="wikipedia_fr.json"):
    """First sentences of the French Wikipedia article of each title."""
    cache = DEFS / cache_name
    out = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [t for t in titles if t not in out]
    for i in range(0, len(todo), 20):
        batch = todo[i:i + 20]
        params = {"action": "query", "format": "json", "prop": "extracts", "exintro": 1, "explaintext": 1,
                  "exsentences": 3, "exlimit": 20, "redirects": 1, "titles": "|".join(batch)}
        for attempt in range(8):
            r = requests.get("https://fr.wikipedia.org/w/api.php", params=params, headers=UA, timeout=60)
            if r.status_code == 200:
                break
            wait = float(r.headers.get("Retry-After") or 0) or 10 + 10 * attempt
            print(f"wikipedia: rate limited, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
        else:
            raise SystemExit("Wikipedia API unavailable, rerun later (answers so far are cached)")
        q = r.json().get("query", {})
        alias = {}
        for kind in ("normalized", "redirects"):
            for x in q.get(kind, []):
                alias[x["from"]] = x["to"]
        by_title = {p["title"]: p.get("extract", "") for p in q.get("pages", {}).values()}
        for t in batch:
            final = t
            for _ in range(3):
                final = alias.get(final, final)
            out[t] = by_title.get(final, "")
        cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"wikipedia ({cache_name}) {min(i + 20, len(todo))}/{len(todo)} articles", flush=True)
        time.sleep(1.0)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
    names = [w["w"] for w in vocab]
    folded = [fold(n) for n in names]
    index = {f: i for i, f in enumerate(folded)}
    multi = {f: i for f, i in index.items() if " " in f}
    max_n = max((f.count(" ") + 1 for f in multi), default=1)

    # inflected form -> lemma, from Lexique383 (most frequent reading wins)
    lemma_of, best = {}, {}
    with open(CACHE / "Lexique383.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["cgram"] not in ("NOM", "ADJ", "VER", "ADV"):
                continue
            fr = float(row["freqfilms2"] or 0) + float(row["freqlivres"] or 0)
            if fr >= best.get(row["ortho"], -1):
                best[row["ortho"]] = fr
                lemma_of[row["ortho"]] = row["lemme"]

    lex_titles = {w["w"] for w in vocab if w["kind"] == "lex"}
    ent_titles = [w["w"] for w in vocab if w["kind"] == "ent"]
    wikt = wiktionary(lex_titles)
    print(f"wiktionary: {len(wikt)}/{len(lex_titles)} common words have a definition", flush=True)
    wiki = wikipedia(ent_titles)
    print(f"wikipedia: {sum(bool(v) for v in wiki.values())}/{len(ent_titles)} names have an introduction", flush=True)
    # encyclopaedia articles describe common nouns in the words a player would use
    nouns = [w["w"] for w in vocab if w["kind"] == "lex" and w["pos"] == "NOM"]
    wiki_nouns = wikipedia([n.capitalize() for n in nouns], "wikipedia_nouns_fr.json")
    def usable(text):
        return bool(text) and not re.search(r"homonymie|peut désigner|peut faire référence|peut signifier|plusieurs sens", text[:300])
    print(f"wikipedia: {sum(usable(v) for v in wiki_nouns.values())}/{len(nouns)} common nouns have a usable article", flush=True)

    boiler = {fold(b) for b in BOILERPLATE}

    def clues_of(text, target):
        toks = [t for t in re.split(r"[^a-zàâäçéèêëîïôöùûüÿœæ0-9-]+", text.lower().replace("’", "'").replace("'", " ")) if t]
        ftoks = [fold(t) for t in toks]
        out, i = [], 0
        while i < len(toks):
            hit = None
            for n in range(min(max_n, len(toks) - i), 1, -1):  # longest name or expression first
                j = multi.get(" ".join(ftoks[i:i + n]))
                if j is not None:
                    hit, i = j, i + n
                    break
            if hit is None:
                lem = lemma_of.get(toks[i], toks[i])
                hit = index.get(fold(lem), index.get(ftoks[i]))
                if hit is not None and fold(names[hit]) in boiler:
                    hit = None
                i += 1
            if hit is not None and hit != target and hit not in out and not morph_related(folded[hit], folded[target]):
                out.append(hit)
        return out

    examples = []
    for i, w in enumerate(vocab):
        if w["kind"] == "lex":
            page = wikt.get(w["w"], {"senses": [], "related": []})
            for sense in page["senses"]:
                c = clues_of(sense, i)
                if len(c) >= 2:
                    examples.append({"t": i, "clues": c[:12], "src": "wiktionary"})
            c = clues_of(" . ".join(page["related"]), i)
            if len(c) >= 2:
                examples.append({"t": i, "clues": c[:16], "src": "related"})
            intro = wiki_nouns.get(w["w"].capitalize(), "") if w["pos"] == "NOM" else ""
            if usable(intro):
                c = clues_of(intro, i)
                if len(c) >= 3:
                    examples.append({"t": i, "clues": c[:16], "src": "wikipedia-noun"})
        else:
            intro = wiki.get(w["w"], "")
            c = clues_of(intro, i) if intro else []
            if len(c) >= 2:
                examples.append({"t": i, "clues": c[:16], "src": "wikipedia"})

    # a clue that appears in a large share of definitions says nothing: drop it everywhere
    df = Counter(c for e in examples for c in set(e["clues"]))
    too_common = {c for c, n in df.items() if n > 0.03 * len(examples)}
    for e in examples:
        e["clues"] = [c for c in e["clues"] if c not in too_common]
    examples = [e for e in examples if len(e["clues"]) >= 2]

    covered = {e["t"] for e in examples}
    kinds = Counter(vocab[t]["kind"] for t in covered)
    n_lex = sum(w["kind"] == "lex" for w in vocab)
    report = {
        "examples": len(examples),
        "by_source": dict(Counter(e["src"] for e in examples)),
        "entries_covered": len(covered),
        "common_words_covered": f"{kinds['lex']}/{n_lex}",
        "names_covered": f"{kinds['ent']}/{len(vocab) - n_lex}",
        "mean_clues": round(sum(len(e["clues"]) for e in examples) / len(examples), 2),
        "dropped_as_too_common": [names[c] for c in sorted(too_common, key=lambda c: -df[c])],
        "without_example": [names[i] for i in range(len(vocab)) if i not in covered][:400],
    }
    (DEFS / "examples_fr_v2.json").write_text(json.dumps({"examples": examples, "report": report}, ensure_ascii=False),
                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "without_example"}, ensure_ascii=False, indent=1))
    print("\nsamples:")
    import random
    for src in sorted(set(e["src"] for e in examples)):
        for e in random.Random(1).sample([e for e in examples if e["src"] == src], 8):
            print(f"   [{src:14s}] {' + '.join(names[c] for c in e['clues'][:8]):80s} -> {names[e['t']]}")
    print("DEFINITIONS DONE", flush=True)


if __name__ == "__main__":
    main()
