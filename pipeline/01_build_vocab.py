"""Étape 1 — Dictionnaire jouable d'une langue : lemmes courants + entités connues.

    python 01_build_vocab.py --lang fr
    python 01_build_vocab.py --lang en

Sources :
  - lemmes FR : Lexique383 (noms, adjectifs, verbes à l'infinitif), triés par fréquence ;
  - lemmes EN : wordfreq (fréquence) filtré par WordNet (formes de base uniquement) ;
  - entités   : articles Wikipédia les plus consultés, mois par mois depuis 2016
                (API Pageviews de Wikimedia), 1 à 3 mots, sans homonymie entre parenthèses.

Sortie : cache/vocab_<lang>.json, trié par popularité décroissante.
"""
import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from datetime import date
from pathlib import Path

import requests
from wordfreq import top_n_list, zipf_frequency

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
UA = {"User-Agent": "vecto-vocab-builder/0.1 (educational word game)"}
LEXIQUE_URL = "http://www.lexique.org/databases/Lexique383/Lexique383.tsv"

# Racines (formes sans accents) écartées du dictionnaire : vulgarité, sexe, insultes.
NSFW = {
    "fr": """porn sexe sexu bite couill salop putain pute encul nique niquer baise baiser chatte bordel merd
             connard connasse conne pede tapette negre negro youpin bougnoul viol pedophil inceste nazi
             branl ejacul orgasm penis vagin clitoris anus anal fellation sodom prostitu bondage fetich
             godemich masturb erotique erection testicule nichon cul chier pisse zob foutre gouine xxx onlyfans pornhub""".split(),
    "en": """porn sex fuck shit bitch cunt dick cock pussy asshole bastard slut whore nigger nigga faggot
             rape pedophil incest nazi wank ejaculat orgasm penis vagina clitoris anus anal fellatio sodom
             prostitut bondage fetish dildo masturbat erotic erection testicle boob tits cum piss xxx
             hentai onlyfans xvideos xhamster xnxx milf blowjob handjob""".split(),
}
# Racines autorisées malgré la liste ci-dessus (« analyse », « Sussex », « cocktail »…).
NSFW_OK = {
    "fr": "analys analog anatom sexagen culture cultiv culte culmin cuisin bitume conne connex connect connaiss "
          "connu baisser merdi calcul recul viole violet violon violen niquel discul acul macul ridicul "
          "particul vehicul circul articul specul bascul muscul minuscul majuscul crepuscul curieu".split(),
    "en": "analy analog anatom sussex essex middlesex wessex cockpit cocktail cockroach peacock hancock hitchcock "
          "dickens dickinson scum cumul cumber cucumber document circum cumin succumb incumb accum raper drape "
          "grape scrape therap title titan constitu institu substitu restitu pissarro shitake sexton "
          "analog canal banal anatom".split(),
}
# Foreign words that film subtitles leave in Lexique383: valid tokens, but not French.
FOREIGN_FR = set("""former supplier user miss man boy girl kid lady river baby short shooter sir offense gym hippo plain
charitable dope tap mile home infant investigation rider bomber junkie pope grief black trip out land speed deal team
shit die rabbi back drifter seller clean drugstore profitable hard about group tune flip corporation latrine british
off rush let blaze tilt golden saucer book favorite house spider dam philosopher gold barber penny exhibition party
jaffer light stater full caller porridge groin slave sherry vamp pager mob cracker taco devon class ive brick gluer
shilling quaker payable ruffian water cold city king queen mamma mammy daddy mister mistress darling honey love money
night day sweet good bad big little old new yes thanks please sorry hello bye boss lover sleeping ladies mme dames
salir saper proprio signor rai salve mas latte amante peso suave amigo duce piazza ponte para primer casa fiel carne
sono coi sana verso loco hombre palazzo volte campo miro grossi dirlo chi dona dico huerta jerez madre padre senor
mujer amor pater milady doña rex girls boys men women people world time life war dead death kill killer gun fire
ice sun moon sky sea wind rain snow tree dog cat bird fish horse wolf bear lion red blue green white brown
one two three first last next never always today tomorrow morning evening friend brother sister mother father son
daughter wife husband child children king-size the and with for you your his her our their this that what who""".split())

JUNK_TITLE = re.compile(
    r"^(liste|list|décès|deaths|naissance|births|portail|portal|wiki|main page|accueil|special|spécial|"
    r"cookie|index|search|recherche|undefined|null|404|http|www)\b|\.(com|org|net|fr|php|html)$|^\W|^\d",
    re.I,
)
STOP_EN = set("""the of and to in is it you that he was for on are with as his they be at have this from or
had by not but what some we can out other were all there when up your how said an each she which do their if will
about many then them would so these her him has more could did my no most who over than may been now any where
after only me our under very through just much before too does also such why went us again off away still should
between never while might both few those always often until got being upon without within among whose whom yet
ever yes else rather quite per via etc its into because here there's don't isn't""".split())


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("œ", "oe").replace("æ", "ae"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def is_nsfw(folded: str, lang: str) -> bool:
    for tok in folded.split():
        for root in NSFW[lang]:
            if tok.startswith(root) and not any(tok.startswith(ok) for ok in NSFW_OK[lang]):
                return True
    return False


def download(url: str, dest: Path):
    if dest.exists():
        return
    print(f"téléchargement de {url}")
    with requests.get(url, headers=UA, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, got = int(r.headers.get("Content-Length", 0)), 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                print(f"\r  {got / 1e6:.0f}/{total / 1e6:.0f} Mo", end="", flush=True)
    print()


def lexical_fr(n: int):
    path = CACHE / "Lexique383.tsv"
    download(LEXIQUE_URL, path)
    best = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pos = row["cgram"]
            if pos not in ("NOM", "ADJ", "VER"):
                continue
            lem = row["lemme"]
            if len(lem) < 3 or not re.fullmatch(r"[a-zàâäçéèêëîïôöùûüÿœæ]+(-[a-zàâäçéèêëîïôöùûüÿœæ]+)*", lem):
                continue
            films, books = float(row["freqlemfilms2"] or 0), float(row["freqlemlivres"] or 0)
            # moyenne géométrique : un mot doit exister à l'oral ET à l'écrit pour être « courant »
            score = (films + 0.05) ** 0.5 * (books + 0.05) ** 0.5
            if lem not in best or score > best[lem][0]:
                best[lem] = (score, pos)
    out = []
    for lem, (score, pos) in sorted(best.items(), key=lambda kv: -kv[1][0]):
        # les sous-titres de films laissent des mots anglais dans Lexique (« water », « man »)
        if zipf_frequency(lem, "en") - zipf_frequency(lem, "fr") > 1.2 and zipf_frequency(lem, "fr") < 3.6:
            continue
        if lem in FOREIGN_FR:
            continue
        out.append({"w": lem, "kind": "lex", "pos": pos})
        if len(out) >= n:
            break
    return out


def lexical_en(n: int):
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    def inflected(w):
        """True for plurals, conjugated verbs and comparatives whose base form is at least as common."""
        for p in ("n", "v", "a", "r"):
            # _morphy lists every base form, even when the inflected form is itself a WordNet entry
            bases = [b for b in wn._morphy(w, p) if b != w]
            base = max(bases, key=lambda b: zipf_frequency(b, "en"), default=None)
            if base and zipf_frequency(base, "en") >= zipf_frequency(w, "en") - 0.7:
                # « building », « painting », « teacher » : dérivés devenus des noms à part entière
                if p == "v" and w.endswith("ing") and any(s.name().startswith(w + ".n.") for s in wn.synsets(w, "n")):
                    continue
                return True
        return False

    out = []
    for w in top_n_list("en", 150000):
        if (len(w) < 3 and w not in ("go", "ox", "pi")) or not re.fullmatch(r"[a-z]+(-[a-z]+)*", w) or w in STOP_EN:
            continue
        pos = None
        for p, tag in (("n", "NOM"), ("a", "ADJ"), ("v", "VER")):
            syn = wn.synsets(w, pos=p)
            if syn and wn.morphy(w, p) == w:
                # écarte les noms propres (couverts par les entités) et les sigles
                if p == "n" and all(l.name()[0].isupper() for s in syn for l in s.lemmas() if l.name().lower() == w):
                    continue
                pos = tag
                break
        if pos is None or inflected(w):
            continue
        out.append({"w": w, "kind": "lex", "pos": pos})
        if len(out) >= n:
            break
    return out


def months(start=(2016, 1)):
    today = date.today()
    y, m = start
    while (y, m) < (today.year, today.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def entities(lang: str, n: int, min_months: int):
    cache = CACHE / "pageviews" / lang
    cache.mkdir(parents=True, exist_ok=True)
    views, seen_months = {}, {}
    todo = list(months())
    for i, (y, m) in enumerate(todo):
        path = cache / f"{y}-{m:02d}.json"
        if not path.exists():
            url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{lang}.wikipedia/"
                   f"all-access/{y}/{m:02d}/all-days")
            for attempt in range(10):
                r = requests.get(url, headers=UA, timeout=60)
                if r.status_code == 200:
                    path.write_text(r.text, encoding="utf-8")
                    break
                if r.status_code == 404:
                    path.write_text('{"items":[{"articles":[]}]}', encoding="utf-8")
                    break
                # 429 : l'API limite le débit, on attend ce qu'elle demande
                wait = float(r.headers.get("Retry-After") or 0) or 5 + 5 * attempt
                print(f"\r  consultations Wikipédia {lang} : {i}/{len(todo)} mois — débit limité, "
                      f"pause {wait:.0f}s ", end="", flush=True)
                time.sleep(wait)
            else:
                raise SystemExit(f"mois {y}-{m:02d} indisponible après 10 essais : relancer plus tard")
            time.sleep(1.0)
        print(f"\r  consultations Wikipédia {lang} : {i + 1}/{len(todo)} mois", end="", flush=True)
        for a in json.loads(path.read_text(encoding="utf-8"))["items"][0]["articles"]:
            title = a["article"].replace("_", " ")
            views[title] = views.get(title, 0) + a["views"]
            seen_months[title] = seen_months.get(title, 0) + 1
    print()
    merged = {}
    for title, v in views.items():
        if ":" in title or seen_months[title] < min_months:
            continue
        base = re.sub(r"\s*\([^)]*\)$", "", title).strip()
        if not base or JUNK_TITLE.search(base) or "(" in base or "/" in base:
            continue
        words = base.split()
        if not 1 <= len(words) <= 3 or len(base) < 3 or len(base) > 28:
            continue
        if re.search(r"\d{3,}", base) or not re.search(r"[A-Za-zÀ-ÿ]{2}", base):
            continue
        f = fold(base)
        if not f or is_nsfw(f, lang):
            continue
        if f in merged:
            keep = base if v > merged[f][1] else merged[f][0]
            merged[f] = (keep, v + merged[f][1], max(seen_months[title], merged[f][2]))
        else:
            merged[f] = (base, v, seen_months[title])
    # popularité durable d'abord : nombre de mois passés dans le top, puis total des vues
    ranked = sorted(merged.values(), key=lambda x: (-min(x[2], 60), -x[1]))[:n]
    return [{"w": w, "kind": "ent", "pos": "ENT", "views": v, "months": mo} for w, v, mo in ranked]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["fr", "en"])
    ap.add_argument("--lex", type=int, default=16000, help="nombre de lemmes courants")
    ap.add_argument("--ents", type=int, default=4000, help="nombre d'entités")
    ap.add_argument("--min-months", type=int, default=24,
                    help="une entité doit figurer dans le top mensuel au moins ce nombre de fois")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)

    lex = [w for w in (lexical_fr(a.lex * 2) if a.lang == "fr" else lexical_en(a.lex * 2))
           if not is_nsfw(fold(w["w"]), a.lang)][: a.lex]
    print(f"{len(lex)} lemmes ; exemples : {', '.join(w['w'] for w in lex[:12])} … "
          f"{', '.join(w['w'] for w in lex[-6:])}")
    ents = entities(a.lang, a.ents, a.min_months)
    print(f"{len(ents)} entités ; exemples : {', '.join(w['w'] for w in ents[:15])}")

    # Icônes choisies à la main (personnages, monuments, œuvres) : placées en tête des entités.
    curated_path = ROOT / f"curated_{a.lang}.txt"
    if curated_path.exists():
        known = {fold(w["w"]) for w in ents}
        curated = []
        for line in curated_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and fold(line) not in {fold(c["w"]) for c in curated}:
                curated.append({"w": line, "kind": "ent", "pos": "ENT", "curated": True})
        cf = {fold(c["w"]) for c in curated}
        ents = curated + [w for w in ents if fold(w["w"]) not in cf]
        print(f"{len(curated)} icônes ajoutées à la main ({len(cf - known)} absentes des pages les plus consultées)")

    # Fusion : popularité = rang relatif dans sa propre liste. Un mot présent des deux côtés
    # (« Football » / « football ») est gardé une fois, sous sa forme lexicale.
    by_fold = {}
    for lst in (lex, ents):
        for rank, w in enumerate(lst):
            w["score"] = rank / len(lst)
            f = fold(w["w"])
            if f in by_fold:
                by_fold[f]["score"] = min(by_fold[f]["score"], w["score"])
                by_fold[f]["also_ent"] = True
                by_fold[f]["curated"] = by_fold[f].get("curated") or w.get("curated", False)
            else:
                by_fold[f] = w
    vocab = sorted(by_fold.values(), key=lambda w: w["score"])
    out = CACHE / f"vocab_{a.lang}.json"
    out.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"{len(vocab)} entrées → {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
