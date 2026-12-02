"""Text rules shared by the pipeline. They mirror engine-wasm/src/text.rs exactly, so that
what the pipeline validates offline is what the game enforces in the browser."""
import re
import unicodedata


def fold(s: str) -> str:
    """Lowercase, strip accents, turn punctuation into single spaces."""
    s = unicodedata.normalize("NFD", s.replace("œ", "oe").replace("Œ", "oe").replace("æ", "ae")
                              .replace("Æ", "ae").replace("ß", "ss"))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^\w]+|_", " ", s).split())


def levenshtein_capped(a: str, b: str, cap: int) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def _parts(folded: str):
    out = [folded]
    if " " in folded:
        out += [p for p in folded.split(" ") if len(p) >= 4]
    return out


def _same_family(a: str, b: str) -> bool:
    short = min(len(a), len(b))
    if short < 4:
        return a == b
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    if s in l:
        return True
    if short >= 5 and a[:5] == b[:5]:
        return True
    cap = 2 if short >= 8 else 1
    return levenshtein_capped(a, b, cap) <= cap


def morph_related(word: str, target: str) -> bool:
    """True when two folded entries belong to the same morphological family."""
    tp = _parts(target)
    return any(_same_family(w, t) for w in _parts(word) for t in tp)
