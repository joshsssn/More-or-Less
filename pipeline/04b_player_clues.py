"""Step 4b — Add player-style clues to the training data.

    python 04b_player_clues.py

Dictionary definitions are dry ("mammifère marin de grande taille"); players think in
associations ("mer + grand + animal"). For each of the game's targets, a language model was asked
to write the formulas and associations an ordinary player would come up with (the brief is in
data/BRIEF_clues.md). This is synthetic supervision: it is written by a model, not observed from
players, and it is documented as such.

Reads   cache/synth/clues_*.jsonl (raw model output) and cache/synth/formulas_judge.json
Writes  data/player_clues.jsonl      cleaned clues, kept in the repository
        data/formulas_judge.json     the 200-formula judge, kept in the repository
        cache/defs/examples_fr_v3.json   = examples_fr_v2.json + player examples
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from common import fold, morph_related

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATA = ROOT / "data"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    DATA.mkdir(exist_ok=True)
    vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
    names = [w["w"] for w in vocab]
    folded = [fold(n) for n in names]
    index = {f: i for i, f in enumerate(folded)}

    def ids(words, target):
        out = []
        for w in words:
            j = index.get(fold(str(w)))
            if j is None or j == target or j in out or morph_related(folded[j], folded[target]):
                continue
            out.append(j)
        return out

    rows, examples, stats = [], [], Counter()
    for path in sorted((CACHE / "synth").glob("clues_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                t = index[fold(r["t"])]
            except (ValueError, KeyError):
                stats["unreadable lines"] += 1
                continue
            formulas = [ids(f, t) for f in r.get("f", [])]
            formulas = [f for f in formulas if len(f) >= 2]
            assoc = ids(r.get("a", []), t)
            stats["clue words written"] += sum(len(f) for f in r.get("f", [])) + len(r.get("a", []))
            stats["clue words kept"] += sum(len(f) for f in formulas) + len(assoc)
            rows.append({"t": names[t], "f": [[names[c] for c in f] for f in formulas], "a": [names[c] for c in assoc]})
            for f in formulas:
                examples.append({"t": t, "clues": f, "src": "player"})
            # every clue the model thought of, pooled: formulas are then drawn from it at random
            pool = list(dict.fromkeys([c for f in formulas for c in f] + assoc))
            if len(pool) >= 3:
                examples.append({"t": t, "clues": pool[:16], "src": "player-pool"})
    with open(DATA / "player_clues.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name in ("BRIEF_clues.md", "BRIEF_judge.md"):
        if (CACHE / "synth" / name).exists():
            shutil.copy(CACHE / "synth" / name, DATA / name)

    judge = CACHE / "synth" / "formulas_judge.json"
    if judge.exists():
        pairs = json.loads(judge.read_text(encoding="utf-8"))
        (DATA / "formulas_judge.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"judge: {len(pairs)} formulas")

    base = json.loads((CACHE / "defs" / "examples_fr_v2.json").read_text(encoding="utf-8"))["examples"]
    (CACHE / "defs" / "examples_fr_v3.json").write_text(json.dumps({"examples": base + examples}, ensure_ascii=False),
                                                        encoding="utf-8")
    kept = 100 * stats["clue words kept"] / max(stats["clue words written"], 1)
    print(f"{len(rows)} targets with player clues · {len(examples)} player examples "
          f"({Counter(e['src'] for e in examples)}) · {kept:.0f}% of the clue words are in the dictionary · "
          f"{stats['unreadable lines']} unreadable lines")
    print(f"training file v3: {len(base)} dictionary examples + {len(examples)} player examples")
    import random
    for r in random.Random(0).sample(rows, 12):
        print(f"   {r['t']:22s} " + " | ".join(" + ".join(f) for f in r["f"][:3]))


if __name__ == "__main__":
    main()
