"""Step 4c — Second wave of player-style clues.

    python 04c_second_wave.py

Two additions written by language models, like the first wave (briefs in data/):
  - wave2_*.jsonl     six more formulas per target, from "a different player" (other angles)
  - extclues_*.jsonl  formulas and associations for 1,500 common entries that are not targets

Writes  data/player_clues_wave2.jsonl, data/player_clues_ext.jsonl
        cache/defs/examples_fr_v4.json  = examples_fr_v3.json + both additions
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

    def load(pattern, src, with_pool):
        rows, examples, bad = [], [], 0
        for path in sorted((CACHE / "synth").glob(pattern)):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    t = index[fold(r["t"])]
                except (ValueError, KeyError):
                    bad += 1
                    continue
                formulas = [f for f in (ids(f, t) for f in r.get("f", [])) if len(f) >= 2]
                assoc = ids(r.get("a", []), t)
                rows.append({"t": names[t], "f": [[names[c] for c in f] for f in formulas], "a": [names[c] for c in assoc]})
                for f in formulas:
                    examples.append({"t": t, "clues": f, "src": src})
                pool = list(dict.fromkeys([c for f in formulas for c in f] + assoc))
                if with_pool and len(pool) >= 3:
                    examples.append({"t": t, "clues": pool[:16], "src": src + "-pool"})
        return rows, examples, bad

    out_examples = []
    for pattern, src, pool, fname in (("wave2_*.jsonl", "player2", False, "player_clues_wave2.jsonl"),
                                      ("extclues_*.jsonl", "player-ext", True, "player_clues_ext.jsonl")):
        rows, examples, bad = load(pattern, src, pool)
        with open(DATA / fname, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out_examples += examples
        print(f"{fname}: {len(rows)} entries, {len(examples)} examples ({Counter(e['src'] for e in examples)}), {bad} unreadable lines")
    for name in ("BRIEF_wave2.md", "BRIEF_ext.md"):
        if (CACHE / "synth" / name).exists():
            shutil.copy(CACHE / "synth" / name, DATA / name)
    base = json.loads((CACHE / "defs" / "examples_fr_v3.json").read_text(encoding="utf-8"))["examples"]
    (CACHE / "defs" / "examples_fr_v4.json").write_text(json.dumps({"examples": base + out_examples}, ensure_ascii=False),
                                                        encoding="utf-8")
    print(f"training file v4: {len(base)} + {len(out_examples)} examples")


if __name__ == "__main__":
    main()
