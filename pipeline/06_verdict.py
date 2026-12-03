"""Step 6 — Verdict: compare embedding tables on data none of them was trained or tuned on.

    python 06_verdict.py shipped A_qwen A_qwen_trained B_w2v B_w2v_trained C_fusion C_fusion_trained

Three judges, by decreasing independence:
  1. FRESH   formulas written before any training and never used to tune anything (formulas_new.py)
  2. TEST    held-out dictionary entries: find the defined word from 3 words of its definition
  3. BENCH   the original formulas (formulas.py); rules were tuned on them, so they flatter the
             table those rules were tuned for

All rankings follow the game rules: target ranked in its own category, operands, their word
family and their near-synonyms (cosine > 0.5) excluded.
"""
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "spike"))
from bench_rules import parse, rank_of, unit  # noqa: E402
from common import fold  # noqa: E402
from formulas import BENCH  # noqa: E402
from formulas_new import FRESH  # noqa: E402

spec = importlib.util.spec_from_file_location("train", ROOT / "05_train_table.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

CACHE = ROOT / "cache"
vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
names = [w["w"] for w in vocab]
folded = [fold(n) for n in names]
index = {f: i for i, f in enumerate(folded)}
is_ent = np.array([w["kind"] == "ent" for w in vocab])
examples = json.loads((CACHE / "defs" / "examples_fr.json").read_text(encoding="utf-8"))["examples"]
split, _ = train.load_split(vocab, examples)
TEST = [e for e in examples if split.get(e["t"]) == "test"]
common = [i for i in range(len(vocab)) if not is_ent[i]][300:3300]


def load(name):
    if name == "shipped":  # exactly what the game serves today
        data = ROOT.parent / "web" / "public" / "data" / "fr"
        n = len(json.loads(gzip.open(data / "vocab.json.gz").read())["words"])
        W = np.frombuffer(gzip.open(data / "vectors.bin.gz").read(), dtype=np.int8).reshape(n, -1).astype(np.float32)
        assert n == len(vocab), "the shipped pack and cache/vocab_fr.json are out of sync"
        return unit(W)
    return unit(np.load(CACHE / "tables" / f"{name}.npy").astype(np.float32))


def formulas(W, items, theta, scoped=True):
    return np.array([rank_of(W, folded, is_ent, ops, t, theta, scoped) for ops, t in items])


def prep(pairs):
    out, skipped = [], 0
    for f, tgt in pairs:
        try:
            out.append((parse(f, index), index[fold(tgt)]))
        except KeyError:
            skipped += 1
    return out, skipped


def leak(W):
    nb = np.argsort(-(W[common] @ W.T), axis=1)[:, 1:11]
    hit = sum(folded[i][:3] == folded[j][:3] and folded[i][:5] != folded[j][:5] for i, row in zip(common, nb) for j in row)
    return 100 * hit / (len(common) * 10)


def cos(A, B):
    r = np.random.default_rng(0)
    return float(np.mean(np.sum(A[r.integers(0, len(A), 20000)] * B[r.integers(0, len(B), 20000)], axis=1)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    fresh, s1 = prep(FRESH)
    bench, s2 = prep(BENCH)
    jp = ROOT / "data" / "formulas_judge.json"
    judge, s3 = prep([tuple(p) for p in json.loads(jp.read_text(encoding="utf-8"))]) if jp.exists() else ([], 0)
    print(f"JUDGE {len(judge)} formulas ({s3} unusable) · FRESH {len(fresh)} ({s1} unusable) · BENCH {len(bench)} ({s2} unusable) "
          f"· TEST {len(TEST)} held-out definitions")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ent_t = torch.tensor(is_ent, device=dev)
    rows = {}
    for name in sys.argv[1:]:
        W = load(name)
        fr, be = formulas(W, fresh, 0.5), formulas(W, bench, 0.5)
        fr_nomask = formulas(W, fresh, 9.0)
        fr_whole = formulas(W, fresh, 9.0, scoped=False)
        test = train.retrieval(torch.tensor(W, device=dev), TEST, ent_t)
        ent_f = np.array([is_ent[t] for _, t in fresh])
        ju = formulas(W, judge, 0.5) if judge else np.array([1])
        ju_nomask = formulas(W, judge, 9.0) if judge else np.array([1])
        ju_whole = formulas(W, judge, 9.0, scoped=False) if judge else np.array([1])
        rows[name] = {
            "judge_top1": float(np.mean(ju == 1)), "judge_top3": float(np.mean(ju <= 3)), "judge_top5": float(np.mean(ju <= 5)),
            "judge_logrank": float(np.mean(np.log(ju))), "judge_nomask_top1": float(np.mean(ju_nomask == 1)),
            "judge_nomask_top5": float(np.mean(ju_nomask <= 5)), "judge_whole_top1": float(np.mean(ju_whole == 1)),
            "judge_whole_top5": float(np.mean(ju_whole <= 5)), "judge_ranks": ju.tolist(),
            "fresh_top1": float(np.mean(fr == 1)), "fresh_top5": float(np.mean(fr <= 5)), "fresh_logrank": float(np.mean(np.log(fr))),
            "fresh_names_top1": float(np.mean(fr[ent_f] == 1)), "fresh_words_top1": float(np.mean(fr[~ent_f] == 1)),
            "fresh_nomask_top1": float(np.mean(fr_nomask == 1)), "fresh_nomask_top5": float(np.mean(fr_nomask <= 5)),
            "fresh_whole_top1": float(np.mean(fr_whole == 1)), "fresh_whole_top5": float(np.mean(fr_whole <= 5)),
            "test_top1": test["top1"], "test_top5": test["top5"], "test_median": test["median"],
            "bench_top1": float(np.mean(be == 1)), "bench_top5": float(np.mean(be <= 5)),
            "spelling_leak": leak(W), "cos_names": cos(W[is_ent], W[is_ent]), "cos_words": cos(W[~is_ent], W[~is_ent]),
            "fresh_ranks": fr.tolist(),
        }
        r = rows[name]
        print(f"{name:26s} | JUDGE #1 {100 * r['judge_top1']:3.0f}% top3 {100 * r['judge_top3']:3.0f}% top5 {100 * r['judge_top5']:3.0f}% "
              f"(no rules {100 * r['judge_whole_top1']:3.0f}%/{100 * r['judge_whole_top5']:3.0f}%) | FRESH #1 {100 * r['fresh_top1']:3.0f}% top5 {100 * r['fresh_top5']:3.0f}% (names {100 * r['fresh_names_top1']:3.0f}% words "
              f"{100 * r['fresh_words_top1']:3.0f}%) | TEST #1 {100 * r['test_top1']:4.1f}% top5 {100 * r['test_top5']:4.1f}% med #{r['test_median']:.0f} "
              f"| BENCH #1 {100 * r['bench_top1']:3.0f}% top5 {100 * r['bench_top5']:3.0f}% | whole dict. FRESH #1 {100 * r['fresh_whole_top1']:3.0f}% "
              f"| leak {r['spelling_leak']:4.1f}% | cos names {r['cos_names']:.2f}", flush=True)
    (CACHE / "tables" / "verdict.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\nfresh formulas, rank per table:")
    for k, (pair, _) in enumerate(zip([p for p in FRESH if fold(p[1]) in index], fresh)):
        pass
    usable = []
    for f, tgt in FRESH:
        try:
            parse(f, index); index[fold(tgt)]; usable.append((f, tgt))
        except KeyError:
            pass
    for k, (f, tgt) in enumerate(usable):
        print(f"   {f:44s} = {tgt:24s} " + "  ".join(f"#{rows[n]['fresh_ranks'][k]:<4d}" for n in rows))
    print("VERDICT DONE")
