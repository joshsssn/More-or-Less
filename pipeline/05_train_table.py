"""Step 5 — Specialise an embedding table for word arithmetic.

    python 05_train_table.py --start cache/tables/A_qwen.npy --name A_qwen

The model is a static embedding table (one 256-d vector per dictionary entry), initialised from
an existing table and trained with the rule of the game as its objective:

    the sum of the vectors of a definition's words must have the defined word as nearest neighbour.

Parametrisation:  E = normalise(E0 · M + Δ)
  - M (256 x 256, starts at identity) is shared by every entry: it reshapes the whole space, so
    what it learns transfers to entries it never saw as a target;
  - Δ (N x 256, starts at zero) lets each entry move on its own; it is kept small by a penalty.

Honest evaluation requires three disjoint sets of target entries, fixed by a seed before training:
  train (80 %), validation (10 %, used to pick the epoch and the settings), test (10 %, verdict).
The targets of the two formula benchmarks are excluded from all three.

A pitfall this script avoids: entries that are never a training target (held-out entries, entries
without a definition) must not serve as wrong answers during training, otherwise the model simply
learns that they are never the answer and pushes them away from everything.

One line of progress per epoch.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "spike"))
from common import fold  # noqa: E402
from formulas import BENCH  # noqa: E402
from formulas_new import FRESH  # noqa: E402

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_split(vocab, examples, seed=0):
    """Assign every covered target entry to train / val / test; benchmark targets to none."""
    index = {fold(w["w"]): i for i, w in enumerate(vocab)}
    bench = {index[fold(t)] for _, t in BENCH + FRESH if fold(t) in index}
    covered = sorted({e["t"] for e in examples} - bench)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(covered))
    n_val = n_test = len(covered) // 10
    split = {}
    for rank, j in enumerate(perm):
        split[covered[j]] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
    return split, bench


def build(E0, M, D):
    return torch.nn.functional.normalize(E0 @ M + D, dim=1)


@torch.no_grad()
def retrieval(E, exs, is_ent, n_clues=3, batch=2048):
    """Rank of each target given the first `n_clues` clues of its example, within its category."""
    ranks = []
    for s in range(0, len(exs), batch):
        chunk = exs[s:s + batch]
        t = torch.tensor([e["t"] for e in chunk], device=DEV)
        q = torch.stack([E[torch.tensor(e["clues"][:n_clues], device=DEV)].sum(0) for e in chunk])
        sims = torch.nn.functional.normalize(q, dim=1) @ E.T
        sims = sims.masked_fill(is_ent[None, :] != is_ent[t][:, None], -9.0)
        for r, e in enumerate(chunk):
            sims[r, e["clues"][:n_clues]] = -9.0  # the words of the formula never count
        st = sims.gather(1, t[:, None])
        ranks.append((sims > st).sum(1) + 1)
    r = torch.cat(ranks).float()
    return {"top1": float((r == 1).float().mean()), "top5": float((r <= 5).float().mean()),
            "top10": float((r <= 10).float().mean()), "median": float(r.median()),
            "logrank": float(r.log().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="starting table (N x d, float)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--lr-map", type=float, default=3e-4)
    ap.add_argument("--lr-delta", type=float, default=3e-3)
    ap.add_argument("--l2-delta", type=float, default=1.0, help="how hard each entry is held near its start")
    ap.add_argument("--l2-map", type=float, default=0.1)
    ap.add_argument("--mode", default="both", choices=["both", "map", "delta"])
    ap.add_argument("--negatives", default="category", choices=["category", "all"],
                    help="wrong answers come from the target's category (the game rule) or from everything")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
    examples = json.loads((CACHE / "defs" / "examples_fr.json").read_text(encoding="utf-8"))["examples"]
    split, bench = load_split(vocab, examples)
    sets = {k: [e for e in examples if split.get(e["t"]) == k] for k in ("train", "val", "test")}
    N = len(vocab)
    is_ent = torch.tensor([w["kind"] == "ent" for w in vocab], device=DEV)
    E0 = torch.tensor(np.load(a.start).astype(np.float32), device=DEV)
    E0 = torch.nn.functional.normalize(E0, dim=1)
    d = E0.shape[1]
    print(f"[{a.name}] table {tuple(E0.shape)} · examples train {len(sets['train'])} / val {len(sets['val'])} / "
          f"test {len(sets['test'])} · {len(bench)} benchmark targets excluded · mode {a.mode}, negatives {a.negatives}",
          flush=True)

    M = torch.eye(d, device=DEV, requires_grad=a.mode in ("both", "map"))
    D = torch.zeros(N, d, device=DEV, requires_grad=a.mode in ("both", "delta"))
    groups = []
    if M.requires_grad:
        groups.append({"params": [M], "lr": a.lr_map})
    if D.requires_grad:
        groups.append({"params": [D], "lr": a.lr_delta})
    opt = torch.optim.Adam(groups)

    # only entries that are pulled as targets may also be pushed as wrong answers
    is_train_target = torch.zeros(N, dtype=torch.bool, device=DEV)
    is_train_target[[t for t, s in split.items() if s == "train"]] = True
    eye = torch.eye(d, device=DEV)
    train = sets["train"]
    history, best, best_state = [], None, None
    base = retrieval(build(E0, eye, torch.zeros_like(D)), sets["val"], is_ent)
    print(f"[{a.name}] before training · val top1 {100 * base['top1']:.1f}% top5 {100 * base['top5']:.1f}% "
          f"median #{base['median']:.0f}", flush=True)

    for epoch in range(1, a.epochs + 1):
        t0, total, steps = time.time(), 0.0, 0
        order = rng.permutation(len(train))
        for s in range(0, len(order), a.batch):
            chunk = [train[j] for j in order[s:s + a.batch]]
            E = build(E0, M, D)
            tgt = torch.tensor([e["t"] for e in chunk], device=DEV)
            picked, q = [], []
            for e in chunk:  # a formula of 2 to 4 clues, as a player would write
                k = min(len(e["clues"]), int(rng.integers(2, 5)))
                c = rng.choice(len(e["clues"]), size=k, replace=False)
                ids = [e["clues"][j] for j in c]
                picked.append(ids)
                q.append(E[torch.tensor(ids, device=DEV)].sum(0))
            logits = torch.nn.functional.normalize(torch.stack(q), dim=1) @ E.T / a.tau
            allowed = is_train_target[None, :].expand(len(chunk), N).clone()
            if a.negatives == "category":
                allowed &= is_ent[None, :] == is_ent[tgt][:, None]
            for r, ids in enumerate(picked):
                allowed[r, ids] = False
            allowed[torch.arange(len(chunk)), tgt] = True
            loss = torch.nn.functional.cross_entropy(logits.masked_fill(~allowed, -1e4), tgt)
            reg = a.l2_delta * D.pow(2).sum(1).mean() + a.l2_map * (M - eye).pow(2).sum()
            opt.zero_grad()
            (loss + reg).backward()
            opt.step()
            total += float(loss)
            steps += 1
        with torch.no_grad():
            E = build(E0, M, D)
            val = retrieval(E, sets["val"], is_ent)
            drift = float((E * E0).sum(1).mean())
        row = {"epoch": epoch, "loss": total / steps, "drift": drift, **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        flag = ""
        if best is None or val["logrank"] < best["val_logrank"] - 1e-4:
            best, best_state, flag = row, E.detach().cpu().numpy(), "  *"
        print(f"[{a.name}] epoch {epoch:2d}/{a.epochs} · loss {row['loss']:.3f} · val top1 {100 * val['top1']:.1f}% "
              f"top5 {100 * val['top5']:.1f}% median #{val['median']:.0f} · cosine to start {drift:.3f} · "
              f"{time.time() - t0:.0f}s{flag}", flush=True)
        if epoch - best["epoch"] >= 6:
            print(f"[{a.name}] no progress on validation for 6 epochs, stopping", flush=True)
            break

    out = CACHE / "tables"
    out.mkdir(exist_ok=True)
    np.save(out / f"{a.name}_trained.npy", best_state.astype(np.float32))
    (out / f"{a.name}_history.json").write_text(json.dumps(
        {"args": vars(a), "before": base, "best": best, "history": history}, indent=1), encoding="utf-8")
    print(f"[{a.name}] kept epoch {best['epoch']} · val top1 {100 * best['val_top1']:.1f}% top5 {100 * best['val_top5']:.1f}% "
          f"(before {100 * base['top1']:.1f}% / {100 * base['top5']:.1f}%) -> {out / (a.name + '_trained.npy')}", flush=True)
    print(f"[{a.name}] TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
