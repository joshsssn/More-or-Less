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
    """Assign every covered target entry to train / val / test; benchmark targets to none.

    The permutation only depends on the first two formula sets, so that adding a later judge
    (data/formulas_judge.json) removes its targets without reshuffling anything: an entry that was
    held out in the first round stays held out."""
    index = {fold(w["w"]): i for i, w in enumerate(vocab)}
    bench = {index[fold(t)] for _, t in BENCH + FRESH if fold(t) in index}
    covered = sorted({e["t"] for e in examples} - bench)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(covered))
    n_val = n_test = len(covered) // 10
    split = {}
    for rank, j in enumerate(perm):
        split[covered[j]] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
    judge_path = ROOT / "data" / "formulas_judge.json"
    if judge_path.exists():
        for _, t in json.loads(judge_path.read_text(encoding="utf-8")):
            j = index.get(fold(t))
            if j is not None:
                split.pop(j, None)
                bench.add(j)
    return split, bench


def pack(exs, width=16):
    """Examples as tensors: targets, clue ids padded to `width`, and number of real clues."""
    t = torch.tensor([e["t"] for e in exs], device=DEV)
    c = torch.zeros(len(exs), width, dtype=torch.long, device=DEV)
    n = torch.zeros(len(exs), dtype=torch.long, device=DEV)
    for r, e in enumerate(exs):
        k = min(len(e["clues"]), width)
        c[r, :k] = torch.tensor(e["clues"][:k], device=DEV)
        n[r] = k
    return t, c, n


def build(E0, M, D):
    return torch.nn.functional.normalize(E0 @ M + D, dim=1)


@torch.no_grad()
def retrieval(E, exs, is_ent, n_clues=3, batch=2048):
    """Rank of each target given the first `n_clues` clues of its example, within its category."""
    T, C, n = exs if isinstance(exs, tuple) else pack(exs)
    ranks = []
    for s in range(0, len(T), batch):
        t, c, k = T[s:s + batch], C[s:s + batch, :n_clues], n[s:s + batch].clamp(max=n_clues)
        use = torch.arange(c.shape[1], device=DEV)[None, :] < k[:, None]
        q = (E[c] * use[..., None]).sum(1)
        sims = torch.nn.functional.normalize(q, dim=1) @ E.T
        sims = sims.masked_fill(is_ent[None, :] != is_ent[t][:, None], -9.0)
        rows, cols = use.nonzero(as_tuple=True)
        sims[rows, c[rows, cols]] = -9.0  # the words of the formula never count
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
    ap.add_argument("--examples", default="examples_fr.json", help="training examples file in cache/defs")
    ap.add_argument("--player-fraction", type=float, default=1.0, help="share of targets whose player clues are used")
    ap.add_argument("--player-weight", type=int, default=1, help="how many times player-style examples are repeated")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--deploy", action="store_true",
                    help="train on every target for exactly --epochs epochs (after the method has been judged)")
    ap.add_argument("--mask-sim", type=float, default=2.0,
                    help="during training, ignore wrong answers this close to a clue, as the game does (2 = off)")
    ap.add_argument("--tag", default="", help="suffix for the output files, to keep several settings side by side")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    vocab = json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))
    # the split is always derived from the first example file, so that the held-out entries stay
    # the same whatever extra data a later round adds
    base = json.loads((CACHE / "defs" / "examples_fr.json").read_text(encoding="utf-8"))["examples"]
    split, bench = load_split(vocab, base)
    examples = json.loads((CACHE / "defs" / a.examples).read_text(encoding="utf-8"))["examples"]
    if a.deploy:
        # Final table for the game: the settings and the number of epochs were chosen and judged on
        # held-out targets; now every target is used, including those that were held out. The
        # validation figures printed below are therefore no longer a measure of generalisation.
        heldout = dict(split)
        split = {e["t"]: "train" for e in examples}
        bench = set()
    if a.player_fraction < 1:  # learning curve: keep the player-style clues of a random share of targets
        keep = {t for t in sorted({e["t"] for e in examples if e.get("src", "").startswith("player")})
                if rng.random() < a.player_fraction}
        examples = [e for e in examples if not e.get("src", "").startswith("player") or e["t"] in keep]
    for e in examples:  # entries only the new data covers join the training set
        if e["t"] not in split and e["t"] not in bench:
            split[e["t"]] = "train"
    is_player = lambda e: e.get("src", "").startswith("player")  # noqa: E731
    sets = {"train": [e for e in examples if split.get(e["t"]) == "train"],
            "val": [e for e in base if (heldout if a.deploy else split).get(e["t"]) == "val"],
            "test": [e for e in base if (heldout if a.deploy else split).get(e["t"]) == "test"]}
    # player-style formulas of held-out targets: the validation set closest to the real game
    player_val = [e for e in examples if e.get("src") == "player" and (heldout if a.deploy else split).get(e["t"]) == "val"]
    sets["train"] += [e for e in sets["train"] if is_player(e)] * (a.player_weight - 1)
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
    Tt, Ct, nt = pack(sets["train"])
    val_pack = pack(sets["val"])
    pval_pack = pack(player_val) if player_val else None
    if pval_pack:
        print(f"[{a.name}] {len(player_val)} player-style validation formulas (held-out targets)", flush=True)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)
    history, best, best_state = [], None, None
    base = retrieval(build(E0, eye, torch.zeros_like(D)), val_pack, is_ent)
    print(f"[{a.name}] before training · val top1 {100 * base['top1']:.1f}% top5 {100 * base['top5']:.1f}% "
          f"median #{base['median']:.0f}", flush=True)

    for epoch in range(1, a.epochs + 1):
        t0, total, steps = time.time(), 0.0, 0
        order = torch.randperm(len(Tt), device=DEV, generator=gen)
        for s in range(0, len(order), a.batch):
            sel = order[s:s + a.batch]
            tgt, c, n = Tt[sel], Ct[sel], nt[sel]
            E = build(E0, M, D)
            # a formula of 2 to 4 clues drawn at random from the definition, as a player would write
            k = torch.minimum(torch.randint(2, 5, (len(sel),), device=DEV, generator=gen), n)
            key = torch.rand(c.shape, device=DEV, generator=gen)
            key[torch.arange(c.shape[1], device=DEV)[None, :] >= n[:, None]] = 2.0
            use = key.argsort(1).argsort(1) < k[:, None]
            q = (E[c] * use[..., None]).sum(1)
            logits = torch.nn.functional.normalize(q, dim=1) @ E.T / a.tau
            allowed = is_train_target[None, :].expand(len(sel), N).clone()
            if a.negatives == "category":
                allowed &= is_ent[None, :] == is_ent[tgt][:, None]
            rows, cols = use.nonzero(as_tuple=True)
            allowed[rows, c[rows, cols]] = False
            if a.mask_sim < 1:
                # the game ignores near-synonyms of the words of the formula: so does the objective,
                # otherwise the model spends its capacity beating answers the game never shows
                with torch.no_grad():
                    Ed = E.detach()
                    for j in range(c.shape[1]):
                        hit = use[:, j]
                        if hit.any():
                            near = (Ed[c[hit, j]] @ Ed.T) > a.mask_sim
                            allowed[hit] &= ~near
            allowed[torch.arange(len(sel), device=DEV), tgt] = True
            loss = torch.nn.functional.cross_entropy(logits.masked_fill(~allowed, -1e4), tgt)
            reg = a.l2_delta * D.pow(2).sum(1).mean() + a.l2_map * (M - eye).pow(2).sum()
            opt.zero_grad()
            (loss + reg).backward()
            opt.step()
            total += loss.item()
            steps += 1
        with torch.no_grad():
            E = build(E0, M, D)
            val = retrieval(E, val_pack, is_ent)
            drift = float((E * E0).sum(1).mean())
            pv = retrieval(E, pval_pack, is_ent, n_clues=4) if pval_pack else None
        row = {"epoch": epoch, "loss": total / steps, "drift": drift, **{f"val_{k}": v for k, v in val.items()}}
        if pv:
            row.update({f"pval_{k}": v for k, v in pv.items()})
        history.append(row)
        flag = ""
        # with player-style validation available, it decides: it is the closest thing to the game
        key = "pval_logrank" if pv else "val_logrank"
        if a.deploy or best is None or row[key] < best[key] - 1e-4:
            best, best_state, flag = row, E.detach().cpu().numpy(), "  *"
        print(f"[{a.name}] epoch {epoch:2d}/{a.epochs} · loss {row['loss']:.3f} · val top1 {100 * val['top1']:.1f}% "
              f"top5 {100 * val['top5']:.1f}% median #{val['median']:.0f}"
              + (f" · player val top1 {100 * pv['top1']:.1f}% top5 {100 * pv['top5']:.1f}%" if pv else "")
              + f" · cosine to start {drift:.3f} · "
              f"{time.time() - t0:.0f}s{flag}", flush=True)
        if epoch - best["epoch"] >= a.patience:
            print(f"[{a.name}] no progress on validation for {a.patience} epochs, stopping", flush=True)
            break

    out = CACHE / "tables"
    out.mkdir(exist_ok=True)
    stem = f"{a.name}_trained{a.tag}"
    np.save(out / f"{stem}.npy", best_state.astype(np.float32))
    (out / f"{stem}_history.json").write_text(json.dumps(
        {"args": vars(a), "before": base, "best": best, "history": history}, indent=1), encoding="utf-8")
    print(f"[{a.name}] kept epoch {best['epoch']} · val top1 {100 * best['val_top1']:.1f}% top5 {100 * best['val_top5']:.1f}% "
          f"(before {100 * base['top1']:.1f}% / {100 * base['top5']:.1f}%) -> {out / (stem + '.npy')}", flush=True)
    print(f"[{a.name}] TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
