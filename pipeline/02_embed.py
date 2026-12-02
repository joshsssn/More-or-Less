"""Step 2 — Embed every dictionary entry with Qwen3-Embedding-4B (4-bit, fits in 4 GB of VRAM).

    python 02_embed.py --lang fr
    python 02_embed.py --lang en

Every entry gets the SAME instruction prefix: in a vector-arithmetic game all vectors must live
on the same manifold, so there is no query/document asymmetry here. The instruction asks for the
meaning of the concept and explicitly tells the model to ignore spelling, which is what makes
`king - man + woman` land on `queen` instead of on words that merely look like `king`.

Progress is printed one line every few seconds (follow it with `Get-Content -Wait` / `tail -f`).
Work is checkpointed every 2,000 entries: an interrupted run resumes where it stopped.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # optional kernels: not needed, and they fail offline

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
SHARD = 2000

PROMPTS = {
    "fr": "Instruct: Given a French word or named entity, represent what it means and what it is "
          "associated with. Ignore its spelling and pronunciation.\nQuery: {}",
    "en": "Instruct: Given an English word or named entity, represent what it means and what it is "
          "associated with. Ignore its spelling and pronunciation.\nQuery: {}",
}


def load_model(name: str, four_bit: bool):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if four_bit:
        from transformers import BitsAndBytesConfig
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModel.from_pretrained(name, quantization_config=cfg, device_map={"": 0})
    else:
        model = AutoModel.from_pretrained(name, dtype=torch.float16).cuda()
    return tok, model.eval()


@torch.inference_mode()
def embed_batch(tok, model, texts):
    b = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
    # left padding => the last position is always the final real token (last-token pooling)
    h = model(**b).last_hidden_state[:, -1].float()
    return torch.nn.functional.normalize(h, dim=-1).cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["fr", "en"])
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt", default=None, help="override the instruction template ({} = entry)")
    a = ap.parse_args()

    words = [w["w"] for w in json.loads((CACHE / f"vocab_{a.lang}.json").read_text(encoding="utf-8"))]
    template = a.prompt or PROMPTS[a.lang]
    out_dir = CACHE / f"emb_{a.lang}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # a change of vocabulary, model or prompt invalidates the checkpoints
    stamp = json.dumps({"model": a.model, "four_bit": not a.no_4bit, "template": template, "words": words},
                       ensure_ascii=False)
    stamp_path = out_dir / "stamp.json"
    if not stamp_path.exists() or stamp_path.read_text(encoding="utf-8") != stamp:
        for f in out_dir.glob("shard_*.npy"):
            f.unlink()
        stamp_path.write_text(stamp, encoding="utf-8")

    starts = [s for s in range(0, len(words), SHARD) if not (out_dir / f"shard_{s:06d}.npy").exists()]
    todo = sum(min(SHARD, len(words) - s) for s in starts)
    print(f"[{a.lang}] {len(words)} entries, {todo} left to embed with {a.model}", flush=True)
    if starts:
        tok, model = load_model(a.model, not a.no_4bit)
        print(f"[{a.lang}] model loaded, VRAM in use: {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
        done, t0, last = 0, time.time(), 0.0
        for s in starts:
            chunk, parts = words[s:s + SHARD], []
            for i in range(0, len(chunk), a.batch):
                parts.append(embed_batch(tok, model, [template.format(w) for w in chunk[i:i + a.batch]]))
                done += len(parts[-1])
                if time.time() - last > 5 or done == todo:
                    last = time.time()
                    rate = done / (last - t0)
                    print(f"[{a.lang}] {done}/{todo} ({100 * done / todo:.1f}%)  {rate:.0f} entries/s  "
                          f"about {(todo - done) / rate / 60:.1f} min left", flush=True)
            emb = np.concatenate(parts)
            if not np.isfinite(emb).all():
                raise SystemExit("non-finite values in the embeddings, aborting")
            np.save(out_dir / f"shard_{s:06d}.npy", emb)
            torch.cuda.empty_cache()
    full = np.concatenate([np.load(out_dir / f"shard_{s:06d}.npy") for s in range(0, len(words), SHARD)])
    assert full.shape[0] == len(words)
    np.save(CACHE / f"emb_{a.lang}.npy", full)
    print(f"[{a.lang}] done: {full.shape} -> {CACHE / f'emb_{a.lang}.npy'}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
