"""Look inside Qwen: dump the last-token state of several layers for every dictionary entry.

The game uses the model's final output, which is trained for document retrieval. Intermediate
layers may hold a more conceptual, less surface-bound representation. This script saves a
selection of layers so that each can be scored on the formula benchmark.

    python spike/qwen_layers.py          ->  cache/layers/L<k>.npy (float16, N x 2560) + final.npy

Progress is printed one line every few seconds.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache"
OUT = CACHE / "layers"
MODEL = "Qwen/Qwen3-Embedding-4B"
PROMPT = ("Instruct: Given a French word or named entity, represent what it means and what it is "
          "associated with. Ignore its spelling and pronunciation.\nQuery: {}")


def main():
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    sys.stdout.reconfigure(encoding="utf-8")
    words = [w["w"] for w in json.loads((CACHE / "vocab_fr.json").read_text(encoding="utf-8"))]
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModel.from_pretrained(MODEL, quantization_config=cfg, device_map={"": 0}).eval()
    n_layers = model.config.num_hidden_layers
    picks = sorted({k for k in (8, 12, 16, 20, 22, 24, 26, 28, 30, 32, 34, n_layers - 1, n_layers) if 0 < k <= n_layers})
    print(f"{len(words)} entries · {n_layers} layers · saving layers {picks} and the final output", flush=True)
    store = {k: [] for k in picks}
    final = []
    t0, last, batch = time.time(), 0.0, 32
    with torch.inference_mode():
        for i in range(0, len(words), batch):
            b = tok([PROMPT.format(w) for w in words[i:i + batch]], padding=True, truncation=True,
                    max_length=128, return_tensors="pt").to("cuda")
            out = model(**b, output_hidden_states=True)
            for k in picks:  # hidden_states[0] is the embedding layer, [k] the output of block k
                store[k].append(out.hidden_states[k][:, -1].float().cpu().numpy().astype(np.float16))
            final.append(out.last_hidden_state[:, -1].float().cpu().numpy().astype(np.float16))
            done = min(i + batch, len(words))
            if time.time() - last > 5 or done == len(words):
                last = time.time()
                rate = done / (last - t0)
                print(f"layers {done}/{len(words)} ({100 * done / len(words):.1f}%)  {rate:.0f} entries/s  "
                      f"about {(len(words) - done) / rate / 60:.1f} min left", flush=True)
    for k in picks:
        np.save(OUT / f"L{k}.npy", np.concatenate(store[k]))
    np.save(OUT / "final.npy", np.concatenate(final))
    print("LAYERS DONE", flush=True)


if __name__ == "__main__":
    main()
