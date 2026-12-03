"""Blend a trained table with its starting point: E = normalise((1 - a) * start + a * trained).

    python spike/interpolate.py A_qwen
Writes cache/tables/<name>_blend<percent>.npy for a few values of a.
"""
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent.parent / "cache" / "tables"
name = sys.argv[1]
s, t = np.load(T / f"{name}.npy"), np.load(T / f"{name}_trained.npy")
s /= np.linalg.norm(s, axis=1, keepdims=True)
t /= np.linalg.norm(t, axis=1, keepdims=True)
for a in (0.25, 0.5, 0.75):
    e = (1 - a) * s + a * t
    np.save(T / f"{name}_blend{int(a * 100)}.npy", (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32))
print("blends written for", name)
