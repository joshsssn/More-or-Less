# Trained embedding tables

Static embedding tables for the French dictionary of the game: one 256-dimensional vector per
entry, rows in the order of `pipeline/cache/vocab_fr.json` (17,101 entries), stored as float16.

| File | What it is |
|---|---|
| `A_qwen.npy` | Qwen3-Embedding-4B, final layer, centred and reduced to 256-d, with first letter and word length erased by LEACE. Untrained starting point. |
| `A_qwen_trained.npy` | The same, specialised on definitions (`pipeline/05_train_table.py`). |
| `B_w2v_trained.npy` | Wikipedia2Vec aligned on the dictionary, then specialised. |
| `C_fusion_trained.npy` | Qwen and Wikipedia2Vec vectors side by side, reduced to 256-d, then specialised. |

`verdict_first_round.json` holds the scores of every table (`pipeline/06_verdict.py`).
The story behind these files is in `docs/decision.md`.
