# Trained embedding tables

Static embedding tables for the French dictionary of the game: one 256-dimensional vector per
entry, rows in the order of the dictionary (17,101 entries), stored as float16.

| File | What it is |
|---|---|
| `A_qwen.npy` | Starting point: Qwen3-Embedding-4B, final layer, centred and reduced to 256-d, with first letter and word length erased by LEACE. |
| `A_qwen_trained.npy`, `B_w2v_trained.npy`, `C_fusion_trained.npy` | First round: specialised on dictionary definitions only. |
| `A_qwen_player_heldout.npy` | Second round: specialised on definitions plus player-style clues, with validation, test and benchmark targets held out. **This is the table the reported scores come from.** |
| `B_w2v_player_heldout.npy`, `C_fusion_player_heldout.npy` | Same training from the Wikipedia2Vec and fusion starting points. |
| `A_qwen_player_deployed.npy` | Same settings, trained on every target. **This is the table shipped in the game.** Its scores on the held-out sets are no longer a measure of generalisation. |

`verdict_first_round.json` and `verdict_second_round.json` hold the scores (`pipeline/06_verdict.py`).
The story behind these files is in `docs/decision.md`.
