# More or Less

**A daily word-arithmetic puzzle.** A target is shown; you write an equation of words, joined by `+` and `−`, whose result lands on it. The shorter the equation, the better.

```
king − man + woman ≈ queen
iron + Paris + monument ≈ Eiffel Tower
```

**[Play it →](https://joshsssn.github.io/More-or-Less/)** · in French · the dictionary stays on your device after the first visit

![The game: a target, the equation builder, the ranked results and the similarity map](docs/screenshot.png)

## How to play

1. Read the target and its five **taboo words**: the closest entries to the target, which you may not use. Words of the target's own family are refused too.
2. Type a word, press `+` or `−` to chain the next one, press `Enter` to compute.
3. The game ranks the whole dictionary against your equation and tells you where the target landed.
4. You win when the target reaches the **top 5**. Top 3 is silver, rank 1 is gold.
5. Each target has a **par**: the number of words that should be enough. Beat it.

There is one shared target per day, plus a free-play mode with about 1,500 targets and a link to challenge a friend on a specific target. The game is in French: every measurement below was made on French data.

## How it works

Nothing runs on a server and no model runs in the browser. Everything expensive happens once, offline; the site is a set of static files.

```mermaid
flowchart LR
    A[French dictionary<br/>17k words and names] --> B[Qwen3-Embedding-4B<br/>2,560-d vectors]
    B --> C[Mean-centring<br/>+ PCA to 256-d]
    C --> S[Specialisation<br/>trained on clues]
    S --> D[int8 quantisation<br/>3.8 MB]
    D --> E[Static files<br/>on GitHub Pages]
    E --> F[Rust engine in WebAssembly<br/>exact k-NN, in the browser]
```

| Step | What happens | Why |
|---|---|---|
| **Dictionary** | 16,000 common French lemmas, about 600 hand-picked icons (characters, monuments, works) and the Wikipedia articles that stay popular year after year | Players must find the words they think of, and targets must be things everyone knows |
| **Embedding** | Every entry goes through Qwen3-Embedding-4B (4-bit, fits in 4 GB of VRAM) with the same instruction: represent the meaning, ignore the spelling | Vector arithmetic only works if all vectors live in the same space |
| **Isotropy** | Subtract the mean vector, keep 256 principal components, re-normalise | Raw LLM embeddings sit in a narrow cone: two random words have a cosine of 0.44. After this step it is 0.00, and sums and differences become meaningful |
| **Quantisation** | One signed byte per dimension | 40× smaller than float32; the cosine between a vector and its quantised version is 0.9999 |
| **Specialisation** | The 256-d table is trained so that sums of clue vectors land on their target (see below) | Rank-1 rate on independent formulas goes from 61% to 80% |
| **Engine** | Rust compiled to WebAssembly with SIMD: integer dot products against all entries, then an exact ranking | Ranking 17,000 entries takes one to two milliseconds on a laptop, so no approximate index is needed |

The in-game *How it works* panel explains the same pipeline to players.

## Choosing the embedding model

Seven candidates were scored on 45 hand-written "intuitive" formulas (`king − man + woman`, `detective + London + pipe`, …), asking where the answer a human expects ends up among 15,000 French entries.

| Model | Expected answer ranked 1st | In the top 5 | Median rank |
|---|---|---|---|
| **Qwen3-Embedding-4B**, "meaning, not spelling" instruction | **30%** | **56%** | **#5** |
| Qwen3-Embedding-0.6B, same instruction | 28% | 49% | #7 |
| Wikipedia2Vec (word2vec with entities) | 15% | 32% | #22 |
| Qwen3-Embedding-0.6B, no instruction | 12% | 26% | #36 |
| Qwen3-Embedding-0.6B, generic instruction | 7% | 35% | #14 |
| multilingual-e5-large | 5% | 19% | #60 |
| multilingual-e5-small | 9% | 16% | #552 |

What the measurements showed:

- **The instruction matters more than the model size.** With a generic instruction, `roi − homme + femme` returned *royale* and *rosace*: words that look like *roi*. Asking the model to ignore spelling took the small model from 7% to 28% exact answers.
- **Classic word vectors are excellent on common words and poor on named things.** Wikipedia2Vec nails `king − man + woman`, but a sum of plain words almost never lands on *Harry Potter* or the *Eiffel Tower*, and those are the fun targets.
- **A wide "forbidden zone" kills the game.** The first design banned the 500 nearest neighbours of the target. Banning only the 10 nearest already blocks a quarter of the words a player naturally reaches for. The zone became five explicit taboo words plus the target's word family.

## What the first playtests changed

The first public build was close to unplayable. Two measurements explained why, and two rules fixed it.

| Rule (58 hand-written formulas) | Expected answer 1st | Top 3 | Top 5 |
|---|---|---|---|
| Rank against the whole dictionary (names only: 29 formulas) | 7% | 14% | – |
| Rank within the target's own category | 52% | 76% | 81% |
| + ignore near-synonyms of the operands | **81%** | **91%** | **93%** |

- **Names live on an island.** Two random names have a mean cosine of 0.22; two random common words, 0.00. A sum of common words therefore always sits closer to other common words than to *Daft Punk*. A target is now ranked among the entries of its own category (names and expressions, or common words).
- **One operand used to drown the others.** `mer + grand + animal` answered *océan, large, eau*: the near-synonym of a single word beat the word that matches all three a little. Candidates whose cosine with one operand exceeds 0.5 no longer count, and *baleine* comes up.
- **Two textbook fixes did not help** and were dropped: hubness correction (CSLS-style) made things worse, and multiplicative scoring (3CosMul) changed almost nothing.

The thresholds were tuned on formulas written by the author, so these figures are optimistic; they are a direction, not a guarantee.

## A model trained for the game

The vectors the game ships are no longer Qwen's raw output. They are a model of their own: a static embedding table, one 256-d vector per dictionary entry, like word2vec. The table starts from Qwen's vectors (distillation) and is then trained with the rule of the game as its objective (specialisation): the sum of the vectors of a few clues must have the target as its nearest neighbour.

```
E = normalise(E0 · M + Δ)      E0: starting table · M: one shared 256×256 map · Δ: one small move per entry
```

**Looking inside Qwen first.** The final layer is the right one to read (rank-1 rate 81% on the tuning benchmark, against 19% at layer 20). A linear probe reads the first letter of a word from its vector 91% of the time; LEACE concept erasure brings the probe back to chance, yet the game barely changes. The name/common-word gap is not a single direction either: erasing it blinds the probe and leaves the rankings as they were.

**Round 1: dictionary definitions.** 44,486 "definition words → headword" examples from the French Wiktionary and Wikipedia. Held-out definition retrieval doubled, but on player-style formulas the trained table was *worse* than the untrained one. A definition ("very large marine mammal") is not what a player types ("sea + big + animal").

**Round 2: player-style clues.** For each of the 1,484 targets, a language model wrote the formulas and associations an ordinary player would think of ([`pipeline/data/player_clues.jsonl`](pipeline/data/player_clues.jsonl), brief in [`pipeline/data/BRIEF_clues.md`](pipeline/data/BRIEF_clues.md)). This is synthetic supervision and is reported as such. The training objective also applies the game's synonym-masking rule.

**Verdict.** The judge is a set of 200 formulas written by a separate agent that saw no table and no result ([`pipeline/data/formulas_judge.json`](pipeline/data/formulas_judge.json)); its targets were excluded from training. The decision rule (replace the shipped pack only for a gain of 5 points or more) was committed before the judge was opened.

| Table, under the game rules | Rank 1 | Top 3 | Top 5 |
|---|---|---|---|
| Previous pack (Qwen, untrained) | 61% | 75% | 79% |
| **Qwen, specialised (shipped)** | **80%** | **88%** | **92%** |
| Qwen + Wikipedia2Vec fusion, specialised | 74% | 86% | 90% |
| Wikipedia2Vec, specialised | 39% | 56% | 63% |

Formula by formula the specialised Qwen table beats the previous pack on 67, loses on 13 and ties on 120. In the situation of a real game (a target the table was trained on, a formula it never saw, taboo words refused; 1,500 formulas from a second writer, `pipeline/data/player_clues_wave2.jsonl`), it wins 78% of the accepted formulas against 36% for the previous pack. Adding that second wave to the training data brought no further gain, so it is kept as a test set. With taboo words actually refused, a random 3-word formula built from the remaining natural clues of an unseen target wins 62% of the time, against 48% before.

Caveats: the clues and the judge were both written by language models, not by players; the shipped table is retrained on every target with the validated settings, so its own held-out score cannot be measured; the game may now be too easy on targets whose clues it was trained on; and because training pulls a target's most obvious descriptors close to it, 41% of natural formulas now contain a taboo word and are refused.

The tables are in [`models/`](models), the full account in [`docs/decision.md`](docs/decision.md) (in French), and the scripts behind all these numbers in [`pipeline/`](pipeline) and [`pipeline/spike/`](pipeline/spike).

## Repository layout

```
engine-wasm/   Rust crate: vectors, exact k-NN (SIMD), taboo rules, autocomplete, daily target
pipeline/      Offline Python pipeline that builds the game data
  01_build_vocab.py    dictionary: lemmas, curated icons, lasting Wikipedia entities
  02_embed.py          embeddings, checkpointed and resumable
  03_postprocess.py    isotropy, int8 pack, target reachability and par
  04_build_definitions.py, 04b_player_clues.py    training examples (clues -> target)
  05_train_table.py    specialise an embedding table with the rule of the game
  06_verdict.py        compare tables on held-out data and independent formulas
  playtest.py          try formulas against a shipped pack
  data/                player-style clues and the 200-formula judge
  spike/               model, rule and probing experiments
models/        Trained embedding tables and their scores
docs/          decision.md: the full account of the project (French)
web/           Svelte + TypeScript interface
  public/data/         the shipped packs (vectors.bin.gz, vocab.json.gz)
.github/       CI: engine tests, build, deployment to GitHub Pages
```

## Running it locally

Requirements: Rust with the `wasm32-unknown-unknown` target, Node 22.

```sh
cd engine-wasm && cargo test        # 15 engine tests
cd ../web && npm ci
npm run build                       # compiles the engine to WebAssembly, then builds the site
npm run preview                     # serves it on http://localhost:4173
```

For interface work, `npm run wasm` once and then `npm run dev`.

## Rebuilding the game data

Requirements: Python 3.10+, an NVIDIA GPU with 4 GB of VRAM, about 9 GB of disk for the model.

```sh
cd pipeline
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # install a CUDA build of PyTorch first
python 01_build_vocab.py --lang fr
python 02_embed.py --lang fr        # about 8 minutes on an RTX 3050 Ti
python 03_postprocess.py --lang fr  # writes web/public/data/fr
```

`run_all.ps1` chains the last two steps and resumes from checkpoints.

## Credits

- Definitions used as training data: French Wiktionary and Wikipedia, CC BY-SA 4.0.
- Embeddings: [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B), Apache 2.0.
- French lemmas and frequencies: [Lexique 3.83](http://www.lexique.org/), CC BY-SA 4.0.
- Word frequencies: [wordfreq](https://github.com/rspeer/wordfreq).
- Entity names and popularity: Wikipedia article titles and the Wikimedia Pageviews API, CC BY-SA 4.0.
- Fonts: Instrument Serif, Instrument Sans and JetBrains Mono, SIL Open Font License.

## License

Copyright © 2026 Josh Soussan. All rights reserved. The source is published for viewing and evaluation; see [LICENSE](LICENSE). Third-party data and models keep their own licenses, listed above.
