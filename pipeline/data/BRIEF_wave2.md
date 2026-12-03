# Brief: a second, different set of player formulas for a French word-association game

In the game a TARGET is shown and the player types a formula of 2 to 4 words joined by "+" whose
combined meaning points at the target, e.g. "père + espace + méchant" for "Dark Vador",
"abeille + maison" for "ruche", "fer + Paris + monument" for "Tour Eiffel".

Another writer has already produced the most obvious formulas for these targets. Your job is to
write what a DIFFERENT player would type: still natural and everyday, but approaching the target
from other angles (where you meet it, what it does, what it is made of, who uses it, what it
reminds you of, a scene, an era, a sensation...). Do not be obscure: a friend reading your formula
should still say "ah yes, of course".

You are given a chunk number K. Working directory: c:/Users/Joshs/Desktop/lab/Vecto/pipeline

Inputs (read only these two files, nothing else in the repository):
- cache/synth/targets_K.txt : about 247 targets, one per line.
- cache/synth/vocab_words.txt : the 17,101 dictionary entries of the game. Clue words should be
  entries of this file (common words are lemmas: nouns in the singular, adjectives in the masculine
  singular, verbs in the infinitive; names are capitalised). Prefer very common words; words that
  are not in the file are dropped later.

For EACH target, in the order of the file, produce one JSON object on one line:

    {"t": "<target exactly as in the file>", "f": [["mot","mot"], ["mot","mot"], ["mot","mot","mot"], ["mot","mot","mot"], ["mot","mot","mot"], ["mot","mot","mot","mot"]]}

- "f": six different formulas of 2, 2, 3, 3, 3 and 4 words. Try not to repeat a word across the six.

Rules for every clue word:
- French, a single dictionary entry: a common word in its base form (lowercase), or a well-known
  name exactly as it is capitalised.
- Never the target itself, never a word that appears in the target's name, never a word of the same
  family as the target.
- Avoid plain synonyms of the target; prefer words that describe or evoke it.

Output: write all lines to cache/synth/wave2_K.jsonl (UTF-8, one JSON object per line, one line per
target, same order as the input file, no blank lines). Use your own subfolder of the scratchpad for
any working file, because other writers share it. Then validate: every line parses as JSON and the
"t" values match the input file line by line.

Do not modify any other file. When done, report the number of lines written and whether validation
passed.
