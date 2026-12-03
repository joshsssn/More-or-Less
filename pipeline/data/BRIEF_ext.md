# Brief: write player-style clues for a French word-association game

In the game a TARGET is shown and the player types a formula of 2 to 4 words joined by "+" whose
combined meaning points at the target, e.g. "père + espace + méchant" or "casque + sombre + sabre"
for the target "Dark Vador", "abeille + maison" for "ruche", "fer + Paris + monument" for
"Tour Eiffel". We need, for every target, the words an ordinary French-speaking player would
think of.

You are given a chunk number K. Working directory: c:\Users\Joshs\Desktop\lab\Vecto\pipeline

Inputs (read only these two files, nothing else in the repository):
- cache/synth/ext_K.txt : 250 targets, one per line (common nouns in lowercase, or
  names/expressions).
- cache/synth/vocab_words.txt : the 17,101 dictionary entries of the game. Clue words should be
  entries of this file whenever possible (common words are lemmas: nouns in the singular,
  adjectives in the masculine singular, verbs in the infinitive; names are capitalised). You do not
  need to check every word, but when unsure whether a word exists, check it, and prefer very common
  words. Words that are not in the file are simply dropped later.

For EACH target, in the order of the file, produce one JSON object on one line:

    {"t": "<target exactly as in the file>", "f": [["mot","mot"], ["mot","mot","mot"], ["mot","mot","mot"], ["mot","mot","mot","mot"]], "a": ["mot", ... 12 words]}

- "f": four different formulas a player could type to reach the target, of 2, 3, 3 and 4 words.
  Each formula combines different facets of the target (what kind of thing it is, a typical
  attribute, a place, a colour, an era, a use, a famous association...). Use different words across
  the four formulas where you can.
- "a": twelve further single-word associations a player might think of, most typical first.

Rules for every clue word:
- French, a single dictionary entry: a common word in its base form (lowercase), or a well-known
  name exactly as it is capitalised ("Paris", "Japon", "Star Wars").
- Never the target itself, never a word that appears in the target's name, never a word of the same
  family as the target (no "royal" for "roi").
- Avoid plain synonyms of the target; prefer words that describe it.
- Everyday vocabulary only. No rare, technical or literary words.

Output: write all lines to cache/synth/extclues_K.jsonl (UTF-8, one JSON object per line, one line per
target, same order as the input file, no blank lines, no surrounding array). Write it in several
steps if easier, but the final file must have exactly one valid JSON line per target. Then validate:
every line parses as JSON and the "t" values match the input file line by line.

Use your own subfolder of the scratchpad for any working file, because other writers share it. Do not modify any other file. When done, report the number of lines written and whether validation
passed.
