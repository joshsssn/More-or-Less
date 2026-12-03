# Brief: write an evaluation set for a French word-arithmetic game

In the game a TARGET is shown and the player types a formula of 2 to 4 dictionary words joined by
"+" whose combined meaning points at the target, e.g. "fer + Paris + monument" for the target
"Tour Eiffel", or "abeille + maison" for "ruche". Your formulas will judge embedding models, so
write them the way an ordinary French-speaking player thinks: obvious, everyday associations
(category, typical attribute, place, colour, era, job, what it is used for...). Do not be clever
or obscure.

Working directory: c:\Users\Joshs\Desktop\lab\Vecto\pipeline

Inputs. Read these and NOTHING else in the repository, so that you stay unbiased (in particular do
not read docs/, logs, tables, results, or any other file in cache/):
- cache/synth/targets_all.txt : the 1,484 possible targets, one per line (common nouns in
  lowercase, and names/expressions such as "Dark Vador", "Tour Eiffel", "Trou noir").
- cache/synth/vocab_words.txt : the 17,101 dictionary entries, one per line. Every operand MUST be
  an exact line of this file (same accents, same capitalisation). Common words are lemmas: nouns in
  the singular, adjectives in the masculine singular, verbs in the infinitive.
- spike/formulas.py and spike/formulas_new.py : formulas that already exist. Do NOT reuse any
  target that appears in those two files.

Task: write 200 formulas, each for a different target taken from targets_all.txt.
- About half names/expressions (capitalised entries), half common nouns. Spread over many themes
  (animals, food, objects, jobs, places, history, science, films, characters, sport, music, brands,
  nature...).
- Each formula has 2, 3 or 4 operands joined by " + ". Vary the lengths (about a third each).
- An operand must not be the target, must not be a word contained in the target's name, and must
  not belong to the target's word family (no "royal" for "roi").
- Avoid near-synonyms of the target as operands (no "bateau" for "navire"): describe it instead.
- Verify every operand and every target is an exact full line of the relevant file (whole-line
  grep). Replace any operand that does not exist by another natural word that does. Do not keep a
  formula you could not verify.

Output: cache/synth/formulas_judge.json, a JSON array of 200 two-element arrays
[["mot + mot + mot", "Cible"], ...], UTF-8, formula first, target second, target spelled exactly
as in targets_all.txt.

Do not modify any other file. Do not run any model or benchmark. When done, report the number of
formulas written, how many targets are names versus common nouns, and anything you were unsure of.
