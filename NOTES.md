# Notes: what the files are for

Task: SemEval-2027 Task 4 (Par-PARSEME), paraphrase a sentence so the idiom is gone. All scores are BERTScore with the idiom filter (0 if the idiom is still there). They are on the public train (we tuned on it too), so treat them as a proxy: the final ranking is the manual one.

To run something, read `HOW_TO_USE.md` first. Everything is plain Python (standard library) and talks to Ollama on localhost.

## Layout

```
scripts\            the code
results\tables\     result tables (CSV)
results\outputs\    raw paraphrases of gemma4:12b and gemma3:12b, one folder per language
docs\               exact prompts and config (Summary_prompt_config.md)
latex\              the report
HOW_TO_USE.md       step by step to run it
requirements.txt    Python packages for the evaluation
NOTES.md            this file
```

## Scripts (`scripts\`)

- `paraphrase.py`: the generator, one language and one model per call. Rewrites each sentence; if the result is empty, unchanged, or still contains the expression the model itself found, it asks again (`--retry`, never uses the gold). Careful: run alone its defaults are temperature 0.3, no seed, retry 0. Our setup (retry 2, temp 0.01, seed 42, thinking off for gemma4/qwen3) is set by `confronta_lingue.py`, so use that one to be comparable.
- `confronta_lingue.py`: the main runner. Loops models x languages, calls `paraphrase.py`, evaluates, writes `confronto_lingue\<LANG>\...` and the tables `risultati_lingue.csv` / `pivot_lingue.csv`. You can stop and restart it, it reuses what is done. `--report-only` only prints the table. Output names do NOT contain the seed: to change the seed use another `--out-dir`.
- `combina_modelli.py`: the chain. Generates nothing, only reads outputs already made. For each sentence it takes model A's paraphrase and, if it still contains the expression found by any model in the chain (`--incrociata`), it moves to the next model. No gold, so it works on the blind test. `--chain a,b,c` (order matters, best first), `--no-eval` (counts only), `--oracolo` (uses the gold: upper bound only, never report it as a result).
- `analisi_identificazione.py`: generates nothing, reads the `.csv` of a run. Per model and language: how often the expression found by the model matches the gold, and how often the idiom is still in the final paraphrase when identification was right vs wrong (tells if the problem is finding the expression or rewriting). `--esporta RO --model gemma4:12b` writes a list of the sentences where the idiom stays, with an empty column to judge them by hand. Uses the gold: analysis only.
- `setup_check.py`: checks Python, packages, Ollama, models, data and `evaluate_nodiv.py` and says how to fix what is missing (`--fix` creates `evaluate_nodiv.py`).
- `make_evaluate_nodiv.py`: makes `evaluate_nodiv.py` next to the official `evaluate.py` (same BERTScore, no diversity part because `diversutils` doesn't build on Windows). `confronta_lingue.py` and `combina_modelli.py` run it for you if `evaluate_nodiv.py` is missing. Japanese needs spaCy `ja_core_news_sm` and `--is_JA`.
- `confronta_modelli.py`: older Romanian-only runner (model x number of examples), needs `paraphrase_ro.py` in the same folder. Kept for the Romanian table; use `confronta_lingue.py` for anything new.

## Result tables (`results\tables\`, CSV exports of our Sheets, decimal comma)

- `Tutte_lingue.csv`: 11 models x 13 languages + mean, same config for all (retry 2, 0 examples, temp 0.01, seed 42). The table to compare against.
- `Catene_modelli.csv`: the chains (2, 3 and 6 models, reverse order) per language, plus the gold upper bound (not usable).
- `Parametri_gemma4_12b.csv`: gemma4:12b with retry 0/2/3 and temp 0.01/0.3. Retry 2 matters (+4.8), retry 3 and temperature don't.
- `Confronto_modelli.csv`: Romanian only, 137 sentences, early models with and without examples. Examples did not help, and the first gpt-oss rows used temp 0.3, so they are not comparable with the rest.

## Raw outputs (`results\outputs\<LANG>\`)

For gemma4:12b and gemma3:12b, files named `<model>_s0_r2_t0.01_e1_n0`:
- `.json`: official format, `{ "source_sent_id" (or "sent_id"), "prediction" }`. This is what gets submitted and evaluated.
- `.csv` (`;` separated): same rows with original sentence, expression found by the model, paraphrase, retries used. Columns with `gold`/`auto` in the name use the gold: analysis only.

When you run things yourself, everything lands in `confronto_lingue\<LANG>\` (also `valutazioni.json` = score cache, `combo_*` = chain results, `.log`, `_eval.json`: not needed in the repo).

Evaluate by hand from `...\par-parseme\tools`: `python evaluate_nodiv.py <gold.json> <pred.json>`.

## Main results (train, 13 languages, mean)

| System | Mean |
|---|---|
| gemma4:12b alone | 72.12 |
| ministral-3:14b alone | 71.59 |
| chain gemma4:12b, ministral-3:14b | 73.72 |
| chain gemma4:12b, ministral-3:14b, ministral-3:3b | 75.68 |
| chain with 6 models | 76.53 |
| reverse order (ministral-3:14b first) | 73.08 |

Caveats: measured on the train we tuned on (several chains tried on the same data, so slightly optimistic), manual evaluation may weigh fidelity differently, about 7 of 10 replacements swap an already fine paraphrase for another, and a chain needs the generations of every model in it. We'd go with the 3-model chain: 6 models add less than 1 point for double the compute.

## Group findings (18/12, not ours)

Giorgio: identifying the expression with gemma4:31b (RunPod) and paraphrasing with gemma4:12b gives 75.60; 31b for both gives 80.33 macro. The 31b does not fit in 16 GB, so whether it is allowed is a question for the call/tutor. Francesco: the prompt wording changes results a lot, so we must align on one configuration before comparing. Mistral 5 Nano/Flash (open weights, 17/12) are too big for 16 GB: not usable locally, report mention only.

## Don't forget

- Never put API keys in chat or in the repo.
- The final submission must not contain empty predictions.
- Same config for everyone before comparing numbers (prompt, retry, temperature, seed, thinking off).
