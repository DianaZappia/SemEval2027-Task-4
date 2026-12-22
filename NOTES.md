# Notes: what the files are for

Task: SemEval-2027 Task 4 (Par-PARSEME), paraphrase a sentence so the idiom is gone. All scores are BERTScore with the idiom filter (0 if the idiom is still there). They are on the public train (we tuned on it too), so treat them as a proxy: the final ranking is the manual one.

To run something, read `HOW_TO_USE.md` first. Everything is plain Python (standard library) and talks to Ollama on localhost.

## Layout

```
Database\par-parseme\   official shared-task data: one folder per language (train.json, train.blind.json),
                        trial\ (EN, FR), baseline-results\ (organizers' baseline outputs), tools\ (evaluate.py ...)
Scripts\                the code
Results\Tables\         result tables (CSV)
Results\Outputs\        raw paraphrases, one folder per language
Docs\                   exact prompts and config (Summary_prompt_config.md), Ollama versions
latex\                  the report
HOW_TO_USE.md           step by step to run it
requirements.txt        Python packages for the evaluation
NOTES.md                this file
```

## Scripts (`Scripts\`)

- `paraphrase.py`: the generator, one language and one model per call. Modes: `one` (our prompt, one step), `two` (identify the expression, then rewrite), `official` (the organizers' prompt), `prompt` (a level of the prompt ladder, `--prompt scarno|medio|ufficiale_task`). If the result is empty, unchanged, or still contains the expression the model itself found, it asks again (`--retry`, never uses the gold). Careful: run alone its defaults are temperature 0.3, no seed, retry 0. Our setup is set by `confronta_lingue.py`, so use that one to be comparable.
- `confronta_lingue.py`: the main runner. Loops models x languages, calls `paraphrase.py`, evaluates, writes `confronto_lingue\<LANG>\...` and the tables `risultati_lingue.csv` / `pivot_lingue.csv`. You can stop and restart it, it reuses what is done. `--report-only` only prints the table. `--mode official` runs the official baseline setup (see below). `--prompts scarno,medio,ufficiale,ufficiale_task,nostro` runs the prompt ladder with the baseline parameters (`ufficiale` and `nostro` reuse files already made). Output names do NOT contain the seed: to change the seed use another `--out-dir`.
- `combina_modelli.py`: the chain. Generates nothing, only reads outputs already made. For each sentence it takes model A's paraphrase and, if it still contains the expression found by any model in the chain (`--incrociata`), it moves to the next model. No gold, so it works on the blind test. `--chain a,b,c` (order matters, best first), `--no-eval` (counts only), `--oracolo` (uses the gold: upper bound only, never report it as a result).
- `analisi_identificazione.py`: generates nothing, reads the `.csv` of a run. Per model and language: how often the expression found by the model matches the gold, and how often the idiom is still in the final paraphrase when identification was right vs wrong (tells if the problem is finding the expression or rewriting). `--esporta RO --model gemma4:12b` writes the sentences where the idiom stays, with an empty column to judge them by hand. Uses the gold: analysis only.
- `registro_esperimenti.py`: the single CSV for the study (`Results\Tables\Registro_esperimenti.csv`): one row per experiment with mean and per-language BERTScore, always compared with the official baseline of the same model (delta, improves / no effect / worsens), and failures flagged with the reason and the languages that get worse. See `HOW_TO_USE.md`, step 7.
- `setup_check.py`: checks Python, packages, Ollama, models, data and `evaluate_nodiv.py` and says how to fix what is missing (`--fix` creates `evaluate_nodiv.py`).
- `make_evaluate_nodiv.py`: makes `evaluate_nodiv.py` next to the official `evaluate.py` (same BERTScore, no diversity part because `diversutils` doesn't build on Windows). The runners call it if `evaluate_nodiv.py` is missing. Japanese needs spaCy `ja_core_news_sm` and `--is_JA`.
- `confronta_modelli.py`: older Romanian-only runner (model x number of examples), needs `paraphrase_ro.py` in the same folder. Kept for the Romanian table; use `confronta_lingue.py` for anything new.

## Our config vs the official baseline

| | Official baseline (`mwe_baseline`) | Our config (`--mode one`) |
|---|---|---|
| Prompt | one call, system + user message, "remove multiword expressions, preserve as many words as possible" | our prompt, no system message, explains what counts as an idiom |
| Temperature | 0.01 | 0.01 |
| Examples | none | none |
| Retry | none | up to 2 (the model's own expression still there, or sentence unchanged) |
| Seed / `num_predict` | not set | 42 / 1500 |
| Thinking | not set | off for gemma4/qwen3, `low` for gpt-oss |
| top_k, top_p, repeat penalty | not set (each model's default in Ollama) | not set |

`--mode official` forces the baseline column (our seed, `num_predict` and thinking-off still apply, and we keep only the last line of the answer, the baseline keeps all of it). Everything else in this file (the tables below) is our config, not the baseline.

## Result tables (`Results\Tables\`, CSV exports of our Sheets, decimal comma)

- `Tutte_lingue.csv`: 11 models x 13 languages + mean, same config for all (our config: retry 2, 0 examples, temp 0.01, seed 42). The table to compare against.
- `Catene_modelli.csv`: the chains (2, 3 and 6 models, reverse order) per language, plus the gold upper bound (not usable).
- `Parametri_gemma4_12b.csv`: gemma4:12b with retry 0/2/3 and temp 0.01/0.3. Retry 2 matters (+4.8), retry 3 and temperature don't.
- `Confronto_modelli.csv`: Romanian only, 137 sentences, early models with and without examples. Examples did not help, and the first gpt-oss rows used temp 0.3, so they are not comparable with the rest.

## Raw outputs (`Results\Outputs\<LANG>\`)

Files named `<model>_s0_r2_t0.01_e1_n0` (our config) for the models we kept in the repo (gemma4:12b, gemma3:12b, and the chain models; the rest is regenerable with `confronta_lingue.py`):
- `.json`: official format, `{ "source_sent_id" (or "sent_id"), "prediction" }`. This is what gets submitted and evaluated.
- `.csv` (`;` separated): same rows with original sentence, expression found by the model, paraphrase, retries used. Columns with `gold`/`auto` in the name use the gold: analysis only.

When you run things yourself, everything lands in `confronto_lingue\<LANG>\` of the folder you run from (also `valutazioni.json` = score cache, `combo_*` = chain results, `.log`, `_eval.json`: not needed in the repo).

Evaluate by hand from `Database\par-parseme\tools`: `python evaluate_nodiv.py <gold.json> <pred.json>`.

## Main results (train, 13 languages, mean, our config)

| System | Mean |
|---|---|
| gemma4:12b alone | 72.12 |
| ministral-3:14b alone | 71.59 |
| chain gemma4:12b, ministral-3:14b | 73.72 |
| chain gemma4:12b, ministral-3:14b, ministral-3:3b | 75.68 |
| chain with 6 models | 76.53 |
| reverse order (ministral-3:14b first) | 73.08 |

Caveats: measured on the train we tuned on (several chains tried on the same data, so slightly optimistic), manual evaluation may weigh fidelity differently, about 7 of 10 replacements swap an already fine paraphrase for another, and a chain needs the generations of every model in it. We'd go with the 3-model chain: 6 models add less than 1 point for double the compute.

Where it fails (`analisi_identificazione.py`, gemma4:12b): it finds the right expression in 71% of the sentences. When it does, the idiom survives in 5% of them; when it doesn't, in 61%. About 4 out of 5 surviving idioms start from a wrong identification.

## Group findings (18-21/12, not ours)

- Giorgio: identifying the expression with gemma4:31b (RunPod) and paraphrasing with gemma4:12b gives 75.60; 31b for both gives 80.33, chain 31b -> 12b -> ministral 81.55. Giving the model the idioms already annotated in the training data (each sentence only uses the idioms of the other sentences) gives 82.79 / 83.46. The gain depends on how many known idioms the test has (the organizers say about a third). Code and README on his branch.
- Francesco: the prompt wording changes results a lot, so we align on one configuration before comparing.
- Mistral 5 Nano/Flash (open weights, 17/12) are too big for 16 GB: report mention only.

## For the report (tutor call, 21/12)

- Exam: no hardware limits, big models are valued. Competition rules are separate.
- The grade rewards idea, originality, robustness (correct test set and metrics) and reproducible code, not the score.
- Say what the improvement over the baseline comes from: model size/family, prompt, approach. Same prompt on both models, same model with both prompts; ablation one component at a time.
- Include failures (approaches that did not help, e.g. examples in the prompt, temperature, third retry, qwen3:14b).
- A chain is fine if its check does not use the ground truth.
- Fine-tuning: LoRA/adapters on a small model, few epochs, split by idiom (not by sentence) to avoid memorization.

## Don't forget

- Never put API keys in chat or in the repo.
- The final submission must not contain empty predictions.
- Same config for everyone before comparing numbers (prompt, retry, temperature, seed, thinking off).

## Prompt ladder (same model, baseline parameters, only the text changes)

| Level | System message | What the prompt says |
|---|---|---|
| `scarno` | no | "paraphrase this sentence", nothing about idioms |
| `medio` | no | + "to remove multiword expressions" |
| `ufficiale` | yes | the organizers' baseline: + role, "keep the same meaning", "preserve as many words as possible" |
| `ufficiale_task` | yes | + what the task is: exactly one idiom/fixed expression/light verb, replace it, no other idiom (our addition, isolates the task description) |
| `nostro` | no | our prompt (role, what counts as an idiom, grammar), run with retry 0 |

All levels end with "respond only with the rephrased sentence", so the output format is not a variable.
