# Notes: what the files are for

Task: SemEval-2027 Task 4 (Par-PARSEME), paraphrase a sentence so the idiom is gone. All numbers below are BERTScore with the idiom filter (0 if the idiom is still there), averaged over the 13 train languages (1,601 sentences). It's the public train, so treat them as a proxy, not the final ranking (that one is manual).

## Scripts (no extra libraries, they talk to Ollama on localhost)

- `paraphrase.py`: the generator. One language, one model. Asks the model to rewrite each sentence; if the result is empty, unchanged, or still contains the expression the model itself found, it asks again (max 2 retries). Never uses the gold.
- `confronta_lingue.py`: the runner. Loops models x languages, calls `paraphrase.py`, evaluates with `evaluate_nodiv.py`, writes everything in `confronto_lingue\<LANG>\` plus a summary table (`pivot_lingue.csv`). Restart-safe: it skips what is already done. `--report-only` just prints the table.
- `combina_modelli.py`: the chain. Generates nothing, only reads the outputs already made. For each sentence it takes model A's paraphrase and, if it still contains the expression found by ANY model in the chain, it moves to the next model. No gold, so it works on the blind test too. Options: `--chain a,b,c` (order matters, put the best first), `--incrociata` (use all models' expressions), `--no-eval` (counts only), `--oracolo` (uses the gold, an upper bound only, never report it as a result).

## Docs

- `prompt_e_configurazione_T4.md`: the exact prompts (paraphrase, identification, retry) and the fixed config (retry 2, 0 examples, temperature 0.01, seed 42, thinking off). Read this if you want to align prompts.

## How to read the output files

For every run, in `confronto_lingue\<LANG>\<model>_s0_r2_t0.01_e1_n0`:
- `.json`: the official format, a list of `{ "source_sent_id" (or "sent_id"): ..., "prediction": ... }`. This is what you submit and what `evaluate_nodiv.py` reads.
- `.csv` (`;` separated): same rows plus original sentence, expression found by the model, paraphrase, retries used. The columns with `gold` or `auto` in the name use the gold, they are for analysis only.
- `valutazioni.json` caches the scores, so nothing is evaluated twice. `combo_*` files are chain results.

Evaluate from `...\par-parseme\tools`: `python evaluate_nodiv.py <gold.json> <pred.json>` (Japanese needs `--is_JA`).

## Main results so far (train, 13 languages)

| System | Mean |
|---|---|
| gemma4:12b alone | 72.12 |
| ministral-3:14b alone | 71.59 |
| chain gemma4:12b, ministral-3:14b | 73.72 |
| chain gemma4:12b, ministral-3:14b, ministral-3:3b | 75.68 |
| reverse order (ministral first) | 73.08 |

Caveats: measured on the train we also tuned on, manual evaluation may weigh fidelity differently, and the chain needs the generations of every model in it.

## Don't forget

- Never put API keys in chat or in the repo.
- The final submission must not contain empty predictions.
- Same config for everyone before comparing numbers (prompt, retry, temperature, seed, thinking off for gemma4/qwen3).
