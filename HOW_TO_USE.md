# How to run it (step by step)

This is the order we use. Commands are PowerShell; on Linux/Mac swap `\` with `/` and the backtick with `\`. We only ran it on Windows (Python 3, RTX 5060 Ti 16 GB), so if something breaks on another setup, tell us.

## 0. What you need

- Python 3 and [Ollama](https://ollama.com) running (`ollama --version` should answer).
- The data is already in this repo: `Database\par-parseme\` (one folder per language with `train.json`, plus `trial\`, `baseline-results\` and `tools\`).
- A GPU with enough memory for the model you pick. 16 GB covers everything we used (gemma4:12b is about 8 GB).

## 1. Set three paths (every new PowerShell window)

Edit only the first line:

```powershell
$REPO = "C:\path\to\SemEval2027-Task-4"       # <- where you cloned this repo
$ROOT = "$REPO\Database\par-parseme"
mkdir runs -Force; cd runs                    # work folder OUTSIDE the repo: all outputs land here
```

All the commands below use `$REPO` and `$ROOT`. Don't run from inside the repo, otherwise `confronto_lingue\` ends up in it.

## 2. Install the Python packages (once)

```powershell
pip install -r $REPO\requirements.txt
python -m spacy download ja_core_news_sm      # only if you evaluate Japanese
```

## 3. Check your setup (once, 10 seconds)

```powershell
python $REPO\Scripts\setup_check.py --root $ROOT --models gemma4:12b,ministral-3:14b,ministral-3:3b --fix
```

It lists what is missing (packages, Ollama, models, data, `evaluate_nodiv.py`) and how to fix each thing. `Database\par-parseme\tools\evaluate_nodiv.py` is already in the repo; if it is ever missing, `--fix` recreates it from `evaluate.py` (the official `evaluate.py` needs `diversutils`, which doesn't build on Windows; the copy drops the diversity part, BERTScore is identical). Always evaluate from the `tools` folder (the scripts already do it).

## 4. Download the models (once)

```powershell
ollama pull gemma4:12b
ollama pull ministral-3:14b
ollama pull ministral-3:3b
```

Use the same tags we used, otherwise numbers can differ. The Ollama version and the models we had are in `Docs\ollama_versioni.txt`. To record yours:

```powershell
ollama --version | Out-File ollama_versioni.txt -Encoding utf8
ollama list | Out-File ollama_versioni.txt -Encoding utf8 -Append
```

## 5. Quick test (a few minutes), do this first

One language, one sentence out of ten, a small model:

```powershell
python $REPO\Scripts\confronta_lingue.py --root $ROOT --models gemma3:4b --langs RO --every 10
```

If it prints a table with a BERTScore, the setup works. If something is wrong it says what, see "Known problems".

## 6. Full run (hours)

All 13 languages, all sentences. Two configurations:

**Our config** (default): our prompt, retry 2, 0 examples, temperature 0.01, seed 42, thinking off for gemma4/qwen3 (all set by the script):

```powershell
python $REPO\Scripts\confronta_lingue.py --root $ROOT --models gemma4:12b,ministral-3:14b,ministral-3:3b
```

About 2.5 hours per model.

**Official baseline config** (`--mode official`): the organizers' prompt (system + user message), temperature 0.01, no retry, no examples. The script forces these; seed 42, `num_predict` 1500 and thinking off for gemma4/qwen3 are our additions. File names get the suffix `_official`, so nothing is overwritten:

```powershell
python $REPO\Scripts\confronta_lingue.py --root $ROOT --mode official --models gemma4:12b,gemma3:4b
```

**Prompt ladder** (baseline parameters, only the prompt text changes; `ufficiale` and `nostro` reuse the files of the baseline and of the retry-0 runs):

```powershell
python $REPO\Scripts\confronta_lingue.py --root $ROOT --prompts scarno,medio,ufficiale,ufficiale_task,nostro --models gemma4:12b
```

You can stop (Ctrl+C) and restart the same command: finished runs are reused. `--report-only` just prints the table of what is already done. Results go to `confronto_lingue\<LANG>\` in the folder you run from. `--every 10` takes one sentence out of ten (quick tests; the file names change, so they don't mix with full runs).

## 7. Log every experiment in one CSV

After each run of `confronta_lingue.py`, from the same folder, add its results to the single log. It compares each experiment with the official baseline of the same model and flags failures (worse, no effect, missing languages). First the baseline, once per model:

```powershell
$REG = "$REPO\Results\Tables\Registro_esperimenti.csv"
python $REPO\Scripts\registro_esperimenti.py --registro $REG --step 01_baseline --baseline --descrizione "official prompt and parameters"
```

Then every other step (use `--params "top_k=20"` for options the runner does not write, `--fallimento "reason"` to flag a failure by hand, `--filtro` to take only some configurations of the last run):

```powershell
python $REPO\Scripts\registro_esperimenti.py --registro $REG --step 02_prompt_scarno --descrizione "minimal prompt" --nota "..."
python $REPO\Scripts\registro_esperimenti.py --registro $REG --mostra
```

Notes: `risultati_lingue.csv` only holds the last run, so register right after each run. The comparison needs the same `--every` as the baseline (a quick test is shown as "not comparable"). The "no effect" threshold is +-0.5 points on the mean, a rough estimate: the seed was never varied.

## 8. Chain (minutes, no Ollama needed)

Needs the outputs of step 6 (or the ones in `Results\Outputs`, copy them into `confronto_lingue\<LANG>\`). Order matters, put the best model first:

```powershell
python $REPO\Scripts\combina_modelli.py --root $ROOT --chain gemma4:12b,ministral-3:14b,ministral-3:3b --incrociata
```

`--no-eval` prints only the counts (seconds). Don't use `--oracolo` for results: it uses the gold and is only an upper bound.

## 9. Where the model goes wrong (minutes, no Ollama needed)

```powershell
python $REPO\Scripts\analisi_identificazione.py
python $REPO\Scripts\analisi_identificazione.py --esporta RO --model gemma4:12b
```

The first prints, per model and language, how often the expression found by the model matches the gold, and how often the idiom survives when identification was right vs wrong. The second writes the sentences where the idiom survives, with an empty column to judge them by hand. Both use the gold: analysis only.

## 10. Read the results

See `NOTES.md`. Short version: `.json` = what you submit, `.csv` = same rows with the expression the model found and the retries used, `pivot_lingue.csv` = languages x models, `combo_*` = chains.

## Known problems

- **`non trovo ...train.json`, language skipped**: `--root` is wrong. It must be the `par-parseme` folder, with one folder per language inside (`$ROOT` above). Both `train.json` and `train.gold.json` are accepted.
- **`ERRORE: non trovo ...<root>...`**: a command copied with a placeholder. Use the `$ROOT` variable from step 1.
- **`Ollama non risponde`**: start Ollama (`ollama serve`) or pass `--host`. You only need it to generate; evaluating, chains and analysis work without it.
- **Output names don't contain the seed**: to try another seed use another `--out-dir`, otherwise existing files are reused.
- **`valutazione non riuscita`**: run `evaluate_nodiv.py` by hand from `tools` to see the real error (usually a missing package, or Japanese without `ja_core_news_sm`).
- **gpt-oss:20b is not reproducible** (same config, different scores). The Gemma and Ministral runs we did are.
- **An empty paraphrase** crashes BERTScore; the scripts replace it with the original sentence (it scores 0). The final submission must not contain empty predictions.
- `confronta_modelli.py` needs `paraphrase_ro.py` next to it.
