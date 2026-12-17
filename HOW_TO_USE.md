# How to run it (step by step)

This is the order we use. Commands are PowerShell, on Linux/Mac swap `\` with `/` and the backtick with `\`. We only ran it on Windows (Python 3, RTX 5060 Ti 16 GB), so if something breaks on another setup, tell us.

## 0. What you need

- Python 3 and [Ollama](https://ollama.com) running (`ollama --version` should answer).
- The official data: the `par-parseme` folder of `sharedtask-data` (one folder per language with `train.json`, plus `tools\`). It is NOT in this repo.
- A GPU with enough memory for the model you pick. 16 GB covers everything we used (gemma4:12b is about 8 GB).

## 1. Install the Python packages (once)

```powershell
pip install -r requirements.txt
python -m spacy download ja_core_news_sm      # only if you evaluate Japanese
```

## 2. Check your setup (once, 10 seconds)

```powershell
python scripts\setup_check.py --root "<path>\par-parseme" --models gemma4:12b,ministral-3:14b,ministral-3:3b --fix
```

It lists what is missing (packages, Ollama, models, data, `evaluate_nodiv.py`) and how to fix each thing. With `--fix` it also creates `evaluate_nodiv.py`. The runners do that automatically too if it is missing, so this step is a safety net, not a must.

What `evaluate_nodiv.py` is: the official `evaluate.py` needs `diversutils`, which doesn't build on Windows. `make_evaluate_nodiv.py` makes a copy without the diversity part (BERTScore is identical). To do it by hand, from the data's `tools` folder:

```powershell
cd "<path>\par-parseme\tools"
python "<path to this repo>\scripts\make_evaluate_nodiv.py"
```

It creates `evaluate_nodiv.py` next to `evaluate.py`; the original is not touched. Always run the evaluation from that `tools` folder (the scripts already do it).

## 3. Download the models (once)

```powershell
ollama pull gemma4:12b
ollama pull ministral-3:14b
ollama pull ministral-3:3b
```

Use the same tags we used, otherwise numbers can differ.

## 4. Quick test (a few minutes), do this first

One language, one sentence out of ten, a small model:

```powershell
python scripts\confronta_lingue.py --root "<path>\par-parseme" --models gemma3:4b --langs RO --every 10
```

If it prints a table with a BERTScore, the setup works. If something is wrong it says what, see "Known problems".

## 5. Full run (hours)

All 13 languages, all sentences, our fixed config (retry 2, 0 examples, temperature 0.01, seed 42, thinking off for gemma4/qwen3, all set by the script):

```powershell
python scripts\confronta_lingue.py --root "<path>\par-parseme" --models gemma4:12b,ministral-3:14b,ministral-3:3b
```

About 2.5 hours per model. You can stop (Ctrl+C) and restart the same command: finished runs are reused. `--report-only` just prints the table of what is already done. Results go to `confronto_lingue\<LANG>\` in the folder you run from.

## 6. Chain (minutes, no Ollama needed)

Needs the outputs of step 5. Order matters, put the best model first:

```powershell
python scripts\combina_modelli.py --root "<path>\par-parseme" --chain gemma4:12b,ministral-3:14b,ministral-3:3b --incrociata
```

`--no-eval` prints only the counts (seconds). Don't use `--oracolo` for results: it uses the gold and is only an upper bound.

## 7. Read the results

See `NOTES.md`. Short version: `.json` = what you submit, `.csv` = same rows with the expression the model found and the retries used, `pivot_lingue.csv` = languages x models, `combo_*` = chains.

## Known problems

- **`non trovo ...train.json (ne' train.gold.json)`, language skipped**: `--root` is wrong. It must be the `par-parseme` folder, with one folder per language inside. Both `train.json` (old zip) and `train.gold.json` (new release) are accepted.
- **`Ollama non risponde`**: start Ollama (`ollama serve`) or pass `--host`. You only need it to generate; evaluating and chains work without it.
- **Output names don't contain the seed**: to try another seed use another `--out-dir`, otherwise existing files are reused.
- **`valutazione non riuscita`**: run `evaluate_nodiv.py` by hand from `tools` to see the real error (usually a missing package, or Japanese without `ja_core_news_sm`).
- **gpt-oss:20b is not reproducible** (same config, different scores). The Gemma and Ministral runs we did are.
- **An empty paraphrase** crashes BERTScore; the scripts replace it with the original sentence (it scores 0). The final submission must not contain empty predictions.
- `confronta_modelli.py` needs `paraphrase_ro.py` next to it.
