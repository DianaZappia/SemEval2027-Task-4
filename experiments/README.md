# Multilingual experiments

Common pipeline for [Par-PARSEME](https://unidive.lisn.upsaclay.fr/doku.php?id=other-events:par-parseme), SemEval-2027 Task 4. It runs local models through Ollama and scores them with the unmodified official evaluator.

The official data is expected in `../parseme-data/par-parseme`, next to this repository. Use `--data-dir` for another location.

## Run

```
source .venv/bin/activate
python experiments/generate.py --run gemma3-4b_zero-shot --model gemma3:4b
python experiments/score.py results/gemma3-4b_zero-shot
```

Quick trial on five sentences in two languages:

```
python experiments/generate.py --run trial --model gemma3:4b --langs FR SV --limit 5
```

Repeat the same command to resume an interrupted run. A run name cannot be reused with different settings.

## Score the official baseline

```
python experiments/score.py ../parseme-data/par-parseme/baseline-results --output results/baseline/scores.json
```

## Test phase

```
python experiments/generate.py --run final --model MODEL --split test
python experiments/package.py results/final
```

`package.py` validates the files and writes `submission.zip` in the layout used by the 2026 pilot. Check it against the 2027 instructions once they are published.

## Task rules applied

- Generation reads only blind files. The marked idiom is used only for scoring.
- Models run locally.
- One paraphrase is written for every sentence, and identifiers keep the field name of the blind file.
- Test data must never be used for development.

## Settings

Defaults: temperature 0.01, seed 42, two retries. A retry happens when the output is empty, truncated, unchanged or on several lines, and uses the next seed. If every attempt fails, the best available output is kept, or the source sentence if there is none. `progress.jsonl` records the status of each sentence.

Reasoning models may need a larger `--num-predict`, or `--think off` where supported.

Prompts are in `prompts/`. Add a file and select it with `--prompt NAME`.

## Results

`results/<run>/` contains `config.json`, `scores.json` and `<LANG>/test.system.json`. In `scores.json`, `idiom_kept_official` follows the official evaluator, while `idiom_kept_all_words` counts outputs that still contain all the idiom words. If every idiom in a language is kept, the official evaluator crashes; `score.py` records 0 in that case. The automatic score does not decide the final ranking, which is manual.
