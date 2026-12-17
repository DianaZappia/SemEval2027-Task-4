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

## Identify the expression

This step asks a model which expression the sentence contains, and measures the answer against the annotation.

```
python experiments/identify.py --run identify_gemma4-12b_ranked --model gemma4:12b --prompt identify_ranked --think off
python experiments/score_identification.py results/identify_gemma4-12b_ranked
```

| Prompt | Content |
|---|---|
| `identify_team` | The team's prompt, one expression |
| `identify_ranked` | Definition with English examples, up to three expressions in order of likelihood |

Several runs can be combined without using the annotation. Each candidate is supported by similar candidates from the other runs, weighted by rank:

```
python experiments/score_identification.py results/RUN_A results/RUN_B --consensus results/identify_consensus
```

Measures, in percent:

- `exact`: the first answer has exactly the words of the annotated expression.
- `found`: the first answer has a word overlap (F1) of at least 0.5 with it.
- `f1`: mean word overlap of the first answer.
- `found in list`: at least one listed answer reaches 0.5.

Words are compared with the raw sentence, characters for Japanese. `dev` and `holdout` split the sentences by expression: choose prompts on `dev` and confirm them on `holdout`.

## Rewrite with the identified expression

```
python experiments/rewrite.py --run rewrite_gemma4-12b_guided --model gemma4:12b --prompt rewrite_guided --think off --expressions results/identify_gemma4-31b_team results/identify_gemma4-31b_ranked
python experiments/score.py results/rewrite_gemma4-12b_guided
```

The expression is the first answer of the first run given in `--expressions`. Later runs fill the sentences for which earlier ones found nothing.

| Prompt | First request |
|---|---|
| `rewrite_guided` | Names the expression to remove |
| `rewrite_team` | The team's prompt, which does not name it |

With both prompts the output is refused if it is empty, unchanged, on several lines, or still contains the expression. The model is then asked again, at most twice, with the reason and the expression. Words are compared by their first five letters, as in the team's scripts.

## Combine runs in a chain

```
python experiments/chain.py --runs results/RUN_A results/RUN_B --expressions results/identify_gemma4-31b_team --output results/chain_A_B
python experiments/score.py results/chain_A_B
```

For each sentence the first acceptable paraphrase is used, in the order given. If none is acceptable, the first run is kept. Outputs with another file name are read with `DIR::FILE`, where `DIR` contains one folder per language.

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

Defaults: temperature 0.01, seed 42, two retries. A retry happens when the output is empty, truncated, unchanged or on several lines, or when Ollama stops a repeating output, and uses the next seed. If every attempt fails, the best available output is kept, or the source sentence if there is none. `progress.jsonl` records the status of each sentence.

Reasoning models may need a larger `--num-predict`, or `--think off` where supported.

Prompts are in `prompts/`. Add a file and select it with `--prompt NAME`.

## Results

`results/<run>/` contains `config.json`, `scores.json` and `<LANG>/test.system.json`. In `scores.json`, `idiom_kept_official` follows the official evaluator, while `idiom_kept_all_words` counts outputs that still contain all the idiom words. If every idiom in a language is kept, the official evaluator crashes; `score.py` records 0 in that case. The automatic score does not decide the final ranking, which is manual.
