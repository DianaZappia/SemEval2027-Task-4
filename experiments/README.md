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

## Use known idioms

`lexicon.py` looks for idioms annotated in the training set. When one occurs in a sentence it becomes the expression, otherwise the first answer of the runs given in `--expressions` is kept. On the training set a sentence never uses its own idiom, nor that of an identical sentence.

```
python experiments/lexicon.py --run identify_lexicon_gemma4-31b --expressions results/identify_gemma4-31b_team results/identify_gemma4-31b_ranked
python experiments/score_identification.py results/identify_lexicon_gemma4-31b
```

An idiom matches when the first five letters of each of its words occur within its length plus three words. Idioms with fewer than two words of three letters or more are left out, and so are Japanese idioms shorter than three characters. For other data, such as `check_data`, pass `--split` and `--target-data-dir`; the lexicon is still read from `--data-dir`.

## Rewrite with the identified expression

```
python experiments/rewrite.py --run rewrite_gemma4-12b_guided --model gemma4:12b --prompt rewrite_guided --think off --expressions results/identify_gemma4-31b_team results/identify_gemma4-31b_ranked
python experiments/score.py results/rewrite_gemma4-12b_guided
```

The first answer of each run given in `--expressions` is collected. The prompt and the retries name the first one found, in the order given.

| Prompt | First request |
|---|---|
| `rewrite_guided` | Names the expression to remove |
| `rewrite_team` | The team's prompt, which does not name it |

With both prompts the output is refused if it is empty, unchanged, on several lines, or still contains one of the collected expressions. The model is then asked again, at most twice, with the reason and the expression still present. Words are compared by their first five letters, as in the team's scripts. `--check first` checks only the first expression, as the runs of 17 December did.

`--reuse RUN...` copies from earlier runs with the same model, prompt and settings every paraphrase whose first expression is unchanged, and generates only the others. With a different `--check`, or several expressions per sentence, only paraphrases that pass the new checks are copied. The first run given wins:

```
python experiments/rewrite.py --run rewrite_gemma4-31b_check --model gemma4:31b --prompt rewrite_team --think off --expressions results/identify_gemma4-31b_team results/identify_gemma4-31b_ranked --reuse results/rewrite_gemma4-31b_team
```

A copied paraphrase is the one a fresh run would give if the model answers the same request in the same way, which Ollama does not guarantee.

## Combine runs in a chain

```
python experiments/chain.py --runs results/RUN_A results/RUN_B --expressions results/identify_gemma4-31b_team --output results/chain_A_B
python experiments/score.py results/chain_A_B
```

For each sentence the first acceptable paraphrase is used, in the order given. It must not contain the first answer of any run in `--expressions`. If none is acceptable, the first run is kept. Outputs with another file name are read with `DIR::FILE`, where `DIR` contains one folder per language.

## Read a sample by hand

The final ranking is manual. `sheet.py` writes a sheet to score paraphrases on the official scale, with systems in a random order on each row:

```
python experiments/sheet.py make --runs results/RUN_A results/RUN_B --only-different --per-language 5 --langs FR PT --output sheets/A_vs_B
python experiments/sheet.py score sheets/A_vs_B
```

`--only-different` keeps only sentences where the systems disagree. The `idiom` column shows the annotated idiom when a gold file exists. Open `sheet.csv` in a spreadsheet and fill, for each paraphrase:

- `removed`: `yes` if the idiom is gone, `no` otherwise. `no` scores 0.
- `I`: meaning of the idiom kept, 0 to 3.
- `S`: meaning of the rest of the sentence kept, 0 to 3.
- `G`: grammar and naturalness, 0 to 3.

Save it as CSV under the same name. `score` computes (2I + S + G) / 12 × 100 per system and language, and skips rows not yet filled. `key.json` holds the order of the systems: do not open it while scoring.

## Check English and Italian

English has three trial sentences and Italian none. `check_data/` holds 20 sentences per language, written for this check, in the layout of the test files:

```
for p in team ranked; do python experiments/identify.py --run identify_gemma4-31b_${p}_enit --model gemma4:31b --prompt identify_$p --think off --data-dir experiments/check_data --split test --langs EN IT; done
python experiments/rewrite.py --run rewrite_gemma4-31b_enit --model gemma4:31b --prompt rewrite_team --think off --expressions results/identify_gemma4-31b_team_enit results/identify_gemma4-31b_ranked_enit --data-dir experiments/check_data --split test --langs EN IT
python experiments/sheet.py make --runs results/rewrite_gemma4-31b_enit --data-dir experiments/check_data --split test --langs EN IT --per-language 20 --output sheets/enit
```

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
