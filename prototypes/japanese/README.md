# Japanese Par-PARSEME prototype

## Quick Start

Use Python 3.11 and a running local Ollama server. Clone the [official PARSEME data repository](https://gitlab.com/parseme/sharedtask-data) next to this repository as `parseme-data`. If it lives elsewhere, pass `--data-dir` pointing to its `par-parseme` directory.

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
$python = ".venv/Scripts/python.exe"
& $python -m pip install -r prototypes/japanese/requirements.txt
ollama pull qwen2.5:3b
& $python -X utf8 -m prototypes.japanese.run_inference --limit 3
& $python -X utf8 -m prototypes.japanese.run_inference
```

The preview writes `.cache/japanese/JA/preview.system.json`. The full run writes `.cache/japanese/JA/test.system.json` with 26 predictions.

## Few-shot comparison

```powershell
& $python -X utf8 -m prototypes.japanese.run_inference --shots 3
& $python -X utf8 -m prototypes.japanese.run_inference --show .cache/japanese/JA/3shot-test.system.json
```

`--shots 0` is the default zero-shot run. With `--shots 3`, three training examples with a Minimal paraphrase are sampled once using seed 42. Every validation sentence uses the same three examples and model settings. The terminal prints the first full few-shot prompt and displays sources and outputs in Japanese and Rōmaji. Few-shot predictions have a separate filename. Use `--output` with a fresh path to repeat a run whose output already exists.

## How it works

1. `run_inference.py` selects validation IDs from `results/split.json`.
2. `src/dataset.py` loads those sentences from the official Japanese blind data.
3. `src/model.py` sends each raw sentence and a Japanese zero-shot instruction to local Ollama. The prompt asks for a natural Japanese paraphrase that removes the original idiom and preserves the meaning and register.
4. `src/evaluation.py` checks the official JSON schema and exact ID coverage before saving the predictions. Quality scoring requires the official evaluator.

## Reproduce the split

```powershell
& $python -m prototypes.japanese.scripts.create_validation_split --seed 42
```

`src/preprocessing.py` groups matching normalized idiom forms and source sentences, then balances category proportions in the holdout. The manifest contains 102 training IDs, 26 validation IDs and the SHA-256 of the annotated source file. To reproduce it, use PARSEME revision `02bb846494b777f98ea230b7ada71621f911744f`. Split creation uses annotations. Inference reads blind sentences only.
