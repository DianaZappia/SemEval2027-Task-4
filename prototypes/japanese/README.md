# Multilingual MWE paraphrasing

SemEval 2027 Task 4 asks for a fluent rewrite that removes the original multiword expression (MWE) while preserving contextual meaning. This prototype compares inference strategies without training or weight updates. It keeps the historical `japanese` package name for existing imports, cache paths and study provenance.

**Start with the [research summary](results/README.md) and [experiment index](results/summary.csv) before running inference.** Japanese and French are development languages. The shared code recognizes JA, FR, EL, FA, HE, KA, LV, PL, PT, RO, SL, SV and UK. Only JA and FR have published splits here. Registration alone does not establish evaluator or model support.

```text
main.py + experiments.py       CLI and comparison grids
src/dataset.py, preprocessing  checks, grouped splits and training-only examples
src/prompts.py, retrieval      templates, random and multilingual E5 selection
src/model.py, inference        Ollama, checkpointing and failure accounting
src/retry.py, decomposition    correction, structured JSON and chaining
src/diana.py, policy           Diana's reference policy and experimental role assignments
src/evaluation.py, portable    official scoring and Windows diversity fallback
src/results.py                local run identifiers and experiment ledger
scripts/                      campaign, optimization, offline audit and PowerShell launcher
tests/                        offline regression and snapshot checks
results/                      immutable findings, predictions and split manifests
```

```text
blind input → prompt + optional permitted examples → inference → validated JSON
                                                                  ↓
                                               gold references → evaluator → results
```

## Setup

Run PowerShell from the repository root with Python 3.11. Install [Ollama](https://ollama.com/) on the inference host. Keep the datasets, evaluation environment and results on the client.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r prototypes/japanese/requirements.txt
& $py -m spacy download ja_core_news_sm
```

Use the [official data repository](https://gitlab.com/parseme/sharedtask-data) as a sibling checkout. For a fresh checkout only, run the following commands. An existing checkout at this revision needs no changes.

```powershell
git clone https://gitlab.com/parseme/sharedtask-data.git ..\parseme-data
git -C ..\parseme-data checkout --detach 02bb846494b777f98ea230b7ada71621f911744f
```

The expected directory is `..\parseme-data\par-parseme` with `tools`, `baseline-results` and language folders containing `train.json` and `train.blind.json`. The main CLI also accepts `--data-dir PATH`. The experiment scripts use the sibling checkout. The shipped manifests are sufficient for zero-shot runs. Use `--experiment split` to verify a holdout and prepare its training pairs. Existing manifests must match. Add a language in `src/dataset.py` only after checking its files, evaluator options and output validation.

JSON Schema checks the input and prediction contracts. BERTScore, Transformers, PyTorch and spaCy support evaluation. NumPy supports ranking and paired comparisons. Pykakasi is only used for Japanese inspection. Qwen2.5 context checks need a local tokenizer. Retrieve it once when using those models.

```powershell
New-Item -ItemType Directory -Force .cache/japanese | Out-Null
Invoke-WebRequest -Uri https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/tokenizer.json -OutFile .cache/japanese/qwen2.5-tokenizer.json
Get-FileHash .cache/japanese/qwen2.5-tokenizer.json
```

The recorded tokenizer SHA-256 is `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`. The first official evaluation may need `bert-base-multilingual-cased`. Similarity selection loads `intfloat/multilingual-e5-small` at the revision pinned in `src/retrieval.py`. The campaign scripts require local model caches. The portable Windows path uses the upstream gate and BERTScore and computes diversity in Python. Paired optimization requires this path.

## Inspect without generation

```powershell
& $py -B -X utf8 -m unittest discover -s prototypes/japanese/tests
& $py -B -X utf8 -m prototypes.japanese.main --help
& $py -B -X utf8 -m prototypes.japanese.main --language JA --model gemma4:12b --scope full --preview
& $py -B -X utf8 -m prototypes.japanese.main --language FR --scope full --experiment baseline --dry-run
```

`--preview` shows the first prompt. `--dry-run` checks the execution plan and can query Ollama metadata. Use `--evaluate` separately for saved predictions. The file must contain one nonempty `prediction` per expected `source_sent_id`. The official archive is filtered to the same IDs.

```powershell
& $py -B -X utf8 -m prototypes.japanese.main --language JA --scope full --evaluate prototypes/japanese/results/predictions/JA/E147.json
& $py -B -X utf8 -m prototypes.japanese.main --language FR --scope full --experiment baseline
```

## Generate and compare

The local default is `http://localhost:11434`. For a forwarded remote service set `$url` to its local tunnel endpoint. Check installed model tags on that server first. Only model requests and inventory checks use this endpoint.

```powershell
$url = "http://localhost:11435"
(Invoke-RestMethod "$url/api/tags").models | Select-Object name,digest
& $py -B -X utf8 -m prototypes.japanese.main --language JA --ollama-url $url
& $py -B -X utf8 -m prototypes.japanese.main --language FR --scope full --model qwen2.5:14b --ollama-url $url --temperature 0.7 --generation-seed 42 --top-p 0.9 --top-k 40 --repeat-penalty 1.1 --output-tokens 192 --context 2048 --no-think --retry conservative --max-retries 1
```

The default is validation, Qwen2.5 7B, original English instructions, temperature 0, context 2048, 192 output tokens, thinking off, direct zero-shot generation and no retries. Select `--experiment models --models TAG1 TAG2`, `--experiment prompts`, `--experiment terminology` or `--experiment decomposition` for comparisons. The structured architecture reserves 320 output tokens. Conditional retries, refinement and chained generation remain available.

```powershell
& $py -B -X utf8 -m prototypes.japanese.main --language JA --experiment split
& $py -B -X utf8 -m prototypes.japanese.main --language JA --shots 3 --preview
& $py -B -X utf8 -m prototypes.japanese.main --language FR --scope crossval --shots 3 --selection similarity --model qwen2.5:14b --ollama-url $url --generation-seed 42
```

Full scope prohibits demonstrations. Cross-validation builds a separate training pool for each fold and scores pooled predictions once. Only training Minimal paraphrases may enter prompts. The official evaluator receives gold after generation.

## Automated studies

Diana Zappia's [reference method](https://github.com/DianaZappia/SemEval2027-Task-4/blob/974776a8d3eb0ba5fea1f2606503cc17580e4cf9/Docs/Summary_prompt_config.md) uses an English language-expert prompt, independent MWE identification and up to two corrections. Check the inventory first. The second command explicitly enables the reference on JA and FR. It requires only Gemma. Keep the same alternative-model list for a given study.

```powershell
& $py -B -X utf8 -m prototypes.japanese.scripts.optimize --endpoint $url --alternatives --phases reference
& $py -B -u -X utf8 -m prototypes.japanese.scripts.optimize --endpoint $url --alternatives --phases reference --hours 1 --run
```

Repeat the launch command to resume. Extend phases in order with `ablate retry decode interact select transfer route`. Omit `--alternatives` to use the default comparison models. The launcher checks compatibility and checkpoints individual requests. A new plan gets a separate directory. The earlier Qwen study remains in `scripts/overnight.ps1` and `scripts/campaign.py`. Its `team-approx` control predates Diana's reference. The raw-response replay in `scripts/gemma_audit.py` needs the original private cache. Its [published audit](results/gemma-audit/report.md) can be inspected without it.

## Reproducibility limits

The curated CSV is a snapshot, separate from the local `results/experiments.csv` ledger and `.cache/japanese`. Use `--evaluate` to verify published outputs. Running a generation command on a fresh checkout can start inference. Reports and logs for new campaigns are local. Do not run two writers concurrently.

The CLI now resolves model digests before cache lookup, checks saved IDs and verifies a content hash on new predictions. Legacy unversioned runs remain historical. Validation also checks blind text against the source, grouping boundaries and equivalent Git line endings. Changed predictions or missing files stop reuse. No prompt, scoring formula or recorded split was changed. The [results notes](results/README.md) explain historical failure handling and the distinction between deployable methods and gold-based diagnostics.
