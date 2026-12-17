# Par-PARSEME development results

We studied how to remove a non-compositional multiword expression (MWE) while preserving the sentence's meaning, without updating model weights. **All results here are development results on released training data.** Japanese and French informed configuration selection. There is no independent test or cross-lingual generalization claim.

[Summary CSV](summary.csv) · [Frozen splits](splits/) · [Predictions](predictions/) · [Experiment settings](experiments/configurations.json) · [Campaign decisions](experiments/decisions.json)

## Read the scores

The official evaluator gives zero when the expression survives its removal check. For a passing output it takes the better available BERTScore F1 against the Minimal and Creative references. Gated BERTScore on the 0–100 scale is the passing fraction times mean passing F1 on that scale. A failure at the gate and a malformed response are different events. The gate can also pass commentary or a semantically poor rewrite. See the [archived Japanese comparison with manual scores](archive/baseline_report.md).

|Protocol|Japanese|French|Interpretation|
|---|---:|---:|---|
|Validation|102 train / 26 held out|76 train / 19 held out|Early development. Compare within each holdout only.|
|Full|128|95|Blind inputs for every released training ID. No demonstrations.|
|Grouped cross-validation|26/26/26/25/25|19/19/19/19/19|Each ID predicted once. Examples from the other four folds. Pooled predictions scored once.|

The split seed is 42. Groups connect identical normalized sentences or annotated expression surfaces, including transitive matches. This does not isolate all related lemmas. Gold is used for partition construction and scoring. Inference receives blind sentences and, only for few-shot methods, permitted Minimal training pairs. The JA/FR macro gives equal weight to the two language scores. Compare full and cross-validation only as systems evaluated on the same IDs with different access to demonstrations.

## Main comparison on the same 223 IDs

|System|JA|FR|Macro|Logical calls|Evidence|
|---|---:|---:|---:|---:|---|
|Official archived GPT-OSS-120B|56.89|70.61|63.750|N/A|baseline-JA / baseline-FR|
|Qwen2.5 14B, original, T0.7|62.60|52.92|57.760|223|E071–E072|
|Same with one conditional retry|64.61|54.61|59.610|234|E111–E112|
|Same with one conservative review|65.06|56.94|61.000|446|E117–E118|
|Gemma 4 12B, original, T0.01|40.76|38.33|39.545|223|[Temperature sweep](gemma-audit/sweep.csv)|
|Gemma 4 12B, Diana reference reproduced locally|70.55|68.18|69.365|479|[JA E147](predictions/JA/E147.json) / [FR E148](predictions/FR/E148.json)|

The strongest recorded macro is the local reproduction. It exceeds the official archive by 13.66 points on JA and trails by 2.43 on FR. The official files were filtered by ID and scored through the same evaluation pipeline. Archive inference time and model digest are unavailable. The Qwen conditional strategy used 11 extra calls for a 1.85-point gain over its original control. A conservative review cost an extra call per input for a 3.24-point gain. These are exploratory observations at one seed.

### Diana Zappia's reference method

Credit goes to Diana for the [original generation code](https://github.com/DianaZappia/SemEval2027-Task-4/blob/974776a8d3eb0ba5fea1f2606503cc17580e4cf9/Scripts/paraphrase.py) and [experimental protocol](https://github.com/DianaZappia/SemEval2027-Task-4/blob/974776a8d3eb0ba5fea1f2606503cc17580e4cf9/Docs/Summary_prompt_config.md). Our [implementation](../src/diana.py) uses her localized English expert prompt, a separate predicted expression, up to two corrections for copies or retained expressions, and last-line extraction. It sends a user message to `/api/chat` at T0.01, seed 42, limit 1500 and thinking off. Top-p, top-k, repeat penalty and allocated context are inherited. Our scheduler batches by role and falls back to the source if all attempts yield empty text. The measured reference had no such failures or truncations.

|Language|Diana's published score|Local score|Identical outputs by ID|Local zeros|Corrections|Recorded inference|
|---|---:|---:|---:|---:|---:|---:|
|[JA](https://github.com/DianaZappia/SemEval2027-Task-4/blob/974776a8d3eb0ba5fea1f2606503cc17580e4cf9/Results/Outputs/JA/gemma4_12b_s0_r2_t0.01_e1_n0.json)|69.98|70.55|101/128|27|18|118.26 s|
|[FR](https://github.com/DianaZappia/SemEval2027-Task-4/blob/974776a8d3eb0ba5fea1f2606503cc17580e4cf9/Results/Outputs/FR/gemma4_12b_s0_r2_t0.01_e1_n0.json)|68.09|68.18|78/95|24|15|90.05 s|

The [published table](https://github.com/DianaZappia/SemEval2027-Task-4/blob/974776a8d3eb0ba5fea1f2606503cc17580e4cf9/Results/Tables/Tutte_lingue.csv) gives more precise values than the original 70.00 / 68.10 report. The two sets cover identical IDs. Source files and evaluator agree after line-ending normalization. We compared strings directly and did not rescore Diana's outputs. Her model digest and runtime defaults remain unverified. Small differences do not demonstrate superiority. The [local traces](reference/) show generation, identification and correction outputs. See [settings](optimization/reference.json) and the [reference report](optimization/report.md). The older `team-approx` run in the [Qwen campaign](experiments/overnight.md) used a different prompt and retry rule.

### Why the scores diverge

In the original Gemma sweep at T0.01 only 43.75% of JA and 41.05% of FR outputs passed, despite mean passing F1 of 93.17 and 93.36. The reference reproduction passed 78.91% and 74.74%, with passing F1 of 89.41 and 91.22. The higher removal rate accounts for the higher aggregate score. Several factors changed together, including the prompt, API, decoding defaults, identification, retries and extraction. Their individual effects are unresolved.

The [historical Gemma audit](gemma-audit/report.md) predates the reproduction. Across 2,230 responses, 29 were rejected as multiline and none were truncated. Last-line replay at T0.01 raised the macro to 39.775 through an English note. Even the **gold-informed offline oracle** over ten temperatures reached only 45.48 JA / 41.36 FR. It cannot be used for blind selection. The [ID-level analysis](gemma-audit/by-id.csv) and [cross-model comparison](gemma-audit/cross-model.csv) support studying complementary errors.

## Negative results and open work

- On the 26-ID Japanese holdout with remote Qwen2.5 7B, original zero-shot scored 54.98 (E012). Generalized instructions scored 42.46, one refinement 40.86, best random few-shot 46.31 and best similarity retrieval 49.74 (E013–E027). Structured generation scored 50.29 and chaining 49.24 (E028–E029). Both parsed every response, yet only 2 and 3 predicted surfaces respectively matched the annotated expression exactly.
- Qwen2.5 14B grouped few-shot trials with 1, 3 and 5 examples ranged from 41.34 to 49.22 macro (E099–E110). None exceeded the matched 57.76 zero-shot control. This does not establish a general result about retrieval.
- The [optimization snapshot](optimization/) contains the reference only. Candidate judging, expert routing and further decoding interactions remain experimental. The previous Qwen run skipped several trials for time or lack of supporting evidence. See [decisions](experiments/decisions.json).
- Next isolate the MWE prompt, identification and correction policy with the same model, IDs and decoding. Confirm small differences using paired seeds. Reserve unseen languages for a frozen protocol. For team integration, reuse blind input validation, grouped manifests, the official prediction writer, per-role call traces and offline paired comparisons. Diana's model-combination experiments can share the same ID-indexed prediction format.

## Snapshot and provenance

The index contains 148 system rows, three official baseline evaluations, 20 offline extraction replays and two offline oracles. `E000` through `E148` follow the original local CSV order. Identical system files share one of 142 paths. `data/` paths refer to the external `par-parseme` directory. The CSV records available versions, seeds, timing and failures. `N/A` means unavailable or inapplicable. Seconds per sentence can include retrieval and reused first-pass costs. Timings depend on endpoint, model residency and hardware. Allocation samples are not peak VRAM.

- The source revision is `02bb846494b777f98ea230b7ada71621f911744f` where verified. The dataset/split hash covers the manifest and blind mapping. Prediction hashes use `src.dataset.digest` on parsed arrays. [Item scores](experiments/item-scores.json) are unscaled F1 vectors in sorted sentence-ID order for the 102 runs that recorded them. [Demonstration records](experiments/demonstrations.json) retain available training IDs and cosine similarities.
- E000–E036 lack complete original fingerprints. Their IDs were checked against the current holdout. Legacy `parameters.seed` described example sampling, not an explicit generation seed. E047–E058 used earlier handling of malformed answers. The later replay kept failed IDs by submitting the unchanged source. These rows remain separate.
- Reports are frozen historical observations. Private request caches, pending checkpoints and the mutable CSV stay local. Run `python -B -X utf8 -m unittest prototypes.japanese.tests.test_publication` from the repository root with the official checkout to verify the snapshot without generation or rescoring.
