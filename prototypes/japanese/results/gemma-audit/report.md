# Gemma 4 12B discrepancy audit

JA and FR are development data from the released training corpora. Each of the ten temperatures covers the same 128 Japanese and 95 French IDs. The audit checks run fingerprints, request prompts, calls, parameters, predictions and the per-ID official scores against the CSV. All 2,230 calls have raw content. No generation or changes to the archive were needed.

|Temperature|Original JA|Original FR|Macro|Last line JA|Last line FR|Fallbacks JA / FR|
|---|---:|---:|---:|---:|---:|---:|
|0|40.77|38.33|39.550|41.23|38.33|3 / 0|
|0.01|40.76|38.33|39.545|41.22|38.33|3 / 0|
|0.5|41.50|38.15|39.825|42.40|38.15|3 / 0|
|0.7|41.31|36.13|38.720|42.22|36.13|2 / 0|
|0.8|42.76|36.07|39.415|43.70|36.07|2 / 0|
|0.9|42.95|38.06|40.505|43.88|38.06|2 / 0|
|1|42.87|37.09|39.980|43.79|37.09|2 / 0|
|1.1|43.42|37.04|40.230|44.81|37.69|3 / 1|
|1.2|43.41|37.03|40.220|44.79|37.68|3 / 1|
|1.5|42.74|36.06|39.400|44.12|36.71|3 / 1|

## Main finding

The gate fails 698 times in JA and 569 times in FR. At 0.01 only 56/128 and 39/95 pass. Mean F1 among passes is 93.17 and 93.36. Of 128 failures at this temperature, only 22 are unchanged sources including 3 fallback copies. The other 106 sentences changed but still failed removal. Better targeting is the priority. Prompt, identification, correction and API effects remain hypotheses until the controlled comparisons run.

Across the sweep 130 JA and 54 FR final predictions exactly equal the source. 29 of those are formatting fallbacks (26 JA on 6 IDs, 3 FR on 1 ID). All 29 are multiline. There are zero empty or truncated responses. The first lines copy the source verbatim 26 times and change only punctuation three times. Last-line extraction gives 27 English notes and two Japanese rewrites on train-s2645 at temperatures 0 and 0.01. Both rewrites still fail the gate. At 0.01 the note on train-s2686 earns F1 0.588 and accounts for the entire 0.230 macro gain. The replay is a scoring diagnostic. Blindly using the last line can reward commentary.

Across 45 temperature pairs per language, mean exact agreement is 69.36% JA and 72.44% FR. Mean intersection over union of zero-score sets is 94.86% and 94.05%. At 0 versus 0.01, 125/128 and 93/95 predictions match, with identical gate failures and identical fallback IDs. 53 JA and 43 FR sentences have only one distinct prediction across all temperatures.

The **offline Oracle Best-of-10** selects the highest official gated F1 per ID, with ties going to the first temperature. Rescoring the selected files gives 45.48 JA and 41.36 FR (43.418 macro from unrounded per-ID maxima). Even this gold-informed upper bound gains only about 2.91 points over temperature 0.9. 66 JA and 53 FR IDs never pass. This bound applies only to the ten historical final answers. It cannot be deployed.

## Cross-model coverage

With matched historical T0.01 settings, Qwen2.5 14B scored 60.21 JA and 48.24 FR. Gemma alone passes 4 JA / 10 FR IDs and Qwen alone passes 37 / 22. Their paired oracle is 65.76 / 59.16. Against Qwen's conservative-1 (65.06 / 56.94, different settings), Gemma alone passes 3 / 5 and Qwen alone 45 / 27. That second comparison confounds model and strategy. It motivates measuring complementarity again under the reproduced configuration. No ID or oracle choice feeds the router.

## Provenance and comparability

* Endpoint http://localhost:11435 reported Ollama 0.40.22 and Gemma 4 12B Q4_K_M digest 6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b, matching all archived model fingerprints. The laptop endpoint did not list Gemma 4. The service advertises thinking, temperature 1, top-p 0.95, top-k 64 and draft_num_predict 3. Its 262144 context capability does not establish allocated context. Inherited repeat penalty and allocated context were unavailable. The live inventory cannot certify a past server version.
* Historical code and metadata reconstruct /api/generate with the original idiom prompt, stream, truncate, shift and think false, seed 42, context 2048, limit 192, top-p 0.9, top-k 40, repeat penalty 1.1 and one call. Input/output token ranges were 71-114 / 7-134 JA and 68-157 / 5-94 FR. The archive has no separate thinking channel or packet capture. The 192 limit did not truncate any of these requests.
* Diana's paraphrase.py SHA-256 924624d50a38d8280ee0bfb8e54f2246ca5ab992e1dc301d379e0ec5483d5fcf and confronta_lingue.py 5cebf58bf4601d17fd8a0169a309ea0a641afa58faf5585bbc05ae0b881d1228 specify mode one, zero demonstrations, /api/chat with one user message, explicit MWE categories, 0.01, seed 42, limit 1500, think false on Gemma 4 and inherited context and sampling controls. IDENT always runs with retry enabled. Normalized copies or predicted expression retention trigger up to two corrections. French uses five-character prefixes and Japanese uses character matching. A nonempty correction replaces the previous answer. Her two-attempt handling of empty content and HTTP 400 is distinct from corrective retries.
* Both local train.json files match the blind ID-to-text mappings. The three substitutions in make_evaluate_nodiv.py (20d489874d190d1fce121c8e53af614fc1d05538af9f3a3898865b32445a80f4) each apply once to the local evaluator. They make diversity and Japanese tokenizer loading optional. Both pipelines use --is_JA only for Japanese. Our scorer retains diversity and the official gate and F1. Her runner can reuse results by filename without checking model digest or seed. No evidence establishes that this occurred.
* Offline equivalence checks against her script matched all three localized templates and 2,230 mocked chat bodies, extractions and sets of retry predicate probes. This verifies code behavior only. Diana's actual predictions, scored IDs, runtime model digest and historical server defaults were unavailable. Her reported 70.00 / 68.10 remains external. The new implementation batches by role, keeps inputs blind and records an unchanged fallback after an exhausted empty response for schema compatibility. Check fallback counts and actual request logs before claiming equivalence.

## Reproduction

Run `python -B -X utf8 -m prototypes.japanese.gemma_audit` from the repository root in the project environment with HF_HUB_OFFLINE=1. See [sweep.csv](sweep.csv), [pairs.csv](pairs.csv), [by-id.csv](by-id.csv), [changed.csv](changed.csv) and [cross-model.csv](cross-model.csv). JA and FR subdirectories contain separate replay and oracle files. Identical replay predictions reuse the original scores. The portable evaluator computes diversity locally and records the official per-ID F1. No diagnostic files enter the campaign prediction cache.
