# JA/FR development on the released training corpora

Equal language weights. No independent test claims. Archive timing is unknown.
Team reference approximated with expert + grounded retry. No teammate source available.
Pass F1 is reconstructed from rounded gated scores. Times include reused first passes.
Changes use a 0.000001 F1 tolerance. Counts cover all 223 inputs.

Deltas are macro points against the listed control. Raw calls, tokens, failure counts and per-ID changes are in progress.json and prediction sidecars.
## References

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|archive|56.89|70.61|63.750|-|-|-|0|-|0.0%|-|
|T0.01|60.21|48.24|54.225|T0|0.1|223|0|0.603|0.0%|-|
|T0|59.95|48.3|54.125|archive|-9.625|223|0|0.678|0.0%|-|
|team-approx|58.14|43.11|50.625|T0.01|-3.6|460|0|0.969|6.3%|48/57 (25.6% worse)|

## Temperature

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|T0.7|62.6|52.92|57.760|T0|3.635|223|223|0.645|0.0%|-|
|T0.5|61.58|51.02|56.300|T0|2.175|223|0|0.592|0.0%|-|
|T0.3|61.36|50.15|55.755|T0|1.63|223|0|0.602|0.0%|-|
|T0.1|60.79|49.23|55.010|T0|0.885|223|0|0.606|0.0%|-|
|T0.01|60.21|48.24|54.225|T0|0.1|223|0|0.603|0.0%|-|
|T0|59.95|48.3|54.125|archive|-9.625|223|0|0.678|0.0%|-|

## Prompt components

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|creative|59.86|53.58|56.720|T0.7|-1.04|223|223|0.716|0.0%|-|
|lexicographer|62.02|50.6|56.310|T0.7|-1.45|223|223|0.765|0.0%|-|
|preserve-language|60.91|51.06|55.985|T0.7|-1.775|223|223|0.639|0.0%|-|
|balanced|61.99|48.97|55.480|T0.7|-2.28|223|223|0.689|0.0%|-|
|contextual|58.0|52.79|55.395|T0.7|-2.365|223|223|0.733|0.0%|-|
|mwe-aware|58.76|52.02|55.390|T0.7|-2.37|223|223|0.673|0.0%|-|
|guided|55.52|52.94|54.230|T0.7|-3.53|223|223|0.628|0.0%|-|
|native|57.57|47.54|52.555|T0.7|-5.205|223|223|0.656|0.0%|-|
|preserve-entities|58.24|46.62|52.430|T0.7|-5.33|223|223|0.617|0.0%|-|
|verify|58.24|44.64|51.440|T0.7|-6.32|223|223|0.678|0.0%|-|
|minimal|55.06|46.87|50.965|T0.7|-6.795|223|223|0.696|0.0%|-|
|no-new-idioms|54.95|46.69|50.820|T0.7|-6.94|223|223|0.703|0.0%|-|
|expert|53.85|47.68|50.765|T0.7|-6.995|223|223|0.66|0.0%|-|

## Combinations

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|

## Demonstrations

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|random-1|51.15|47.29|49.220|T0.7|-8.54|223|223|0.686|0.0%|-|
|similarity-5|49.15|44.69|46.920|T0.7|-10.84|223|223|0.731|0.0%|-|
|random-5|49.16|42.43|45.795|T0.7|-11.965|223|223|0.675|0.0%|-|
|similarity-3|46.47|42.91|44.690|T0.7|-13.07|223|223|0.778|0.0%|-|
|random-3|46.67|38.2|42.435|T0.7|-15.325|223|223|0.708|0.0%|-|
|similarity-1|42.54|40.14|41.340|T0.7|-16.42|223|223|0.77|0.0%|-|

## Corrections

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|conservative-1|65.06|56.94|61.000|T0.7|3.24|446|223|1.19|100.0%|11/19 (8.5% worse)|
|conservative-2|64.41|56.99|60.700|T0.7|2.94|485|262|1.313|100.0%|10/19 (8.5% worse)|
|conditional-2|64.63|54.61|59.620|T0.7|1.86|235|12|0.675|4.9%|5/0 (0.0% worse)|
|conditional-1|64.61|54.61|59.610|T0.7|1.85|234|11|0.671|4.9%|5/0 (0.0% worse)|
|alternative-1|64.59|54.61|59.600|T0.7|1.84|234|11|0.672|4.9%|5/0 (0.0% worse)|
|idiom-1|64.35|52.86|58.605|T0.7|0.845|458|235|0.939|5.4%|4/4 (1.8% worse)|
|refine-1|54.73|47.5|51.115|T0.7|-6.645|446|223|1.254|100.0%|38/27 (12.1% worse)|

## Best of three

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|

## Interactions

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|

## Transfer

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|transfer-T0|52.66|41.02|46.840|-|-|223|223|0.407|0.0%|-|

## Leaderboard

|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|archive|56.89|70.61|63.750|-|-|-|0|-|0.0%|-|
|conservative-1|65.06|56.94|61.000|T0.7|3.24|446|223|1.19|100.0%|11/19 (8.5% worse)|
|conservative-2|64.41|56.99|60.700|T0.7|2.94|485|262|1.313|100.0%|10/19 (8.5% worse)|
|conditional-2|64.63|54.61|59.620|T0.7|1.86|235|12|0.675|4.9%|5/0 (0.0% worse)|
|conditional-1|64.61|54.61|59.610|T0.7|1.85|234|11|0.671|4.9%|5/0 (0.0% worse)|
|alternative-1|64.59|54.61|59.600|T0.7|1.84|234|11|0.672|4.9%|5/0 (0.0% worse)|
|idiom-1|64.35|52.86|58.605|T0.7|0.845|458|235|0.939|5.4%|4/4 (1.8% worse)|
|T0.7|62.6|52.92|57.760|T0|3.635|223|223|0.645|0.0%|-|
|creative|59.86|53.58|56.720|T0.7|-1.04|223|223|0.716|0.0%|-|
|lexicographer|62.02|50.6|56.310|T0.7|-1.45|223|223|0.765|0.0%|-|
|T0.5|61.58|51.02|56.300|T0|2.175|223|0|0.592|0.0%|-|
|preserve-language|60.91|51.06|55.985|T0.7|-1.775|223|223|0.639|0.0%|-|
|T0.3|61.36|50.15|55.755|T0|1.63|223|0|0.602|0.0%|-|
|balanced|61.99|48.97|55.480|T0.7|-2.28|223|223|0.689|0.0%|-|
|contextual|58.0|52.79|55.395|T0.7|-2.365|223|223|0.733|0.0%|-|
|mwe-aware|58.76|52.02|55.390|T0.7|-2.37|223|223|0.673|0.0%|-|
|T0.1|60.79|49.23|55.010|T0|0.885|223|0|0.606|0.0%|-|
|guided|55.52|52.94|54.230|T0.7|-3.53|223|223|0.628|0.0%|-|
|T0.01|60.21|48.24|54.225|T0|0.1|223|0|0.603|0.0%|-|
|T0|59.95|48.3|54.125|archive|-9.625|223|0|0.678|0.0%|-|
|native|57.57|47.54|52.555|T0.7|-5.205|223|223|0.656|0.0%|-|
|preserve-entities|58.24|46.62|52.430|T0.7|-5.33|223|223|0.617|0.0%|-|
|verify|58.24|44.64|51.440|T0.7|-6.32|223|223|0.678|0.0%|-|
|refine-1|54.73|47.5|51.115|T0.7|-6.645|446|223|1.254|100.0%|38/27 (12.1% worse)|
|minimal|55.06|46.87|50.965|T0.7|-6.795|223|223|0.696|0.0%|-|
|no-new-idioms|54.95|46.69|50.820|T0.7|-6.94|223|223|0.703|0.0%|-|
|expert|53.85|47.68|50.765|T0.7|-6.995|223|223|0.66|0.0%|-|
|team-approx|58.14|43.11|50.625|T0.01|-3.6|460|0|0.969|6.3%|48/57 (25.6% worse)|
|random-1|51.15|47.29|49.220|T0.7|-8.54|223|223|0.686|0.0%|-|
|similarity-5|49.15|44.69|46.920|T0.7|-10.84|223|223|0.731|0.0%|-|
|transfer-T0|52.66|41.02|46.840|-|-|223|223|0.407|0.0%|-|
|random-5|49.16|42.43|45.795|T0.7|-11.965|223|223|0.675|0.0%|-|
|similarity-3|46.47|42.91|44.690|T0.7|-13.07|223|223|0.778|0.0%|-|
|random-3|46.67|38.2|42.435|T0.7|-15.325|223|223|0.708|0.0%|-|
|similarity-1|42.54|40.14|41.340|T0.7|-16.42|223|223|0.77|0.0%|-|

*Executed counts calls to build the cached artifact, excluding reused first passes.
## Language diagnostics

|Run|Language|Removal %|Pass F1 ×100|GPU MiB|Retries|ID calls|Source fallbacks|
|---|---|---:|---:|---:|---:|---:|---:|
|archive|JA|64.06|88.8|-|-|-|-|
|archive|FR|77.89|90.65|-|-|-|-|
|T0|JA|69.53|86.22|8655|0|0|4 (3.12%)|
|T0|FR|53.68|89.97|8655|0|0|5 (5.26%)|
|T0.01|JA|69.53|86.59|8655|0|0|4 (3.12%)|
|T0.01|FR|53.68|89.86|8655|0|0|5 (5.26%)|
|team-approx|JA|67.19|86.53|8655|12|128|6 (4.69%)|
|team-approx|FR|48.42|89.03|8655|2|95|7 (7.37%)|
|T0.1|JA|70.31|86.46|8655|0|0|4 (3.12%)|
|T0.1|FR|54.74|89.94|8655|0|0|4 (4.21%)|
|T0.3|JA|71.09|86.31|8655|0|0|4 (3.12%)|
|T0.3|FR|55.79|89.89|8655|0|0|3 (3.16%)|
|T0.5|JA|71.09|86.62|8655|0|0|4 (3.12%)|
|T0.5|FR|56.84|89.76|8655|0|0|3 (3.16%)|
|T0.7|JA|72.66|86.16|8655|0|0|8 (6.25%)|
|T0.7|FR|58.95|89.78|8655|0|0|3 (3.16%)|
|expert|JA|61.72|87.25|8655|0|0|11 (8.59%)|
|expert|FR|53.68|88.82|8655|0|0|6 (6.32%)|
|native|JA|67.19|85.69|8655|0|0|4 (3.12%)|
|native|FR|53.68|88.55|8655|0|0|7 (7.37%)|
|lexicographer|JA|71.88|86.29|8655|0|0|9 (7.03%)|
|lexicographer|FR|56.84|89.02|8655|0|0|6 (6.32%)|
|mwe-aware|JA|68.75|85.47|8655|0|0|8 (6.25%)|
|mwe-aware|FR|57.89|89.85|8655|0|0|7 (7.37%)|
|minimal|JA|63.28|87.01|8655|0|0|8 (6.25%)|
|minimal|FR|51.58|90.87|8655|0|0|6 (6.32%)|
|balanced|JA|71.88|86.25|8655|0|0|7 (5.47%)|
|balanced|FR|54.74|89.46|8655|0|0|4 (4.21%)|
|creative|JA|70.31|85.13|8655|0|0|8 (6.25%)|
|creative|FR|60.0|89.3|8655|0|0|7 (7.37%)|
|no-new-idioms|JA|63.28|86.83|8655|0|0|11 (8.59%)|
|no-new-idioms|FR|51.58|90.52|8655|0|0|4 (4.21%)|
|preserve-entities|JA|67.19|86.68|8655|0|0|4 (3.12%)|
|preserve-entities|FR|51.58|90.39|8655|0|0|5 (5.26%)|
|preserve-language|JA|70.31|86.63|8655|0|0|8 (6.25%)|
|preserve-language|FR|56.84|89.83|8655|0|0|4 (4.21%)|
|guided|JA|64.84|85.62|8655|0|0|6 (4.69%)|
|guided|FR|58.95|89.81|8655|0|0|5 (5.26%)|
|contextual|JA|68.75|84.36|8655|0|0|10 (7.81%)|
|contextual|FR|58.95|89.55|8655|0|0|12 (12.63%)|
|verify|JA|67.97|85.69|8655|0|0|11 (8.59%)|
|verify|FR|49.47|90.23|8655|0|0|9 (9.47%)|
|random-1|JA|57.81|88.48|8655|0|0|8 (6.25%)|
|random-1|FR|51.58|91.68|8655|0|0|10 (10.53%)|
|similarity-1|JA|48.44|87.82|8655|0|0|20 (15.62%)|
|similarity-1|FR|44.21|90.79|8655|0|0|14 (14.74%)|
|random-3|JA|52.34|89.16|8655|0|0|13 (10.16%)|
|random-3|FR|42.11|90.73|8655|0|0|7 (7.37%)|
|similarity-3|JA|52.34|88.78|8655|0|0|16 (12.50%)|
|similarity-3|FR|47.37|90.59|8655|0|0|8 (8.42%)|
|random-5|JA|55.47|88.63|8655|0|0|6 (4.69%)|
|random-5|FR|46.32|91.61|8655|0|0|6 (6.32%)|
|similarity-5|JA|54.69|89.87|8655|0|0|7 (5.47%)|
|similarity-5|FR|48.42|92.29|8655|0|0|5 (5.26%)|
|conditional-1|JA|75.0|86.15|8655|8|0|1 (0.78%)|
|conditional-1|FR|61.05|89.45|8655|3|0|0 (0.00%)|
|alternative-1|JA|75.0|86.12|8655|8|0|1 (0.78%)|
|alternative-1|FR|61.05|89.45|8655|3|0|0 (0.00%)|
|idiom-1|JA|75.0|85.8|8655|10|128|5 (3.91%)|
|idiom-1|FR|58.95|89.67|8655|2|95|3 (3.16%)|
|conservative-1|JA|76.56|84.98|8655|128|0|3 (2.34%)|
|conservative-1|FR|64.21|88.68|8655|95|0|0 (0.00%)|
|refine-1|JA|63.28|86.49|8655|128|0|1 (0.78%)|
|refine-1|FR|52.63|90.25|8655|95|0|0 (0.00%)|
|conservative-2|JA|75.78|84.99|8655|150|0|4 (3.12%)|
|conservative-2|FR|64.21|88.75|8655|112|0|0 (0.00%)|
|conditional-2|JA|75.0|86.17|8655|9|0|1 (0.78%)|
|conditional-2|FR|61.05|89.45|8655|3|0|0 (0.00%)|
|transfer-T0|JA|60.16|87.54|4421|0|0|0 (0.00%)|
|transfer-T0|FR|45.26|90.63|4421|0|0|1 (1.05%)|

## Decisions and recommendations

- Temperature → T0.7
- Individual → T0.7
- Universal → T0.7
- Demonstrations → T0.7
- Correction → conservative-1
- Single call → T0.7
- Quality → conservative-1

## Efficiency and integration

Each row below improves on every faster primary configuration. Compare the extra latency and calls before adopting a more complex strategy.

- T0.5 — 56.300, 0.592 s/input, 223 calls
- T0.7 — 57.760, 0.645 s/input, 223 calls
- conditional-1 — 59.610, 0.671 s/input, 234 calls
- conditional-2 — 59.620, 0.675 s/input, 235 calls
- conservative-1 — 61.000, 1.190 s/input, 446 calls

Transfer conservative-1 as the lowest-call option within 0.5 points of the best.
Also transfer the selected universal prompt and original control. Verify independently on held-out languages.

~~~
{'temperature': 0.7, 'num_ctx': 2048, 'think': False, 'revision': 'ea01f12cb606c7b311f3f38babc37732e885767e11a4116bbb764d3b5734dcd4', 'seed': 42, 'num_predict': 192, 'top_p': 0.9, 'top_k': 40, 'repeat_penalty': 1.1, 'tokenizer': 'qwen2.5', 'model': 'qwen2.5:14b', 'model_digest': '7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6', 'retry': 'conservative', 'limit': 1}
~~~

## Change from each model's T0

- T0 — primary +0.000, secondary +0.000

## Universal templates

T0.7
~~~
The following {language} sentence contains one idiom. Rewrite it without the original idiom, preserving both its meaning and the meaning of the rest of the sentence. Keep the grammar, naturalness and register intact. Output only the paraphrased sentence in {language}.

Original: {sentence}
~~~

## Failed, skipped or pending
- T0.7-seed123 — Skipped for time budget
- T0.7-seed456 — Skipped for time budget
- D — No coherent combination supported by positive ablations
- random-10 — Skipped for time budget
- similarity-10 — Skipped for time budget
- random-20 — Skipped for time budget
- similarity-20 — Skipped for time budget
- numbered-random-1 — Skipped for time budget
- sample-3 — Skipped for time budget
- H — No independent consistent gain from both few-shot and retry
- transfer-T0.7 — Skipped for time budget
- transfer-conservative-1 — Skipped for time budget
