# JA/FR development on released training data

Diana's reported 69.05 is external. Reference measures her policy on the configured service.
Seed 42 screening. Pareto comparisons use recorded call times including original model loads.
Resumed and cached wall times differ from cold runs. GPU figures are snapshots.

|Configuration|JA|FR|Macro|s/input|Calls/input|Pareto|
|---|---:|---:|---:|---:|---:|---|
|reference|70.55|68.18|69.365|0.936|2.15|yes|

## Incumbents

- quality → reference
- efficiency → reference

## Decisions


## Diagnostics by language and seed

Truncation is per request. Failures count source fallbacks per input. Wall time includes evaluation and cache reads.
See progress.json for exact settings, timings, model fingerprints, ID comparisons and seed evidence.

|Run|Language|Gate|Removed %|Pass F1|Entropy / variety / balance|Failed %|Truncated %|Calls|Load s|Wall s|
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
|reference|JA|70.55|78.91|89.41|4.844 / 127 / 1.000|0.00|0.00|274|14.51|152.5|
|reference|FR|68.18|74.74|91.22|5.573 / 382 / 0.937|0.00|0.00|205|5.09|116.3|

Requested phases completed
