| Model | Average | Average excluding HE | No. of languages | Notes |
|---|---:|---:|---:|---|
| hybrid_dual_v2_120b | **84.04** | 84.61 | 13 | Cerebras gpt-oss-120b (1,601 sentences). Zero-score outputs: 5.6%. |
| 31b+lexicon pipeline | **83.46** | 84.47 | 13 | Dedicated branch. Zero-score outputs: 7.9%. |
| gemma4:31b + lexicon | **82.79** | 83.77 | 13 | Dedicated branch. Zero-score outputs: 9.1%. |
| gemma4:31b team | **80.33** | 81.55 | 13 | Dedicated branch. Zero-score outputs: 11.9%. |
| gemma4:12b | **72.12** | 73.77 | 13 | Best on JA, KA, PL, PT, SL (5 of 13 languages). Zero-score outputs: 20.1%. |
| ministral-3:14b | **71.59** | 73.17 | 13 | 0.5 points behind gemma4:12b (not a significant difference). Best on FA, FR, RO. Zero-score outputs: 14.6%. |
| ministral-3:3b | **70.75** | 71.40 | 13 | Small model, 1.4 points below gemma4:12b. Best on HE, LV, UK. Zero-score outputs: 15.1%. |
| Official baseline (gpt-oss-120b) | **70.69** | 72.21 | 13 | Dedicated branch. Zero-score outputs: 20.0%. |
| ministral-3:8b | **69.84** | 71.08 | 13 | Lower average than the 3b model, but within the margin of noise. Zero-score outputs: 16.4%. |
| gemma3:12b | **68.60** | 70.21 | 13 | Best on EL. Romanian score identical to 12/14: reproducible. Zero-score outputs: 21.4%. |
| aya-expanse:8b | **67.92** | 69.98 | 13 | Claims 23 languages, but covers only 9 of ours. Best on SV (76.2). Zero-score outputs: 18.9%. |
| qwen3.5:9b | **66.67** | 68.23 | 13 | Weak on Georgian (57.1). Zero-score outputs: 24.7%. |
| gemma3:4b | **64.19** | 65.58 | 13 | Romanian score identical to 12/14. Zero-score outputs: 25.4%. |
| gemma4:e4b | **64.09** | 66.26 | 13 | Zero-score outputs: 29.2%. |
| gpt-oss:20b | **63.33** | 64.95 | 13 | Hebrew: one empty response replaced with the original sentence (scored 0). Romanian score 59.32 versus 63.51 on 12/14 with the same parameters: not reproducible. Zero-score outputs: 29.7%. |
| qwen3:14b | **52.02** | 53.59 | 13 | Lowest score; reasoning disabled. Zero-score outputs: 43.2%. |

| Model | EL | FA | FR | HE | JA | KA | LV | PL | PT | RO | SL | SV | UK | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid_dual_v2_120b | 86.73 | 80.66 | 81.53 | 77.21 | 80.98 | 86.27 | 85.28 | 88.50 | 87.13 | 81.63 | 88.71 | 83.56 | 84.35 | **84.04** |
| 31b+lexicon pipeline | 86.94 | 78.94 | 80.93 | 71.36 | 79.73 | 87.66 | 85.50 | 88.22 | 86.45 | 81.02 | 89.69 | 83.00 | 85.53 | **83.46** |
| gemma4:31b + lexicon | 86.58 | 78.29 | 78.50 | 71.10 | 79.02 | 87.11 | 83.77 | 87.80 | 85.71 | 80.31 | 90.02 | 82.25 | 85.86 | **82.79** |
| gemma4:31b team | 85.27 | 78.29 | 78.50 | 65.71 | 79.03 | 85.17 | 81.73 | 82.87 | 74.18 | 75.37 | 90.02 | 82.25 | 85.96 | **80.33** |
| gemma4:12b | 76.00 | 67.92 | 68.09 | 52.32 | 69.98 | 81.09 | 71.20 | 81.10 | 73.52 | 62.82 | 85.00 | 72.49 | 76.02 | **72.12** |
| ministral-3:14b | 73.08 | 71.21 | 81.72 | 52.60 | 66.97 | 66.23 | 69.34 | 76.24 | 70.39 | 75.50 | 79.33 | 71.89 | 76.18 | **71.59** |
| ministral-3:3b | 72.33 | 69.33 | 78.64 | 62.99 | 64.91 | 59.97 | 76.18 | 73.56 | 65.44 | 65.62 | 79.86 | 72.67 | 78.30 | **70.75** |
| Official baseline (gpt-oss-120b) | 75.12 | 68.77 | 70.61 | 52.54 | 56.89 | 63.99 | 75.25 | 72.12 | 80.21 | 74.74 | 82.93 | 66.24 | 79.60 | **70.69** |
| ministral-3:8b | 74.76 | 65.63 | 73.91 | 54.99 | 58.55 | 62.06 | 74.91 | 75.55 | 70.02 | 72.88 | 78.64 | 68.63 | 77.40 | **69.84** |
| gemma3:12b | 76.27 | 69.34 | 64.20 | 49.30 | 66.74 | 69.42 | 75.25 | 71.91 | 63.70 | 59.30 | 82.78 | 69.13 | 74.51 | **68.60** |
| aya-expanse:8b | 75.51 | 68.75 | 66.00 | 43.17 | 61.25 | 66.03 | 70.56 | 72.76 | 63.48 | 65.60 | 77.69 | 76.24 | 75.87 | **67.92** |
| qwen3.5:9b | 70.62 | 68.44 | 70.47 | 47.86 | 64.30 | 57.11 | 64.94 | 75.11 | 66.67 | 59.00 | 81.37 | 65.05 | 75.74 | **66.67** |
| gemma3:4b | 70.29 | 70.45 | 57.29 | 47.60 | 65.96 | 51.70 | 72.19 | 71.46 | 57.71 | 56.80 | 78.33 | 61.80 | 72.93 | **64.19** |
| gemma4:e4b | 68.17 | 65.28 | 61.15 | 38.07 | 67.25 | 58.98 | 63.33 | 70.62 | 62.14 | 57.55 | 71.36 | 71.76 | 77.50 | **64.09** |
| gpt-oss:20b | 67.25 | 61.59 | 62.62 | 43.89 | 57.92 | 56.77 | 66.19 | 72.21 | 66.17 | 59.32 | 80.28 | 58.38 | 70.74 | **63.33** |
| qwen3:14b | 62.00 | 51.38 | 47.98 | 33.20 | 57.16 | 33.83 | 50.70 | 54.63 | 52.32 | 48.34 | 68.66 | 48.86 | 67.19 | **52.02** |

| Language | Sentences | 31b+lexicon pipeline BERTScore | 31b+lexicon pipeline Zero-score outputs | hybrid_dual_v2_120b BERTScore | hybrid_dual_v2_120b Zero-score outputs | Delta |
|---|---:|---:|---:|---:|---:|---:|
| EL | 147 | 86.94 | 4 | 86.73 | 2 | **-0.21** |
| FA | 104 | 78.94 | 9 | 80.66 | 6 | **+1.72** |
| FR | 95 | 80.93 | 11 | 81.53 | 10 | **+0.60** |
| HE | 141 | 71.36 | 29 | 77.21 | 18 | **+5.85** |
| JA | 128 | 79.73 | 10 | 80.98 | 7 | **+1.25** |
| KA | 150 | 87.66 | 9 | 86.27 | 8 | **-1.39** |
| LV | 142 | 85.50 | 9 | 85.28 | 6 | **-0.22** |
| PL | 79 | 88.22 | 2 | 88.50 | 0 | **+0.28** |
| PT | 148 | 86.45 | 9 | 87.13 | 6 | **+0.68** |
| RO | 137 | 81.02 | 15 | 81.63 | 12 | **+0.61** |
| SL | 128 | 89.69 | 4 | 88.71 | 2 | **-0.98** |
| SV | 66 | 83.00 | 5 | 83.56 | 4 | **+0.56** |
| UK | 136 | 85.53 | 10 | 84.35 | 9 | **-1.18** |
| **AVG** | 1601 | 83.46 | 126 | 84.04 | 90 | **+0.58** |
