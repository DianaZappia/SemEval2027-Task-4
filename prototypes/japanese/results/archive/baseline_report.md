# Official Japanese baseline on training data

Scores use a 0–100 scale. Manual scores are published weighted totals × 100 / 12.
Published rows: 128. Complete score pairs: 128.
Missing cells by field: `{'auto': 0, 'idiom': 0, 'sentence': 0, 'grammar': 0, 'total': 0}`. Missing training IDs: 0.

| Group | Metric | N | Mean | Median | Sample SD | Zero % |
|---|---|---:|---:|---:|---:|---:|
| overall | automatic | 128.00 | 56.89 | 84.80 | 42.99 | 35.94 |
| overall | manual | 128.00 | 50.91 | 58.33 | 42.04 | 32.03 |
| AdjID | automatic | 10.00 | 82.23 | 91.33 | 29.34 | 10.00 |
| AdjID | manual | 10.00 | 75.00 | 100.00 | 41.01 | 20.00 |
| NID | automatic | 63.00 | 44.71 | 72.41 | 44.56 | 49.21 |
| NID | manual | 63.00 | 46.96 | 50.00 | 41.11 | 31.75 |
| VID | automatic | 55.00 | 66.24 | 86.24 | 39.28 | 25.45 |
| VID | manual | 55.00 | 51.06 | 58.33 | 42.55 | 34.55 |

Pearson: 0.4155148778337017. Spearman: 0.385906209385397.
Both use complete pairs. These are descriptive associations on the training set.

Disagreement examples use ≥75 for high and ≤25 for low. The CSV supplies scores and sources. Prediction text is unavailable in the CSV.

## Automatic high manual low

- `. JA_GSDLUW_train3.folia.xml train-s2874` · NID · auto 93.57, manual 0.00 · `譜 が 複雑 で 、 [[替え の 手]] が 多く 、 装飾的 な 傾向 が つよい 。`
- `. JA_GSDLUW_train3.folia.xml train-s2238` · VID · auto 92.20, manual 0.00 · `わいわい [[楽しく やる]] とき に おすすめ 。`
- `. JA_GSDLUW_train3.folia.xml train-s2609` · NID · auto 91.81, manual 0.00 · `遺体 の そば に 吉住さん の もの と み られる [[手提げバッグ]] と 病院 の 駐車場 に 車 が 残さ れ てい て 、 吉住さん は 出勤途中 に 事件 に 遭っ た と み られ てい ます 。`

## Manual high automatic low

- `. JA_GSDLUW_train3.folia.xml train-s2217` · NID · auto 0.00, manual 100.00 · `[[利用日]] の 1か月前 から 当日 まで 発売 。`
- `. JA_GSDLUW_train3.folia.xml train-s2786` · NID · auto 0.00, manual 100.00 · `ランチタイム も 良い です が 、 [[夜メニュー]] の 手打ちパスタ と 金華豚 の アロスト が 最高 でし たー 。`
- `. JA_GSDLUW_train3.folia.xml train-s3194` · NID · auto 0.00, manual 100.00 · `「 Ray 」 10月号 で は 、 ペンシルパンツ を 使っ た 最新 の [[着こなしテクニック]] を 多数紹介 。`
