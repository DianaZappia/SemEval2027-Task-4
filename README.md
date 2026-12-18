# Par-PARSEME, SemEval-2027 Task 4: branch `giorgio`

Sistema in due passi per parafrasare frasi con un idioma, su modelli aperti eseguiti con Ollama:

1. **Identificazione**: se la frase contiene un idioma già annotato nel training lo usiamo (`experiments/lexicon.py`); altrimenti `gemma4:31b` indica l'espressione idiomatica.
2. **Riscrittura**: `gemma4:31b` riscrive la frase con il prompt del gruppo (quello di Diana). Se la parafrasi contiene ancora l'espressione trovata, riprova fino a due volte nominandola.

Facoltativo: una **catena** che passa a `gemma4:12b` e poi a `ministral-3:14b` quando la parafrasi del 31b contiene ancora l'espressione.

## Risultati

Macro BERTScore con l'idioma che azzera il punteggio, calcolato dal valutatore ufficiale sulle 1.601 frasi di training in 13 lingue. Temperatura 0.01, seed 42, Ollama 0.40.22.

| Sistema | Macro | Cartella |
|---|---|---|
| Baseline ufficiale | 70.69 | `results/baseline` |
| `gemma4:12b`, metodo di Diana | 72.12 | branch `dianaZ` |
| `gemma4:12b`, prompt del gruppo + espressioni del 31b | 75.60 | `results/rewrite_gemma4-12b_team` |
| `ministral-3:14b`, idem | 77.33 | `results/rewrite_ministral-3-14b_team` |
| `gemma4:31b`, idem | 80.33 | `results/rewrite_gemma4-31b_team` |
| Catena 31b → 12b → ministral | 81.55 | `results/chain_gemma4-31b_gemma4-12b_ministral-3-14b` |
| **`gemma4:31b` + idiomi noti** | **82.79** | `results/rewrite_gemma4-31b_lexicon` |
| **Catena con idiomi noti** | **83.46** | `results/chain_gemma4-31b-lexicon_gemma4-12b_ministral-3-14b` |

Prove scartate, con i risultati fuori dal repository:

| Prova | Macro |
|---|---|
| Zero-shot con il mio primo prompt (`gemma4` 12b, 26b, 31b) | 44.26, 50.30, 49.12 |
| Prompt che nomina l'espressione già alla prima richiesta (12b, 31b, ministral) | 71.64, 71.86, 72.75 |
| 31b che riprova anche sulla seconda espressione più probabile | 80.43 |

Identificazione: espressione trovata (sovrapposizione di almeno metà delle parole), prompt del gruppo.

| `gemma4:12b` | `gemma4:26b` | `gemma4:31b` | `ministral-3:14b` | 31b + idiomi noti del training (`experiments/lexicon.py`) |
|---|---|---|---|---|
| 69.6% | 71.1% | 73.2% | 43.4% | 79.4% |

L'ultima colonna parte dal 31b con le risposte di entrambi i prompt di identificazione (75.7%). Per gli idiomi noti, ogni frase di training usa solo gli idiomi delle altre frasi.

## Cosa abbiamo imparato

- **Gli idiomi noti dal training valgono circa 2,5 punti:** il 31b passa da 80.33 a 82.79, con forti guadagni in portoghese (74 → 86), ebraico, rumeno e polacco. Su questi dati la frase non può usare il proprio idioma, ma gli idiomi frequenti (come i giorni della settimana in portoghese) favoriscono la stima.
- **Il collo di bottiglia è l'identificazione.** Con l'espressione giusta, il 31b lascia l'idioma in 10 frasi su 1.215. Con quella sbagliata, in 181 su 386.
- **Conviene il prompt del gruppo, che chiede di togliere qualsiasi idioma:** spesso rimedia quando l'identificazione sbaglia. Nominare l'espressione già alla prima richiesta peggiora di circa 8 punti.
- **La catena guadagna perché gli altri modelli scelgono da soli cosa togliere.** Far riprovare lo stesso modello su un'altra espressione non aiuta.
- **Ministral toglie più idiomi ma riscrive molto e a volte cambia il significato:** `flûte douce` (flauto dolce) diventa `flûte traversière` (flauto traverso). Il suo punteggio automatico è probabilmente ottimistico.
- **Inglese e italiano**, che non hanno dati di training, sono stati provati su 20 frasi ciascuno, scritte per la prova (`experiments/check_data`): idioma trovato e tolto in 40 frasi su 40. Sono frasi facili.
- **Limiti:** tutti i numeri vengono dal training e dal punteggio automatico. La classifica finale è manuale.

## Contenuto

| Percorso | Contenuto |
|---|---|
| `experiments/` | Script (identificazione, riscrittura, catena, punteggio, schede, consegna) e prompt. Istruzioni complete in [`experiments/README.md`](experiments/README.md) |
| `experiments/check_data/` | 20 frasi inglesi e 20 italiane per la prova, non ufficiali |
| `results/<run>/` | `config.json` con le impostazioni, `<LANG>/test.system.json` o `expressions.json`, `progress.jsonl` con le risposte grezze, `scores.json` |
| `sheets/` | Schede per il giudizio manuale, da compilare |

## Rifare il sistema

Servono Python 3.10+, Ollama 0.40.22, una GPU da 24 GB per il 31b e i dati ufficiali in `../parseme-data/par-parseme`.

```
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
for p in team ranked; do python experiments/identify.py --run identify_gemma4-31b_$p --model gemma4:31b --prompt identify_$p --think off; done
python experiments/lexicon.py --run identify_lexicon_gemma4-31b --expressions results/identify_gemma4-31b_team results/identify_gemma4-31b_ranked
python experiments/rewrite.py --run rewrite_gemma4-31b_lexicon --model gemma4:31b --prompt rewrite_team --think off --check first --expressions results/identify_lexicon_gemma4-31b
python experiments/score.py results/rewrite_gemma4-31b_lexicon
```

Per il test si aggiunge `--split test` e si crea il file da consegnare con `python experiments/package.py results/<run>`.

## Giudizio manuale

- `sheets/31b_vs_chain`: le 100 frasi in cui 31b con idiomi noti e catena con idiomi noti differiscono. In 21 vince la catena perché il 31b lascia l'idioma, in 1 il contrario; nelle 74 in cui entrambi lo tolgono decide la fedeltà.
- `sheets/enit`: le 40 frasi inglesi e italiane.

Apri `sheet.csv` con un foglio di calcolo e, per ogni parafrasi, compila:
- `removed`: `sì` o `no`;
- `I`, `S` e `G`, da 0 a 3: significato dell'idioma, significato del resto, grammatica.

Non aprire `key.json`: dice quale sistema ha scritto ogni parafrasi. Poi:

```
python experiments/sheet.py score sheets/31b_vs_chain
```
