# T4 Par-PARSEME: prompt e configurazione usati (Diana, PC di Roberto)

Script: `paraphrase.py` (v7, solo libreria standard) lanciato da `confronta_lingue.py`. I prompt sono **in inglese**, con il nome della lingua al posto di "Romanian" (es. French, Japanese, Georgian). **Nessun messaggio di sistema e nessun esempio** (`--shots 0`): ogni richiesta è un solo messaggio utente. Spiegazione dell'idioma: sì, una riga (elenco di cosa conta come espressione).

## Configurazione fissa
- Ollama su localhost (`/api/chat`), `--mode one --retry 2 --shots 0`
- temperatura 0,01, seed 42, `num_predict` 1500
- ragionamento spento (`think: false`) per gemma4 e qwen3; `low` per gpt-oss
- tutte le 1.601 frasi del train, 13 lingue; valutazione con `evaluate_nodiv.py` (BERTScore con filtro)

## Passo 1 — parafrasi (`ONE`), con {lang} = nome della lingua
```
You are a {lang} language expert. Rewrite the sentence below so that it keeps
exactly the same meaning but no longer contains any idiom or multiword expression
(fixed phrase, compound noun, light-verb construction, idiomatic adjective phrase)
from the original: replace it with different words. Change as little as possible of
the rest. Keep correct {lang} grammar.
Answer with the rewritten sentence only, no comments.

Sentence: {s}
Rewritten:
```

## Passo 2 — identificazione dell'espressione (`IDENT`), usata solo per il retry
```
The {lang} sentence below contains exactly one multiword expression (an idiom,
a fixed compound noun, a light-verb construction, or an idiomatic
adjective phrase). Find it and copy it exactly as it appears in the sentence.
Answer with the expression only, no comments.

Sentence: {s}
Expression:
```

## Passo 3 — retry (`RETRY`), max 2 volte
Si attiva se la parafrasi è vuota, uguale all'originale, oppure contiene ancora l'espressione trovata al passo 2 (controllo sui primi 5 caratteri di ogni parola; per il giapponese sui caratteri). Non usa il gold.
```
You are a {lang} language expert. Original sentence:
{s}

Your previous rewrite was:
{p}

It is NOT acceptable: {why}
Rewrite the ORIGINAL sentence again so that the expression "{e}" is gone: replace it
(or just part of it) with different, ordinary words, or delete it if the sentence still
makes sense. Do not use another idiom, fixed phrase or light-verb construction instead.
Keep the same meaning, change as little as possible of the rest, correct {lang} grammar.
Answer with the rewritten sentence only, no comments.
Rewritten:
```
`{why}` = `it is identical to the original sentence.` oppure `it still contains the expression "{e}".`

## Dove sono le risposte
`confronto_lingue\<LINGUA>\<modello>_s0_r2_t0.01_e1_n0.json` (formato ufficiale: `source_sent_id` e `prediction`) e `.csv` (stesse righe con originale, espressione trovata dal modello, parafrasi, numero di retry usati).
