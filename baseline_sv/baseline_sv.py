#!/usr/bin/env python3
"""
Baseline zero-shot in context (solo prompt) SV con Ollama locale.
Decoder only, modello qwen2.5:7b che ha visto svedese in pretraining e lavora su 7B parametri per essere eseguibile in locale senza GPU per questa baseline iniziale (Tipo Chinchilla).
next token prediction, un token alla volta, pretraining non supervisionato
HO SCELTO TEMPERATURA 0.3 e seed 42 per avere un po' di variabilità ma non troppo. 0.5 o 0.7 sono troppo casuali, 0.1 o 0.2 troppo ripetitivi.

Uso:
  python3 baseline_sv/baseline_sv.py
  python3 baseline_sv/baseline_sv.py --model qwen2.5:7b --limit 10
"""

import argparse
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

# Percorsi di default
BLIND_PATH = "sharedtask-data-master/par-parseme/SV/train.blind.json"
GOLD_PATH = "sharedtask-data-master/par-parseme/SV/train.json"

OUTPUT_PATH = "baseline_sv/predictions_sv.json"
OLLAMA_URL = "http://localhost:11434/api/chat"

# Prompt di sistema con le regole del task Par-PARSEME
PROMPT = (
    "You are an expert native Swedish linguist.\n"
    "Paraphrase the given Swedish sentence containing one idiomatic expression.\n"
    "Rules:\n"
    "1. Preserve the exact meaning of the original sentence.\n"
    "2. Remove the original idiomatic expression (do NOT keep all of its words).\n"
    "3. Write naturally in Swedish; creative rephrasing is encouraged.\n"
    "4. Output ONLY the paraphrased sentence, with no quotes or explanations."
)


def call_ollama(sentence: str, model: str) -> str:
    """Invio frase a ollama in locale e restituisce la parafrasi pulita"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Sentence: {sentence}\nParaphrase:"},
        ],
        "stream": False,
        "options": {"temperature": 0.3, "seed": 42},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return clean_output(data["message"]["content"])


def clean_output(text: str) -> str:
    """Rimuove prefissi, virgolette o righe extra aggiunte dal modello"""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    out = lines[0] if lines else ""
    out = re.sub(r"^(?:paraphrase|parafras|svar)\s*:\s*", "", out, flags=re.I).strip()
    if len(out) >= 2 and out[0] == out[-1] and out[0] in ('"', "'", "«"):
        out = out[1:-1].strip()
    return out


# --- Funzioni di controllo rapido rispetto al gold SV/train.json ---

def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    return re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)


def extract_mwe(tagged_text: str) -> str:
    """Prende l'idioma marcato tra [[...]] nel file gold"""
    parts = re.findall(r"\[\[([^\]]+)\]\]", tagged_text)
    return " ".join(p.strip() for p in parts if p.strip())


def passed_mwe_gate(prediction: str, mwe: str) -> bool:
    """True se la parafrasi NON contiene tutti i token dell'idioma originale"""
    mwe_tokens = normalize_tokens(mwe)
    if not mwe_tokens:
        return True
    pred_tokens = set(normalize_tokens(prediction))
    return not all(tok in pred_tokens for tok in mwe_tokens)


def surface_distance(source: str, prediction: str) -> float:
    """Distanza lessicale (1 - Jaccard) tra frase originale e parafrasi."""
    s1, s2 = set(normalize_tokens(source)), set(normalize_tokens(prediction))
    if not s1 and not s2:
        return 0.0
    return 1.0 - len(s1 & s2) / len(s1 | s2)


def print_quick_summary(predictions: list[dict], gold_path: Path) -> None:
    """Stampa percentuale MWE-gate, distanza media e 3 esempi.""" 
    gold_by_id = {
        r["source_sent_id"]: r
        for r in json.loads(gold_path.read_text(encoding="utf-8"))
    }
    gate_ok = 0
    distances = []

    for i, item in enumerate(predictions, start=1):
        gold = gold_by_id.get(item["source_sent_id"])
        if not gold:
            continue
        mwe = extract_mwe(gold["text"])
        ok = passed_mwe_gate(item["prediction"], mwe)
        dist = surface_distance(gold["raw_text"], item["prediction"])
        gate_ok += int(ok)
        distances.append(dist)

    total = len(distances)
    if total:
        print(
            f"\nRisultato ({total} frasi): "
            f"MWE-gate = {gate_ok}/{total} ({100 * gate_ok / total:.1f}%), "
            f"distanza media = {sum(distances) / total:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline (SV) con Ollama")
    parser.add_argument("--model", default="qwen2.5:7b", help="modello ollama da usare")
    parser.add_argument("--output", default=OUTPUT_PATH, help="file JSON di output")
    parser.add_argument("--limit", type=int, default=0, help="numero di frasi (0 = tutte)")
    args = parser.parse_args()

    #carica le frasi blind svedesi
    records = json.loads(Path(BLIND_PATH).read_text(encoding="utf-8"))
    if args.limit > 0:
        records = records[: args.limit]


    #genera la parafrasi per ogni frase con Ollama
    predictions = []
    for i, rec in enumerate(records, start=1):
        paraphrase = call_ollama(rec["raw_text"], model=args.model)
        predictions.append({
            "source_sent_id": rec["source_sent_id"],
            "prediction": paraphrase,
        })
        print(f"Elaborate {i}/{len(records)}", end="\r")

    #salva le predizioni nel formato in json
    out_path = Path(args.output)
    out_path.write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSalvate {len(predictions)} predizioni in {out_path}")

    #controllo locale rispetto al gold
    gold_path = Path(GOLD_PATH)
    if gold_path.exists():
        print_quick_summary(predictions, gold_path)


if __name__ == "__main__":
    main()
