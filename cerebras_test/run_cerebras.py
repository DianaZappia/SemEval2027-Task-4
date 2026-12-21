#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

from openai import APIConnectionError, APIError, OpenAI, RateLimitError

ALL_LANGS = ["EL", "FA", "FR", "HE", "JA", "KA", "LV", "PL", "PT", "RO", "SL", "SV", "UK"]

LANG_NAMES = {
    "EL": "Greek",
    "FA": "Persian",
    "FR": "French",
    "HE": "Hebrew",
    "JA": "Japanese",
    "KA": "Georgian",
    "LV": "Latvian",
    "PL": "Polish",
    "PT": "Portuguese",
    "RO": "Romanian",
    "SL": "Slovene",
    "SV": "Swedish",
    "UK": "Ukrainian",
    "EN": "English",
    "IT": "Italian",
}

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = BASE_DIR / "sharedtask-data-master-par-parseme" / "par-parseme"
DEFAULT_GIORGIO_IDENT = BASE_DIR / "SemEval2027-Task-4-giorgio" / "results" / "identify_lexicon_gemma4-31b"
DEFAULT_OUT_ROOT = Path(__file__).resolve().parent / "outputs"

# --- Prompt esatti di Diana (Summary_prompt_config.md / paraphrase.py v7) ---

ONE_TEMPLATE = (
    "You are a Romanian language expert. Rewrite the sentence below so that it keeps "
    "exactly the same meaning but no longer contains any idiom or multiword expression "
    "(fixed phrase, compound noun, light-verb construction, idiomatic adjective phrase) "
    "from the original: replace it with different words. Change as little as possible of "
    "the rest. Keep correct Romanian grammar, with diacritics.\n"
    "Answer with the rewritten sentence only, no comments.\n\n"
    "Sentence: {s}\nRewritten:"
)

IDENT_TEMPLATE = (
    "The Romanian sentence below contains exactly one multiword expression (an idiom, "
    "a fixed compound noun, a light-verb construction such as 'a avea loc', or an idiomatic "
    "adjective phrase). Find it and copy it exactly as it appears in the sentence.\n"
    "Answer with the expression only, no comments.\n\n"
    "Sentence: {s}\nExpression:"
)

RETRY_TEMPLATE = (
    "You are a Romanian language expert. Original sentence:\n{s}\n\n"
    "Your previous rewrite was:\n{p}\n\n"
    "It is NOT acceptable: {why}\n"
    "Rewrite the ORIGINAL sentence again so that the expression \"{e}\" is gone: replace it "
    "(or just part of it) with different, ordinary words, or delete it if the sentence still "
    "makes sense. Do not use another idiom, fixed phrase or light-verb construction instead. "
    "Keep the same meaning, change as little as possible of the rest, correct Romanian with diacritics.\n"
    "Answer with the rewritten sentence only, no comments.\nRewritten:"
)


def localize(prompt: str, lang_name: str) -> str:
    p = prompt.replace("Romanian", lang_name)
    if lang_name != "Romanian":
        p = (
            p.replace(", with diacritics", "")
            .replace(" with diacritics", "")
            .replace(" such as 'a avea loc'", "")
        )
    return p



def norm(w: str) -> str:
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w]", "", w)


def toks(text: str, nospace: bool) -> list[str]:
    if nospace:
        return [t for t in (norm(c) for c in text) if t]
    return [t for t in (norm(w) for w in text.split()) if t]


def still_there(expr: str, pred: str, nospace: bool) -> bool | None:
    t = toks(expr, nospace)
    if not t or not pred:
        return None
    if nospace:
        return "".join(t) in "".join(toks(pred, nospace))
    words = set(toks(pred, nospace))
    return all(x in words for x in t)


def stems(text: str, nospace: bool, k: int = 5) -> list[str]:
    if nospace:
        s = "".join(toks(text, nospace))
        return [s[i : i + 2] for i in range(max(len(s) - 1, 1))] if s else []
    return [t[:k] for t in toks(text, nospace)]


def still_there_wide(expr: str, pred: str, nospace: bool) -> bool | None:
    if nospace:
        return still_there(expr, pred, nospace)
    t = stems(expr, nospace)
    if not t or not pred:
        return None
    ps = set(stems(pred, nospace))
    return all(x in ps for x in t)


def unchanged(orig: str, pred: str, nospace: bool) -> bool:
    return toks(orig, nospace) == toks(pred, nospace)


def clean_response(text: str | None) -> str:
    if not text:
        return ""
    out = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not out:
        return ""
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1].strip().strip('"').strip("'")
    last = re.sub(r"^(?:rewritten|paraphrase|expression)\s*:\s*", "", last, flags=re.I).strip()
    return last.strip('"')


class RateLimitedClient:

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float,
        seed: int | None,
        max_tokens: int,
        reasoning_effort: str,
        min_interval: float,
        max_requests: int,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.min_interval = min_interval
        self.max_requests = max_requests
        self.last_call_ts = 0.0
        self.requests_made = 0

    def ask(self, prompt: str) -> str:
        if self.max_requests > 0 and self.requests_made >= self.max_requests:
            raise RuntimeError(
                f"Raggiunto il limite di sicurezza della sessione"
            )

        backoff = 15.0
        for attempt in range(6):
            # Rispetta il rate limit (es. 12.5s -> max ~4.8 req/min)
            now = time.time()
            wait = self.min_interval - (now - self.last_call_ts)
            if wait > 0:
                time.sleep(wait)

            kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if self.seed is not None:
                kwargs["seed"] = self.seed
            if self.reasoning_effort and self.reasoning_effort != "none":
                kwargs["reasoning_effort"] = self.reasoning_effort

            try:
                self.last_call_ts = time.time()
                self.requests_made += 1
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content if resp.choices else ""
                cleaned = clean_response(content)
                return cleaned
            except RateLimitError as e:
                print(f"\n[429 Rate Limit] Attendo {backoff:.0f}s prima di riprovare... ({e})", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 180.0)
            except (APIConnectionError, APIError) as e:
                msg = str(e)
                # Se il provider non supporta reasoning_effort o seed, fallback pulito
                if "reasoning_effort" in msg and "reasoning_effort" in kwargs:
                    self.reasoning_effort = "none"
                    continue
                print(f"\n[API Error tentativo {attempt+1}/6] Attendo {backoff:.0f}s... ({e})", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 120.0)
        return ""


def load_giorgio_expressions(giorgio_dir: Path, lang: str) -> dict[str, list[str]]:
    path = giorgio_dir / lang / "expressions.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[str, list[str]] = {}
    for row in data:
        sid = row.get("source_sent_id") or row.get("sent_id")
        exprs = row.get("expressions") or []
        if sid:
            mapping[sid] = [e for e in exprs if e and e.strip()]
    return mapping


def load_progress(progress_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not progress_path.exists():
        return done
    with progress_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[rec["source_sent_id"]] = rec
            except json.JSONDecodeError:
                continue
    return done


def write_lang_outputs(lang_out_dir: Path, items: list[dict], done: dict[str, dict]) -> None:
    preds = []
    csv_rows = []
    for it in items:
        sid = it.get("source_sent_id") or it.get("sent_id")
        orig = it.get("raw_text") or it.get("text")
        if sid not in done:
            continue
        rec = done[sid]
        pred = rec["prediction"].strip() or orig  # Mai stringa vuota (fa crashare BERTScore!)
        preds.append({"source_sent_id": sid, "prediction": pred})
        csv_rows.append(
            {
                "source_sent_id": sid,
                "original": orig,
                "found_expression": rec.get("found_expression", ""),
                "prediction": pred,
                "retries_used": rec.get("retries_used", 0),
                "empty_fallback": int(not bool(rec["prediction"].strip())),
            }
        )

    (lang_out_dir / "predictions.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if csv_rows:
        with (lang_out_dir / "details.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), delimiter=";")
            writer.writeheader()
            writer.writerows(csv_rows)


def process_language(
    lang: str,
    client: RateLimitedClient,
    data_root: Path,
    run_dir: Path,
    ident_source: str,
    giorgio_dir: Path,
    max_retries: int,
    limit: int,
) -> bool:
    blind_path = data_root / lang / "train.blind.json"
    if not blind_path.exists():
        print(f"[SKIP] Non trovo {blind_path}")
        return True

    lang_name = LANG_NAMES[lang]
    nospace = lang_name in ("Japanese", "Chinese")
    one_p = localize(ONE_TEMPLATE, lang_name)
    ident_p = localize(IDENT_TEMPLATE, lang_name)
    retry_p = localize(RETRY_TEMPLATE, lang_name)

    items = json.loads(blind_path.read_text(encoding="utf-8"))
    if limit > 0:
        items = items[:limit]

    giorgio_exprs = load_giorgio_expressions(giorgio_dir, lang) if ident_source == "giorgio" else {}

    lang_out_dir = run_dir / lang
    lang_out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = lang_out_dir / "progress.jsonl"
    done = load_progress(progress_path)

    remaining = [it for it in items if (it.get("source_sent_id") or it.get("sent_id")) not in done]
    print(
        f"\n=== {lang} ({lang_name}) — {len(done)}/{len(items)} gia' fatte, {len(remaining)} da fare ===",
        flush=True,
    )

    if not remaining:
        write_lang_outputs(lang_out_dir, items, done)
        return True

    t0 = time.time()
    for idx, it in enumerate(items, 1):
        sid = it.get("source_sent_id") or it.get("sent_id")
        if sid in done:
            continue
        orig = it.get("raw_text") or it.get("text")

        try:
            pred = client.ask(one_p.format(s=orig))

            found = ""
            if max_retries > 0:
                if ident_source == "giorgio" and sid in giorgio_exprs and giorgio_exprs[sid]:
                    found = giorgio_exprs[sid][0]
                else:
                    found = client.ask(ident_p.format(s=orig))

            retries_used = 0
            for _ in range(max_retries):
                is_empty = not pred.strip()
                is_same = (not is_empty) and unchanged(orig, pred, nospace)
                has_expr = (not is_empty) and bool(found) and bool(still_there_wide(found, pred, nospace))

                if not (is_empty or is_same or has_expr):
                    break

                if is_empty or is_same:
                    why = "it is identical to the original sentence."
                    p_show = orig if is_empty else pred
                else:
                    why = f'it still contains the expression "{found}".'
                    p_show = pred

                expr_label = found if found else "the idiomatic expression"
                new_pred = client.ask(retry_p.format(s=orig, p=p_show, why=why, e=expr_label))
                retries_used += 1
                if new_pred.strip():
                    pred = new_pred

            rec = {
                "source_sent_id": sid,
                "original": orig,
                "found_expression": found,
                "prediction": pred,
                "retries_used": retries_used,
            }
            done[sid] = rec
            with progress_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            elapsed = time.time() - t0
            print(
                f"  [{lang}] {len(done)}/{len(items)} | req sessione: {client.requests_made} | "
                f"retry: {retries_used} | tempo: {elapsed/60:.1f}m",
                flush=True,
            )

        except RuntimeError as limit_err:
            print(f"\n[STOP SICURO] {limit_err}", flush=True)
            write_lang_outputs(lang_out_dir, items, done)
            return False

    write_lang_outputs(lang_out_dir, items, done)
    print(f"  [{lang}] Completata! Salvato {lang_out_dir / 'predictions.json'}", flush=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Par-PARSEME con gpt-oss-120b su Cerebras/OpenAI-compatible API")
    ap.add_argument("--run", required=True, help="Nome della run (es. gpt_oss_120b_diana_lexicon)")
    ap.add_argument("--langs", nargs="+", default=ALL_LANGS, help="Lingue da eseguire (default: tutte e 13)")
    ap.add_argument("--limit", type=int, default=0, help="Limita a N frasi per lingua (0 = tutte)")
    ap.add_argument("--model", default="gpt-oss-120b", help="ID del modello sul provider")
    ap.add_argument("--base-url", default="https://api.cerebras.ai/v1", help="Endpoint OpenAI-compatible")
    ap.add_argument("--api-key-env", default="CEREBRAS_API_KEY", help="Nome variabile d'ambiente con la API key")
    ap.add_argument("--temperature", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high", "none"])
    ap.add_argument("--retry", type=int, default=2, help="Numero massimo di retry (config Diana = 2)")
    ap.add_argument(
        "--ident-source",
        choices=["giorgio", "self"],
        default="giorgio",
        help="'giorgio' riusa identify_lexicon_gemma4-31b (~1850 req totali, 1 giorno); 'self' chiama il modello anche per IDENT (~3600 req, 2 giorni)",
    )
    ap.add_argument("--min-interval", type=float, default=12.5, help="Secondi minimi tra 2 richieste (12.5s = <5 req/min per Cerebras)")
    ap.add_argument("--max-requests", type=int, default=2350, help="Limite richieste per sessione (2350 < 2400/giorno di Cerebras)")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--giorgio-ident-dir", type=Path, default=DEFAULT_GIORGIO_IDENT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(
            f"ERRORE: variabile d'ambiente {args.api_key_env} non trovata!\n"
            f'Esegui prima: export {args.api_key_env}="LA_TUA_CHIAVE"',
            file=sys.stderr,
        )
        sys.exit(1)

    run_dir = args.out_root / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run": args.run,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "retry": args.retry,
        "ident_source": args.ident_source,
        "langs": [l.upper() for l in args.langs],
        "limit": args.limit,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    client = RateLimitedClient(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        min_interval=args.min_interval,
        max_requests=args.max_requests,
    )

    print(
        f"Avvio run '{args.run}' | modello={args.model} | ident={args.ident_source} | "
        f"retry={args.retry} | interval={args.min_interval}s | max_req={args.max_requests}",
        flush=True,
    )

    for lang in [l.upper() for l in args.langs]:
        ok = process_language(
            lang=lang,
            client=client,
            data_root=args.data_root,
            run_dir=run_dir,
            ident_source=args.ident_source,
            giorgio_dir=args.giorgio_ident_dir,
            max_retries=args.retry,
            limit=args.limit,
        )
        if not ok:
            break

    print(f"\nFinito! Richieste usate in questa sessione: {client.requests_made}", flush=True)


if __name__ == "__main__":
    main()
