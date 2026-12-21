#!/usr/bin/env python3
"""
Par-PARSEME (SemEval-2027 Task 4) — Pipeline ibrida v2 (100% blind, zero data leakage):
Catena locale di Giorgio (gemma4:31b+lexicon -> gemma4:12b -> ministral-3:14b)
potenziata con gpt-oss-120b (Cerebras API) tramite:
  1) Raffinazione incrementale sulla miglior parafrasi locale (non riparte da zero
     dall'originale, quindi non reintroduce mai espressioni gia' rimosse da gemma4:31b).
  2) Check blind di non-regressione (accetta la riparazione solo se rimuove strettamente
     piu' espressioni senza reintrodurne nessuna gia' rimossa e senza troncare/espandere).
  3) Modalita' 'dual' con 4° identificatore indipendente (gpt-oss-120b) per catturare
     gli idiomi sfuggiti a gemma4:31b, con filtro anti-falsi-positivi 100% blind.

Due modalita' (--mode):
  - repair (~25 min per tutte le 1.601 frasi, ~122-180 chiamate API):
      Raffina solo le ~122 frasi in cui tutti e 3 i modelli locali hanno fallito il check
      blind sui 3 identificatori di Giorgio.
  - dual (micro-test 40 frasi ~10 min; run completa 1.601 frasi ~1 notte con caffeinate -i):
      Aggiunge gpt-oss-120b come 4° identificatore indipendente (identify_ranked) e
      raffina incrementalmente le frasi in cui l'espressione trovata e' ancora presente.

Esempi d'uso:
  # 1) Stage 1 v2 completo su tutte e 13 le lingue (~25 min):
  python3 gpt_oss_120b_exp/hybrid_repair.py --run hybrid_refine_120b --mode repair

  # 2) Stage 2 micro-test su 40 frasi delle 4 lingue con piu' zeri (~10 min):
  python3 gpt_oss_120b_exp/hybrid_repair.py --run hybrid_dual_v2_test --mode dual --langs HE RO FR JA --limit 10

  # 3) Stage 2 completo su tutte e 13 le lingue (~1 notte):
  caffeinate -i python3 gpt_oss_120b_exp/hybrid_repair.py --run hybrid_dual_v2_120b --mode dual
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

from openai import APIConnectionError, APIError, OpenAI, RateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cerebras import ALL_LANGS, BASE_DIR, DEFAULT_DATA_ROOT, DEFAULT_OUT_ROOT, LANG_NAMES, clean_response

GIORGIO_RESULTS = BASE_DIR / "SemEval2027-Task-4-giorgio" / "results"

GIORGIO_RUNS = [
    "rewrite_gemma4-31b_lexicon",
    "rewrite_gemma4-12b_team",
    "rewrite_ministral-3-14b_team",
]

GIORGIO_EXPRS = [
    "identify_lexicon_gemma4-31b",
    "identify_gemma4-31b_team",
    "identify_gemma4-31b_ranked",
]

PREFIX_LENGTH = 5
WORD_RE = re.compile(r"\w+")
LIST_MARKER = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
SURROUNDING = " \t\"'“”„«»「」`*.,;:"

IDENT_RANKED_TEMPLATE = (
    "You annotate fixed expressions in {language}. Exactly one expression was annotated in the sentence below. "
    "Many annotated expressions look ordinary, so do not search only for colourful idioms.\n"
    "It belongs to one of these types, shown with English examples:\n"
    '- verbal: "kick the bucket", "take place", "take into account", "be part of", and impersonal formulas such as "it is necessary" or "there is"\n'
    '- nominal: "prime minister", "web site", "law school", "mass media", "quality of life", and names of days or institutions made of several parts\n'
    '- adjectival or adverbial: "state of the art", "left-wing", "by heart"\n'
    "The parts may be separated by other words. In languages that write compounds as one word, the expression may be a single word.\n"
    "Two tests help: the combination is conventional, so replacing one part with a synonym sounds odd; or its meaning is more specific than the sum of its parts. "
    "Free combinations and names of people or places are not expressions.\n"
    "List the three most likely expressions, best first, one per line. Copy only the words of the expression, "
    "exactly as they appear in the sentence, leaving out words that merely stand between its parts. No numbers, labels or comments.\n\n"
    "Sentence: {sentence}\nExpressions:"
)

REFINE_TEMPLATE = (
    "You are a {language} language expert.\n"
    "Original sentence:\n{sentence}\n\n"
    "Current paraphrase (already good for the rest of the sentence):\n{base_pred}\n\n"
    "Problem: the current paraphrase STILL contains {still_desc}.\n"
    "Edit the CURRENT PARAPHRASE so that {still_desc} completely removed: replace {pronoun} with different, ordinary {language} words "
    "that keep the exact same meaning as the original sentence.\n"
    "{forbidden_line}"
    "CRITICAL RULES:\n"
    "- Keep the rest of the current paraphrase as unchanged as possible.\n"
    "- Do NOT add, drop, or distort any information from the original sentence.\n"
    "- Do NOT use another idiom or fixed phrase.\n"
    "- Output the revised {language} sentence ONLY, with no explanations or quotes.\n\n"
    "Revised:"
)

GUIDED_SCRATCH_TEMPLATE = (
    "You are a {language} language expert. In the sentence below, {target_desc} must be removed.\n"
    "Rewrite the sentence so that {target_desc} completely gone: replace {pronoun} with different, ordinary {language} words "
    "that keep the exact same meaning in this context. Do not use another idiom or fixed phrase.\n"
    "Keep the full meaning of the sentence: do not add, drop or change information. Change as little as possible of the rest. "
    "The result must be correct and natural {language}.\n"
    "Answer with the rewritten sentence only, no comments.\n\n"
    "Sentence: {sentence}\nRewritten:"
)

REFINE_RETRY_TEMPLATE = (
    "You are a {language} language expert.\n"
    "Original sentence:\n{sentence}\n\n"
    "Your previous attempt:\n{previous}\n\n"
    "It is NOT acceptable: {reason}\n"
    "Rewrite the sentence so that {target_desc} completely gone (replace its key content words with different, ordinary words). "
    "{forbidden_line}"
    "Keep the exact meaning of the original sentence, change as little as possible of the rest, correct and natural {language}.\n"
    "Answer with the revised sentence only, no comments.\nRevised:"
)


# --- Normalizzazione e controlli blind (identici a Giorgio rewrite.py / chain.py) ---

def simplify(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.lower())
    kept = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\W", "", kept)


def normalize_text(text: str) -> str:
    return " ".join(WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))


def contains_expression(expression: str, text: str, lang: str) -> bool:
    if lang == "JA":
        target = simplify(expression)
        return bool(target) and target in simplify(text)
    wanted = {simplify(word)[:PREFIX_LENGTH] for word in expression.split()} - {""}
    present = {simplify(word)[:PREFIX_LENGTH] for word in text.split()}
    return bool(wanted) and wanted <= present


def remaining_expressions(expressions: list[str], text: str, lang: str) -> list[str]:
    return [e for e in expressions if contains_expression(e, text, lang)]


def acceptable(sentence: str, prediction: str, expressions: list[str], lang: str) -> bool:
    if not normalize_text(prediction) or normalize_text(prediction) == normalize_text(sentence):
        return False
    return not remaining_expressions(expressions, prediction, lang)


def length_sane(sentence: str, prediction: str, lang: str) -> bool:
    """Controllo blind di sanita' lunghezza (evita troncamenti o spiegazioni lunghe)."""
    s_len = len(simplify(sentence)) if lang == "JA" else len(normalize_text(sentence).split())
    p_len = len(simplify(prediction)) if lang == "JA" else len(normalize_text(prediction).split())
    if s_len == 0 or p_len == 0:
        return False
    ratio = p_len / s_len
    return 0.45 <= ratio <= 2.2


def text_units(text: str, lang: str) -> Counter:
    words = WORD_RE.findall(normalize_text(text))
    return Counter("".join(words) if lang == "JA" else words)


def occurs_in_sentence(candidate: str, sentence: str, lang: str) -> bool:
    parts = text_units(candidate, lang)
    return bool(parts) and not (parts - text_units(sentence, lang))


def plausible_mwe(candidate: str, sentence: str, lang: str) -> bool:
    """Filtro 100% blind anti-falsi-positivi per il 4° identificatore."""
    if not occurs_in_sentence(candidate, sentence, lang):
        return False
    if lang == "JA":
        c_len = len(simplify(candidate))
        s_len = max(len(simplify(sentence)), 1)
        return 2 <= c_len <= max(12, int(0.55 * s_len))
    c_words = normalize_text(candidate).split()
    s_words = max(len(normalize_text(sentence).split()), 1)
    # Almeno 2 parole (o 1 parola lunga composta in lingue germaniche/slave) e non > 60% della frase
    if len(c_words) == 1:
        if lang not in ("SV", "DE", "SL", "LV", "PL", "UK", "KA") or len(c_words[0]) < 8:
            return False
    return 1 <= len(c_words) <= max(2, int(0.6 * s_words))


def parse_ranked_candidates(raw_text: str, sentence: str, lang: str, limit: int = 3) -> list[str]:
    if not raw_text:
        return []
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S)
    candidates: list[str] = []
    for line in cleaned.splitlines():
        cand = LIST_MARKER.sub("", line).strip(SURROUNDING)
        if cand and occurs_in_sentence(cand, sentence, lang) and cand not in candidates:
            candidates.append(cand)
    return candidates[:limit]


# --- Client API con rate limiting ---

class HybridClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float,
        seed: int | None,
        max_tokens: int,
        min_interval: float,
        max_requests: int,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.min_interval = min_interval
        self.max_requests = max_requests
        self.last_call_ts = 0.0
        self.requests_made = 0

    def ask_raw(self, prompt: str, reasoning_effort: str = "medium", max_tokens: int | None = None) -> str:
        if self.max_requests > 0 and self.requests_made >= self.max_requests:
            raise RuntimeError(
                f"Raggiunto il limite di sicurezza della sessione ({self.max_requests} richieste). "
                "Progressi salvati: rilanciare il comando per riprendere."
            )

        backoff = 15.0
        eff = reasoning_effort
        for attempt in range(6):
            now = time.time()
            wait = self.min_interval - (now - self.last_call_ts)
            if wait > 0:
                time.sleep(wait)

            kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": max_tokens or self.max_tokens,
            }
            if self.seed is not None:
                kwargs["seed"] = self.seed
            if eff and eff != "none":
                kwargs["reasoning_effort"] = eff

            try:
                self.last_call_ts = time.time()
                resp = self.client.chat.completions.create(**kwargs)
                self.requests_made += 1
                return (resp.choices[0].message.content or "") if resp.choices else ""
            except RateLimitError as e:
                print(f"\n[429 Rate Limit] Attendo {backoff:.0f}s... ({e})", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 180.0)
            except (APIConnectionError, APIError) as e:
                msg = str(e)
                if "reasoning_effort" in msg and "reasoning_effort" in kwargs:
                    eff = "none"
                    continue
                print(f"\n[API Error tentativo {attempt+1}/6] Attendo {backoff:.0f}s... ({e})", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 120.0)
        return ""

    def ask_sentence(self, prompt: str, reasoning_effort: str = "medium") -> str:
        return clean_response(self.ask_raw(prompt, reasoning_effort=reasoning_effort))


# --- Caricamento dati Giorgio ---

def load_giorgio_runs(lang: str) -> list[tuple[str, dict[str, str]]]:
    runs = []
    for name in GIORGIO_RUNS:
        path = GIORGIO_RESULTS / name / lang / "test.system.json"
        if not path.exists():
            path = GIORGIO_RESULTS / name / lang / "predictions.json"
        if not path.exists():
            raise FileNotFoundError(f"Manca predizione di Giorgio: {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        mapping = {(r.get("source_sent_id") or r.get("sent_id")): r["prediction"] for r in rows}
        runs.append((name, mapping))
    return runs


def load_giorgio_exprs(lang: str) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for name in GIORGIO_EXPRS:
        path = GIORGIO_RESULTS / name / lang / "expressions.json"
        if not path.exists():
            raise FileNotFoundError(f"Manca file espressioni di Giorgio: {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        for r in rows:
            sid = r.get("source_sent_id") or r.get("sent_id")
            exprs = r.get("expressions") or []
            if sid and exprs:
                lst = merged.setdefault(sid, [])
                if exprs[0] not in lst:
                    lst.append(exprs[0])
    return merged


def load_jsonl_progress(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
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


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def format_expr_desc(exprs: list[str]) -> tuple[str, str]:
    if len(exprs) == 1:
        return f'the expression "{exprs[0]}"', "it"
    quoted = ", ".join(f'"{e}"' for e in exprs)
    return f"these expressions: {quoted}", "them"


def incremental_refine(
    client: HybridClient,
    sentence: str,
    base_pred: str,
    lang: str,
    all_exprs: list[str],
    max_retries: int,
    reasoning_effort: str,
) -> tuple[str, int]:
    """Raffina incrementalmente base_pred rimuovendo solo le espressioni rimaste."""
    lang_name = LANG_NAMES[lang]
    base_valid = bool(normalize_text(base_pred)) and (normalize_text(base_pred) != normalize_text(sentence))
    base_rem = remaining_expressions(all_exprs, base_pred, lang) if base_valid else list(all_exprs)
    already_removed = [e for e in all_exprs if e not in base_rem]

    forbidden_line = ""
    if already_removed:
        quoted_ok = ", ".join(f'"{e}"' for e in already_removed)
        forbidden_line = f"- Do NOT reintroduce already-removed expressions: {quoted_ok}.\n"

    targets = base_rem if base_rem else (all_exprs if all_exprs else ["the idiomatic expression"])
    still_desc, pronoun = format_expr_desc(targets)

    if base_valid and base_rem:
        p1 = REFINE_TEMPLATE.format(
            language=lang_name,
            sentence=sentence,
            base_pred=base_pred,
            still_desc=still_desc,
            pronoun=pronoun,
            forbidden_line=forbidden_line,
        )
    else:
        p1 = GUIDED_SCRATCH_TEMPLATE.format(
            language=lang_name,
            sentence=sentence,
            target_desc=still_desc,
            pronoun=pronoun,
        )

    pred = client.ask_sentence(p1, reasoning_effort=reasoning_effort)
    retries_used = 0

    for _ in range(max_retries):
        is_empty = not normalize_text(pred)
        is_same = (not is_empty) and (normalize_text(pred) == normalize_text(sentence))
        bad_len = (not is_empty) and (not length_sane(sentence, pred, lang))
        still = [] if is_empty else remaining_expressions(all_exprs, pred, lang)

        if not (is_empty or is_same or bad_len or still):
            break

        if is_empty or is_same:
            why = "it is identical to the original sentence."
            p_show = base_pred if base_valid else sentence
            still_list = targets
        elif bad_len:
            why = "its length is too different from the original sentence (truncated or extra commentary)."
            p_show = pred
            still_list = still if still else targets
        else:
            quoted = ", ".join(f'"{e}"' for e in still)
            why = f"it still contains: {quoted}."
            p_show = pred
            still_list = still

        t_desc, _ = format_expr_desc(still_list)
        p_retry = REFINE_RETRY_TEMPLATE.format(
            language=lang_name,
            sentence=sentence,
            previous=p_show,
            reason=why,
            target_desc=f"{t_desc} is" if len(still_list) == 1 else f"ALL of {t_desc} are",
            forbidden_line=forbidden_line,
        )
        new_pred = client.ask_sentence(p_retry, reasoning_effort=reasoning_effort)
        retries_used += 1
        if normalize_text(new_pred):
            pred = new_pred

    return pred, retries_used


def pick_best_local_base(
    sentence: str,
    sid: str,
    giorgio_runs: list[tuple[str, dict[str, str]]],
    all_exprs: list[str],
    lang: str,
) -> tuple[str, str, list[str]]:
    """Sceglie in modo 100% blind la miglior base locale (minor numero di espressioni rimaste)."""
    best = None
    for idx, (run_name, pred_map) in enumerate(giorgio_runs):
        cand = pred_map[sid]
        valid = bool(normalize_text(cand)) and (normalize_text(cand) != normalize_text(sentence))
        rem = remaining_expressions(all_exprs, cand, lang) if valid else list(all_exprs)
        score_key = (0 if valid else 1, len(rem), idx)
        if best is None or score_key < best[0]:
            best = (score_key, run_name, cand, rem)
    assert best is not None
    return best[1], best[2], best[3]


def export_lang_outputs(lang_out_dir: Path, items: list[dict], done: dict[str, dict]) -> None:
    preds = []
    csv_rows = []
    for it in items:
        sid = it.get("source_sent_id") or it.get("sent_id")
        orig = it.get("raw_text") or it.get("text")
        if sid not in done:
            continue
        rec = done[sid]
        pred = rec["prediction"].strip() or orig
        preds.append({"source_sent_id": sid, "prediction": pred})
        csv_rows.append(
            {
                "source_sent_id": sid,
                "source": rec.get("source", ""),
                "giorgio_exprs": " | ".join(rec.get("giorgio_exprs", [])),
                "gpt_expr": rec.get("gpt_expr", ""),
                "repaired": int(bool(rec.get("repaired", False))),
                "repair_accepted": int(bool(rec.get("repair_accepted", False))),
                "retries_used": rec.get("retries_used", 0),
                "original": orig,
                "prediction": pred,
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
    mode: str,
    client: HybridClient,
    data_root: Path,
    run_dir: Path,
    max_retries: int,
    ident_effort: str,
    repair_effort: str,
    limit: int,
) -> bool:
    blind_path = data_root / lang / "train.blind.json"
    if not blind_path.exists():
        print(f"[SKIP] Non trovo {blind_path}")
        return True

    items = json.loads(blind_path.read_text(encoding="utf-8"))
    if limit > 0:
        items = items[:limit]

    giorgio_runs = load_giorgio_runs(lang)
    giorgio_exprs = load_giorgio_exprs(lang)

    lang_out_dir = run_dir / lang
    lang_out_dir.mkdir(parents=True, exist_ok=True)
    ident_progress_path = lang_out_dir / "ident_progress.jsonl"
    progress_path = lang_out_dir / "progress.jsonl"

    ident_done = load_jsonl_progress(ident_progress_path) if mode == "dual" else {}
    done = load_jsonl_progress(progress_path)

    remaining_items = [it for it in items if (it.get("source_sent_id") or it.get("sent_id")) not in done]
    print(
        f"\n=== {lang} ({LANG_NAMES[lang]}) [{mode}] — {len(done)}/{len(items)} gia' fatte, "
        f"{len(remaining_items)} da processare ===",
        flush=True,
    )

    if not remaining_items:
        export_lang_outputs(lang_out_dir, items, done)
        return True

    t0 = time.time()
    stats = Counter()

    for it in items:
        sid = it.get("source_sent_id") or it.get("sent_id")
        if sid in done:
            continue
        orig = it.get("raw_text") or it.get("text")
        g_exprs = list(giorgio_exprs.get(sid, []))
        all_exprs = list(g_exprs)
        gpt_expr = ""

        try:
            # In modalita' dual: 4° identificatore indipendente (gpt-oss-120b) con filtro blind
            if mode == "dual":
                if sid in ident_done:
                    gpt_cands = ident_done[sid].get("expressions", [])
                else:
                    p_ident = IDENT_RANKED_TEMPLATE.format(language=LANG_NAMES[lang], sentence=orig)
                    raw = client.ask_raw(p_ident, reasoning_effort=ident_effort, max_tokens=512)
                    gpt_cands = parse_ranked_candidates(raw, orig, lang, limit=3)
                    ident_rec = {"source_sent_id": sid, "expressions": gpt_cands}
                    ident_done[sid] = ident_rec
                    append_jsonl(ident_progress_path, ident_rec)
                for cand in gpt_cands:
                    if plausible_mwe(cand, orig, lang):
                        gpt_expr = cand
                        if gpt_expr not in all_exprs:
                            all_exprs.append(gpt_expr)
                        break

            # Controlla se una delle 3 run locali di Giorgio soddisfa gia' TUTTE le espressioni
            chosen_source = None
            chosen_pred = None
            for run_name, pred_map in giorgio_runs:
                cand_pred = pred_map[sid]
                if acceptable(orig, cand_pred, all_exprs, lang):
                    chosen_source = run_name
                    chosen_pred = cand_pred
                    break

            repaired = False
            repair_accepted = False
            retries_used = 0

            if chosen_pred is None:
                # Scegli la miglior base locale e raffinala incrementalmente con gpt-oss-120b!
                base_name, base_pred, base_rem = pick_best_local_base(
                    orig, sid, giorgio_runs, all_exprs, lang
                )
                repaired = True
                new_pred, retries_used = incremental_refine(
                    client=client,
                    sentence=orig,
                    base_pred=base_pred,
                    lang=lang,
                    all_exprs=all_exprs,
                    max_retries=max_retries,
                    reasoning_effort=repair_effort,
                )

                new_valid = (
                    bool(normalize_text(new_pred))
                    and (normalize_text(new_pred) != normalize_text(orig))
                    and length_sane(orig, new_pred, lang)
                )
                new_rem = remaining_expressions(all_exprs, new_pred, lang) if new_valid else all_exprs

                # Accetta SOLO se: valida + rimuove strettamente piu' espressioni + non reintroduce
                # nessuna espressione che base_pred aveva gia' rimosso!
                no_regression = set(new_rem).issubset(set(base_rem))
                if new_valid and no_regression and (len(new_rem) == 0 or len(new_rem) < len(base_rem)):
                    chosen_pred = new_pred
                    chosen_source = "gpt-oss-120b_refine"
                    repair_accepted = True
                    stats["repaired_ok"] += 1
                else:
                    chosen_pred = base_pred
                    chosen_source = f"{base_name}_fallback"
                    repair_accepted = False
                    stats["repaired_fallback"] += 1
            else:
                stats["kept_local"] += 1

            rec = {
                "source_sent_id": sid,
                "source": chosen_source,
                "giorgio_exprs": g_exprs,
                "gpt_expr": gpt_expr,
                "repaired": repaired,
                "repair_accepted": repair_accepted,
                "retries_used": retries_used,
                "prediction": chosen_pred,
            }
            done[sid] = rec
            append_jsonl(progress_path, rec)

            if repaired or mode == "dual":
                elapsed = time.time() - t0
                print(
                    f"  [{lang}] {len(done)}/{len(items)} | {chosen_source} | "
                    f"req: {client.requests_made} | tempo: {elapsed/60:.1f}m",
                    flush=True,
                )

        except RuntimeError as limit_err:
            print(f"\n[STOP SICURO] {limit_err}", flush=True)
            export_lang_outputs(lang_out_dir, items, done)
            return False

    export_lang_outputs(lang_out_dir, items, done)
    if mode == "dual" and ident_done:
        expr_out = [
            {
                "source_sent_id": (it.get("source_sent_id") or it.get("sent_id")),
                "expressions": ident_done.get(it.get("source_sent_id") or it.get("sent_id"), {}).get("expressions", []),
            }
            for it in items
            if (it.get("source_sent_id") or it.get("sent_id")) in ident_done
        ]
        (lang_out_dir / "expressions.json").write_text(
            json.dumps(expr_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(
        f"  [{lang}] Completata! locali={stats['kept_local']}, "
        f"riparate_ok={stats['repaired_ok']}, fallback={stats['repaired_fallback']}",
        flush=True,
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline ibrida v2 Giorgio + gpt-oss-120b (100% blind)")
    ap.add_argument("--run", required=True, help="Nome della run (es. hybrid_refine_120b o hybrid_dual_v2_120b)")
    ap.add_argument("--mode", choices=["repair", "dual"], default="repair")
    ap.add_argument("--langs", nargs="+", default=ALL_LANGS, help="Lingue da processare (default: tutte e 13)")
    ap.add_argument("--limit", type=int, default=0, help="Limita a N frasi per lingua (0 = tutte)")
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--base-url", default="https://api.cerebras.ai/v1")
    ap.add_argument("--api-key-env", default="CEREBRAS_API_KEY")
    ap.add_argument("--temperature", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--ident-effort", default="low", choices=["low", "medium", "high", "none"])
    ap.add_argument("--repair-effort", default="medium", choices=["low", "medium", "high", "none"])
    ap.add_argument("--retry", type=int, default=2)
    ap.add_argument("--min-interval", type=float, default=12.5)
    ap.add_argument("--max-requests", type=int, default=2350)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        print(f"ERRORE: variabile d'ambiente {args.api_key_env} non impostata!")
        print(f'Esportala con:  export {args.api_key_env}="<API_KEY>"')
        sys.exit(1)

    langs = [l.upper() for l in args.langs]
    for l in langs:
        if l not in LANG_NAMES:
            print(f"Lingua non riconosciuta: {l}")
            sys.exit(1)

    run_dir = args.out_root / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "version": "v2_incremental_refine",
        "run": args.run,
        "mode": args.mode,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "seed": args.seed,
        "ident_effort": args.ident_effort,
        "repair_effort": args.repair_effort,
        "retry": args.retry,
        "langs": langs,
        "limit": args.limit,
        "giorgio_runs": GIORGIO_RUNS,
        "giorgio_exprs": GIORGIO_EXPRS,
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    client = HybridClient(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        max_tokens=args.max_tokens,
        min_interval=args.min_interval,
        max_requests=args.max_requests,
    )

    print(
        f"Avvio hybrid_repair v2: run={args.run} | mode={args.mode} | model={args.model} | "
        f"ident_effort={args.ident_effort} | repair_effort={args.repair_effort} | "
        f"langs={','.join(langs)} | limit={args.limit or 'ALL'}",
        flush=True,
    )

    for lang in langs:
        ok = process_language(
            lang=lang,
            mode=args.mode,
            client=client,
            data_root=args.data_root,
            run_dir=run_dir,
            max_retries=args.retry,
            ident_effort=args.ident_effort,
            repair_effort=args.repair_effort,
            limit=args.limit,
        )
        if not ok:
            print("\nRun messa in pausa. Rilanciare lo stesso comando per riprendere.")
            break

    print(f"\nRichieste API effettuate in questa sessione: {client.requests_made}")
    print(
        f"Per valutare e generare tabella CSV + report Markdown GitHub:\n"
        f"  python3 gpt_oss_120b_exp/valuta_e_tabella.py --run {args.run} --compare-giorgio"
    )


if __name__ == "__main__":
    main()
