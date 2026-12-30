#!/usr/bin/env python3
"""
EC-MBR (Edit-Consensus & Semantic-MBR Reranking) per Par-PARSEME.

Idea: invece della classica catena sequenziale fissa, uso due controlli 100% blind:
1. Edit-Consensus: guardo quali parole della frase originale vengono rimosse/cambiate
   dalla maggioranza dei modelli (probabile idioma) e scarto chi le lascia intatte.
2. MBR semantico: tra le parafrasi valide scelgo quella piu coerente con le altre
   usando bert-base-multilingual-cased (layer 9) + preservazione del contesto.
"""

import argparse
import csv
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ALL_LANGS = ["EL", "FA", "FR", "HE", "JA", "KA", "LV", "PL", "PT", "RO", "SL", "SV", "UK"]
PREFIX_LENGTH = 5
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").strip().split())


def simplify_word(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.lower())
    kept = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\W", "", kept)


def extract_units(text: str, language: str) -> set[str]:
    """Estrae le unita da confrontare: prefissi di 5 caratteri (o bigrammi per JA)."""
    if not text:
        return set()
    if language == "JA":
        cleaned = re.sub(r"[\s\W_]+", "", unicodedata.normalize("NFC", text))
        if len(cleaned) < 2:
            return {cleaned} if cleaned else set()
        return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}
    units = set()
    for token in WORD_RE.findall(text):
        stem = simplify_word(token)
        if len(stem) >= 2:
            units.add(stem[:PREFIX_LENGTH])
    return units


def contains_expression(expression: str, text: str, language: str) -> bool:
    """Controllo blind se l'espressione e ancora presente (stessa logica del gruppo)."""
    if not expression or not text:
        return False
    if language == "JA":
        target = simplify_word(expression)
        return bool(target) and target in simplify_word(text)
    wanted = {simplify_word(w)[:PREFIX_LENGTH] for w in expression.split()} - {""}
    present = {simplify_word(w)[:PREFIX_LENGTH] for w in text.split()}
    return bool(wanted) and wanted <= present


def kept_explicit_expression(expressions: list[str], text: str, language: str):
    for expr in expressions:
        if contains_expression(expr, text, language):
            return expr
    return None


def compute_edit_consensus(
    sentence: str,
    candidates: dict[str, str],
    language: str,
    tau: float = 0.50,
    ctx_max_rate: float = 0.35,
):
    """Calcola quanto spesso ogni parola della frase originale viene tolta dai modelli."""
    src_norm = normalize_text(sentence)
    src_units = extract_units(sentence, language)
    if not src_units:
        return {}, set(), set()

    # Ignoro i modelli che ricopiano la frase identica per non falsare le medie
    active_unit_sets = []
    for pred in candidates.values():
        p_norm = normalize_text(pred)
        if p_norm and p_norm != src_norm:
            active_unit_sets.append(extract_units(p_norm, language))

    if len(active_unit_sets) < 2:
        return {u: 0.0 for u in src_units}, set(), set(src_units)

    n_active = len(active_unit_sets)
    rates = {
        u: sum(1 for u_set in active_unit_sets if u not in u_set) / n_active
        for u in src_units
    }
    implicit_mwe = {u for u, r in rates.items() if r >= tau}
    literal_ctx = {u for u, r in rates.items() if r < ctx_max_rate}
    return rates, implicit_mwe, literal_ctx


def implicit_survival_score(prediction: str, rates: dict[str, float], implicit_mwe: set[str], language: str) -> float:
    """Percentuale pesata delle parole ad alto tasso di rimozione ancora rimaste nella parafrasi."""
    if not implicit_mwe:
        return 0.0
    p_units = extract_units(prediction, language)
    total_w = sum(rates[u] for u in implicit_mwe)
    if total_w <= 0:
        return 0.0
    kept_w = sum(rates[u] for u in implicit_mwe if u in p_units)
    return kept_w / total_w


def context_preservation_score(prediction: str, literal_ctx: set[str], language: str) -> float:
    """Quante parole del contesto stabile (non toccate dagli altri modelli) sono rimaste."""
    if not literal_ctx:
        return 1.0
    p_units = extract_units(prediction, language)
    return len(literal_ctx & p_units) / len(literal_ctx)


def length_sanity_penalty(sentence: str, prediction: str, language: str) -> float:
    """Penalizza risposte troncate o esageratamente lunghe."""
    if language == "JA":
        s_len = max(1, len(re.sub(r"\s+", "", sentence)))
        p_len = len(re.sub(r"\s+", "", prediction))
    else:
        s_len = max(1, len(sentence.split()))
        p_len = len(prediction.split())
    ratio = p_len / s_len
    if ratio < 0.45:
        return (0.45 - ratio) * 0.5
    if ratio > 1.85:
        return min(0.3, (ratio - 1.85) * 0.2)
    return 0.0


class FastMBertScorer:
    """Calcola BERTScore F1 a coppie caricando mBERT una sola volta (layer 9)."""

    def __init__(self, model_name: str = "bert-base-multilingual-cased", layer: int = 9, batch_size: int = 64):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.device = torch.device("cpu")
        self.layer = layer
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_name, output_hidden_states=True, local_files_only=True
        ).to(self.device)
        self.model.eval()
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_sentences(self, texts: list[str]) -> None:
        missing = [t for t in dict.fromkeys(texts) if t and t not in self._cache]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            hidden = out.hidden_states[self.layer]
            attn = enc["attention_mask"]
            for i, text in enumerate(batch):
                seq_len = int(attn[i].sum().item())
                # Tolgo [CLS] e [SEP]
                vecs = hidden[i, 1 : seq_len - 1] if seq_len > 2 else hidden[i, :seq_len]
                vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
                self._cache[text] = vecs.cpu()

    def bertscore_f1(self, cand: str, ref: str) -> float:
        if cand == ref:
            return 1.0
        v1 = self._cache.get(cand)
        v2 = self._cache.get(ref)
        if v1 is None or v2 is None or v1.numel() == 0 or v2.numel() == 0:
            return 0.0
        sim = torch.matmul(v1, v2.T)
        p = sim.max(dim=1).values.mean().item()
        r = sim.max(dim=0).values.mean().item()
        if p + r <= 0:
            return 0.0
        return 2.0 * p * r / (p + r)


def select_candidate(
    sentence: str,
    candidates: dict[str, str],
    model_order: list[str],
    explicit_expressions: list[str],
    language: str,
    mode: str,
    scorer=None,
    tau: float = 0.50,
    surv_thresh: float = 0.75,
    alpha_ctx: float = 0.25,
    beta_surv: float = 0.10,
):
    """Sceglie la parafrasi migliore per una frase in base alla modalita scelta."""
    src_norm = normalize_text(sentence)
    rates, implicit_mwe, literal_ctx = compute_edit_consensus(sentence, candidates, language, tau=tau)

    cand_info = {}
    for m in model_order:
        pred = normalize_text(candidates.get(m, ""))
        non_identical = bool(pred) and (pred != src_norm)
        kept_exp = kept_explicit_expression(explicit_expressions, pred, language) if non_identical else "IDENTICAL"
        pass_explicit = non_identical and (kept_exp is None)
        surv_imp = implicit_survival_score(pred, rates, implicit_mwe, language) if non_identical else 1.0
        pass_implicit = non_identical and (surv_imp < surv_thresh)
        ctx_score = context_preservation_score(pred, literal_ctx, language) if non_identical else 0.0
        len_pen = length_sanity_penalty(sentence, pred, language) if non_identical else 1.0
        cand_info[m] = {
            "pred": pred,
            "non_identical": non_identical,
            "pass_explicit": pass_explicit,
            "pass_implicit": pass_implicit,
            "surv_imp": surv_imp,
            "ctx_score": ctx_score,
            "len_pen": len_pen,
        }

    # Modalita waterfall (ordine fisso, senza MBR)
    if mode == "waterfall":
        for m in model_order:
            if cand_info[m]["pass_explicit"]:
                return m, cand_info[m]["pred"], {"tier": "explicit", "implicit_mwe": sorted(implicit_mwe)}
        m0 = model_order[0]
        return m0, cand_info[m0]["pred"] or src_norm, {"tier": "fallback", "implicit_mwe": sorted(implicit_mwe)}

    if mode == "implicit_waterfall":
        for m in model_order:
            if cand_info[m]["pass_explicit"] and cand_info[m]["pass_implicit"]:
                return m, cand_info[m]["pred"], {"tier": "both", "implicit_mwe": sorted(implicit_mwe)}
        for m in model_order:
            if cand_info[m]["pass_explicit"]:
                return m, cand_info[m]["pred"], {"tier": "explicit_only", "implicit_mwe": sorted(implicit_mwe)}
        m0 = model_order[0]
        return m0, cand_info[m0]["pred"] or src_norm, {"tier": "fallback", "implicit_mwe": sorted(implicit_mwe)}

    # Modalita con MBR: scelgo prima il livello di filtraggio piu alto non vuoto
    if mode == "explicit_mbr":
        tiers = [
            ("explicit", [m for m in model_order if cand_info[m]["pass_explicit"]]),
            ("non_identical", [m for m in model_order if cand_info[m]["non_identical"]]),
        ]
    elif mode == "implicit_only":
        tiers = [
            ("implicit", [m for m in model_order if cand_info[m]["pass_implicit"]]),
            ("non_identical", [m for m in model_order if cand_info[m]["non_identical"]]),
        ]
    elif mode == "full":
        tiers = [
            ("both", [m for m in model_order if cand_info[m]["pass_explicit"] and cand_info[m]["pass_implicit"]]),
            ("explicit", [m for m in model_order if cand_info[m]["pass_explicit"]]),
            ("implicit", [m for m in model_order if cand_info[m]["pass_implicit"]]),
            ("non_identical", [m for m in model_order if cand_info[m]["non_identical"]]),
        ]
    else:
        raise ValueError(f"Modalita non valida: {mode}")

    chosen_tier = "fallback"
    pool = []
    for tier_name, members in tiers:
        if members:
            chosen_tier = tier_name
            pool = members
            break

    if not pool:
        m0 = model_order[0]
        return m0, cand_info[m0]["pred"] or src_norm, {"tier": "fallback", "implicit_mwe": sorted(implicit_mwe)}

    if len(pool) == 1:
        m = pool[0]
        return m, cand_info[m]["pred"], {"tier": chosen_tier, "implicit_mwe": sorted(implicit_mwe)}

    # Calcolo score MBR + contesto sui candidati rimasti
    best_m = pool[0]
    best_score = -1e9
    scores_debug = {}
    for m in pool:
        p_m = cand_info[m]["pred"]
        if scorer is not None:
            others = [cand_info[o]["pred"] for o in pool if o != m]
            mbr = sum(scorer.bertscore_f1(p_m, p_o) for p_o in others) / len(others)
        else:
            mbr = 0.0
        ctx = cand_info[m]["ctx_score"]
        surv = cand_info[m]["surv_imp"] if mode in ("full", "implicit_only") else 0.0
        pen = cand_info[m]["len_pen"]
        total = (1.0 - alpha_ctx) * mbr + alpha_ctx * ctx - beta_surv * surv - pen
        scores_debug[m] = round(total, 4)
        if total > best_score:
            best_score = total
            best_m = m

    return best_m, cand_info[best_m]["pred"], {
        "tier": chosen_tier,
        "implicit_mwe": sorted(implicit_mwe),
        "scores": scores_debug,
    }


def load_json_predictions(path: Path) -> dict[str, str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        row.get("source_sent_id", row.get("sent_id")): row.get("prediction", "")
        for row in rows
    }


def load_explicit_expressions(expr_dirs: list[Path], language: str) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for d in expr_dirs:
        p = d / language / "expressions.json"
        if not p.exists():
            continue
        for row in json.loads(p.read_text(encoding="utf-8")):
            sid = row.get("source_sent_id", row.get("sent_id"))
            bucket = merged.setdefault(sid, [])
            for e in row.get("expressions", [])[:1]:
                if e and e not in bucket:
                    bucket.append(e)
    return merged


def get_pool_spec(pool_name: str, base_dir: Path):
    """Definisce i 3 pool di modelli usati nelle prove."""
    giorgio = base_dir / "SemEval2027-Task-4-giorgio" / "results"
    diana = base_dir / "SemEval2027-Task-4-dianaZ" / "Results" / "Outputs"
    gab = base_dir / "gpt_oss_120b_exp" / "outputs"

    if pool_name == "local_small":
        candidates = [
            ("gemma4_12b", diana, "gemma4_12b_s0_r2_t0.01_e1_n0.json"),
            ("ministral_14b", diana, "ministral_3_14b_s0_r2_t0.01_e1_n0.json"),
            ("ministral_3b", diana, "ministral_3_3b_s0_r2_t0.01_e1_n0.json"),
            ("gemma3_12b", diana, "gemma3_12b_s0_r2_t0.01_e1_n0.json"),
        ]
        expr_dirs = [
            giorgio / "identify_gemma4-12b_team",
            giorgio / "identify_ministral-3-14b_team",
        ]
        return candidates, expr_dirs

    if pool_name == "local_31b":
        candidates = [
            ("gemma4_31b_lex", giorgio / "rewrite_gemma4-31b_lexicon", "test.system.json"),
            ("gemma4_31b", giorgio / "rewrite_gemma4-31b_team", "test.system.json"),
            ("gemma4_12b_g", giorgio / "rewrite_gemma4-12b_team", "test.system.json"),
            ("ministral_14b_g", giorgio / "rewrite_ministral-3-14b_team", "test.system.json"),
            ("gemma4_12b_d", diana, "gemma4_12b_s0_r2_t0.01_e1_n0.json"),
            ("ministral_14b_d", diana, "ministral_3_14b_s0_r2_t0.01_e1_n0.json"),
        ]
        expr_dirs = [
            giorgio / "identify_lexicon_gemma4-31b",
            giorgio / "identify_gemma4-31b_team",
            giorgio / "identify_gemma4-12b_team",
            giorgio / "identify_ministral-3-14b_team",
        ]
        return candidates, expr_dirs

    if pool_name == "hybrid_120b":
        candidates = [
            ("gpt120b_dual", gab / "hybrid_dual_v2_120b", "predictions.json"),
            ("gpt120b_refine", gab / "hybrid_refine_120b", "predictions.json"),
            ("gemma4_31b_lex", giorgio / "rewrite_gemma4-31b_lexicon", "test.system.json"),
            ("gemma4_31b", giorgio / "rewrite_gemma4-31b_team", "test.system.json"),
            ("gemma4_12b_g", giorgio / "rewrite_gemma4-12b_team", "test.system.json"),
            ("ministral_14b_g", giorgio / "rewrite_ministral-3-14b_team", "test.system.json"),
        ]
        expr_dirs = [
            giorgio / "identify_lexicon_gemma4-31b",
            gab / "hybrid_dual_v2_120b",
            giorgio / "identify_gemma4-31b_team",
            giorgio / "identify_gemma4-12b_team",
            giorgio / "identify_ministral-3-14b_team",
        ]
        return candidates, expr_dirs

    raise ValueError(f"Pool non riconosciuto: {pool_name}")


def run_ec_mbr(
    pool_name: str,
    mode: str,
    output_dir: Path,
    base_dir: Path,
    langs=ALL_LANGS,
    tau: float = 0.50,
    surv_thresh: float = 0.75,
    alpha_ctx: float = 0.25,
    beta_surv: float = 0.10,
    scorer=None,
) -> dict:
    data_root = base_dir / "sharedtask-data-master-par-parseme" / "par-parseme"
    cand_spec, expr_dirs = get_pool_spec(pool_name, base_dir)
    model_order = [label for label, _, _ in cand_spec]

    need_scorer = mode in ("explicit_mbr", "implicit_only", "full")
    if need_scorer and scorer is None:
        scorer = FastMBertScorer()

    output_dir.mkdir(parents=True, exist_ok=True)
    tier_counts = Counter()
    model_counts = Counter()

    for lang in langs:
        blind_path = data_root / lang / "train.blind.json"
        blind_rows = json.loads(blind_path.read_text(encoding="utf-8"))
        id_field = "source_sent_id" if "source_sent_id" in blind_rows[0] else "sent_id"

        preds_by_model = {
            label: load_json_predictions(root / lang / fname)
            for label, root, fname in cand_spec
        }
        expr_map = load_explicit_expressions(expr_dirs, lang)

        # Calcolo gli embedding di tutte le frasi candidate in un colpo solo per lingua
        if need_scorer and scorer is not None:
            all_texts = []
            for row in blind_rows:
                sid = row[id_field]
                for label in model_order:
                    t = normalize_text(preds_by_model[label].get(sid, ""))
                    if t:
                        all_texts.append(t)
            scorer.encode_sentences(all_texts)

        out_preds = []
        details = []
        for row in blind_rows:
            sid = row[id_field]
            sentence = row["raw_text"]
            cands = {label: preds_by_model[label].get(sid, "") for label in model_order}
            chosen_m, chosen_pred, meta = select_candidate(
                sentence=sentence,
                candidates=cands,
                model_order=model_order,
                explicit_expressions=expr_map.get(sid, []),
                language=lang,
                mode=mode,
                scorer=scorer if need_scorer else None,
                tau=tau,
                surv_thresh=surv_thresh,
                alpha_ctx=alpha_ctx,
                beta_surv=beta_surv,
            )
            tier_counts[meta["tier"]] += 1
            model_counts[chosen_m] += 1
            out_preds.append({id_field: sid, "prediction": chosen_pred})
            details.append(
                {
                    "sent_id": sid,
                    "chosen_model": chosen_m,
                    "tier": meta["tier"],
                    "implicit_mwe": " ".join(meta["implicit_mwe"]),
                    "source": sentence,
                    "prediction": chosen_pred,
                }
            )

        lang_dir = output_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        (lang_dir / "predictions.json").write_text(
            json.dumps(out_preds, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (lang_dir / "details.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["sent_id", "chosen_model", "tier", "implicit_mwe", "source", "prediction"]
            )
            writer.writeheader()
            writer.writerows(details)

    config = {
        "pool": pool_name,
        "mode": mode,
        "models": model_order,
        "tau": tau,
        "surv_thresh": surv_thresh,
        "alpha_ctx": alpha_ctx,
        "beta_surv": beta_surv,
        "tier_counts": dict(tier_counts),
        "model_counts": dict(model_counts),
    }
    (output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Reranker blind EC-MBR per Par-PARSEME")
    parser.add_argument("--pool", choices=["local_small", "local_31b", "hybrid_120b"], required=True)
    parser.add_argument(
        "--mode",
        choices=["waterfall", "implicit_waterfall", "explicit_mbr", "implicit_only", "full"],
        default="full",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--langs", nargs="+", default=ALL_LANGS)
    parser.add_argument("--tau", type=float, default=0.50)
    parser.add_argument("--surv-thresh", type=float, default=0.75)
    parser.add_argument("--alpha-ctx", type=float, default=0.25)
    parser.add_argument("--beta-surv", type=float, default=0.10)
    args = parser.parse_args()

    cfg = run_ec_mbr(
        pool_name=args.pool,
        mode=args.mode,
        output_dir=args.output,
        base_dir=args.base_dir,
        langs=args.langs,
        tau=args.tau,
        surv_thresh=args.surv_thresh,
        alpha_ctx=args.alpha_ctx,
        beta_surv=args.beta_surv,
    )
    print(json.dumps(cfg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
