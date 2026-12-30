#!/usr/bin/env python3
"""
Prova variante Anchor-Aware di EC-MBR per i pool sbilanciati (31B / 120B + modelli piccoli).
In pratica tengo sempre il modello piu grande (anchor) se passa i due gate,
e uso il reranking MBR sugli altri modelli solo quando l'anchor fallisce.
"""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_ROOT = BASE_DIR / "sharedtask-data-master-par-parseme" / "par-parseme"
TOOLS_DIR = DATA_ROOT / "tools"
OUT_ROOT = Path(__file__).resolve().parent / "results"

sys.path.insert(0, str(TOOLS_DIR))
from bert_score import BERTScorer

from ec_mbr import (
    ALL_LANGS,
    FastMBertScorer,
    compute_edit_consensus,
    context_preservation_score,
    implicit_survival_score,
    kept_explicit_expression,
    length_sanity_penalty,
    load_explicit_expressions,
    load_json_predictions,
    normalize_text,
)
from run_ablations import eval_run_all_langs


def run_anchor_ec_mbr(
    run_name: str,
    cand_spec: list,
    expr_dirs: list[Path],
    mbr_scorer: FastMBertScorer,
    eval_scorer: BERTScorer,
    tau: float = 0.60,
    anchor_surv_thresh: float = 0.85,
) -> dict:
    model_order = [label for label, _, _ in cand_spec]
    anchor = model_order[0]
    run_dir = OUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()

    for lang in ALL_LANGS:
        blind_rows = json.loads((DATA_ROOT / lang / "train.blind.json").read_text(encoding="utf-8"))
        id_field = "source_sent_id" if "source_sent_id" in blind_rows[0] else "sent_id"
        preds = {label: load_json_predictions(root / lang / fname) for label, root, fname in cand_spec}
        expr_map = load_explicit_expressions(expr_dirs, lang)

        all_texts = [
            normalize_text(preds[m].get(r[id_field], ""))
            for r in blind_rows
            for m in model_order
        ]
        mbr_scorer.encode_sentences([t for t in all_texts if t])

        out_rows = []
        for r in blind_rows:
            sid = r[id_field]
            sent = r["raw_text"]
            src_norm = normalize_text(sent)
            cands = {m: normalize_text(preds[m].get(sid, "")) for m in model_order}
            explicit = expr_map.get(sid, [])

            rates, imp_mwe, lit_ctx = compute_edit_consensus(sent, cands, lang, tau=tau)

            # Controllo prima il modello principale (anchor)
            p_anc = cands[anchor]
            anc_non_id = bool(p_anc) and p_anc != src_norm
            anc_pass_exp = anc_non_id and (kept_explicit_expression(explicit, p_anc, lang) is None)
            anc_surv = implicit_survival_score(p_anc, rates, imp_mwe, lang) if anc_non_id else 1.0
            anc_pass_imp = anc_non_id and (anc_surv < anchor_surv_thresh)

            if anc_pass_exp and anc_pass_imp:
                chosen_m, chosen_p = anchor, p_anc
                counts["anchor_kept"] += 1
            else:
                valid_both = []
                valid_exp = []
                valid_imp = []
                for m in model_order[1:]:
                    pm = cands[m]
                    if not pm or pm == src_norm:
                        continue
                    pe = kept_explicit_expression(explicit, pm, lang) is None
                    si = implicit_survival_score(pm, rates, imp_mwe, lang)
                    pi = si < anchor_surv_thresh
                    if pe and pi:
                        valid_both.append(m)
                    if pe:
                        valid_exp.append(m)
                    if pi:
                        valid_imp.append(m)

                pool = valid_both or valid_exp or valid_imp
                if not pool:
                    chosen_m, chosen_p = anchor, p_anc or src_norm
                    counts["anchor_fallback"] += 1
                elif len(pool) == 1:
                    chosen_m, chosen_p = pool[0], cands[pool[0]]
                    counts[f"rescued_by_{chosen_m}"] += 1
                else:
                    all_active = [cands[m] for m in model_order if cands[m] and cands[m] != src_norm]
                    best_m, best_s = pool[0], -1e9
                    for m in pool:
                        pm = cands[m]
                        others = [t for t in all_active if t != pm] or all_active
                        mbr = sum(mbr_scorer.bertscore_f1(pm, o) for o in others) / len(others)
                        ctx = context_preservation_score(pm, lit_ctx, lang)
                        pen = length_sanity_penalty(sent, pm, lang)
                        sc = 0.75 * mbr + 0.25 * ctx - pen
                        if sc > best_s:
                            best_s, best_m = sc, m
                    chosen_m, chosen_p = best_m, cands[best_m]
                    counts[f"rescued_mbr_{chosen_m}"] += 1

            out_rows.append({id_field: sid, "prediction": chosen_p})

        lang_dir = run_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        (lang_dir / "predictions.json").write_text(
            json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    res = eval_run_all_langs(eval_scorer, run_dir)
    res["selection_counts"] = dict(counts)
    (run_dir / "scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  {run_name:32s} | Macro={res['macro_bertscore']:6.2f} | "
        f"NoHE={res['macro_no_he']:6.2f} | Zeros={res['total_zeros']:3d}/{res['total_sentences']} ({res['zeros_pct']:5.2f}%)",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    giorgio = BASE_DIR / "SemEval2027-Task-4-giorgio" / "results"
    diana = BASE_DIR / "SemEval2027-Task-4-dianaZ" / "Results" / "Outputs"
    gab = BASE_DIR / "gpt_oss_120b_exp" / "outputs"

    mbr_scorer = FastMBertScorer()
    eval_scorer = BERTScorer(model_type="bert-base-multilingual-cased", device="cpu")

    cand_31b = [
        ("gemma4_31b_lex", giorgio / "rewrite_gemma4-31b_lexicon", "test.system.json"),
        ("gemma4_12b_g", giorgio / "rewrite_gemma4-12b_team", "test.system.json"),
        ("ministral_14b_g", giorgio / "rewrite_ministral-3-14b_team", "test.system.json"),
        ("gemma4_12b_d", diana, "gemma4_12b_s0_r2_t0.01_e1_n0.json"),
        ("ministral_14b_d", diana, "ministral_3_14b_s0_r2_t0.01_e1_n0.json"),
    ]
    expr_31b = [
        giorgio / "identify_lexicon_gemma4-31b",
        giorgio / "identify_gemma4-31b_team",
        giorgio / "identify_gemma4-12b_team",
        giorgio / "identify_ministral-3-14b_team",
    ]
    run_anchor_ec_mbr("anchor_ec_mbr__local_31b", cand_31b, expr_31b, mbr_scorer, eval_scorer)

    cand_hyb = [
        ("gpt120b_dual", gab / "hybrid_dual_v2_120b", "predictions.json"),
        ("gemma4_31b_lex", giorgio / "rewrite_gemma4-31b_lexicon", "test.system.json"),
        ("gemma4_12b_g", giorgio / "rewrite_gemma4-12b_team", "test.system.json"),
        ("ministral_14b_g", giorgio / "rewrite_ministral-3-14b_team", "test.system.json"),
        ("gemma4_12b_d", diana, "gemma4_12b_s0_r2_t0.01_e1_n0.json"),
        ("ministral_14b_d", diana, "ministral_3_14b_s0_r2_t0.01_e1_n0.json"),
    ]
    expr_hyb = [
        giorgio / "identify_lexicon_gemma4-31b",
        gab / "hybrid_dual_v2_120b",
        giorgio / "identify_gemma4-31b_team",
        giorgio / "identify_gemma4-12b_team",
        giorgio / "identify_ministral-3-14b_team",
    ]
    run_anchor_ec_mbr("anchor_ec_mbr__hybrid_120b", cand_hyb, expr_hyb, mbr_scorer, eval_scorer)

    print(f"Finito in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
