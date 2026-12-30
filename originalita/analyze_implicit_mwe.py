#!/usr/bin/env python3
"""
Controllo diagnostico sull'Edit-Consensus implicito.
Qui leggo il gold solo alla fine per misurare se il trucco di guardare quali parole
cambiano i modelli riesce davvero a beccare gli idiomi (mai usato in inferenza).
"""

import csv
import json
import re
from pathlib import Path

from ec_mbr import (
    ALL_LANGS,
    compute_edit_consensus,
    extract_units,
    get_pool_spec,
    load_explicit_expressions,
    load_json_predictions,
)

SPAN_RE = re.compile(r"\[\[(.*?)\]\]")


def gold_mwe_units(annotated_text: str, language: str) -> set[str]:
    spans = SPAN_RE.findall(annotated_text)
    units = set()
    for sp in spans:
        units |= extract_units(sp, language)
    return units


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    data_root = base_dir / "sharedtask-data-master-par-parseme" / "par-parseme"
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    for pool_name in ["local_small", "local_31b"]:
        cand_spec, expr_dirs = get_pool_spec(pool_name, base_dir)
        model_order = [label for label, _, _ in cand_spec]

        rows_out = []
        tot_sent = 0
        tot_mwe_rate_sum = 0.0
        tot_mwe_units = 0
        tot_ctx_rate_sum = 0.0
        tot_ctx_units = 0
        tot_imp_hit50 = 0
        tot_imp_any = 0
        tot_exp_hit50 = 0
        tot_exp_miss_imp_hit = 0
        tot_union_hit50 = 0

        for lang in ALL_LANGS:
            gold_rows = json.loads((data_root / lang / "train.json").read_text(encoding="utf-8"))
            preds_by_model = {
                label: load_json_predictions(root / lang / fname) for label, root, fname in cand_spec
            }
            expr_map = load_explicit_expressions(expr_dirs, lang)

            l_mwe_sum = 0.0
            l_mwe_n = 0
            l_ctx_sum = 0.0
            l_ctx_n = 0
            l_imp_hit = 0
            l_imp_any = 0
            l_exp_hit = 0
            l_rescued = 0
            l_union = 0

            for g in gold_rows:
                sid = g["source_sent_id"]
                sentence = g["raw_text"]
                g_units = gold_mwe_units(g["text"], lang)
                if not g_units:
                    continue

                cands = {label: preds_by_model[label].get(sid, "") for label in model_order}
                rates, imp_mwe, _ = compute_edit_consensus(sentence, cands, lang, tau=0.50)

                for u, r in rates.items():
                    if u in g_units:
                        l_mwe_sum += r
                        l_mwe_n += 1
                    else:
                        l_ctx_sum += r
                        l_ctx_n += 1

                # Stesso criterio di Giorgio: almeno meta delle unita dell'idioma beccate
                overlap_imp = len(imp_mwe & g_units) / len(g_units)
                imp_ok = overlap_imp >= 0.5
                if imp_ok:
                    l_imp_hit += 1
                if imp_mwe & g_units:
                    l_imp_any += 1

                exp_ok = False
                for e in expr_map.get(sid, []):
                    e_units = extract_units(e, lang)
                    if e_units and (len(e_units & g_units) / len(g_units)) >= 0.5:
                        exp_ok = True
                        break
                if exp_ok:
                    l_exp_hit += 1
                if (not exp_ok) and imp_ok:
                    l_rescued += 1
                if exp_ok or imp_ok:
                    l_union += 1

            n = len(gold_rows)
            tot_sent += n
            tot_mwe_rate_sum += l_mwe_sum
            tot_mwe_units += l_mwe_n
            tot_ctx_rate_sum += l_ctx_sum
            tot_ctx_units += l_ctx_n
            tot_imp_hit50 += l_imp_hit
            tot_imp_any += l_imp_any
            tot_exp_hit50 += l_exp_hit
            tot_exp_miss_imp_hit += l_rescued
            tot_union_hit50 += l_union

            rows_out.append(
                {
                    "lang": lang,
                    "n": n,
                    "mean_edit_rate_MWE": round(l_mwe_sum / max(1, l_mwe_n), 4),
                    "mean_edit_rate_CTX": round(l_ctx_sum / max(1, l_ctx_n), 4),
                    "edit_contrast_ratio": round(
                        (l_mwe_sum / max(1, l_mwe_n)) / max(1e-6, (l_ctx_sum / max(1, l_ctx_n))), 2
                    ),
                    "imp_hit50_pct": round(100.0 * l_imp_hit / n, 1),
                    "imp_any_pct": round(100.0 * l_imp_any / n, 1),
                    "exp_hit50_pct": round(100.0 * l_exp_hit / n, 1),
                    "exp_missed_imp_rescued": l_rescued,
                    "union_hit50_pct": round(100.0 * l_union / n, 1),
                }
            )

        mean_mwe = tot_mwe_rate_sum / max(1, tot_mwe_units)
        mean_ctx = tot_ctx_rate_sum / max(1, tot_ctx_units)
        rows_out.append(
            {
                "lang": "TOTAL/AVG",
                "n": tot_sent,
                "mean_edit_rate_MWE": round(mean_mwe, 4),
                "mean_edit_rate_CTX": round(mean_ctx, 4),
                "edit_contrast_ratio": round(mean_mwe / max(1e-6, mean_ctx), 2),
                "imp_hit50_pct": round(100.0 * tot_imp_hit50 / tot_sent, 1),
                "imp_any_pct": round(100.0 * tot_imp_any / tot_sent, 1),
                "exp_hit50_pct": round(100.0 * tot_exp_hit50 / tot_sent, 1),
                "exp_missed_imp_rescued": tot_exp_miss_imp_hit,
                "union_hit50_pct": round(100.0 * tot_union_hit50 / tot_sent, 1),
            }
        )

        csv_path = out_dir / f"implicit_mwe_analysis_{pool_name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)

        print(f"\n--- Analisi Edit-Consensus ({pool_name}) ---")
        print(
            f"Tasso modifica MWE: {mean_mwe*100:.1f}% vs contesto: {mean_ctx*100:.1f}% "
            f"(rapporto {mean_mwe/max(1e-6, mean_ctx):.2f}x)"
        )
        print(
            f"Hit@50% implicito: {100*tot_imp_hit50/tot_sent:.1f}% | "
            f"Esplicito: {100*tot_exp_hit50/tot_sent:.1f}% | "
            f"Recuperate: +{tot_exp_miss_imp_hit} -> Unione: {100*tot_union_hit50/tot_sent:.1f}%"
        )


if __name__ == "__main__":
    main()
