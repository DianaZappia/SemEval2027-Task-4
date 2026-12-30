#!/usr/bin/env python3
"""
Lancia tutte le prove di ablation di EC-MBR sui 3 pool (local_small, local_31b, hybrid_120b)
e valuta i risultati sulle 13 lingue usando lo stesso filtro di evaluate_nodiv.py.
"""

import csv
import json
import os
import sys
import time
from itertools import compress
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_ROOT = BASE_DIR / "sharedtask-data-master-par-parseme" / "par-parseme"
TOOLS_DIR = DATA_ROOT / "tools"
OUT_ROOT = Path(__file__).resolve().parent / "results"

sys.path.insert(0, str(TOOLS_DIR))
import evaluate_nodiv as official_eval
from bert_score import BERTScorer

from ec_mbr import ALL_LANGS, FastMBertScorer, run_ec_mbr


def eval_lang_exact(bert_scorer: BERTScorer, lang: str, pred_path: Path) -> dict:
    """Valuta una lingua replicando esattamente evaluate_nodiv.py ma senza ricaricare mBERT."""
    gold_path = DATA_ROOT / lang / "train.json"
    gold_data = official_eval.load_json(str(gold_path))
    pred_data = official_eval.load_json(str(pred_path))
    merged = official_eval.merge_gold_and_predictions(gold_data, pred_data)
    preds, refs_c, refs_m, _, mask = official_eval.extract_references_and_predictions(
        merged, is_JA=(lang == "JA")
    )

    f_preds = list(compress(preds, mask))
    f_refs_c = list(compress(refs_c, mask))
    f_refs_m = list(compress(refs_m, mask))

    if not f_preds:
        return {"bertscore": 0.0, "passed": 0, "zeros": len(mask), "total": len(mask)}

    _, _, F1_c = bert_scorer.score(f_preds, f_refs_c)
    _, _, F1_m = bert_scorer.score(f_preds, f_refs_m)
    best_scores = [max(float(F1_c[i]), float(F1_m[i])) for i in range(len(f_preds))]
    avg_score = 100.0 * sum(best_scores) / float(len(mask))
    zeros = len(mask) - sum(mask)
    return {
        "bertscore": round(avg_score, 2),
        "passed": len(f_preds),
        "zeros": zeros,
        "total": len(mask),
    }


def eval_run_all_langs(bert_scorer: BERTScorer, run_dir: Path) -> dict:
    langs_scores = {}
    for lang in ALL_LANGS:
        pred_path = run_dir / lang / "predictions.json"
        langs_scores[lang] = eval_lang_exact(bert_scorer, lang, pred_path)

    macro = sum(v["bertscore"] for v in langs_scores.values()) / len(ALL_LANGS)
    macro_no_he = sum(v["bertscore"] for k, v in langs_scores.items() if k != "HE") / (len(ALL_LANGS) - 1)
    total_zeros = sum(v["zeros"] for v in langs_scores.values())
    total_sents = sum(v["total"] for v in langs_scores.values())

    result = {
        "run": run_dir.name,
        "macro_bertscore": round(macro, 2),
        "macro_no_he": round(macro_no_he, 2),
        "total_zeros": total_zeros,
        "total_sentences": total_sents,
        "zeros_pct": round(100.0 * total_zeros / max(1, total_sents), 2),
        "languages": langs_scores,
    }
    (run_dir / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("Carico mBERT (per MBR e valutazione)...", flush=True)
    mbr_scorer = FastMBertScorer()
    eval_scorer = BERTScorer(model_type="bert-base-multilingual-cased", device="cpu")

    experiments = [
        ("local_small", "waterfall"),
        ("local_small", "implicit_waterfall"),
        ("local_small", "explicit_mbr"),
        ("local_small", "implicit_only"),
        ("local_small", "full"),
        ("local_31b", "waterfall"),
        ("local_31b", "implicit_waterfall"),
        ("local_31b", "explicit_mbr"),
        ("local_31b", "implicit_only"),
        ("local_31b", "full"),
        ("hybrid_120b", "waterfall"),
        ("hybrid_120b", "implicit_waterfall"),
        ("hybrid_120b", "explicit_mbr"),
        ("hybrid_120b", "implicit_only"),
        ("hybrid_120b", "full"),
    ]

    summary_rows = []
    per_lang_rows = []

    for pool_name, mode in experiments:
        run_name = f"{pool_name}__{mode}"
        run_dir = OUT_ROOT / run_name
        run_ec_mbr(
            pool_name=pool_name,
            mode=mode,
            output_dir=run_dir,
            base_dir=BASE_DIR,
            scorer=mbr_scorer,
        )
        res = eval_run_all_langs(eval_scorer, run_dir)
        print(
            f"  {run_name:32s} | Macro={res['macro_bertscore']:6.2f} | "
            f"NoHE={res['macro_no_he']:6.2f} | Zeros={res['total_zeros']:3d}/{res['total_sentences']} ({res['zeros_pct']:5.2f}%)",
            flush=True,
        )
        summary_rows.append(
            {
                "pool": pool_name,
                "mode": mode,
                "macro_bertscore": res["macro_bertscore"],
                "macro_no_he": res["macro_no_he"],
                "total_zeros": res["total_zeros"],
                "zeros_pct": res["zeros_pct"],
            }
        )
        row_lang = {"system": run_name, "macro": res["macro_bertscore"], "zeros": res["total_zeros"]}
        for lang in ALL_LANGS:
            row_lang[lang] = res["languages"][lang]["bertscore"]
        per_lang_rows.append(row_lang)

    with (OUT_ROOT / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pool", "mode", "macro_bertscore", "macro_no_he", "total_zeros", "zeros_pct"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with (OUT_ROOT / "per_language_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["system", "macro", "zeros"] + ALL_LANGS)
        writer.writeheader()
        writer.writerows(per_lang_rows)

    print(f"\nFinito tutto in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
