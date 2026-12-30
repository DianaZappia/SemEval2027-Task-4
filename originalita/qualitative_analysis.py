#!/usr/bin/env python3
"""
Estrae esempi concreti di frasi migliorate (zeri recuperati) e peggiorate
tra la catena waterfall classica e EC-MBR, utili da citare nel report.
"""

import csv
import json
import os
import sys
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
from ec_mbr import ALL_LANGS


def load_preds(run_dir: Path, lang: str) -> dict[str, str]:
    rows = json.loads((run_dir / lang / "predictions.json").read_text(encoding="utf-8"))
    return {r.get("source_sent_id", r.get("sent_id")): r["prediction"] for r in rows}


def load_details(run_dir: Path, lang: str) -> dict[str, dict]:
    out = {}
    with (run_dir / lang / "details.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["sent_id"]] = row
    return out


def analyze_pair(pool: str, base_mode: str = "waterfall", new_mode: str = "full") -> dict:
    base_dir = OUT_ROOT / f"{pool}__{base_mode}"
    new_dir = OUT_ROOT / f"{pool}__{new_mode}"

    rescued_zeros = []
    introduced_zeros = []
    flute_examples = []
    changed_count = 0

    for lang in ALL_LANGS:
        gold = json.loads((DATA_ROOT / lang / "train.json").read_text(encoding="utf-8"))
        p_base = load_preds(base_dir, lang)
        p_new = load_preds(new_dir, lang)
        d_base = load_details(base_dir, lang)
        d_new = load_details(new_dir, lang)

        for g in gold:
            sid = g["source_sent_id"]
            pb = p_base[sid]
            pn = p_new[sid]
            if pb != pn:
                changed_count += 1

            ok_b = official_eval.has_mwe_been_deleted({**g, "prediction": pb}, is_JA=(lang == "JA"))
            ok_n = official_eval.has_mwe_been_deleted({**g, "prediction": pn}, is_JA=(lang == "JA"))

            entry = {
                "lang": lang,
                "sent_id": sid,
                "annotated": g["text"],
                "raw_text": g["raw_text"],
                "base_model": d_base[sid]["chosen_model"],
                "base_pred": pb,
                "new_model": d_new[sid]["chosen_model"],
                "new_tier": d_new[sid]["tier"],
                "implicit_mwe": d_new[sid]["implicit_mwe"],
                "new_pred": pn,
            }

            if "flûte" in g["raw_text"].lower() or "flute" in g["raw_text"].lower():
                flute_examples.append(entry)
            if (not ok_b) and ok_n:
                rescued_zeros.append(entry)
            elif ok_b and (not ok_n):
                introduced_zeros.append(entry)

    return {
        "pool": pool,
        "comparison": f"{new_mode} vs {base_mode}",
        "total_changed": changed_count,
        "rescued_zeros_count": len(rescued_zeros),
        "introduced_zeros_count": len(introduced_zeros),
        "net_zeros_saved": len(rescued_zeros) - len(introduced_zeros),
        "flute_examples": flute_examples,
        "sample_rescued_zeros": rescued_zeros[:15],
        "sample_introduced_zeros": introduced_zeros[:10],
    }


def main() -> None:
    report = {}
    for pool in ["local_small", "local_31b", "hybrid_120b"]:
        report[pool] = analyze_pair(pool, "waterfall", "full")
        r = report[pool]
        print(
            f"[{pool:11s}] cambiate={r['total_changed']:4d} | "
            f"zeri recuperati=+{r['rescued_zeros_count']:3d} | "
            f"zeri introdotti=-{r['introduced_zeros_count']:2d} | "
            f"netto={r['net_zeros_saved']:+4d}"
        )

    out_path = OUT_ROOT / "qualitative_analysis.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Salvato in {out_path}")


if __name__ == "__main__":
    main()
