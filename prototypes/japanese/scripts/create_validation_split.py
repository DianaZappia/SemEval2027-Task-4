"""Write a reproducible manifest and optionally materialize separate split files."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from ..src.dataset import DEFAULT_DATA, RESULTS, annotated_records, write_json
from ..src.preprocessing import grouped_holdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=RESULTS / "split.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--export-dir", type=Path, help="Local directory for JSON subsets")
    args = parser.parse_args()
    gold = args.data_dir / "JA" / "train.json"
    records = annotated_records(gold)
    manifest = grouped_holdout([sample for sample, _ in records], args.seed, args.fraction)
    manifest["train_file_sha256"] = hashlib.sha256(gold.read_bytes()).hexdigest()
    write_json(args.output, manifest)
    if args.export_dir:
        for partition in ("train", "validation"):
            ids = set(manifest[partition])
            selected = [(s, row) for s, row in records if s.input.source_sent_id in ids]
            write_json(args.export_dir / f"{partition}.gold.json", [row for _, row in selected])
            write_json(args.export_dir / f"{partition}.blind.json",
                       [asdict(s.input) for s, _ in selected])
    print(manifest["category_counts"])


if __name__ == "__main__":
    main()
