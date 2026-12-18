import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    PREDICTION_FILE,
    SPLIT_LANGUAGES,
    blind_path,
    gold_path,
    load_blind,
    read_json,
    write_json,
)
from generate import normalize
from score import SPAN

SHEET_FILE = "sheet.csv"
KEY_FILE = "key.json"
SCORES = ("I", "S", "G")


def load_predictions(run_dir, language):
    path = Path(run_dir) / language / PREDICTION_FILE
    return {
        row.get("source_sent_id", row.get("sent_id")): row["prediction"]
        for row in read_json(path)
    }


def load_idioms(data_dir, split, language):
    path = gold_path(data_dir, split, language)
    if not path.exists():
        return {}
    return {
        row["source_sent_id"]: " … ".join(SPAN.findall(row["text"]))
        for row in read_json(path)
    }


def make(args):
    if (args.output / SHEET_FILE).exists():
        sys.exit(f"Error: {args.output / SHEET_FILE} already exists")
    generator = random.Random(args.seed)
    letters = [chr(ord("A") + index) for index in range(len(args.runs))]
    items = []
    for language in args.langs or SPLIT_LANGUAGES[args.split]:
        _, sentences = load_blind(blind_path(args.data_dir, args.split, language))
        runs = [load_predictions(run_dir, language) for run_dir in args.runs]
        idioms = load_idioms(args.data_dir, args.split, language)
        eligible = [
            (identifier, sentence)
            for identifier, sentence in sentences
            if all(identifier in run for run in runs)
            and (
                not args.only_different
                or len({normalize(run[identifier]) for run in runs}) > 1
            )
        ]
        chosen = generator.sample(eligible, min(args.per_language, len(eligible)))
        for identifier, sentence in chosen:
            order = list(range(len(args.runs)))
            generator.shuffle(order)
            items.append((language, identifier, sentence, idioms.get(identifier, ""), order, runs))
    header = ["item", "language", "sentence", "idiom"]
    for letter in letters:
        header += [f"paraphrase_{letter}", f"removed_{letter}"]
        header += [f"{score}_{letter}" for score in SCORES]
    header.append("notes")
    key = {"runs": [str(run_dir) for run_dir in args.runs], "items": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / SHEET_FILE).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for number, (language, identifier, sentence, idiom, order, runs) in enumerate(
            items, 1
        ):
            row = [number, language, sentence, idiom]
            for position in order:
                row += [runs[position][identifier]] + [""] * (1 + len(SCORES))
            writer.writerow(row + [""])
            key["items"][str(number)] = {"id": identifier, "order": order}
    write_json(args.output / KEY_FILE, key)
    print(f"{len(items)} sentences written to {args.output / SHEET_FILE}")


def parse_score(value, item, column):
    value = value.strip()
    if value not in {"0", "1", "2", "3"}:
        raise ValueError(f"item {item}, {column}: expected 0 to 3, found {value!r}")
    return int(value)


def parse_removed(value, item, column):
    value = value.strip().lower()
    if value in {"y", "yes", "s", "si", "sì", "1"}:
        return True
    if value in {"n", "no", "0"}:
        return False
    raise ValueError(f"item {item}, {column}: expected yes or no, found {value!r}")


def score(args):
    key = read_json(args.sheet_dir / KEY_FILE)
    runs = key["runs"]
    totals = defaultdict(list)
    by_language = defaultdict(list)
    skipped = 0
    with (args.sheet_dir / SHEET_FILE).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            item = row["item"]
            order = key["items"][item]["order"]
            letters = [chr(ord("A") + index) for index in range(len(order))]
            if not all(row[f"removed_{letter}"].strip() for letter in letters):
                skipped += 1
                continue
            for letter, position in zip(letters, order):
                if not parse_removed(row[f"removed_{letter}"], item, f"removed_{letter}"):
                    value = 0.0
                else:
                    i, s, g = (
                        parse_score(row[f"{name}_{letter}"], item, f"{name}_{letter}")
                        for name in SCORES
                    )
                    value = (2 * i + s + g) / 12 * 100
                totals[position].append(value)
                by_language[(row["language"], position)].append(value)
    if not totals:
        sys.exit("Error: no completed rows")
    languages = sorted({language for language, _ in by_language})
    print("system".ljust(48) + "all".rjust(8) + "".join(code.rjust(7) for code in languages))
    for position, run in enumerate(runs):
        line = Path(run).name[:47].ljust(48)
        line += f"{sum(totals[position]) / len(totals[position]):8.1f}"
        for language in languages:
            values = by_language[(language, position)]
            line += f"{sum(values) / len(values):7.1f}" if values else "      -"
        print(line)
    count = len(totals[0])
    print(f"{count} sentences scored, {skipped} incomplete rows skipped")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    maker = commands.add_parser("make")
    maker.add_argument("--runs", type=Path, nargs="+", required=True)
    maker.add_argument("--output", type=Path, required=True)
    maker.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    maker.add_argument("--langs", nargs="+", choices=LANGUAGES, metavar="LANG")
    maker.add_argument("--per-language", type=int, default=10)
    maker.add_argument("--only-different", action="store_true")
    maker.add_argument("--seed", type=int, default=7)
    maker.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    scorer = commands.add_parser("score")
    scorer.add_argument("sheet_dir", type=Path)
    args = parser.parse_args()
    if args.command == "make":
        if args.per_language < 1:
            parser.error("--per-language must be positive")
        make(args)
    else:
        score(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Error: {error}")
