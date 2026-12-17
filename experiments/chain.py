import argparse
import sys
from collections import Counter
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    PREDICTION_FILE,
    SPLIT_LANGUAGES,
    blind_path,
    load_blind,
    read_json,
    write_json,
)
from generate import normalize
from rewrite import contains_expression, load_expressions


def load_predictions(source, language):
    directory, _, file_name = source.partition("::")
    path = Path(directory) / language / (file_name or PREDICTION_FILE)
    return {
        row.get("source_sent_id", row.get("sent_id")): row["prediction"]
        for row in read_json(path)
    }


def acceptable(sentence, prediction, expression, language):
    if not normalize(prediction) or normalize(prediction) == normalize(sentence):
        return False
    return not contains_expression(expression, prediction, language)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, metavar="DIR[::FILE]")
    parser.add_argument("--expressions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    chosen = {}
    totals = Counter()
    for language in SPLIT_LANGUAGES[args.split]:
        id_field, sentences = load_blind(
            blind_path(args.data_dir, args.split, language)
        )
        expressions = load_expressions(args.expressions, language)
        runs = [load_predictions(source, language) for source in args.runs]
        for source, predictions in zip(args.runs, runs):
            if set(predictions) != {identifier for identifier, _ in sentences}:
                raise ValueError(f"{source}: {language} is incomplete")
        rows = []
        for identifier, sentence in sentences:
            expression = expressions.get(identifier, "")
            position = next(
                (
                    index
                    for index, predictions in enumerate(runs)
                    if acceptable(
                        sentence, predictions[identifier], expression, language
                    )
                ),
                None,
            )
            totals["none" if position is None else position] += 1
            prediction = runs[position or 0][identifier]
            rows.append({id_field: identifier, "prediction": prediction or sentence})
        chosen[language] = rows
    for language, rows in chosen.items():
        write_json(args.output / language / PREDICTION_FILE, rows)
    write_json(
        args.output / "config.json",
        {
            "task": "chain",
            "split": args.split,
            "runs": args.runs,
            "expressions": [str(run_dir) for run_dir in args.expressions],
        },
    )
    for index, source in enumerate(args.runs):
        print(f"{totals[index]:5} {source}")
    print(f"{totals['none']:5} no acceptable paraphrase, first run kept")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
