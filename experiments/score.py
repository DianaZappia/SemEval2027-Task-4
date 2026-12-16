import argparse
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    PREDICTION_FILE,
    SPLIT_LANGUAGES,
    gold_path,
    read_json,
    write_json,
)

COMPAT_DIR = Path(__file__).resolve().parent / "compat"
SPAN = re.compile(r"\[\[(.*?)\]\]")
WORD = re.compile(r"[^\W_]+")
BERTSCORE = re.compile(r"Average f-bertscore for the current system: ([\d.]+)")
GATED = re.compile(r"Number of elements with a 0 score \(MWE not deleted\): (\d+)")
DIVERSITY = re.compile(
    r"Entropy, variety, balance for the current system:\s+([\d.]+), (\d+), ([\d.]+)"
)


def normalize(text):
    return unicodedata.normalize("NFC", text).casefold()


def keeps_all_idiom_words(annotated, prediction, language):
    segments = [normalize(segment) for segment in SPAN.findall(annotated)]
    prediction = normalize(prediction)
    if language == "JA":
        return all("".join(segment.split()) in prediction for segment in segments)
    words = {word for segment in segments for word in WORD.findall(segment)}
    return words <= set(WORD.findall(prediction))


def run_evaluator(tools_dir, gold, predictions, language):
    with tempfile.TemporaryDirectory() as directory:
        gold_file = Path(directory) / "gold.json"
        prediction_file = Path(directory) / PREDICTION_FILE
        write_json(gold_file, gold)
        write_json(prediction_file, predictions)
        command = [sys.executable, str(tools_dir / "evaluate.py")]
        if language == "JA":
            command.append("--is_JA")
        command += [str(gold_file), str(prediction_file)]
        environment = {
            **os.environ,
            "PYTHONPATH": str(COMPAT_DIR),
            "PYTHONIOENCODING": "utf-8",
        }
        result = subprocess.run(
            command, capture_output=True, encoding="utf-8", env=environment
        )
    if result.returncode:
        if "IndexError" in result.stderr and "refs[0]" in result.stderr:
            return None
        raise RuntimeError(f"{language}: official evaluator failed\n{result.stderr[-2000:]}")
    return result.stdout


def score_language(tools_dir, gold, rows, language):
    by_id = {
        row.get("source_sent_id", row.get("sent_id")): row["prediction"] for row in rows
    }
    selected = [row for row in gold if row["source_sent_id"] in by_id]
    if len(by_id) != len(rows) or len(selected) != len(rows):
        raise ValueError(f"{language}: duplicate or unknown sentence identifiers")
    predictions = [
        {
            "source_sent_id": row["source_sent_id"],
            "prediction": by_id[row["source_sent_id"]],
        }
        for row in selected
    ]
    output = run_evaluator(tools_dir, selected, predictions, language)
    if output is None:
        bertscore, gated = 0.0, len(selected)
        entropy = variety = balance = None
    else:
        bertscore = float(BERTSCORE.search(output).group(1))
        gated = int(GATED.search(output).group(1))
        entropy, variety, balance = map(float, DIVERSITY.search(output).groups())
    return {
        "sentences": len(selected),
        "total_sentences": len(gold),
        "bertscore": bertscore,
        "idiom_kept_official": gated,
        "idiom_kept_all_words": sum(
            keeps_all_idiom_words(row["text"], by_id[row["source_sent_id"]], language)
            for row in selected
        ),
        "entropy": entropy,
        "variety": variety,
        "balance": balance,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", choices=SPLIT_LANGUAGES)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config_path = args.run_dir / "config.json"
    split = args.split or (
        read_json(config_path)["split"] if config_path.exists() else "train"
    )
    scores = {}
    for language in LANGUAGES:
        path = args.run_dir / language / PREDICTION_FILE
        if not path.exists():
            continue
        score = score_language(
            args.data_dir / "tools",
            read_json(gold_path(args.data_dir, split, language)),
            read_json(path),
            language,
        )
        scores[language] = score
        print(
            f"{language} BERTScore {score['bertscore']:.2f} "
            f"idiom kept {score['idiom_kept_official']}/{score['sentences']} official, "
            f"{score['idiom_kept_all_words']}/{score['sentences']} all words",
            flush=True,
        )
    if not scores:
        raise ValueError(f"{args.run_dir}: no predictions found")
    total = sum(score["bertscore"] for score in scores.values())
    expected = SPLIT_LANGUAGES[split]
    summary = {
        "split": split,
        "complete": set(expected) <= set(scores)
        and all(s["sentences"] == s["total_sentences"] for s in scores.values()),
        "languages_scored": len(scores),
        "languages_expected": len(expected),
        "macro_bertscore_scored_languages": round(total / len(scores), 2),
        "macro_bertscore_all_languages": round(total / len(expected), 2),
        "languages": scores,
    }
    write_json(args.output or args.run_dir / "scores.json", summary)
    print(
        f"Macro BERTScore: {summary['macro_bertscore_all_languages']:.2f} "
        f"over {len(expected)} languages, "
        f"{summary['macro_bertscore_scored_languages']:.2f} over {len(scores)} scored"
    )
    if not summary["complete"]:
        print("Partial run: not comparable with the official baseline")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
