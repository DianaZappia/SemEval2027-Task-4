import argparse
import hashlib
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    SPLIT_LANGUAGES,
    blind_path,
    gold_path,
    load_blind,
    read_json,
    write_json,
)
from identify import EXPRESSION_FILE, units
from score import SPAN

MARKED = re.compile(r"(\[\[.*?\]\])")
METRICS = ("exact", "found", "f1", "found_any")


def overlap(first, second):
    total = sum(first.values()) + sum(second.values())
    return 2 * sum((first & second).values()) / total if total else 0.0


def gold_units(annotated, sentence, language):
    characters = []
    marked = []
    for part in MARKED.split(annotated):
        inside = bool(SPAN.fullmatch(part))
        for character in part[2:-2] if inside else part:
            if not character.isspace():
                characters.append(character)
                marked.append(inside)
    positions = [i for i, character in enumerate(sentence) if not character.isspace()]
    matcher = SequenceMatcher(
        None, characters, [sentence[i] for i in positions], autojunk=False
    )
    touched = {
        positions[block.b + offset]
        for block in matcher.get_matching_blocks()
        for offset in range(block.size)
        if marked[block.a + offset]
    }
    if language == "JA":
        return units("".join(sentence[i] for i in sorted(touched)), language)
    words = [
        match.group()
        for match in re.finditer(r"[^\W_]+", sentence)
        if touched & set(range(*match.span()))
    ]
    return units(" ".join(words), language)


def consensus(ranked_lists, language):
    pool = {
        candidate: units(candidate, language)
        for ranked in ranked_lists
        for candidate in ranked
    }
    support = {
        candidate: sum(
            max(
                (
                    overlap(parts, pool[other]) / rank
                    for rank, other in enumerate(ranked, 1)
                ),
                default=0.0,
            )
            for ranked in ranked_lists
        )
        for candidate, parts in pool.items()
    }
    return sorted(pool, key=lambda candidate: -support[candidate])


def evaluate(candidates, gold, language):
    scores = [overlap(units(candidate, language), gold) for candidate in candidates]
    first = scores[0] if scores else 0.0
    return {
        "exact": float(first == 1.0),
        "found": float(first >= 0.5),
        "f1": first,
        "found_any": float(max(scores, default=0.0) >= 0.5),
    }


def average(rows):
    return {
        metric: round(100 * sum(row[metric] for row in rows) / len(rows), 2)
        for metric in METRICS
    }


def macro(groups):
    averages = [average(rows) for rows in groups if rows]
    return {
        metric: round(sum(row[metric] for row in averages) / len(averages), 2)
        for metric in METRICS
    }


def load_gold(data_dir, split, language):
    _, sentences = load_blind(blind_path(data_dir, split, language))
    sentences = dict(sentences)
    gold = {}
    for row in read_json(gold_path(data_dir, split, language)):
        identifier = row["source_sent_id"]
        expression = gold_units(row["text"], sentences[identifier], language)
        key = language + " ".join(sorted(expression.elements()))
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        part = "holdout" if digest[0] % 2 else "dev"
        gold[identifier] = (expression, row["MWE_type"], part)
    return gold


def load_run(run_dir, language):
    path = run_dir / language / EXPRESSION_FILE
    if not path.exists():
        return {}
    return {
        row.get("source_sent_id", row.get("sent_id")): row["expressions"]
        for row in read_json(path)
    }


def summarize(predictions, gold_by_language):
    by_language = {}
    by_type = defaultdict(list)
    by_part = defaultdict(lambda: defaultdict(list))
    for language, rows in predictions.items():
        gold = gold_by_language[language]
        if not set(rows) <= set(gold):
            raise ValueError(f"{language}: unknown sentence identifiers")
        for identifier, candidates in rows.items():
            expression, kind, part = gold[identifier]
            result = evaluate(candidates, expression, language)
            by_language.setdefault(language, []).append(result)
            by_type[kind].append(result)
            by_part[part][language].append(result)
    return {
        "complete": all(
            len(by_language.get(language, [])) == len(gold)
            for language, gold in gold_by_language.items()
        ),
        "macro": macro(by_language.values()),
        "dev": macro(by_part["dev"].values()) if by_part["dev"] else None,
        "holdout": macro(by_part["holdout"].values()) if by_part["holdout"] else None,
        "types": {
            kind: {"sentences": len(rows), **average(rows)}
            for kind, rows in sorted(by_type.items())
        },
        "languages": {
            language: {"sentences": len(rows), **average(rows)}
            for language, rows in by_language.items()
        },
    }


def describe(scores):
    return (
        f"exact {scores['exact']:6.2f}  found {scores['found']:6.2f}  "
        f"f1 {scores['f1']:6.2f}  found in list {scores['found_any']:6.2f}"
    )


def report(name, summary):
    print(f"== {name}")
    for language, scores in summary["languages"].items():
        print(f"{language:8}{describe(scores)}")
    for kind, scores in summary["types"].items():
        print(f"{kind:8}{describe(scores)}")
    for part in ("dev", "holdout", "macro"):
        if summary[part]:
            print(f"{part:8}{describe(summary[part])}")
    if not summary["complete"]:
        print("Partial run: not comparable with complete runs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--consensus", type=Path, metavar="OUTPUT_DIR")
    args = parser.parse_args()
    if args.consensus and len(args.run_dirs) < 2:
        parser.error("--consensus needs at least two runs")
    if args.consensus and args.consensus.exists():
        parser.error(f"{args.consensus} already exists")
    gold = {
        language: load_gold(args.data_dir, args.split, language)
        for language in SPLIT_LANGUAGES[args.split]
    }
    runs = []
    for run_dir in args.run_dirs:
        predictions = {language: load_run(run_dir, language) for language in gold}
        predictions = {language: rows for language, rows in predictions.items() if rows}
        if not predictions:
            raise ValueError(f"{run_dir}: no identified expressions found")
        runs.append(predictions)
        summary = summarize(predictions, gold)
        write_json(run_dir / "identification.json", summary)
        report(run_dir.name, summary)
    if not args.consensus:
        return
    combined = {}
    for language in LANGUAGES:
        if not all(language in run for run in runs):
            continue
        shared = [
            identifier
            for identifier in runs[0][language]
            if all(identifier in run[language] for run in runs)
        ]
        combined[language] = {
            identifier: consensus([run[language][identifier] for run in runs], language)
            for identifier in shared
        }
        write_json(
            args.consensus / language / EXPRESSION_FILE,
            [
                {"source_sent_id": identifier, "expressions": candidates}
                for identifier, candidates in combined[language].items()
            ],
        )
    if not combined:
        raise ValueError("the runs have no language in common")
    summary = summarize(combined, gold)
    write_json(
        args.consensus / "config.json",
        {"task": "consensus", "runs": [run_dir.name for run_dir in args.run_dirs]},
    )
    write_json(args.consensus / "identification.json", summary)
    report(args.consensus.name, summary)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
