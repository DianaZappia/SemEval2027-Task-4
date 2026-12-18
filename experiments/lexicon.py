import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    RESULTS_DIR,
    SPLIT_LANGUAGES,
    TRAIN_LANGUAGES,
    blind_path,
    gold_path,
    load_blind,
    read_json,
    write_json,
)
from identify import EXPRESSION_FILE
from rewrite import PREFIX_LENGTH, load_expressions, simplify
from score_identification import gold_units

WORD = re.compile(r"[^\W_]+")
EDGES = re.compile(r"^[\W_]+|[\W_]+$")
MIN_CONTENT_WORDS = 2
MIN_CONTENT_LENGTH = 3
MIN_JAPANESE_LENGTH = 3
SLACK = 3


def make_entry(units, language):
    if language == "JA":
        text = "".join(sorted(units.elements()))
        return text if len(text) >= MIN_JAPANESE_LENGTH else None
    prefixes = frozenset(
        simplify(word)[:PREFIX_LENGTH] for word in units.elements() if simplify(word)
    )
    content = sum(len(prefix) >= MIN_CONTENT_LENGTH for prefix in prefixes)
    return prefixes if content >= MIN_CONTENT_WORDS else None


def build_lexicon(data_dir, language):
    _, sentences = load_blind(blind_path(data_dir, "train", language))
    sentences = dict(sentences)
    lexicon = defaultdict(list)
    for row in read_json(gold_path(data_dir, "train", language)):
        identifier = row["source_sent_id"]
        units = gold_units(row["text"], sentences[identifier], language)
        entry = make_entry(units, language)
        if entry:
            lexicon[entry].append((identifier, " ".join(sentences[identifier].split())))
    return lexicon


def find(entry, sentence, language):
    if language == "JA":
        text = "".join(sentence.split())
        for stem in (entry, entry[:-1]):
            if len(stem) >= MIN_JAPANESE_LENGTH and stem in text:
                return stem
        return None
    words = [
        (match.group(), index)
        for index, token in enumerate(sentence.split())
        for match in WORD.finditer(token)
    ]
    tokens = sentence.split()
    prefixes = [simplify(word)[:PREFIX_LENGTH] for word, _ in words]
    width = len(entry) + SLACK
    for start, prefix in enumerate(prefixes):
        window = prefixes[start : start + width]
        if prefix in entry and entry <= set(window):
            picked = sorted(
                {
                    words[start + offset][1]
                    for offset, other in enumerate(window)
                    if other in entry
                }
            )
            return " ".join(EDGES.sub("", tokens[index]) for index in picked)
    return None


def lookup(lexicon, identifier, sentence, language):
    normalized = " ".join(sentence.split())
    matches = []
    for entry, sources in lexicon.items():
        usable = [
            source
            for source in sources
            if source[0] != identifier and source[1] != normalized
        ]
        if not usable:
            continue
        found = find(entry, sentence, language)
        if found:
            matches.append((len(entry), len(usable), found))
    if not matches:
        return None
    return max(matches, key=lambda match: (match[0], match[1]))[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--expressions", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    parser.add_argument("--langs", nargs="+", choices=LANGUAGES, metavar="LANG")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--target-data-dir", type=Path)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_dir = args.results_dir / args.run
    if run_dir.exists():
        parser.error(f"{run_dir} already exists")
    target_dir = args.target_data_dir or args.data_dir
    for language in args.langs or SPLIT_LANGUAGES[args.split]:
        id_field, sentences = load_blind(blind_path(target_dir, args.split, language))
        model = load_expressions(args.expressions, language)
        lexicon = (
            build_lexicon(args.data_dir, language)
            if language in TRAIN_LANGUAGES
            else {}
        )
        rows = []
        counts = Counter()
        for identifier, sentence in sentences:
            known = lookup(lexicon, identifier, sentence, language)
            guessed = model.get(identifier, [])
            first = known or (guessed[0] if guessed else None)
            counts["lexicon" if known else "model" if first else "none"] += 1
            if known and guessed and known != guessed[0]:
                counts["changed"] += 1
            rows.append({id_field: identifier, "expressions": [first] if first else []})
        write_json(run_dir / language / EXPRESSION_FILE, rows)
        print(f"{language}: {dict(counts)}", flush=True)
    write_json(
        run_dir / "config.json",
        {
            "task": "lexicon",
            "split": args.split,
            "lexicon": "train",
            "expressions": [path.resolve().name for path in args.expressions],
            "min_content_words": MIN_CONTENT_WORDS,
            "min_content_length": MIN_CONTENT_LENGTH,
            "min_japanese_length": MIN_JAPANESE_LENGTH,
            "slack": SLACK,
        },
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Error: {error}")
