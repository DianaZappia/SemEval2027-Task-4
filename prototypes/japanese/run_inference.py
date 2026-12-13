"""Generate or display validation predictions from the official blind file."""

import argparse
import random
from pathlib import Path

from pykakasi import kakasi

from .src.dataset import DEFAULT_DATA, RESULTS, load_annotated, load_blind, read_json
from .src.evaluation import write_predictions
from .src.model import build_prompt, paraphrase


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--shots", type=int, default=0, help="Number of fixed training examples")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--limit", type=int, help="Generate only the first N predictions")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", type=Path, help="Display saved predictions without inference")
    args = parser.parse_args()

    by_id = {sample.source_sent_id: sample
             for sample in load_blind(args.data_dir / "JA/train.blind.json")}
    converter = kakasi()

    def show_pair(sentence: str, prediction: str) -> None:
        for label, text in (("Originale", sentence), ("Parafrasi", prediction)):
            romaji = " ".join(part["hepburn"] for part in converter.convert(text))
            print(f"{label} (日本語)  {text}\n{label} (Rōmaji)  {romaji}", flush=True)
        print()

    if args.show is not None:
        for row in read_json(args.show):
            identifier = row["source_sent_id"]
            if identifier not in by_id:
                parser.error(f"Prediction ID missing from the blind file: {identifier}")
            show_pair(by_id[identifier].raw_text, row["prediction"])
        return

    split = read_json(RESULTS / "split.json")
    ids = split["validation"]
    if args.shots < 0:
        parser.error("--shots must be nonnegative")
    if args.limit is not None and not 1 <= args.limit <= len(ids):
        parser.error(f"--limit must be between 1 and {len(ids)}")
    try:
        samples = [by_id[identifier] for identifier in ids[:args.limit]]
    except KeyError as error:
        parser.error(f"Validation ID missing from the blind file: {error}")
    filename = "preview.system.json" if args.limit is not None else "test.system.json"
    if args.shots:
        filename = f"{args.shots}shot-{filename}"
    output = args.output or Path(".cache/japanese/JA") / filename
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new --output path.")

    examples = ()
    if args.shots:
        train_ids = set(split["train"])
        if train_ids.intersection(ids):
            parser.error("Training and validation IDs overlap")
        candidates = sorted(
            (row.input.source_sent_id, row.input.raw_text, text)
            for row in load_annotated(args.data_dir / "JA/train.json")
            if row.input.source_sent_id in train_ids
            for kind, text in row.references if kind == "Minimal"
        )
        if args.shots > len(candidates):
            parser.error(f"Only {len(candidates)} training examples have a Minimal paraphrase")
        selected = random.Random(42).sample(candidates, args.shots)
        examples = tuple((source, target) for _, source, target in selected)
        print("Training examples:", ", ".join(identifier for identifier, _, _ in selected))
        print(f"Prompt for the first validation sample:\n{build_prompt(samples[0].raw_text, examples)}\n",
              flush=True)

    def generate(sentence: str) -> str:
        prediction = paraphrase(sentence, args.model, examples)
        show_pair(sentence, prediction)
        return prediction

    try:
        write_predictions(generate, samples, output, args.data_dir / "tools/test.system.schema.json")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {len(samples)} schema-validated predictions to {output}")


if __name__ == "__main__":
    main()
