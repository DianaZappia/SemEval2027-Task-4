"""Run upstream quality scoring when the Unix diversutils extension is unavailable."""

import difflib
import math
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

from .dataset import read_json


def diversity(predictions, originals):
    """Match evaluate.py's whitespace diff and WG4's natural-log Shannon measures."""
    counts = Counter()
    for source, prediction in zip(originals, predictions):
        tokens = prediction.split()
        for tag, _, _, start, end in difflib.SequenceMatcher(None, source.split(), tokens).get_opcodes():
            if tag != "equal":
                counts.update(tokens[start:end])
    probabilities = (n / counts.total() for n in counts.values())
    entropy = -sum(p * math.log(p) for p in probabilities)
    variety = len(counts)
    balance = entropy / math.log(variety) if variety > 1 else math.nan
    return entropy, variety, balance


def main():
    tools = Path(sys.argv[1])
    gold, predictions = map(Path, sys.argv[-2:])
    sys.path.insert(0, str(tools.resolve()))
    # evaluate.py imports this unconditionally. Only its diversity function needs it.
    sys.modules["diversutils"] = ModuleType("diversutils")
    import evaluate

    merged = evaluate.merge_gold_and_predictions(read_json(gold), read_json(predictions))
    preds, creative, minimal, originals, mask = evaluate.extract_references_and_predictions(merged, "--is_JA" in sys.argv)
    # Observe the two upstream F1 vectors for offline, paired error analysis.
    scores = []
    original_score = evaluate.score

    def observe(*args, **kwargs):
        result = original_score(*args, **kwargs)
        scores.append(result[2].tolist())
        return result

    if "--items" in sys.argv:
        evaluate.score = observe
    if any(mask):
        evaluate.evaluate_performance(preds, creative, minimal, mask)
    else:
        print("Average f-bertscore for the current system: 0.00")
        print("Number of evaluated elements: 0")
        print(f"Number of elements with a 0 score (MWE not deleted): {len(mask)}")
    if "--items" in sys.argv:
        import json
        passed = iter(map(max, zip(*scores)))
        items = {key: next(passed) if ok else 0 for key, ok in zip(merged, mask, strict=True)}
        print("Item scores:", json.dumps(items))
    entropy, variety, balance = diversity(preds, originals)
    print(f"Entropy, variety, balance for the current system: {entropy:.3f}, {variety}, {balance:.3f}")


if __name__ == "__main__":
    main()
