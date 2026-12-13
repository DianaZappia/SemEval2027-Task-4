"""Official prediction format, submission validation and scorer invocation."""

import subprocess
import sys
from pathlib import Path
from typing import Protocol, Sequence

from jsonschema import Draft202012Validator

from .dataset import BlindSample, read_json, write_json


class Paraphraser(Protocol):
    """A provider-independent sentence-to-sentence model interface."""

    def __call__(self, sentence: str, language: str = "ja") -> str:
        """Return one paraphrase in the requested language."""
        ...


def validate_predictions(rows: object, samples: Sequence[BlindSample], schema: Path) -> None:
    """Apply the upstream schema and require exactly one nonblank answer per input."""
    Draft202012Validator(read_json(schema)).validate(rows)
    if not isinstance(rows, list) or not samples:
        raise ValueError("Expected a prediction array and at least one input")
    expected = {sample.source_sent_id for sample in samples}
    if len(expected) != len(samples):
        raise ValueError("Duplicate input IDs")
    observed: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"source_sent_id", "prediction"}:
            raise ValueError("Each prediction must contain source_sent_id and prediction")
        identifier = row["source_sent_id"]
        if identifier in observed or not row["prediction"].strip():
            raise ValueError(f"Duplicate ID or blank prediction: {identifier!r}")
        observed.add(identifier)
    if observed != expected:
        raise ValueError(f"Prediction coverage mismatch. Missing: {sorted(expected - observed)}. "
                         f"Unexpected: {sorted(observed - expected)}.")


def write_predictions(model: Paraphraser, samples: Sequence[BlindSample],
                      output: Path, schema: Path) -> None:
    """Pass only raw sentences to the model and serialize validated predictions."""
    rows = [{"source_sent_id": sample.source_sent_id, "prediction": model(sample.raw_text)}
            for sample in samples]
    validate_predictions(rows, samples, schema)
    write_json(output, rows)


def evaluate_official(gold: Path, predictions: Path, tools: Path) -> str:
    """Run the unchanged official single-language evaluator through the current Python."""
    records = read_json(gold)
    Draft202012Validator(read_json(tools / "test.schema.json")).validate(records)
    samples = []
    for index, row in enumerate(records):
        identifier = row.get("source_sent_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"{gold}[{index}]: evaluator requires a nonblank source_sent_id")
        samples.append(BlindSample(identifier, row["raw_text"]))
    validate_predictions(read_json(predictions), samples, tools / "test.system.schema.json")
    command = [sys.executable, "-X", "utf8", str(tools / "evaluate.py"), "--is_JA",
               str(gold.resolve()), str(predictions.resolve())]
    result = subprocess.run(command, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Official evaluator failed ({result.returncode}):\n"
                           f"{result.stdout}{result.stderr}")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.stdout
