"""Official single-language evaluation and optional post-hoc idiom analysis."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator

from .dataset import gold_rows, read_json, segments, write_json


def validate_predictions(rows, ids, tools):
    """Require one nonblank answer per selected blind ID, with no intermediate fields."""
    Draft202012Validator(read_json(tools / "test.system.schema.json")).validate(rows)
    observed = [row["source_sent_id"] for row in rows]
    if not ids or sorted(observed) != sorted(ids):
        raise ValueError("Prediction IDs differ from evaluation IDs")
    if any(row.keys() != {"source_sent_id", "prediction"} or not row["prediction"].strip()
           for row in rows):
        raise ValueError("Invalid prediction format or blank prediction")


def evaluate(data, language, split, ids, path, baseline=False, items=False):
    """Gold enters only after predictions exist. Filter the archived baseline to the same IDs."""
    tools = data / "tools"
    rows = read_json(path)
    if baseline:
        rows = [row for row in rows if row["source_sent_id"] in ids]
    validate_predictions(rows, ids, tools)
    annotated = gold_rows(data, language, split)
    records = [annotated[key] for key in ids]
    Draft202012Validator(read_json(tools / "test.schema.json")).validate(records)
    with TemporaryDirectory() as temp:
        gold = Path(temp) / "gold.json"
        predictions = Path(temp) / "predictions.json"
        write_json(gold, records)
        write_json(predictions, rows)
        scores = score(tools, language, gold, predictions, len(ids), items=items)
        if "items" in scores:
            write_json(path.with_suffix(".scores.json"), scores.pop("items"))
        return scores


def score(tools, language, gold, predictions, count, items=False):
    portable = find_spec("diversutils") is None
    command = [sys.executable, "-X", "utf8"]
    if portable:
        command.extend(["-m", "prototypes.japanese.src.portable", str(tools)])
    else:
        command.append(str(tools / "evaluate.py"))
    if items and portable:
        command.append("--items")
    if language == "JA":
        command.append("--is_JA")
    command.extend([str(gold), str(predictions)])
    result = subprocess.run(command, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Official evaluator failed ({result.returncode}):\n"
                           f"{result.stdout}{result.stderr}")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    fields = dict(line.split(":", 1) for line in result.stdout.splitlines() if ":" in line)
    passed = int(fields["Number of evaluated elements"])
    failed = int(fields["Number of elements with a 0 score (MWE not deleted)"])
    if passed + failed != count:
        raise ValueError("Evaluator counts disagree with evaluation size")
    diversity = fields["Entropy, variety, balance for the current system"]
    entropy, variety, balance = map(str.strip, diversity.split(","))
    import json
    return {
        **({"items": json.loads(fields["Item scores"])} if "Item scores" in fields else {}),
        "sentences": count,
        "gated_bertscore": fields["Average f-bertscore for the current system"].strip(),
        "removed": passed, "not_removed": failed,
        "removal_pct": round(100 * passed / count, 2),
        "entropy": entropy, "variety": variety, "balance": balance,
        "diversity_backend": "python" if portable else "diversutils",
    }


def exact_surface(predicted, segments):
    """Match concatenated spans in order, ignoring whitespace but not inflection."""
    return bool(predicted) and "".join(predicted.split()) == "".join("".join(segments).split())


def diagnose(data, language, split, path: Path):
    predictions = read_json(path)
    metadata = read_json(path.with_suffix(".meta.json"))
    ids = split["validation"]
    traces = metadata.get("intermediates", {})
    if (metadata.get("architecture") not in ("structured", "chained") or set(ids) != set(traces)
            or len(predictions) != len(ids) or {r["source_sent_id"] for r in predictions} != set(ids)):
        raise ValueError("Expected complete structured or chained predictions and metadata")
    for row in predictions:
        if traces[row["source_sent_id"]]["paraphrase"] != row["prediction"]:
            raise ValueError("Prediction and trace disagree")

    annotated = gold_rows(data, language, split)
    rows = []
    for key in ids:
        trace = traces[key]
        idiom = trace.get("idiom")
        parts = segments(annotated[key])
        rows.append(dict(source_sent_id=key, predicted_idiom=idiom, gold_segments=parts,
                         substring_match=trace["substring_match"], fallback=trace["fallback"],
                         exact_surface=exact_surface(idiom, parts)))
    hits = sum(row["exact_surface"] for row in rows)
    output = path.with_suffix(".idioms.json")
    write_json(output, rows)
    print(f"Gold surface matches: {hits}/{len(rows)} ({100 * hits / len(rows):.2f}%)")
    print(f"Offline details saved to {output}")
