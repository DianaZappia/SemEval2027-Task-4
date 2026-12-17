"""Dataset paths, blind inputs and the training-only example export."""

import hashlib
import json
import re
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[4] / "parseme-data" / "par-parseme"
RESULTS = Path(__file__).resolve().parents[1] / "results"
CACHE = Path(".cache/japanese")
LANGUAGES = {
    "JA": "Japanese", "EL": "Greek", "FA": "Persian", "FR": "French", "HE": "Hebrew",
    "KA": "Georgian", "LV": "Latvian", "PL": "Polish", "PT": "Portuguese", "RO": "Romanian",
    "SL": "Slovenian", "SV": "Swedish", "UK": "Ukrainian",
}
SPAN = re.compile(r"\[\[([^\[\]]+)\]\]")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def manifest_path(language):
    return RESULTS / "splits" / f"{language}.json"


def fold_path(language, split):
    return RESULTS / "splits" / f"{language}-folds-{digest(split)[:16]}.json"


def fold_splits(split):
    """Expose just one fold and its complementary training pool at a time."""
    for held_out in split["folds"]:
        yield dict(train=sorted(set(split["validation"]) - set(held_out)),
                   validation=held_out, manifest=digest(split))


def examples_path(language, split):
    return CACHE / language / f"training-{digest(split)[:16]}.json"


def read_json(path: Path) -> object:
    """Read UTF-8 JSON with a path-aware error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def write_json(path: Path, data: object) -> None:
    """Write reusable UTF-8 JSON without escaping Japanese text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_blind(path: Path) -> dict[str, str]:
    """Only unannotated source sentences can cross the generation boundary."""
    blind = {}
    for row in read_json(path):
        if not isinstance(row, dict) or row.keys() != {"source_sent_id", "raw_text"}:
            raise ValueError(f"{path}: expected blind fields only")
        key, text = row["source_sent_id"], row["raw_text"]
        if not isinstance(key, str) or not isinstance(text, str):
            raise ValueError(f"{path}: expected string ID and text for {key}")
        if key in blind or not key.strip() or not text.strip():
            raise ValueError(f"Duplicate or empty input: {key}")
        blind[key] = text
    return blind


def source_hash(path: Path, expected=None) -> str:
    """Recognize the same Git blob with LF or CRLF without rewriting its manifest."""
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if expected and actual != expected:
        lf = data.replace(b"\r\n", b"\n")
        for variant in (lf, lf.replace(b"\n", b"\r\n")):
            if hashlib.sha256(variant).hexdigest() == expected:
                return expected
    return actual


def verified_source(data, language, split):
    path = data / language / "train.json"
    expected = split["train_file_sha256"]
    if source_hash(path, expected) != expected:
        raise ValueError("Annotated source checksum differs from the split manifest")
    return path


def training_targets(language, split):
    export = examples_path(language, split)
    if not export.exists():
        raise ValueError("Run --experiment split first to prepare training examples")
    targets = read_json(export)
    if not targets.keys() <= set(split["train"]):
        raise ValueError("Example IDs outside training split")
    return targets


def segments(row):
    parts = SPAN.findall(row["text"])
    if not parts or row["text"].count("[[") != len(parts) or row["text"].count("]]") != len(parts):
        raise ValueError(f"Invalid idiom spans: {row['source_sent_id']}")
    return parts


def gold_rows(data, language, split):
    """For split preparation, evaluation and diagnostics only."""
    path = verified_source(data, language, split)
    return {row["source_sent_id"]: row for row in read_json(path)}
