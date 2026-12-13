"""Read the Japanese Par-PARSEME training and blind JSON arrays."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[4] / "parseme-data" / "par-parseme"
RESULTS = Path(__file__).resolve().parents[1] / "results"
SPAN = re.compile(r"\[\[([^\[\]]+)\]\]")


class DatasetError(ValueError):
    """A dataset could not be decoded or violates the expected contract."""


@dataclass(frozen=True)
class BlindSample:
    """Fields present in the official blind file."""

    source_sent_id: str
    raw_text: str


@dataclass(frozen=True)
class AnnotatedSample:
    """Training or evaluation record with an explicit blind projection."""

    input: BlindSample
    id: int
    current_id: str
    text: str
    category: str
    segments: tuple[str, ...]
    references: tuple[tuple[str, str], ...]
    comments: tuple[str, ...]


def read_json(path: Path) -> object:
    """Read UTF-8 JSON with a path-aware error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise DatasetError(f"{path}: {error}") from error


def write_json(path: Path, data: object) -> None:
    """Write reusable UTF-8 JSON without escaping Japanese text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _records(path: Path) -> list[dict]:
    records = read_json(path)
    if not isinstance(records, list) or not records:
        raise DatasetError(f"{path}: expected a nonempty JSON array")
    seen = set()
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise DatasetError(f"{path}[{index}]: expected an object")
        for key in ("source_sent_id", "raw_text"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise DatasetError(f"{path}[{index}]: invalid {key}")
        source_id = row["source_sent_id"]
        if source_id in seen:
            raise DatasetError(f"{path}[{index}]: duplicate source_sent_id {source_id!r}")
        seen.add(source_id)
    return records


def load_blind(path: Path) -> list[BlindSample]:
    """Load inference inputs and reject unexpected fields."""
    result = []
    for row in _records(path):
        if row.keys() != {"source_sent_id", "raw_text"}:
            raise DatasetError(f"{path}: expected only blind fields for {row['source_sent_id']!r}")
        result.append(BlindSample(row["source_sent_id"], row["raw_text"]))
    return result


def annotated_records(path: Path) -> list[tuple[AnnotatedSample, dict]]:
    """Validate training records and retain original JSON for evaluator exports."""
    result = []
    ids: set[int] = set()
    current_ids: set[str] = set()
    for row in _records(path):
        source_id = row["source_sent_id"]
        location = f"{path} ({source_id})"
        for key in ("text", "MWE_type", "current_id"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise DatasetError(f"{location}: invalid {key}")
        if type(row.get("id")) is not int or row["id"] in ids:
            raise DatasetError(f"{location}: invalid or duplicate id")
        if row["current_id"] in current_ids:
            raise DatasetError(f"{location}: duplicate current_id")
        ids.add(row["id"])
        current_ids.add(row["current_id"])
        marked = row["text"]
        segments = tuple(SPAN.findall(marked))
        unmarked = SPAN.sub("", marked)
        if (not segments or any(not part.strip() for part in segments)
                or "[[" in unmarked or "]]" in unmarked):
            raise DatasetError(f"{location}: invalid MWE markup")
        comments = row.get("Comments", row.get("comments", []))
        if not isinstance(comments, list) or any(not isinstance(c, str) for c in comments):
            raise DatasetError(f"{location}: invalid comments")
        labels = row.get("label")
        if not isinstance(labels, list) or not labels:
            raise DatasetError(f"{location}: missing labels")
        references: dict[str, str] = {}
        for label in labels:
            if not isinstance(label, str):
                raise DatasetError(f"{location}: invalid label type")
            kind, _, paraphrase = label.partition(":")
            if (kind not in {"Creative", "Minimal"} or kind in references
                    or not paraphrase.strip() or "[**TODO**]" in label):
                raise DatasetError(f"{location}: malformed or duplicate reference {label!r}")
            references[kind] = paraphrase.strip()
        sample = AnnotatedSample(BlindSample(source_id, row["raw_text"]), row["id"],
                                 row["current_id"], marked, row["MWE_type"],
                                 segments, tuple(references.items()), tuple(comments))
        result.append((sample, row))
    return result


def load_annotated(path: Path) -> list[AnnotatedSample]:
    """Load annotated samples for training, auditing or evaluation."""
    return [sample for sample, _ in annotated_records(path)]
