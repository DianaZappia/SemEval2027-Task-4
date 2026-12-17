"""Reproduce the grouped holdout and export only Minimal training targets."""

import random
import unicodedata
from collections import Counter

from jsonschema import Draft202012Validator

from .dataset import (examples_path, fold_path, fold_splits, load_blind, manifest_path,
                      read_json, segments, source_hash, write_json)


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def groups_for_split(samples):
    """Keep connected duplicates of either a surface idiom or a sentence together."""
    groups = []
    for row in sorted(samples, key=lambda x: x["source_sent_id"]):
        keys = (normalize("".join(segments(row))), normalize(row["raw_text"]))
        group = [(keys, row)]
        kept = []
        for previous in groups:
            if any(k[0] == keys[0] or k[1] == keys[1] for k, _ in previous):
                group.extend(previous)
            else:
                kept.append(previous)
        groups = [*kept, group]
    return [[row for _, row in group] for group in groups]


def grouped_holdout(samples: list[dict], seed: int = 42,
                    fraction: float = 0.2) -> dict:
    """Select a seed-reproducible grouped holdout close to category and size targets."""
    groups = groups_for_split(samples)
    if not 0 < fraction < 1 or len(groups) < 2:
        raise ValueError("A split requires 0 < fraction < 1 and at least two groups")
    counts = Counter(row["MWE_type"] for row in samples)
    group_counts = [Counter(row["MWE_type"] for row in group) for group in groups]
    rng = random.Random(seed)
    order = list(range(len(groups)))
    best_loss = float("inf")
    best_indices: set[int] = set()
    for _ in range(512):
        rng.shuffle(order)
        validation: Counter[str] = Counter()
        for position, index in enumerate(order[:-1], 1):
            validation.update(group_counts[index])
            size_error = (sum(validation.values()) / len(samples) - fraction) ** 2
            category_error = sum((validation[k] / n - fraction) ** 2
                                 for k, n in counts.items()) / len(counts)
            loss = size_error + category_error
            if loss < best_loss:
                best_loss = loss
                best_indices = set(order[:position])
    split = {"train": [], "validation": []}
    for index, group in enumerate(groups):
        split["validation" if index in best_indices else "train"].extend(group)
    return {
        "strategy": "normalized surface idiom and sentence grouped holdout",
        "seed": seed,
        "target_validation_fraction": fraction,
        "group_count": len(groups),
        "category_counts": {name: dict(Counter(row["MWE_type"] for row in rows))
                            for name, rows in split.items()},
        **{name: sorted(row["source_sent_id"] for row in rows) for name, rows in split.items()},
    }


def corpus(data, language):
    """Check compatibility before inference. Only preprocessing sees annotations."""
    path = data / language / "train.json"
    records = read_json(path)
    blind = load_blind(path.with_name("train.blind.json"))
    schema = Draft202012Validator(read_json(data / "tools/test.schema.json"))
    for error in schema.iter_errors(records):
        raise ValueError(f"{path} {error.json_path}: {error.message}")
    sources = {r.get("source_sent_id"): r["raw_text"] for r in records}
    if not blind or len(records) != len(blind) or sources != blind:
        raise ValueError(f"{path}: annotated and blind inputs disagree or contain duplicate IDs")
    for row in records:
        segments(row)
        if not any(label.startswith(("Minimal:", "Creative:")) and label.partition(":")[2].strip()
                   for label in row["label"]):
            raise ValueError(f"No usable reference: {row['source_sent_id']}")
    manifest = manifest_path(language)
    expected = read_json(manifest)["train_file_sha256"] if manifest.exists() else None
    return records, blind, source_hash(path, expected)


def validation_inputs(data, language):
    """Validate the saved partition and blind projection before selecting inputs."""
    split = read_json(manifest_path(language))
    records, blind, checksum = corpus(data, language)
    if checksum != split["train_file_sha256"]:
        raise ValueError("Annotated source checksum differs from the split manifest")
    ids = split["train"] + split["validation"]
    if not split["validation"] or len(ids) != len(blind) or set(ids) != blind.keys():
        raise ValueError("The split must cover the blind data exactly once")
    train = set(split["train"])
    for group in groups_for_split(records):
        if len({r["source_sent_id"] in train for r in group}) > 1:
            raise ValueError("A sentence or expression group crosses the split")
    return split, blind


def export_targets(language, split, records):
    targets = {}
    for row in records:
        key = row["source_sent_id"]
        if key in split["train"]:
            for label in row["label"]:
                kind, _, text = label.partition(":")
                if kind == "Minimal" and text.strip() and key not in targets:
                    targets[key] = text.strip()
    write_json(examples_path(language, split), targets)
    return len(targets)


def grouped_folds(records):
    """Shuffle ties reproducibly, then assign large groups to the smallest fold first."""
    groups = groups_for_split(records)
    if len(groups) < 5:
        raise ValueError("Five-fold evaluation requires at least five independent groups")
    random.Random(42).shuffle(groups)
    folds = [[] for _ in range(5)]
    for group in sorted(groups, key=len, reverse=True):
        min(folds, key=len).extend(row["source_sent_id"] for row in group)
    return [sorted(fold) for fold in folds]


def full_split(blind, checksum):
    return dict(scope="full", validation=sorted(blind), train_file_sha256=checksum)


def released_inputs(data, language, scope, demonstrations=False, save=True):
    """Build the complete evaluation ID list independently of the holdout."""
    records, blind, checksum = corpus(data, language)
    split = full_split(blind, checksum)
    if scope == "crossval":
        split.update(scope=scope, seed=42, folds=grouped_folds(records))
        path = fold_path(language, split)
        if path.exists() and read_json(path) != split:
            raise ValueError(f"Fold manifest mismatch: {path}")
        if save and not path.exists():
            write_json(path, split)
        if save and demonstrations:
            for fold in fold_splits(split):
                export_targets(language, fold, records)
    return split, blind


def prepare(data, language, seed=42, fraction=0.2):
    """Verify an existing manifest or create one for a new language. Never replace a split."""
    records, blind, checksum = corpus(data, language)
    split = grouped_holdout(records, seed, fraction)
    split["train_file_sha256"] = checksum
    manifest = manifest_path(language)
    if manifest.exists() and read_json(manifest) != split:
        raise ValueError(f"Different split already exists at {manifest}")
    if not manifest.exists():
        write_json(manifest, split)
    count = export_targets(language, split, records)
    print(f"{manifest}: {count} Minimal pairs, {len(split['validation'])} validation inputs")
