"""Split construction and analysis-only normalization."""

import random
import unicodedata
from collections import Counter

from .dataset import AnnotatedSample


def compact(text: str) -> str:
    """Remove whitespace for comparisons, preserving the original elsewhere."""
    return "".join(text.split())


def normalize_for_grouping(text: str) -> str:
    """Normalize width and whitespace for split grouping only."""
    return compact(unicodedata.normalize("NFKC", text)).casefold()


def surface_key(sample: AnnotatedSample) -> str:
    """Join annotated MWE spans in their original order."""
    return normalize_for_grouping("".join(sample.segments))


def groups_for_split(samples: list[AnnotatedSample]) -> list[list[AnnotatedSample]]:
    """Keep connected duplicates of either a surface idiom or a sentence together."""
    groups: list[list[AnnotatedSample]] = []
    for sample in sorted(samples, key=lambda row: row.input.source_sent_id):
        group = [sample]
        kept = []
        keys = (surface_key(sample), normalize_for_grouping(sample.input.raw_text))
        for previous in groups:
            if any(surface_key(row) == keys[0] or
                   normalize_for_grouping(row.input.raw_text) == keys[1] for row in previous):
                group.extend(previous)
            else:
                kept.append(previous)
        groups = [*kept, group]
    return groups


def grouped_holdout(samples: list[AnnotatedSample], seed: int = 42,
                    fraction: float = 0.2) -> dict:
    """Select a seed-reproducible grouped holdout close to category and size targets."""
    groups = groups_for_split(samples)
    if not 0 < fraction < 1 or len(groups) < 2:
        raise ValueError("A split requires 0 < fraction < 1 and at least two groups")
    counts = Counter(row.category for row in samples)
    group_counts = [Counter(row.category for row in group) for group in groups]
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
        "category_counts": {name: dict(Counter(row.category for row in rows))
                            for name, rows in split.items()},
        **{name: sorted(row.input.source_sent_id for row in rows) for name, rows in split.items()},
    }
