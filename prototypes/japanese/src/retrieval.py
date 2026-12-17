"""Local sentence similarity over the fixed training split."""

import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

from .dataset import fold_splits, training_targets

SEED = 42
MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CACHE = Path(".cache/japanese/embeddings")


class Encoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()

    def __call__(self, texts):
        import torch

        # E5 uses the same prefix on both sides for symmetric sentence similarity.
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), 16):
                batch = ["query: " + text for text in texts[start:start + 16]]
                inputs = self.tokenizer(batch, padding=True, return_tensors="pt")
                if inputs.input_ids.shape[1] > 512:
                    raise ValueError("Sentence exceeds E5's 512-token input limit")
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                batches.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.vstack(batches)


def train_vectors(ids, blind, encode, cache=CACHE):
    sources = [(key, blind[key]) for key in ids]
    signature = json.dumps([MODEL, REVISION, "query: ", sources], ensure_ascii=False)
    path = cache / (hashlib.sha256(signature.encode()).hexdigest() + ".npy")
    if path.exists():
        return np.load(path, allow_pickle=False)
    vectors = encode([text for _, text in sources])
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def rank(ids, vectors, query, k):
    """Rows and query are unit vectors. Break equal cosine scores by training ID."""
    if not 1 <= k <= len(ids):
        raise ValueError(f"Expected 1 to {len(ids)} examples")
    scores = vectors @ query
    return sorted(zip(ids, scores.tolist()), key=lambda pair: (-pair[1], pair[0]))[:k]


def retrieve(split, blind, targets, samples, k):
    start = perf_counter()
    ids = sorted(split["train"])
    encode = Encoder()
    vectors = train_vectors(ids, blind, encode)
    eligible = [i for i, key in enumerate(ids) if key in targets]
    ids = [ids[i] for i in eligible]
    vectors = vectors[eligible]
    setup = perf_counter() - start
    selections = {}
    for key in samples:
        start = perf_counter()
        query = encode([blind[key]])[0]
        matches = rank(ids, vectors, query, k)
        selections[key] = {
            "examples": [{"id": key, "cosine": score} for key, score in matches],
            "retrieval_seconds": perf_counter() - start,
        }
    return selections, setup


def examples(run, split, blind, ids):
    """Return pairs per input and separate retrieval measurements for the sidecar."""
    if not run.shots:
        return {}, {}
    if "folds" not in split:
        return select(run, split, blind, ids)

    pairs, details = {}, {}
    setup = 0.0
    for fold in fold_splits(split):
        examples, info = select(run, fold, blind, fold["validation"])
        pairs.update(examples)
        if "example_ids" in info:
            details.setdefault("fold_example_ids", []).append(info["example_ids"])
        else:
            details.setdefault("selections", {}).update(info["selections"])
            setup += info["retrieval_setup_seconds"]
    if "selections" in details:
        details.update(retrieval_setup_seconds=setup, embedding_model=MODEL, embedding_revision=REVISION)
    if set(pairs) != set(ids):
        raise ValueError("Incomplete out-of-fold examples")
    return pairs, details


def select(run, split, blind, ids):
    if set(ids).intersection(split["train"]):
        raise ValueError("Demonstration pool overlaps evaluation inputs")
    targets = training_targets(run.language, split)
    if not 1 <= run.shots <= len(targets):
        raise ValueError(f"Only {len(targets)} Minimal training examples available")
    if run.selection_strategy == "random":
        size = min(len(targets), max(20, run.shots))
        chosen = random.Random(SEED).sample(sorted(targets), size)[:run.shots]
        pairs = tuple((blind[i], targets[i]) for i in chosen)
        return dict.fromkeys(ids, pairs), {"example_ids": chosen}

    selections, setup = retrieve(split, blind, targets, ids, run.shots)
    pairs = {}
    for key, info in selections.items():
        pairs[key] = tuple((blind[m["id"]], targets[m["id"]]) for m in info["examples"])
    return pairs, dict(selections=selections, retrieval_setup_seconds=setup,
                       embedding_model=MODEL, embedding_revision=REVISION)
