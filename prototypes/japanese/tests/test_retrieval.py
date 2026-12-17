"""Offline retrieval tests with small synthetic vectors and no generation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from prototypes.japanese.experiments import Run
from prototypes.japanese.src import retrieval, inference, model
from prototypes.japanese.src.model import CONTEXT, OUTPUT, ContextError, check_context


class RetrievalTests(unittest.TestCase):
    def test_cosine_order_ties_and_prefixes(self):
        ids = ["b", "c", "a", "d"]
        vectors = np.array([[0, 1], [-1, 0], [0, -1], [1, 0]])
        query = np.array([1.0, 0.0])
        ranked = retrieval.rank(ids, vectors, query, 4)
        self.assertEqual(ranked, [("d", 1), ("a", 0), ("b", 0), ("c", -1)])
        self.assertEqual(retrieval.rank(ids[::-1], vectors[::-1], query, 2), ranked[:2])
        with self.assertRaises(ValueError):
            retrieval.rank(ids, vectors, query, 5)

    def test_training_isolation(self):
        split = {"train": ["a", "b"], "validation": ["v"]}
        targets = {"a": "答え"}
        blind = {k: k for k in ("v", "a", "b")}
        encode = Mock(return_value=np.array([[1.0, 0.0]]))
        with patch.object(retrieval, "Encoder", return_value=encode), patch.object(
            retrieval, "train_vectors", return_value=np.array([[0, 1], [1, 0]])
        ) as train:
            selections, _ = retrieval.retrieve(split, blind, targets, [blind["v"]], 1)
        self.assertEqual(train.call_args.args[0], ["a", "b"])
        encode.assert_called_once_with(["v"])
        self.assertEqual(selections["v"]["examples"], [{"id": "a", "cosine": 0.0}])

    def test_training_cache_invalidation(self):
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            encode = Mock(return_value=np.array([[1.0, 0.0]]))
            blind = {"a": "入力"}
            for _ in range(2):
                retrieval.train_vectors(["a"], blind, encode, cache)
            encode.assert_called_once_with(["入力"])
            blind["a"] = "変更"
            retrieval.train_vectors(["a"], blind, encode, cache)
            with patch.object(retrieval, "REVISION", "other"):
                retrieval.train_vectors(["a"], blind, encode, cache)
            self.assertEqual(encode.call_count, 3)

    def test_context_limit_checks_longest_prompt(self):
        limit = CONTEXT - OUTPUT - 64
        with patch.object(model, "tokenizer") as tokenizer:
            batch = tokenizer.return_value.encode_batch
            batch.return_value = [Mock(ids=range(limit))]
            check_context(["fits"])
            batch.return_value.append(Mock(ids=range(limit + 1)))
            with self.assertRaises(ContextError):
                check_context(["fits", "too long"])

    def test_nested_random_pairs(self):
        blind = {str(i): str(i) for i in range(25)}
        split = {"train": list(blind)}
        with patch.object(retrieval, "training_targets", return_value=blind):
            small, _ = retrieval.examples(Run(shots=3, selection_strategy="random"), split, blind, ["v"])
            large, _ = retrieval.examples(Run(shots=20, selection_strategy="random"), split, blind, ["v"])
        self.assertEqual(small["v"], large["v"][:3])

    def test_generation_timing_includes_retrieval(self):
        run = Run(shots=1, selection_strategy="similarity")
        details = {"selections": {"v": {"retrieval_seconds": 0.25}}, "retrieval_setup_seconds": 2}
        with (patch.object(model, "generate", return_value={"response": "\u7b54\u3048", "prompt_eval_count": 1}),
              patch.object(model, "model_memory", return_value={}),
              patch.object(inference, "perf_counter", side_effect=[10, 11.5])):
            _, saved = inference.generate(run, {"v": "入力"}, {"v": "prompt"}, details)
        self.assertEqual(saved["avg_seconds"], 1.75)
        self.assertEqual(saved["avg_generation_seconds"], 1.5)
        self.assertEqual(saved["selections"]["v"]["generation_seconds"], 1.5)
