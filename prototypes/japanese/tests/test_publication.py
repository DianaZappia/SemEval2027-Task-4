"""Check the frozen research snapshot without contacting Ollama or running BERTScore."""

import csv
import statistics
import unittest

from prototypes.japanese.src import dataset, evaluation, preprocessing
from prototypes.japanese.src.dataset import DEFAULT_DATA, RESULTS, digest, read_json


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (RESULTS / "summary.csv").open(encoding="utf8") as file:
            rows = list(csv.DictReader(file))
        cls.index = {r["experiment_id"]: r for r in rows}
        if len(cls.index) != len(rows):
            raise ValueError("Duplicate experiment identifiers")
        cls.scores = read_json(RESULTS / "experiments/item-scores.json")

    def test_quality_and_oracle(self):
        for key, scores in self.scores.items():
            row = self.index[key]
            self.assertEqual(len(scores), int(row["sentences"]))
            self.assertEqual(scores.count(0), int(row["zero_count"]))
            self.assertAlmostEqual(100 * statistics.mean(scores), float(row["gated_bertscore"]), delta=.0051)
        for lang in ("JA", "FR"):
            runs = [self.scores[key] for key, row in self.index.items()
                    if row["language"] == lang and row["model"] == "gemma4:12b"
                    and row["kind"] == "system" and row["method"] == "direct"]
            self.assertEqual(len(runs), 10)
            oracle = self.index["oracle-" + lang]
            self.assertEqual(oracle["kind"], "gold oracle")
            upper_bound = statistics.mean(map(max, zip(*runs, strict=True)))
            self.assertAlmostEqual(100 * upper_bound, float(oracle["gated_bertscore"]), delta=.0051)

    @unittest.skipUnless((DEFAULT_DATA / "tools/evaluate.py").exists(), "Requires the official data checkout")
    def test_predictions_and_folds(self):
        examples = read_json(RESULTS / "experiments/demonstrations.json")
        for lang in ("JA", "FR"):
            validation, blind = preprocessing.validation_inputs(DEFAULT_DATA, lang)
            folds, _ = preprocessing.released_inputs(DEFAULT_DATA, lang, "crossval", save=False)
            full = preprocessing.full_split(blind, folds["train_file_sha256"])
            pools = {k: set(f["train"]) for f in dataset.fold_splits(folds) for k in f["validation"]}
            self.assertEqual(set(pools), set(blind))
            self.assertEqual(sum(map(len, folds["folds"])), len(blind))
            for key, row in self.index.items():
                if row["language"] != lang:
                    continue
                with self.subTest(key=key):
                    split = {"validation": validation, "full": full, "crossval": folds}[row["scope"]]
                    ids = split["validation"]
                    if row["dataset_split_hash"] != "N/A":
                        self.assertEqual(digest([split, blind]), row["dataset_split_hash"])
                    path = row["predictions"]
                    official = path.startswith("data/")
                    predictions = read_json(DEFAULT_DATA / path[5:] if official else RESULTS / path)
                    self.assertEqual(digest(predictions), row["predictions_hash"])
                    if official and split == validation:
                        predictions = [r for r in predictions if r["source_sent_id"] in ids]
                    evaluation.validate_predictions(predictions, ids, DEFAULT_DATA / "tools")
                    self.assertEqual(len(predictions), int(row["sentences"]))
                    if key not in examples:
                        continue
                    chosen = examples[key]
                    if "fold_example_ids" in chosen:
                        for fold, selected in zip(dataset.fold_splits(folds), chosen["fold_example_ids"], strict=True):
                            self.assertLessEqual(set(selected), set(fold["train"]))
                    else:
                        self.assertEqual(set(chosen), set(ids))
                        for k, matches in chosen.items():
                            pool = pools[k] if split == folds else set(validation["train"])
                            self.assertLessEqual({example for example, _ in matches}, pool)
