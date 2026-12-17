"""Offline end-to-end checks with a tiny corpus, fake Ollama and a stub scorer."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from prototypes.japanese import main
from prototypes.japanese.experiments import Run, plan
from prototypes.japanese.src import dataset, evaluation, model, preprocessing, results
from prototypes.japanese.src.dataset import read_json, write_json
from prototypes.japanese.src.evaluation import score
from prototypes.japanese.src.prompts import TERMS, build_prompt
from prototypes.japanese.src.retry import malformed, revise


REMOTE = "http://localhost:11435"


class RetryTests(unittest.TestCase):
    def test_conditional(self):
        request = Mock(side_effect=["", "とても忙しい。"])
        source = "猫の手も借りたい。"
        result = revise(source, source, "prompt", "conditional", 2, request)
        self.assertEqual(result, "とても忙しい。")
        self.assertEqual(request.call_count, 2)
        self.assertNotEqual(*request.call_args_list)
        for draft in (result, "invalid", ""):
            request.reset_mock()
            request.side_effect = None
            request.return_value = result
            revise(source, draft, "prompt", "conditional", 1, request)
            self.assertEqual(request.call_count, int(draft != result))

    def test_review_and_stop(self):
        draft = "とても忙しい。"
        request = Mock(return_value=draft)
        source = "猫の手も借りたい。"
        self.assertEqual(revise(source, draft, "prompt", "refine", 2, request), draft)
        request.assert_called_once()
        for text in (source, draft):
            self.assertIn(text, request.call_args.args[0])

    def test_prompt_versions(self):
        for version in ("original", "generalized", *TERMS):
            prompt = build_prompt("入力", (("例文", "回答"),), version=version)
            self.assertIn("Japanese", prompt)
            self.assertTrue(prompt.endswith("Original: 例文\nParaphrase: 回答\n\nOriginal: 入力\nParaphrase:"))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        for module, name in [(dataset, "RESULTS"), (dataset, "CACHE"), (results, "CACHE")]:
            self.enterContext(patch.object(module, name, self.root))
        self.enterContext(patch.object(results, "CSV", self.root / "experiments.csv"))
        self.enterContext(patch.object(model, "check_context"))
        self.http = self.enterContext(patch.object(model, "urlopen"))
        self.score = self.enterContext(patch.object(evaluation, "score", return_value={
            "sentences": 1, "gated_bertscore": "54.98", "removal_pct": 60}))
        for schema in ("test.schema.json", "test.system.schema.json"):
            write_json(self.root / "tools" / schema, {})
        blind = [dict(source_sent_id=str(i), raw_text=f"入力{i}") for i in range(5)]
        gold = [dict(row, text=f"[[秘密{i}]]", MWE_type="VID", label=[f"Minimal: 例{i}"])
                for i, row in enumerate(blind)]
        write_json(self.root / "JA/train.json", gold)
        write_json(self.root / "JA/train.blind.json", blind)
        self.cli("--experiment", "split")

    def cli(self, *args):
        main.main(["--data-dir", str(self.root), "--ollama-url", REMOTE, *args])

    def responses(self, *texts):
        payloads = [{"models": [{"name": model.MODEL, "digest": "test-version"}]}]
        payloads.extend({"response": t, "prompt_eval_count": 10} for t in texts)
        payloads.append({"models": [{"name": model.MODEL, "size": 2**30, "size_vram": 2**30}]})
        self.http.side_effect = [io.BytesIO(json.dumps(p).encode()) for p in payloads]

    def test_split_blind_boundary_and_preview(self):
        split, blind = preprocessing.validation_inputs(self.root, "JA")
        self.cli("--experiment", "split")
        self.assertEqual(split, read_json(dataset.manifest_path("JA")))
        targets = dataset.training_targets("JA", split)
        self.assertEqual(set(targets), set(split["train"]))
        key = split["validation"][0]
        with patch.object(evaluation, "gold_rows", side_effect=AssertionError):
            self.cli("--shots", "3", "--preview")
        self.http.assert_not_called()
        write_json(dataset.examples_path("JA", split), {key: "leak"})
        with self.assertRaises(ValueError):
            self.cli("--shots", "1", "--preview")
        with self.assertRaises(ValueError):
            dataset.load_blind(self.root / "JA/train.json")

    def test_scope_guards_and_full_reuse(self):
        for args in (["--scope", "full", "--shots", "1"],
                     ["--scope", "full", "--experiment", "similarity"],
                     ["--scope", "crossval", "--limit", "2"]):
            with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                main.parse_args(args)
        self.responses(*["回答です。"] * 5)
        self.cli("--scope", "full")
        with patch.object(model, "tags", return_value={model.MODEL: "test-version"}):
            self.http.reset_mock()
            self.cli("--scope", "crossval")
            self.cli("--scope", "crossval")
            self.http.assert_not_called()
        full, cv = results.history()
        self.assertEqual([full["scope"], cv["scope"]], ["full", "crossval"])
        self.assertNotEqual(full["run_id"], cv["run_id"])
        path = Path(cv["predictions"])
        self.assertEqual(read_json(path), read_json(Path(full["predictions"])))
        self.assertEqual(read_json(path.with_suffix(".meta.json"))["reused_from"], full["predictions"])
        self.assertEqual(self.score.call_count, 2)
        self.assertEqual(self.score.call_args.args[-1], 5)

    def test_grouped_out_of_fold_examples(self):
        path = self.root / "JA/train.json"
        records = read_json(path)
        # A sentence duplicate linked to a different record by the marked idiom.
        records.append(dict(records[0], source_sent_id="5", raw_text=" 入力 1 "))
        records.append(dict(records[2], source_sent_id="6", raw_text="extra", text="[[extra]]"))
        write_json(path, records)
        write_json(path.with_name("train.blind.json"),
                   [{k: row[k] for k in ("source_sent_id", "raw_text")} for row in records])
        self.responses(*["回答です。"] * 7)
        self.cli("--scope", "crossval", "--shots", "1")
        self.score.assert_called_once()
        row, = results.history()
        output = Path(row["predictions"])
        ids = [r["source_sent_id"] for r in read_json(output)]
        self.assertEqual(ids, list("0123456"))
        split = read_json(next((self.root / "splits").glob("JA-folds-*.json")))
        self.assertEqual(split["folds"], preprocessing.grouped_folds(records[::-1]))
        self.assertIn(["0", "1", "5"], split["folds"])
        self.assertEqual(sorted(sum(split["folds"], [])), ids)
        chosen = read_json(output.with_suffix(".meta.json"))["fold_example_ids"]
        for fold, examples in zip(dataset.fold_splits(split), chosen, strict=True):
            targets = dataset.training_targets("JA", fold)
            self.assertEqual(set(targets), set(ids) - set(fold["validation"]))
            self.assertTrue(set(examples) <= targets.keys())

    def test_incompatible_corpus_stops_before_generation(self):
        path = self.root / "JA/train.json"
        records = read_json(path)
        records[0]["text"] = "[[broken"
        write_json(path, records)
        with self.assertRaisesRegex(ValueError, "Invalid idiom spans: 0"):
            self.cli("--scope", "full")
        self.http.assert_not_called()

    def test_blind_edit_and_group_leak_stop_before_inference(self):
        path = self.root / "JA/train.blind.json"
        blind = read_json(path)
        write_json(path, [dict(blind[0], raw_text="different"), *blind[1:]])
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.cli()
        write_json(path, blind)
        manifest = dataset.manifest_path("JA")
        split = read_json(manifest)
        gold = self.root / "JA/train.json"
        records = read_json(gold)
        train = int(split["train"][0])
        held = int(split["validation"][0])
        records[train]["text"] = records[held]["text"]
        write_json(gold, records)
        split["train_file_sha256"] = dataset.source_hash(gold)
        write_json(manifest, split)
        with self.assertRaisesRegex(ValueError, "crosses the split"):
            self.cli()
        self.http.assert_not_called()

    def test_signed_cache_requires_unchanged_predictions_and_model(self):
        self.responses("別の文です。")
        self.cli()
        row, = results.history()
        path = Path(row["predictions"])
        with patch.object(model, "tags", return_value={model.MODEL: "changed"}), patch.object(
                model, "generate", return_value={"response": "別の回答", "prompt_eval_count": 10}), patch.object(
                model, "model_memory", return_value={}):
            self.cli()
        self.assertNotEqual(row["run_id"], results.history()[-1]["run_id"])
        self.responses()
        write_json(path, [dict(read_json(path)[0], prediction="edited")])
        with self.assertRaisesRegex(ValueError, "changed since scoring"):
            self.cli()
        self.responses()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing prediction file"):
            self.cli()

    def test_git_line_endings_only(self):
        gold = self.root / "JA/train.json"
        before = dataset.source_hash(gold)
        content = gold.read_bytes().replace(b"\r\n", b"\n")
        gold.write_bytes(content if gold.read_bytes() != content else content.replace(b"\n", b"\r\n"))
        self.assertNotEqual(dataset.source_hash(gold), before)
        self.assertEqual(dataset.source_hash(gold, before), before)
        gold.write_bytes(content + b" ")
        self.assertNotEqual(dataset.source_hash(gold, before), before)

    def test_versioned_run_and_first_pass_from_csv(self):
        from prototypes.japanese.scripts import campaign
        from types import SimpleNamespace
        args = SimpleNamespace(endpoint=REMOTE)
        config = dict(model="example", model_digest="version", temperature=0.1, seed=42)
        self.enterContext(patch.object(model, "model_memory", return_value={}))
        self.score.return_value["sentences"] = 5
        with patch.object(campaign, "DEFAULT_DATA", self.root), patch.object(
                model, "tags", return_value={"example": "version"}), patch.object(
                model, "generate", return_value=dict(response="回答", prompt_eval_count=20)) as send:
            row = campaign.language_run(args, config, "JA", "T0.1", self.root)
            retry = campaign.language_run(args, dict(config, retry="conditional", limit=1),
                                          "JA", "conditional-1", self.root)
        self.assertEqual(send.call_count, 5)
        self.assertEqual(row["scope"], "full")
        self.assertEqual(row["seed"], "42")
        self.assertEqual(retry["executed_calls"], "0")
        self.assertEqual(retry["model_calls"], "5")

    def test_full_keeps_unusable_outputs_and_reuses_score(self):
        def response(text, reason="stop"):
            return dict(response=text, done_reason=reason, prompt_eval_count=8)

        replies = [response("unfinished", "length"), response(""), response("a\nb"),
                   response("???"), response("\u7b54\u3048")]
        with patch.object(model, "generate", side_effect=replies) as send, patch.object(
                model, "tags", return_value={model.MODEL: "local"}), patch.object(
                model, "model_memory", return_value={}):
            for _ in range(2):
                self.cli("--scope", "full", "--generation-seed", "42")
        self.assertEqual(send.call_count, 5)
        self.score.assert_called_once()
        self.assertEqual(self.score.call_args.args[-1], 5)
        row, = results.history()
        path = Path(row["predictions"])
        meta = read_json(path.with_suffix(".meta.json"))
        self.assertEqual(meta["failures"], 4)
        self.assertEqual(meta["failure_pct"], 80)
        self.assertEqual(meta["requests"]["0"][0]["raw"], "unfinished")
        self.assertEqual(meta["failed_predictions"]["0"], {"reason": "truncated", "truncated": True})
        blind = dataset.load_blind(self.root / "JA/train.blind.json")
        self.assertEqual([r["prediction"] for r in read_json(path)[:4]], list(blind.values())[:4])

    def test_remote_retry_and_cache_hit(self):
        self.responses("", "別の文です。")
        args = ["--retry", "conditional", "--max-retries", "1"]
        self.cli(*args)
        self.responses()
        self.cli(*args)
        urls = [getattr(c.args[0], "full_url", c.args[0]) for c in self.http.call_args_list]
        self.assertEqual(urls, [REMOTE + "/api/" + p for p in ("tags", "generate", "generate", "ps", "tags")])
        self.assertEqual(self.score.call_count, 1)
        row, = results.history()
        self.assertEqual(row["gpu_mib"], "1024")
        self.assertEqual(row["actual_retries"], "1")
        self.assertEqual(row["model_calls"], "2")

    def test_interrupted_scoring_and_first_pass_reuse(self):
        self.responses("有効な回答です。")
        self.score.side_effect = RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            self.cli()
        self.score.side_effect = None
        self.responses()
        self.cli()
        self.http.reset_mock()
        self.responses()
        self.cli("--retry", "conditional", "--max-retries", "1")
        self.assertEqual(self.http.call_count, 1)  # Only the preflight model list.
        original, conditional = results.history()
        self.assertEqual(original["avg_seconds"], conditional["avg_seconds"])
        self.assertEqual(conditional["actual_retries"], "0")

    def test_legacy_rows_are_limited_to_the_original_dataset(self):
        from dataclasses import asdict
        base = Run()
        row = dict(asdict(base), sentences="1", gated_bertscore="55", removal_pct="60",
                   predictions="previous.json")
        del row["language"]
        rows = [{key: str(value) for key, value in row.items()}]
        self.assertTrue(results.lookup(base, results.LEGACY_JA, ["x"], rows)[1])
        self.assertIsNone(results.lookup(base, "different", ["x"], rows)[1])
        self.assertIsNone(results.lookup(Run(ollama_url=REMOTE), results.LEGACY_JA, ["x"], rows)[1])

    def test_structured_prediction_and_metadata(self):
        self.responses(json.dumps(dict(idiom="表現", meaning="意味", paraphrase="答え")))
        self.cli("--architecture", "structured")
        path = Path(results.history()[0]["predictions"])
        row, = read_json(path)
        self.assertEqual(set(row), {"source_sent_id", "prediction"})
        meta = read_json(path.with_suffix(".meta.json"))
        self.assertEqual(meta["intermediates"][row["source_sent_id"]]["meaning"], "意味")
        self.assertEqual(row["prediction"], "答え")
        self.assertNotIn("秘密", json.loads(self.http.call_args_list[1].args[0].data)["prompt"])

    def test_no_local_fallback(self):
        self.http.side_effect = ConnectionRefusedError()
        with self.assertRaisesRegex(RuntimeError, REMOTE):
            self.cli()
        self.http.assert_called_once_with(REMOTE + "/api/tags", timeout=10)
        self.http.side_effect = [io.BytesIO(b'{"models":[]}')]
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.cli()

    def test_evaluator_language_flag(self):
        output = ("Average f-bertscore for the current system: 50\nNumber of evaluated elements: 1\n"
                  "Number of elements with a 0 score (MWE not deleted): 1\n"
                  "Entropy, variety, balance for the current system: 1, 2, 3")
        with patch("subprocess.run", return_value=Mock(returncode=0, stdout=output, stderr="")) as run:
            for language in ("JA", "FR"):
                stats = score(self.root, language, "a", "b", 2)
                self.assertEqual("--is_JA" in run.call_args.args[0], language == "JA")
                self.assertEqual(stats["removal_pct"], 50)
        self.assertTrue(malformed("letters"))
        self.assertFalse(malformed("Bonjour", "French"))

    def test_cache_keys_and_grids(self):
        base = Run()
        self.assertEqual(model.endpoint("http://127.0.0.1:11434/"), model.LOCAL)
        variants = [Run(language="FR"), Run(ollama_url=REMOTE), Run(model="other")]
        for stage, count in (("shots", 6), ("similarity", 6), ("decomposition", 3),
                             ("retries", 5), ("terminology", 4), ("prompts", 2)):
            runs = plan(stage, base, winner="original")
            self.assertEqual(len(runs), count)
            self.assertEqual(runs[0], base)
            variants.extend(runs[1:])
        self.assertEqual(len({results.run_id(r, "s", ["v"]) for r in variants}), len(variants))
        self.assertNotEqual(results.run_id(base, "s", ["v"]), results.run_id(base, "t", ["v"]))
        self.assertTrue(all(r.prompt_version == "generalized"
                            for r in plan("retries", base, winner="generalized")))


class CampaignTests(unittest.TestCase):
    def test_decoding_compatibility_and_payload(self):
        args = main.parse_args(["--generation-seed", "42", "--temperature", "0.01", "--context", "4096",
                                "--top-p", "0.9", "--top-k", "40", "--repeat-penalty", "1.1",
                                "--output-tokens", "200", "--components", "expert"])
        options = main.decoding(args)
        with patch.object(model, "urlopen", return_value=io.BytesIO(b'{"prompt_eval_count":10}')) as http:
            model.generate("test", "example", REMOTE, settings=options)
        body = json.loads(http.call_args.args[0].data)
        self.assertEqual(body["options"], dict(seed=42, temperature=0.01, num_ctx=4096,
                                               top_p=0.9, top_k=40, repeat_penalty=1.1, num_predict=200))
        ids = [results.run_id(Run(settings=dict(options, **override)), "s", ["a"])
               for override in ({}, {"seed": 123}, {"temperature": 0.3}, {"components": ["native"]},
                                {"model_digest": "a"}, {"top_k": 5})]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertIsNone(main.decoding(main.parse_args([])))
        self.assertIn("in French", build_prompt("test", target="French", components=["expert"]))

    def test_checkpoint_and_grounding(self):
        from prototypes.japanese.src import inference
        from prototypes.japanese.src.retry import correct, grounded

        self.assertTrue(grounded(["気", "入る"], "気に入る"))
        self.assertFalse(grounded(["入る", "気"], "気に入る"))
        ask = Mock(return_value='["absent"]')
        self.assertEqual(correct("idiom", "a", "b", "French", 2, ask), "b")
        ask.assert_called_once()
        run = Run(settings={"seed": 42})
        inputs = {"a": "x", "b": "y"}
        answer = dict(response="回答", prompt_eval_count=10)
        with TemporaryDirectory() as temp, patch.object(model, "model_memory", return_value={}):
            path = Path(temp) / "partial.json"
            with patch.object(model, "generate", side_effect=[answer, ConnectionError()]):
                with self.assertRaises(ConnectionError):
                    inference.generate(run, inputs, inputs, {}, checkpoint=path)
            with patch.object(model, "generate", return_value=answer) as send:
                predictions, info = inference.generate(run, inputs, inputs, {}, checkpoint=path)
            send.assert_called_once()
            self.assertEqual(len(predictions), 2)
            self.assertEqual(info["model_calls"], 2)

    def test_checkpoint_replace_retries_and_recovers_pending_answer(self):
        from prototypes.japanese.src import inference

        run = Run(settings={"seed": 42})
        inputs = {"a": "x", "b": "y"}
        response = dict(response="回答", prompt_eval_count=10)
        replace = Path.replace
        with (TemporaryDirectory() as temp, patch.object(inference, "sleep") as pause,
              patch.object(model, "model_memory", return_value={}),
              patch.object(model, "generate", return_value=response) as send):
            path = Path(temp) / "probe.system.partial.json"
            pending = path.with_suffix(".tmp")

            def transient_lock(source, target):
                if not pause.called:
                    raise PermissionError()
                return replace(source, target)

            with patch.object(Path, "replace", transient_lock):
                inference.generate(run, inputs, {"a": "x"}, {}, checkpoint=path)
            pause.assert_called_once()
            previous = path.read_bytes()
            with patch.object(Path, "replace", side_effect=PermissionError()) as locked:
                with self.assertRaises(PermissionError):
                    inference.generate(run, inputs, inputs, {}, checkpoint=path)
                self.assertEqual(locked.call_count, 7)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(read_json(pending)), ["a", "b"])
            predictions, _ = inference.generate(run, inputs, inputs, {}, checkpoint=path)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(len(predictions), 2)
            self.assertFalse(pending.exists())
            self.assertEqual(list(read_json(path)), ["a", "b"])

    def test_retry_and_independent_judging(self):
        from prototypes.japanese.src import inference

        def response(text):
            return dict(response=text, prompt_eval_count=10)

        inputs = {"id": "原文"}
        run = Run(settings={"seed": 42, "retry_temperature": 0.3}, retry_strategy="conditional", max_retries=1)
        with patch.object(model, "model_memory", return_value={}), patch.object(model, "generate") as send:
            send.side_effect = [response("原文"), response("修正")]
            _, info = inference.generate(run, inputs, inputs, {})
            self.assertNotEqual(send.call_args.kwargs["settings"]["seed"], 42)
            self.assertEqual(info["triggered"], 1)
            send.side_effect = [response(x) for x in ("候補一", "候補二", "候補三", "2")]
            run = Run(settings={"seed": 42, "candidates": 3})
            _, info = inference.generate(run, inputs, inputs, {})
            self.assertEqual((info["model_calls"], info["judge_calls"]), (4, 1))
            self.assertEqual(len({c["seed"] for c in info["requests"]["id"][:3]}), 3)

    def test_campaign_with_fake_scores_and_resume(self):
        from prototypes.japanese.scripts import campaign
        from types import SimpleNamespace
        args = SimpleNamespace(primary="primary", secondary="secondary", endpoint=REMOTE, phase="all")
        signature = {"models": {name: {"digest": name} for name in ("primary", "secondary")}}
        state = dict(completed={}, issues={}, selected={}, decisions={})

        def fake(args, config, lang, name, folder):
            (folder / "fake.json").touch()
            score = 60 if lang == "JA" else 40
            return dict(gated_bertscore=score + len(config.get("components", [])),
                        removed=10, removal_pct=10, predictions=str(folder / "fake.json"),
                        triggered=0, model_calls=campaign.LANGS[lang], avg_seconds=1)

        with TemporaryDirectory() as temp, patch.object(campaign, "language_run", side_effect=fake) as run:
            folder = Path(temp)
            campaign.optimize(args, signature, folder, state, float("inf"))
            self.assertEqual(state["completed"]["T0"]["macro"], 50)
            self.assertIn("transfer-T0", state["completed"])
            self.assertTrue((folder / "report.md").exists())
            run.reset_mock()
            campaign.optimize(args, signature, folder, state, float("inf"))
            run.assert_not_called()

    def test_failed_retry_checkpoint_and_invalid_judge(self):
        from prototypes.japanese.src import inference

        inputs = {"a": "original"}
        run = Run(language="FR", settings={"seed": 42}, retry_strategy="conditional", max_retries=1)
        empty = dict(response="", prompt_eval_count=5)
        with (TemporaryDirectory() as temp, patch.object(model, "model_memory", return_value={}),
              patch.object(model, "generate", return_value=empty) as send):
            checkpoint = Path(temp) / "partial.json"
            for _ in range(2):
                rows, info = inference.generate(run, inputs, inputs, {}, checkpoint=checkpoint)
                self.assertEqual(rows[0]["prediction"], "original")
                self.assertEqual(info["actual_retries"], 1)
                self.assertEqual(info["failed_predictions"]["a"]["reason"], "empty")
            self.assertEqual(send.call_count, 2)
            self.assertEqual(read_json(checkpoint)["a"]["failure"], "empty")
            run = Run(language="FR", settings={"seed": 42, "candidates": 3})
            send.side_effect = [dict(empty, response=x) for x in ("a", "b", "c", "99")]
            rows, info = inference.generate(run, inputs, inputs, {})
            self.assertEqual(rows[0]["prediction"], "original")
            self.assertEqual(info["failed_predictions"]["a"]["reason"], "invalid selection")
            send.side_effect = ConnectionError("offline")
            with self.assertRaises(ConnectionError):
                inference.generate(run, inputs, inputs, {})
