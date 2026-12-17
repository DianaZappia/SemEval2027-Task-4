"""Network-free checks of the development campaign."""
import io
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from prototypes.japanese.scripts import optimize
from prototypes.japanese.experiments import Run
from prototypes.japanese.src import diana, model, policy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        cache = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(policy, "BANK", Path(cache)))
        self.enterContext(patch.object(model, "tags", return_value={"a": "x", "b": "y"}))
        self.enterContext(patch.object(model, "model_memory", return_value={}))
        self.http = self.enterContext(patch.object(policy, "urlopen"))
        servers = {k: dict(digest=v, capabilities=["thinking"]) for k, v in model.tags("").items()}
        settings = dict(ollama_version="1", servers=servers, seed=42, temperature=.01, think=False, num_predict=1500)
        self.run_spec = Run(language="FR", model="a", prompt_version="diana", ollama_url="http://localhost:11435",
                            settings=settings, retry_strategy="diana", max_retries=2)

    def responses(self, *answers):
        self.http.side_effect = [io.BytesIO(json.dumps({"message": {"content": s}}).encode()) for s in answers]

    def generate(self, run, until=float("inf")):
        return policy.generate(run, {"s": "Un coup de main."}, ["s"], "dataset", until)

    def test_reference_retry_prefix_recovery(self):
        self.responses('note\n"Un coup de main."', "coup de main", "Le coup de main.", "Une aide.")
        rows, log = self.generate(self.run_spec)
        self.assertEqual(rows[0]["prediction"], "Une aide.")
        self.assertEqual(log["calls_by_role"], {"generator": 1, "identify": 1, "retry": 2})
        self.assertEqual(log["candidates_by_id"]["s"], ["Un coup de main.", "Le coup de main.", "Une aide."])
        req = self.http.call_args_list[0].args[0]
        self.assertEqual(req.full_url, "http://localhost:11435/api/chat")
        body = json.loads(req.data)
        self.assertEqual(body["options"], dict(seed=42, temperature=.01, num_predict=1500))
        self.assertFalse(body["think"])
        self.assertEqual(body["messages"][0]["content"], diana.ONE.format(language="French", s="Un coup de main."))
        path = next(policy.BANK.rglob("*.json"))
        path.replace(path.with_suffix(".tmp"))
        replay, info = self.generate(replace(self.run_spec, max_retries=1), until=0)
        self.assertEqual(replay[0]["prediction"], "Le coup de main.")
        self.assertEqual(info["executed_calls"], 0)
        self.assertEqual(self.generate(self.run_spec, until=0)[0], rows)
        with self.assertRaises(policy.BudgetExpired):
            self.generate(replace(self.run_spec, settings=dict(self.run_spec.settings, seed=123)), until=0)
        with self.assertRaises(policy.BudgetExpired):
            self.generate(replace(self.run_spec, ollama_url="http://localhost:11434"), until=0)

    def test_deduplicate_rejudge_and_role_settings(self):
        settings = dict(self.run_spec.settings, judge=True, candidates=3, judge_model="b",
                        judge_options={"temperature": 0.}, generator_options={"temperature": .5})
        run = replace(self.run_spec, settings=settings, max_retries=0, retry_strategy="none")
        self.responses("A", "B", "A", "2", "1")
        rows, details = self.generate(run)
        self.assertEqual(details["duplicates"], 1)
        self.assertEqual(details["model_calls"], 4)
        judge = json.loads(self.http.call_args.args[0].data)
        self.assertEqual((judge["model"], judge["options"]["temperature"]), ("b", 0))
        other, details = self.generate(replace(run, settings=dict(settings, reverse=True)))
        self.assertEqual(details["executed_calls"], 1)
        self.assertEqual(rows, other)

    def test_empty_fallback_and_invalid_identification(self):
        self.responses("", "", "?")
        rows, details = self.generate(self.run_spec)
        self.assertEqual(rows[0]["prediction"], "Un coup de main.")
        self.assertEqual(details["failures"], 1)
        self.assertEqual(details["model_calls"], 3)
        self.assertEqual(diana.last_line('<think>test\n</think>\n"texte"'), "texte")
        self.assertTrue(diana.reason("別の文", "猫の手です", "猫の手", "Japanese"))
        self.assertFalse(diana.reason("別の文", "猫です", "猫の手", "Japanese"))

    def test_no_generation_by_default(self):
        with patch.object(optimize, "preflight", return_value={"servers": {}}), patch.object(optimize, "study") as study:
            optimize.launch([])
            study.assert_not_called()
        self.http.assert_not_called()

    def test_paired_promotion_and_resume(self):
        state = dict(runs={}, decisions={}, incumbents={})
        args = SimpleNamespace(model="a", alternatives=[], phases=["reference", "ablate"])
        signature = {"servers": self.run_spec.settings["servers"]}

        def fake(config, *_):
            score = 60 if config.get("api") == "generate" else 50
            return {lang: dict(gated_bertscore=score, avg_seconds=1., model_calls=10) for lang in optimize.LANGS}

        with patch.object(optimize, "save"), patch.object(optimize, "paired", return_value=[2, 15]), \
                patch.object(optimize, "evaluate_config", side_effect=fake) as evaluate:
            optimize.study(args, signature, policy.BANK, state, float("inf"))
            self.assertEqual(state["incumbents"]["quality"], "ablate/generate")
            self.assertEqual({call.args[0]["seed"] for call in evaluate.call_args_list}, {42, 123, 456})
            evaluate.reset_mock()
            optimize.study(args, signature, policy.BANK, state, float("inf"))
            evaluate.assert_not_called()
            self.assertEqual(state["incumbents"]["quality"], "ablate/generate")
