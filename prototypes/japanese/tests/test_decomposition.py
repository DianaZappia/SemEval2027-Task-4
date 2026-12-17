"""Exercise decomposition entirely offline."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from prototypes.japanese.src import decomposition as dec, evaluation, model
from prototypes.japanese.src.dataset import write_json
from prototypes.japanese.src.prompts import build_prompt, first_prompt, second_prompt

SOURCE = "彼は顔が広い。"
FIELDS = {"idiom": "顔が広い", "meaning": "知り合いが多い"}
FINAL = "彼は知り合いが多い。"


def response(value, reason="stop"):
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return {"response": raw, "done_reason": reason, "prompt_eval_count": 95, "eval_count": 40}


class DecompositionTests(unittest.TestCase):
    def simulate(self, architecture, outputs):
        with patch.object(dec, "generate", side_effect=outputs) as send, \
                patch.object(dec, "check_context"), redirect_stdout(io.StringIO()):
            answer, trace = dec.predict(SOURCE, architecture, "http://localhost:11435")
        self.assertEqual(answer, FINAL)
        for call in send.call_args_list:
            self.assertEqual(call.args[1:3], (dec.MODEL, "http://localhost:11435"))
        return trace

    def test_structured_evaluates_only_paraphrase(self):
        output = response(dict(**FIELDS, paraphrase=FINAL))
        trace = self.simulate("structured", [output])
        self.assertEqual(len(trace["calls"]), 1)
        self.assertEqual(trace["calls"][0]["raw"], output["response"])
        self.assertTrue(trace["parsed"] and trace["substring_match"])
        self.assertFalse(trace["fallback"])

    def test_nonmatch_still_used_by_chain(self):
        fields = dict(FIELDS, idiom="顔が広かった")
        trace = self.simulate("chained", [response(fields), response(FINAL)])
        self.assertFalse(trace["substring_match"])
        self.assertTrue(trace["parsed"])
        self.assertFalse(trace["fallback"])
        for value in (SOURCE, *fields.values()):
            self.assertIn(value, trace["calls"][1]["prompt"])

    def test_invalid_or_truncated_json_falls_back_once(self):
        for invalid in [response("bad"), response({}), response(dict(FIELDS, meaning=" ")),
                        response(FIELDS, "length"), response(dict(FIELDS, idiom=5))]:
            trace = self.simulate("chained", [invalid, response(FINAL)])
            self.assertTrue(trace["failure"])
            self.assertTrue(trace["fallback"])
            self.assertIsNone(trace["substring_match"])
            self.assertEqual(trace["calls"][1]["prompt"], build_prompt(SOURCE))
        invalid = self.simulate("structured", [response(FIELDS), response(FINAL)])
        valid = self.simulate("structured", [response(dict(**FIELDS, paraphrase=FINAL))])
        stats = dec.metrics({"v": valid, "w": invalid})
        self.assertEqual(stats["model_calls"], 3)
        self.assertEqual(stats["parse_success_pct"], 50)
        self.assertEqual(stats["substring_match_pct"], 100)
        self.assertEqual(stats["fallback_count"], 1)

    def test_request_format(self):
        schema = dec.schema_for("structured")
        with patch.object(model, "urlopen", return_value=io.BytesIO(json.dumps(response("ok")).encode())) as send:
            model.generate("prompt", dec.MODEL, "http://localhost:11435", schema, dec.STRUCTURED_OUTPUT)
        req = send.call_args.args[0]
        body = json.loads(req.data)
        self.assertEqual(req.full_url, "http://localhost:11435" + "/api/generate")
        self.assertEqual(body["format"], schema)
        self.assertFalse(body["think"])
        self.assertEqual(body["options"], {"temperature": 0, "num_ctx": 2048, "num_predict": 320})

    def test_surface_diagnostic(self):
        self.assertTrue(evaluation.exact_surface("顔が広い", ["顔 が", "広い"]))
        self.assertFalse(evaluation.exact_surface("顔", ["顔 が", "広い"]))
        self.assertFalse(evaluation.exact_surface(None, ["顔 が", "広い"]))

    def test_diagnostic_requires_complete_predictions_before_gold_access(self):
        with TemporaryDirectory() as folder, patch.object(evaluation, "gold_rows") as gold:
            path = Path(folder) / "test.json"
            write_json(path, [])
            write_json(path.with_suffix(".meta.json"), {"architecture": "structured"})
            with self.assertRaises(ValueError):
                evaluation.diagnose(None, "JA", {"validation": ["v"]}, path)
            gold.assert_not_called()

    def test_target_language(self):
        for prompt in [first_prompt("x", "structured", "French"), second_prompt("x", "a", "b", "French")]:
            self.assertIn("French", prompt)
            self.assertNotIn("Japanese", prompt)
