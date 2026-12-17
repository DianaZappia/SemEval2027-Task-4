"""Structured generation and two-call chaining using only the blind sentence."""

import json
from time import perf_counter

from jsonschema import Draft202012Validator, ValidationError

from .model import OUTPUT, MODEL, check_context, generate
from .prompts import build_prompt, first_prompt, second_prompt

ARCHITECTURES = ("direct", "structured", "chained")
# Preserve a full sentence's 192-token allowance plus room for both extra fields.
STRUCTURED_OUTPUT = 320


def schema_for(architecture):
    keys = ["idiom", "meaning"]
    if architecture == "structured":
        keys.append("paraphrase")
    return {"type": "object", "additionalProperties": False, "required": keys,
            "properties": {k: {"type": "string", "minLength": 1} for k in keys}}


def parse_fields(raw, schema):
    fields = json.loads(raw)
    Draft202012Validator(schema).validate(fields)
    if any(not value.strip() for value in fields.values()):
        raise ValueError("Blank JSON field")
    return {key: value.strip() for key, value in fields.items()}


def predict(sentence, architecture, url, target="Japanese", model=MODEL, settings=None):
    """Return one evaluation sentence and a trace of every attempted call."""
    if architecture not in ("structured", "chained"):
        raise ValueError("Expected structured or chained generation")
    calls = []

    def call(step, prompt, schema=None, budget=OUTPUT):
        start = perf_counter()
        if settings:
            budget = settings.get("num_predict", budget)
            response = generate(prompt, model, url, schema, budget, settings)
        else:
            response = generate(prompt, model, url, schema, budget)
        raw = response["response"]
        calls.append(dict(step=step, prompt=prompt, raw=raw, seconds=perf_counter() - start,
                          output_limit=budget, output_tokens=response.get("eval_count"),
                          done_reason=response.get("done_reason")))
        if schema is None and response.get("done_reason") == "length":
            return ""
        return raw.strip()

    schema = schema_for(architecture)
    budget = STRUCTURED_OUTPUT if architecture == "structured" else OUTPUT
    trace = dict(calls=calls, parsed=False, substring_match=None, fallback=False)
    raw = call(architecture, first_prompt(sentence, architecture, target), schema, budget)
    try:
        if calls[-1]["done_reason"] == "length":
            raise ValueError(f"Structured output truncated at {budget} tokens")
        fields = parse_fields(raw, schema)
    except (ValueError, ValidationError) as error:
        trace.update(fallback=True, failure=str(error))
        final = call("direct_fallback", build_prompt(sentence, target=target))
    else:
        trace.update(fields, parsed=True, substring_match=fields["idiom"] in sentence)
        if architecture == "chained":
            prompt = second_prompt(sentence, fields["idiom"], fields["meaning"], target)
            if model == MODEL and not settings:
                check_context([prompt], verbose=False)
            final = call("paraphrase", prompt)
        else:
            final = fields["paraphrase"]
    trace["paraphrase"] = final
    return final, trace


def metrics(traces):
    items = list(traces.values())
    calls = [call for item in items for call in item["calls"]]
    parsed = [item for item in items if item["parsed"]]
    matched = sum(item["substring_match"] for item in parsed)
    return dict(model_calls=len(calls), total_inference_seconds=round(sum(c["seconds"] for c in calls), 6),
                parse_success_pct=round(100 * len(parsed) / len(items), 2),
                substring_match_pct=round(100 * matched / len(parsed), 2) if parsed else None,
                fallback_count=sum(item["fallback"] for item in items))
