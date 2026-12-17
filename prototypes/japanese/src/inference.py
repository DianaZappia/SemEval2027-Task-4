"""Generate from blind text and optional training pairs. No gold or scores are inputs."""

import json
from time import perf_counter, sleep

from . import decomposition, model, retrieval
from .dataset import LANGUAGES, read_json, write_json
from .prompts import build_prompt, first_prompt, second_prompt
from .retry import choose, correct, malformed, revise


def prompts(run, split, blind, ids):
    target = LANGUAGES[run.language]
    settings = run.settings or {}
    pairs, details = retrieval.examples(run, split, blind, ids)
    if run.architecture == "direct":
        texts = {key: build_prompt(blind[key], pairs.get(key, ()), run.prompt_language,
                                   run.prompt_version, target, settings.get("components", ()),
                                   settings.get("layout", "classic")) for key in ids}
    else:
        texts = {key: first_prompt(blind[key], run.architecture, target) for key in ids}
    if settings.get("tokenizer") or run.model == model.MODEL:
        budget = decomposition.STRUCTURED_OUTPUT if run.architecture == "structured" else model.OUTPUT
        model.check_context(list(texts.values()), settings.get("num_predict", budget),
                            context=settings.get("num_ctx", model.CONTEXT))
    return texts, details


def preview(run, blind, texts, details):
    key = next(iter(texts))
    for example in details.get("selections", {}).get(key, {}).get("examples", []):
        print(f"{example['cosine']:.6f}  {example['id']}")
    print(texts[key])
    if run.architecture != "direct":
        print(json.dumps(decomposition.schema_for(run.architecture)))
    if run.architecture == "chained":
        print(second_prompt(blind[key], "<predicted idiom>", "<predicted meaning>", LANGUAGES[run.language]))


def _replace_checkpoint(checkpoint):
    """Retry the same closed file. Leave both versions intact on persistent locks."""
    temp = checkpoint.with_suffix(".tmp")
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 0.8):
        try:
            temp.replace(checkpoint)
            return
        except PermissionError:
            sleep(delay)
    temp.replace(checkpoint)


def _load_checkpoint(checkpoint, texts, initial):
    """Recover a pending replacement only when it extends the saved prefix by one."""
    saved = read_json(checkpoint) if checkpoint.exists() else {}
    temp = checkpoint.with_suffix(".tmp")
    if not temp.exists():
        return saved
    pending = read_json(temp)
    if (not isinstance(pending, dict) or len(pending) != len(saved) + 1
            or list(pending) != list(texts)[:len(pending)]
            or list(pending.items())[:-1] != list(saved.items())):
        raise ValueError(f"Conflicting checkpoint files. Inspect {temp} before resuming.")
    for key, item in pending.items():
        if (item["prompt"] != texts[key] or item["initial"] != initial.get(key)
                or not item["answer"].strip() or not isinstance(item["calls"], list)):
            raise ValueError(f"Invalid pending checkpoint entry for {key} in {temp}")
    _replace_checkpoint(checkpoint)
    return pending


def generate(run, blind, texts, details, cached=None, verbose=False, checkpoint=None):
    """Reuse a compatible zero-shot first pass for refinement, including its original cost."""
    initial, saved = cached or ({}, {})
    durations, retries = [], []
    settings = run.settings or {}
    log = {}
    failures = {}
    target = LANGUAGES[run.language]
    traces = {}
    predictions = []
    completed = _load_checkpoint(checkpoint, texts, initial) if checkpoint else {}
    if completed and set(completed) != set(list(texts)[:len(completed)]):
        raise ValueError("Checkpoint does not match the ordered inputs")

    def request(prompt, step="generate", schema=None):
        if verbose:
            print(prompt)
        start = perf_counter()
        options = settings.copy()
        if step == "candidate" or (step == "retry" and "retry_temperature" in settings):
            options["seed"] = settings.get("seed", 42) + len(log[key]) + 1
            if step == "retry":
                options["temperature"] = settings["retry_temperature"]
        response = model.generate(prompt, run.model, run.ollama_url, schema, settings=options)
        truncated = response.get("done_reason") == "length"
        answer = "" if truncated else response["response"].strip()
        log[key].append(dict(step=step, prompt=prompt, raw=response["response"], truncated=truncated,
                             input_tokens=response["prompt_eval_count"], output_tokens=response.get("eval_count"),
                             seed=options.get("seed"), temperature=options.get("temperature", 0),
                             seconds=perf_counter() - start))
        times = retries if step == "retry" else durations
        times.append(log[key][-1]["seconds"])
        return answer

    for key, prompt in texts.items():
        sentence = blind[key]
        log[key] = []
        reason = None
        if key in completed:
            item = completed[key]
            if item["prompt"] != prompt or item["initial"] != initial.get(key):
                raise ValueError(f"Different prompt or cached first pass at {key}")
            answer = item["answer"]
            reason = item.get("failure")
            log[key] = item["calls"]
            for call in log[key]:
                times = retries if call["step"] == "retry" else durations
                times.append(call["seconds"])
        elif run.architecture != "direct":
            answer, trace = decomposition.predict(sentence, run.architecture, run.ollama_url,
                                                  target, run.model, run.settings)
            traces[key] = trace
            durations.extend(c["seconds"] for c in trace["calls"])
        else:
            answer = initial[key] if initial else request(prompt)
            if settings.get("candidates") == 3:
                candidates = [answer, request(prompt, "candidate"), request(prompt, "candidate")]
                answer = choose(sentence, candidates, target, settings["seed"] + len(predictions), request)
            elif run.retry_strategy in ("idiom", "conservative"):
                answer = correct(run.retry_strategy, sentence, answer, target, run.max_retries, request)
            elif run.max_retries:
                answer = revise(sentence, answer, prompt, run.retry_strategy, run.max_retries,
                                lambda text: request(text, "retry"), target)
        events = traces[key]["calls"] if key in traces else log[key]
        prior = saved.get("failed_predictions", {}).get(key, {})
        truncated = prior.get("truncated", False) or any(
            c.get("truncated") or c.get("done_reason") == "length" for c in events)

        if malformed(answer, target) and not reason:
            if truncated:
                reason = "truncated"
            elif events and events[-1]["step"] == "judge":
                reason = "invalid selection"
            elif answer or any(c["raw"].strip() for c in events if c["step"] != "identify"):
                reason = "invalid format"
            else:
                reason = "empty"
        if reason:
            answer = sentence
            failures[key] = dict(reason=reason, truncated=truncated)
            if key in traces:
                traces[key]["paraphrase"] = answer
        if checkpoint and key not in completed:
            completed[key] = dict(prompt=prompt, initial=initial.get(key), answer=answer,
                                  calls=log[key], failure=reason, truncated=truncated)
            write_json(checkpoint.with_suffix(".tmp"), completed)
            _replace_checkpoint(checkpoint)
        if "selections" in details:
            if initial:
                details["selections"][key] = saved["selections"][key]
            else:
                details["selections"][key]["generation_seconds"] = durations[-1]
        predictions.append({"source_sent_id": key, "prediction": answer})
        if verbose:
            print(key, answer)

    count = len(texts)
    first_seconds = saved.get("avg_seconds", 0) * count
    if settings:
        first_seconds = saved.get("total_inference_seconds", first_seconds)
    seconds = sum(durations) + sum(retries) + first_seconds
    lookup = sum(row["retrieval_seconds"] for row in details.get("selections", {}).values())
    details.update(avg_seconds=round((seconds + lookup) / count, 4),
                   avg_generation_seconds=round(seconds / count, 6),
                   avg_retrieval_seconds=round(lookup / count, 6),
                   actual_retries=len(retries), retry_seconds=round(sum(retries), 4),
                   total_inference_seconds=round(seconds, 6), fallback_count=0,
                   model_calls=len(durations) + len(retries) + len(initial))
    if traces:
        details.update(decomposition.metrics(traces), intermediates=traces)
    details.update(failures=len(failures), failure_pct=round(100 * len(failures) / count, 2),
                   failed_predictions=failures)
    if not traces:
        calls = [c for events in log.values() for c in events]
        details.update(requests=log, executed_calls=len(calls),
                       identification_calls=sum(c["step"] == "identify" for c in calls),
                       judge_calls=sum(c["step"] == "judge" for c in calls),
                       triggered=sum(any(c["step"] == "retry" for c in events) for events in log.values()),
                       fallback_count=len(failures),
                       truncated=sum(c["truncated"] for c in calls) + saved.get("truncated", 0))
        if initial:
            details["first_pass_run_id"] = saved.get("run_id")
            details["first_pass_cache"] = True
    if initial and not durations and not retries:
        for key in ("model_mib", "gpu_mib", "cpu_mib", "gpu_pct", "inference_hardware"):
            details[key] = saved.get(key)
    else:
        details.update(model.model_memory(run.model, run.ollama_url))
        details["inference_hardware"] = model.hardware(details.get("gpu_pct"))
    return predictions, details
