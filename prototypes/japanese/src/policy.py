"""Blind, role-batched inference for the JA/FR optimization study."""
import json
import random
import re
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import diana, model, retry
from .dataset import CACHE, LANGUAGES, digest, read_json, write_json
from .inference import _replace_checkpoint
from .prompts import build_prompt

BANK = CACHE / "requests"


class BudgetExpired(Exception):
    """Stop between requests. Finished responses are already on disk."""


def send(url, api, body):
    """Diana's two technical attempts. Save the actual request and returned content."""
    attempts = []
    for _ in range(2):
        start = monotonic()
        req = Request(f"{url}/api/{api}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=600) as response:
                data = json.load(response)
        except HTTPError as exc:
            if exc.code >= 500:
                raise ConnectionError(f"Ollama returned {exc.code}") from exc
            if exc.code != 400 or body.get("think") is not False:
                raise
            attempts.append(dict(body=body, status=400, seconds=monotonic()-start))
            body = {k: v for k, v in body.items() if k != "think"}
            continue
        except (URLError, TimeoutError) as exc:
            raise ConnectionError(f"Lost {url}") from exc
        answer = data["message"]["content"] if api == "chat" else data["response"]
        attempts.append(dict(body=body, raw=answer, seconds=monotonic()-start,
                             reason=data.get("done_reason"), load_ns=data.get("load_duration"),
                             input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"),
                             thinking_chars=len((data.get("message", data).get("thinking") or ""))))
        if re.sub(r"<think>.*?</think>", "", answer.strip(), flags=re.S).strip():
            break
    return attempts


def response(run, dataset, key, role, number, prompt, deadline, overrides):
    """Cache by actual wire parameters. Extraction and selection can change independently."""
    cfg = run.settings
    name = cfg.get(role + "_model", run.model)
    server = cfg["servers"][name]
    options = {k: cfg[k] for k in model.OPTIONS if k in cfg}
    if role == "expert":
        options.update(cfg.get("generator_options", {}))
    options.update(cfg.get(role + "_options", {}))
    options.update(overrides)
    think = options.pop("think", cfg["think"])
    options = {k: v for k, v in options.items() if v is not None}
    if think and "thinking" not in server["capabilities"]:
        raise ValueError(f"{name} does not advertise thinking support")
    if "thinking" not in server["capabilities"]:
        think = None
    if "num_ctx" in options and options.get("num_predict", 0) >= options["num_ctx"]:
        raise model.ContextError("Requested output leaves no context for input")
    api = cfg.get("api", "chat")
    body = diana.payload(name, prompt, options, think, api)
    identity = digest([dataset, key, run.ollama_url, cfg["ollama_version"], server, api, body, number])
    path = BANK / run.language / identity[:2] / (identity + ".json")
    pending = path.with_suffix(".tmp")
    if not path.exists() and pending.exists():
        try:
            saved = json.loads(pending.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeError):
            saved = None
        if saved and saved[0]["body"] == body and "raw" in saved[-1]:
            _replace_checkpoint(path)
    cached = path.exists()
    if cached:
        attempts = read_json(path)
        if attempts[0]["body"] != body:
            raise ValueError(f"Request cache mismatch: {path}")
    else:
        if monotonic() >= deadline:
            raise BudgetExpired
        attempts = send(run.ollama_url, api, body)
        write_json(pending, attempts)
        _replace_checkpoint(path)
    last = attempts[-1]
    raw = last.get("raw", "")
    text = diana.last_line(raw)
    if cfg.get("extraction") == "strict" and role not in ("judge", "review"):
        text = "" if last.get("reason") == "length" or retry.malformed(raw.strip(), LANGUAGES[run.language]) else raw.strip()
    return text, dict(step=role, cache=identity, cached=cached, attempts=attempts, text=text)


def generate(run, blind, ids, dataset, deadline):
    """Group model calls by role to avoid swapping models for every sentence."""
    start = monotonic()
    cfg = run.settings
    lang = LANGUAGES[run.language]
    source = {k: blind[k] for k in ids}
    logs = {k: [] for k in ids}
    memory = {}

    def batch(role, prompts, number=0, **overrides):
        answers = {}
        name = cfg.get(role + "_model", run.model)
        if prompts and model.tags(run.ollama_url).get(name) != cfg["servers"][name]["digest"]:
            raise RuntimeError(f"Changed or missing model {name}")
        for key, prompt in prompts.items():
            text, event = response(run, dataset, key, role, number, prompt, deadline, overrides)
            logs[key].append(event)
            answers[key] = text
        if any(not logs[k][-1]["cached"] for k in prompts):
            memory[name] = model.model_memory(name, run.ollama_url)
        return answers

    prompts = {k: diana.ONE.format(language=lang, s=s) if run.prompt_version == "diana"
               else build_prompt(s, target=lang) for k, s in source.items()}
    pred = batch("generator", prompts)
    pool = {k: [pred[k]] for k in ids}
    found = {}
    if (run.max_retries and run.retry_strategy != "review") or cfg.get("routing") == "conditional":
        found = batch("identify", {k: diana.IDENT.format(language=lang, s=s) for k, s in source.items()})

    def problem(k):
        why = diana.reason(source[k], pred[k], found[k], lang)
        if run.retry_strategy == "grounded":
            parts = re.split(r"…|\.{3}", found[k])
            if not retry.grounded(parts, source[k]) or not retry.grounded(parts, pred[k]):
                return ""
            why = f'the original expression "{found[k]}" remains.'
        return why

    for n in range(run.max_retries):
        tasks = {}
        if run.retry_strategy == "review":
            critiques = batch("review", {
                k: f"Check this {lang} rewrite for expression removal, accuracy and fluency. "
                   f"Reply OK if acceptable, otherwise state a specific defect on one line.\n"
                   f"Original: {source[k]}\nRewrite: {pred[k]}" for k in ids})
            tasks = {k: retry.REVIEW.format(sentence=source[k], prediction=pred[k], language=lang)
                     + f"\nReviewer feedback: {v}" for k, v in critiques.items() if v and v.upper().strip(".") != "OK"}
        else:
            for k in ids:
                why = problem(k)
                if not why:
                    continue
                tasks[k] = (prompts[k] if run.retry_strategy == "alternative" else
                            diana.RETRY.format(language=lang, s=source[k], p=pred[k], why=why, e=found[k]))
        if not tasks:
            break
        sampling = {"seed": cfg["seed"] + n + 1} if cfg.get("resample") else {}
        for k, candidate in batch("retry", tasks, 0 if sampling else n, **sampling).items():
            pool[k].append(candidate)
            if candidate:
                pred[k] = candidate

    for n in range(1, cfg.get("candidates", 1)):
        settings = dict(seed=cfg["seed"] + n)
        if cfg.get("mixed"):
            settings["temperature"] = (.3, .7, .5, 1.)[n-1]
        for k, text in batch("generator", prompts, **settings).items():
            pool[k].append(text)
    if cfg.get("routing"):
        tasks = {k: prompts[k] for k in ids if cfg["routing"] == "ensemble" or not pred[k] or problem(k)}
        for k, text in batch("expert", tasks).items():
            pool[k].append(text)

    duplicates = invalid_judgments = 0
    order, tasks = {}, {}
    if cfg.get("judge"):
        for k, values in pool.items():
            options = list(dict.fromkeys(x for x in values if x))
            duplicates += sum(bool(x) for x in values) - len(options)
            if len(options) < 2:
                pred[k] = next(iter(options), "")
                continue
            random.Random(f"{cfg['seed']}:{k}").shuffle(options)
            if cfg.get("reverse"):
                options.reverse()
            order[k] = options
            tasks[k] = (f"Choose the best {lang} rewrite. Remove the multiword expression, preserve meaning "
                        "and all other information, register and natural language. Output only its number.\n"
                        f"Original: {source[k]}\n" + "\n".join(f"{i}. {v}" for i, v in enumerate(options, 1)))
        for k, answer in batch("judge", tasks).items():
            if answer in map(str, range(1, len(order[k])+1)):
                pred[k] = order[k][int(answer)-1]
            else:
                invalid_judgments += 1
                pred[k] = pred[k] or order[k][0]

    events = [event for group in logs.values() for event in group]
    attempts = [a for e in events for a in e["attempts"]]
    seconds = sum(a["seconds"] for a in attempts)
    retries = [e for e in events if e["step"] == "retry"]
    failures = [k for k in ids if not pred[k]]
    truncated = sum(a.get("reason") == "length" for a in attempts)
    by_role = {role: sum(len(e["attempts"]) for e in events if e["step"] == role)
               for role in sorted({e["step"] for e in events})}
    details = dict(requests=logs, candidates_by_id=pool, judge_order=order, duplicates=duplicates,
                   invalid_judgments=invalid_judgments, prompts=prompts, failed_ids=failures,
                   model_calls=len(attempts), executed_calls=sum(len(e["attempts"]) for e in events if not e["cached"]),
                   calls_by_role=by_role, retry_seconds=sum(a["seconds"] for e in retries for a in e["attempts"]),
                   actual_retries=len(retries), triggered=sum(any(e["step"] == "retry" for e in group) for group in logs.values()),
                   identification_calls=len(found), judge_calls=len(order), failures=len(failures),
                   failure_pct=100*len(failures)/len(ids), truncated=truncated,
                   truncation_pct=100*truncated/len(attempts), total_inference_seconds=seconds,
                   avg_seconds=seconds/len(ids), inference_wall_seconds=monotonic()-start,
                   load_seconds=sum(a.get("load_ns") or 0 for a in attempts)/1e9,
                   allocations=memory, inference_hardware=model.hardware(memory.get(run.model, {}).get("gpu_pct")),
                   **memory.get(run.model, {}))
    return [dict(source_sent_id=k, prediction=pred[k] or source[k]) for k in ids], details
