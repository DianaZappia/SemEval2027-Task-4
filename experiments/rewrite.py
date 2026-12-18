import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    PREDICTION_FILE,
    RESULTS_DIR,
    SPLIT_LANGUAGES,
    blind_path,
    load_blind,
    read_json,
    write_json,
)
from generate import (
    PROGRESS_FILE,
    PROMPTS_DIR,
    THINK_VALUES,
    check_config,
    clean_output,
    load_progress,
)
from identify import EXPRESSION_FILE
from ollama_client import OllamaClient, OllamaError

PLACEHOLDER = re.compile(r"\{(language|sentence|expression|previous|reason)\}")
PREFIX_LENGTH = 5
REUSE_KEYS = (
    "model",
    "model_digest",
    "prompt_sha256",
    "split",
    "temperature",
    "seed",
    "retries",
    "num_ctx",
    "num_predict",
    "think",
)


def simplify(word):
    decomposed = unicodedata.normalize("NFD", word.lower())
    kept = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\W", "", kept)


def contains_expression(expression, text, language):
    if language == "JA":
        target = simplify(expression)
        return bool(target) and target in simplify(text)
    wanted = {simplify(word)[:PREFIX_LENGTH] for word in expression.split()} - {""}
    present = {simplify(word)[:PREFIX_LENGTH] for word in text.split()}
    return bool(wanted) and wanted <= present


def load_expressions(run_dirs, language):
    expressions = {}
    for run_dir in run_dirs:
        path = run_dir / language / EXPRESSION_FILE
        if not path.exists():
            raise ValueError(f"{path} not found")
        for row in read_json(path):
            identifier = row.get("source_sent_id", row.get("sent_id"))
            found = expressions.setdefault(identifier, [])
            if row["expressions"] and row["expressions"][0] not in found:
                found.append(row["expressions"][0])
    return expressions


def kept_expression(expressions, text, language):
    return next(
        (
            expression
            for expression in expressions
            if contains_expression(expression, text, language)
        ),
        None,
    )


def checked_expressions(config, expressions):
    return expressions if config["check"] == "all" else expressions[:1]


def load_reusable(reuse_dirs, config, language, expressions):
    reusable = {}
    for reuse_dir in reuse_dirs or []:
        previous = read_json(reuse_dir / "config.json")
        changed = [key for key in REUSE_KEYS if previous.get(key) != config[key]]
        if changed:
            raise ValueError(f"{reuse_dir.name} differs in: {', '.join(changed)}")
        same_check = previous.get("check", "first") == config["check"]
        progress = load_progress(reuse_dir / language / PROGRESS_FILE)
        for identifier, row in progress.items():
            if identifier in reusable:
                continue
            found = expressions.get(identifier, [])
            earlier = row.get("expressions", [row.get("expression", "")])
            if (earlier[0] if earlier else "") != (found[0] if found else ""):
                continue
            checked = checked_expressions(config, found)
            passes = row["status"] == "ok" and not kept_expression(
                checked, row["prediction"], language
            )
            if (same_check and len(found) <= 1) or passes:
                reusable[identifier] = {**row, "expressions": found, "reused": True}
    return reusable


def fill(template, **values):
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def explain(status, expression):
    if status == "unchanged":
        return "it is identical to the original sentence."
    if status == "expression_kept":
        return f'it still contains the expression "{expression}".'
    return "it is not a single complete sentence."


def rewrite(client, config, prompt, language, sentence, expressions):
    expression = expressions[0] if expressions else ""
    values = {"language": LANGUAGES[language], "sentence": sentence}
    first = fill(
        prompt["user" if expression else "unknown"], expression=expression, **values
    )
    checked = checked_expressions(config, expressions)
    best = ""
    best_status = "empty"
    named = expression
    for attempt in range(config["retries"] + 1):
        content = first
        if best and expression:
            content = fill(
                prompt["retry"],
                previous=best,
                reason=explain(best_status, named),
                expression=named,
                **values,
            )
        options = {
            "temperature": config["temperature"],
            "seed": config["seed"] + attempt,
            "num_ctx": config["num_ctx"],
            "num_predict": config["num_predict"],
        }
        try:
            text, done_reason = client.chat(
                config["model"],
                [{"role": "user", "content": content}],
                options,
                THINK_VALUES[config["think"]],
            )
        except OllamaError as error:
            if "token repeat limit" not in str(error):
                raise
            if not best:
                best_status = "repeated"
            continue
        prediction, status = clean_output(text, sentence)
        if done_reason == "length":
            if not best:
                best_status = "truncated"
            continue
        kept = kept_expression(checked, prediction, language) if status == "ok" else None
        if kept:
            status = "expression_kept"
        if status == "ok":
            return prediction, status, attempt + 1
        if prediction:
            best, best_status, named = prediction, status, kept or expression
    return best or sentence, best_status, config["retries"] + 1


def run_language(client, config, prompt, expressions, args, run_dir, language):
    id_field, sentences = load_blind(
        blind_path(args.data_dir, config["split"], language)
    )
    selected = sentences[: args.limit] if args.limit else sentences
    language_dir = run_dir / language
    language_dir.mkdir(parents=True, exist_ok=True)
    progress_path = language_dir / PROGRESS_FILE
    done = {
        **load_reusable(args.reuse, config, language, expressions),
        **load_progress(progress_path),
    }
    progress_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in done.values()),
        encoding="utf-8",
    )
    with progress_path.open("a", encoding="utf-8") as progress:
        for identifier, sentence in selected:
            if identifier in done:
                continue
            started = time.monotonic()
            found = expressions.get(identifier, [])
            prediction, status, attempts = rewrite(
                client, config, prompt, language, sentence, found
            )
            row = {
                "id": identifier,
                "expressions": found,
                "prediction": prediction,
                "status": status,
                "attempts": attempts,
                "seconds": round(time.monotonic() - started, 2),
            }
            progress.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress.flush()
            done[identifier] = row
    completed = [identifier for identifier, _ in sentences if identifier in done]
    write_json(
        language_dir / PREDICTION_FILE,
        [
            {id_field: identifier, "prediction": done[identifier]["prediction"]}
            for identifier in completed
        ],
    )
    counts = Counter(done[identifier]["status"] for identifier in completed)
    unknown = sum(
        not done[identifier].get("expressions", done[identifier].get("expression"))
        for identifier in completed
    )
    reused = sum(bool(done[identifier].get("reused")) for identifier in completed)
    print(
        f"{language}: {len(completed)}/{len(sentences)} sentences, "
        f"{dict(counts)}, {unknown} without expression, {reused} reused",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expressions", type=Path, nargs="+", required=True)
    parser.add_argument("--prompt", default="rewrite_guided")
    parser.add_argument("--check", choices=["all", "first"], default="all")
    parser.add_argument("--reuse", type=Path, nargs="+")
    parser.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    parser.add_argument("--langs", nargs="+", choices=LANGUAGES, metavar="LANG")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=1500)
    parser.add_argument("--think", choices=THINK_VALUES, default="default")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", args.run):
        parser.error("--run accepts letters, digits, dots, hyphens and underscores")
    if args.limit < 0 or args.retries < 0:
        parser.error("--limit and --retries must not be negative")
    return args


def main():
    args = parse_args()
    prompt_text = (PROMPTS_DIR / f"{args.prompt}.json").read_text(encoding="utf-8")
    prompt = json.loads(prompt_text)
    if "retry" not in prompt:
        raise ValueError(f"{args.prompt} is not a rewriting prompt")
    languages = args.langs or SPLIT_LANGUAGES[args.split]
    expressions = {}
    for language in SPLIT_LANGUAGES[args.split]:
        try:
            expressions[language] = load_expressions(args.expressions, language)
        except ValueError:
            if language in languages:
                raise
    digest = hashlib.sha256(
        json.dumps(expressions, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    client = OllamaClient(args.url, args.timeout)
    config = {
        "task": "rewrite",
        "model": args.model,
        "model_digest": client.digest(args.model),
        "ollama_version": client.version(),
        "prompt": args.prompt,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "expressions": [run_dir.resolve().name for run_dir in args.expressions],
        "expressions_sha256": digest,
        "check": args.check,
        "split": args.split,
        "temperature": args.temperature,
        "seed": args.seed,
        "retries": args.retries,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "think": args.think,
    }
    run_dir = args.results_dir / args.run
    check_config(run_dir / "config.json", config)
    for language in languages:
        run_language(
            client, config, prompt, expressions[language], args, run_dir, language
        )


if __name__ == "__main__":
    try:
        main()
    except (OllamaError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
