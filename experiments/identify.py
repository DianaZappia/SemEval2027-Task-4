import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from data import (
    DEFAULT_DATA_DIR,
    LANGUAGES,
    RESULTS_DIR,
    SPLIT_LANGUAGES,
    blind_path,
    load_blind,
    write_json,
)
from generate import (
    PROGRESS_FILE,
    PROMPTS_DIR,
    THINK_VALUES,
    THINKING,
    check_config,
    load_progress,
)
from ollama_client import OllamaClient, OllamaError
from score import WORD, normalize

EXPRESSION_FILE = "expressions.json"
LIST_MARKER = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
SURROUNDING = " \t\"'“”„«»「」`*.,;:"


def units(text, language):
    words = WORD.findall(normalize(text))
    return Counter("".join(words) if language == "JA" else words)


def occurs(candidate, sentence, language):
    parts = units(candidate, language)
    return bool(parts) and not parts - units(sentence, language)


def parse_candidates(text, sentence, language, limit):
    candidates = []
    for line in THINKING.sub("", text).splitlines():
        candidate = LIST_MARKER.sub("", line).strip(SURROUNDING)
        if occurs(candidate, sentence, language) and candidate not in candidates:
            candidates.append(candidate)
    return candidates[:limit]


def identify(client, config, prompt, language, sentence):
    content = (
        prompt["user"]
        .replace("{language}", LANGUAGES[language])
        .replace("{sentence}", sentence)
    )
    messages = [{"role": "user", "content": content}]
    text = ""
    status = "empty"
    for attempt in range(config["retries"] + 1):
        options = {
            "temperature": config["temperature"],
            "seed": config["seed"] + attempt,
            "num_ctx": config["num_ctx"],
            "num_predict": config["num_predict"],
        }
        try:
            text, _ = client.chat(
                config["model"], messages, options, THINK_VALUES[config["think"]]
            )
        except OllamaError as error:
            if "token repeat limit" not in str(error):
                raise
            status = "repeated"
            continue
        candidates = parse_candidates(text, sentence, language, prompt["candidates"])
        if candidates:
            return candidates, "ok", attempt + 1, text
        status = "not_in_sentence" if text.strip() else "empty"
    return [], status, config["retries"] + 1, text


def run_language(client, config, prompt, data_dir, run_dir, language, limit):
    id_field, sentences = load_blind(blind_path(data_dir, config["split"], language))
    selected = sentences[:limit] if limit else sentences
    language_dir = run_dir / language
    language_dir.mkdir(parents=True, exist_ok=True)
    progress_path = language_dir / PROGRESS_FILE
    done = load_progress(progress_path)
    progress_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in done.values()),
        encoding="utf-8",
    )
    with progress_path.open("a", encoding="utf-8") as progress:
        for identifier, sentence in selected:
            if identifier in done:
                continue
            started = time.monotonic()
            candidates, status, attempts, text = identify(
                client, config, prompt, language, sentence
            )
            row = {
                "id": identifier,
                "expressions": candidates,
                "status": status,
                "attempts": attempts,
                "seconds": round(time.monotonic() - started, 2),
                "output": text,
            }
            progress.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress.flush()
            done[identifier] = row
    completed = [identifier for identifier, _ in sentences if identifier in done]
    write_json(
        language_dir / EXPRESSION_FILE,
        [
            {id_field: identifier, "expressions": done[identifier]["expressions"]}
            for identifier in completed
        ],
    )
    failed = sum(done[identifier]["status"] != "ok" for identifier in completed)
    print(
        f"{language}: {len(completed)}/{len(sentences)} sentences, {failed} not ok",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="identify_ranked")
    parser.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    parser.add_argument("--langs", nargs="+", choices=LANGUAGES, metavar="LANG")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=256)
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
    if "candidates" not in prompt:
        raise ValueError(f"{args.prompt} is not an identification prompt")
    client = OllamaClient(args.url, args.timeout)
    config = {
        "task": "identify",
        "model": args.model,
        "model_digest": client.digest(args.model),
        "ollama_version": client.version(),
        "prompt": args.prompt,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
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
    for language in args.langs or SPLIT_LANGUAGES[args.split]:
        run_language(
            client, config, prompt, args.data_dir, run_dir, language, args.limit
        )


if __name__ == "__main__":
    try:
        main()
    except (OllamaError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
