import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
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
from ollama_client import OllamaClient, OllamaError

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PROGRESS_FILE = "progress.jsonl"
THINK_VALUES = {"default": None, "off": False, "on": True}
QUOTES = {'"': '"', "“": "”", "«": "»", "「": "」", "„": "”"}
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return "".join(character for character in text if character.isalnum())


def clean_output(text, source):
    lines = [line.strip() for line in THINKING.sub("", text).splitlines()]
    lines = [line for line in lines if line]
    if len(lines) > 1 and lines[0].endswith(":"):
        lines = lines[1:]
    if not lines:
        return "", "empty"
    prediction = lines[0]
    closing = QUOTES.get(prediction[0])
    if len(prediction) > 1 and prediction[-1] == closing and source[0] != prediction[0]:
        prediction = prediction[1:-1].strip()
    if len(lines) > 1:
        return prediction, "multiple_lines"
    if not normalize(prediction):
        return "", "empty"
    if normalize(prediction) == normalize(source):
        return prediction, "unchanged"
    return prediction, "ok"


def build_messages(prompt, language, sentence):
    return [
        {
            "role": role,
            "content": prompt[role]
            .replace("{language}", LANGUAGES[language])
            .replace("{sentence}", sentence),
        }
        for role in ("system", "user")
    ]


def paraphrase(client, config, messages, source):
    best = ""
    status = "empty"
    for attempt in range(config["retries"] + 1):
        options = {
            "temperature": config["temperature"],
            "seed": config["seed"] + attempt,
            "num_ctx": config["num_ctx"],
            "num_predict": config["num_predict"],
        }
        try:
            text, done_reason = client.chat(
                config["model"], messages, options, THINK_VALUES[config["think"]]
            )
        except OllamaError as error:
            if "token repeat limit" not in str(error):
                raise
            status = "repeated"
            continue
        prediction, status = clean_output(text, source)
        if done_reason == "length":
            status = "truncated"
        if status == "ok":
            return prediction, status, attempt + 1
        if prediction and status != "truncated":
            best = prediction
    return best or source, status, config["retries"] + 1


def load_progress(path):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[row["id"]] = row
    return rows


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
        for index, (identifier, sentence) in enumerate(selected, 1):
            if identifier in done:
                continue
            started = time.monotonic()
            messages = build_messages(prompt, language, sentence)
            prediction, status, attempts = paraphrase(client, config, messages, sentence)
            row = {
                "id": identifier,
                "prediction": prediction,
                "status": status,
                "attempts": attempts,
                "seconds": round(time.monotonic() - started, 2),
            }
            progress.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress.flush()
            done[identifier] = row
            print(f"{language} {index}/{len(selected)} {status}", flush=True)
    completed = [identifier for identifier, _ in sentences if identifier in done]
    write_json(
        language_dir / PREDICTION_FILE,
        [
            {id_field: identifier, "prediction": done[identifier]["prediction"]}
            for identifier in completed
        ],
    )
    failed = sum(done[identifier]["status"] != "ok" for identifier in completed)
    print(f"{language}: {len(completed)}/{len(sentences)} sentences, {failed} not ok")


def check_config(path, config):
    if not path.exists():
        write_json(path, config)
        return
    previous = read_json(path)
    changed = [key for key in config if previous.get(key) != config[key]]
    if changed:
        raise ValueError(
            f"{path.parent.name} already exists with different settings: "
            f"{', '.join(changed)}. Choose another --run name."
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="zero_shot")
    parser.add_argument("--split", choices=SPLIT_LANGUAGES, default="train")
    parser.add_argument("--langs", nargs="+", choices=LANGUAGES, metavar="LANG")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=2048)
    parser.add_argument("--think", choices=THINK_VALUES, default="default")
    parser.add_argument("--timeout", type=int, default=600)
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
    client = OllamaClient(args.url, args.timeout)
    config = {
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
            client,
            config,
            json.loads(prompt_text),
            args.data_dir,
            run_dir,
            language,
            args.limit,
        )


if __name__ == "__main__":
    try:
        main()
    except (OllamaError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
