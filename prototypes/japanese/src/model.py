"""Generate text through Ollama."""

import json
import os
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from . import GENERATION_ALIASES
from .dataset import CACHE, digest

LOCAL = "http://localhost:11434"
MODEL = "qwen2.5:7b"
CONTEXT = 2048
OUTPUT = 192
TEMPERATURE = 0
THINK = False


def endpoint(value: str) -> str:
    url = urlsplit(value.strip())
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or url.path.strip("/")):
        raise ValueError("Expected an Ollama base URL such as http://localhost:11435")
    host = "localhost" if url.hostname == "127.0.0.1" else url.hostname
    if ":" in host:
        host = f"[{host}]"
    return f"{url.scheme}://{host}" + (f":{url.port}" if url.port else "")


def tags(url):
    try:
        with urlopen(f"{url}/api/tags", timeout=10) as response:
            return {item["name"]: item.get("digest") for item in json.load(response)["models"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ConnectionError(f"Cannot read models from {url}. Check Ollama and any SSH tunnel: {error}") from error


def describe(url, name):
    request = Request(url + "/api/show", json.dumps({"model": name}).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=15) as response:
        info = json.load(response)
    metadata = info["model_info"]
    family = metadata["general.architecture"]
    return dict(capabilities=info.get("capabilities", []), parameters=info.get("parameters"),
                context=metadata.get(f"{family}.context_length"), family=family)


def hardware(gpu_pct) -> str:
    if gpu_pct in (None, ""):
        return "Allocation unknown"
    if gpu_pct in ("0", "0.0", 0):
        return "CPU only"
    return os.getenv("OLLAMA_HARDWARE", "GPU" if gpu_pct == 100 else "CPU + GPU")


class ContextError(ValueError):
    """A configuration cannot fit all inputs with the generation budget."""


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer

    path = CACHE / "qwen2.5-tokenizer.json"
    if not path.exists():
        raise RuntimeError(f"Missing {path}. See the tokenizer setup in the Japanese README.")
    return Tokenizer.from_file(str(path))


def check_context(prompts: list[str], output=OUTPUT, verbose=True, context=CONTEXT) -> None:
    """Preflight Qwen2.5 prompts locally, reserving room for chat formatting."""
    longest = max(len(item.ids) for item in tokenizer().encode_batch(prompts))
    required = longest + 64 + output
    if verbose:
        print(f"Longest input: {longest} tokens + 64 template allowance + {output} output")
    if required > context:
        raise ContextError(f"Requires {required} tokens including allowances, limit {context}")


OPTIONS = ("temperature", "top_p", "top_k", "repeat_penalty", "seed", "num_ctx", "num_predict")


def generate(prompt: str, model: str, ollama_url: str, schema=None, output=OUTPUT, settings=None) -> dict:
    settings = settings or {}
    options = dict(temperature=TEMPERATURE, num_ctx=CONTEXT, num_predict=output)
    options.update({k: settings[k] for k in OPTIONS if k in settings})
    payload = {"model": model, "prompt": prompt, "stream": False, "think": settings.get("think", THINK),
               "truncate": False, "shift": False,
               "options": options}
    if settings.get("tokenizer") == "qwen2.5":
        check_context([prompt], options["num_predict"], False, options["num_ctx"])
    if schema is not None:
        payload["format"] = schema
    request = Request(f"{ollama_url}/api/generate",
                      data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code < 500:
            raise ValueError(f"Ollama rejected request: {error.read(500)!r}") from error
        raise ConnectionError(str(error)) from error
    except (URLError, TimeoutError) as error:
        raise ConnectionError(f"Ollama request failed for {model} at {ollama_url}: {error}") from error
    if result["prompt_eval_count"] + options["num_predict"] > options["num_ctx"]:
        raise ContextError("Ollama prompt exceeds the reserved input budget")
    return result


def model_memory(model: str, ollama_url: str = LOCAL) -> dict:
    """Snapshot Ollama's resident model allocation after generation."""
    try:
        with urlopen(f"{ollama_url}/api/ps", timeout=5) as response:
            for item in json.load(response)["models"]:
                if item["name"] == model and item["size"]:
                    total, gpu = item["size"], item["size_vram"]
                    return dict(model_mib=round(total / 2**20), gpu_mib=round(gpu / 2**20),
                                cpu_mib=round((total - gpu) / 2**20),
                                gpu_pct=round(100 * gpu / total, 1))
    except (OSError, KeyError, ValueError):
        pass
    return {}


@lru_cache(maxsize=1)
def generation_revision():
    folder = Path(__file__).parent
    revision = digest([(folder / f"{module}.py").read_text(encoding="utf8")
                       for module in ("prompts", "inference", "retry", "retrieval", "decomposition", "model")])
    return GENERATION_ALIASES.get(revision, revision)


def configured(name, url, overrides, offline=False):
    """Only explicit decoding experiments opt into versioned generation settings."""
    settings = dict(temperature=TEMPERATURE, num_ctx=CONTEXT, think=THINK, revision=generation_revision())
    settings.update(overrides)
    if name.split(":")[0] == "qwen2.5":
        settings["tokenizer"] = "qwen2.5"
    if not offline:
        if settings["think"] and "thinking" not in describe(url, name)["capabilities"]:
            raise ValueError(f"{name} does not advertise thinking support")
        version = tags(url).get(name)
        if not version:
            raise ValueError(f"Missing model or digest for {name} on {url}")
        settings["model_digest"] = version
    return settings
