"""Index validated historical runs and keep new caches tied to their inputs."""

import csv
from dataclasses import asdict
from pathlib import Path

from . import retrieval
from .dataset import CACHE, RESULTS, digest, read_json
from .decomposition import STRUCTURED_OUTPUT
from .model import CONTEXT, LOCAL, OUTPUT, TEMPERATURE, THINK

CSV = RESULTS / "experiments.csv"
# Fingerprint of the original manifest and blind inputs, before run IDs were recorded.
LEGACY_JA = "e1e803b3721e63efb3ef74a64afc2b8aef8d0810696ee1069698f09ca51fc2d9"
PARAMETERS = dict(temperature=TEMPERATURE, context=CONTEXT, output=OUTPUT, think=THINK,
                  seed=retrieval.SEED, structured_output=STRUCTURED_OUTPUT, prompt_revision=1)


def run_id(run, dataset, ids):
    config = asdict(run)
    if not run.settings:
        config.pop("settings")
    key = [config, dataset, ids, PARAMETERS]
    if run.selection_strategy == "similarity":
        key.extend([retrieval.MODEL, retrieval.REVISION])
    return digest(key)


def history():
    if not CSV.exists():
        return []
    with CSV.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def matches(row, run, dataset, ids):
    if row.get("run_id"):
        return row["run_id"] == run_id(run, dataset, ids)
    if run.settings or run.language != "JA" or dataset != LEGACY_JA or row["sentences"] != str(len(ids)):
        return False
    if PARAMETERS != dict(temperature=0, context=2048, output=192, think=False, seed=42,
                          structured_output=320, prompt_revision=1):
        return False
    legacy = asdict(run)
    legacy.pop("language")
    legacy.pop("settings")
    if run.max_retries:
        legacy["architecture"] = run.retry_strategy
    if run.selection_strategy == "similarity" and row["embedding_revision"] != retrieval.REVISION:
        return False
    return all(row[k] == str(v) for k, v in legacy.items())


def lookup(run, dataset, ids, rows):
    """Find a matching CSV record or a prediction saved before scoring finished."""
    for row in reversed(rows):
        if row.get("gated_bertscore") and row.get("removal_pct") and matches(row, run, dataset, ids):
            return Path(row["predictions"]), row
    folder = CACHE / run.language / run.architecture
    return folder / f"{run_id(run, dataset, ids)[:24]}.system.json", None


def metadata(path, run, dataset, ids):
    if not path.is_file():
        raise ValueError(f"Missing prediction file: {path}")
    info = read_json(path.with_suffix(".meta.json"))
    if info.get("language", "JA") != run.language or info.get("dataset", LEGACY_JA) != dataset:
        raise ValueError(f"Wrong language or dataset for {path}")
    if info.get("ollama_url", LOCAL) != run.ollama_url or info.get("model") != run.model:
        raise ValueError(f"Wrong endpoint or model for {path}")
    if (run.settings or info.get("run_id")) and info.get("run_id") != run_id(run, dataset, ids):
        raise ValueError(f"Configuration mismatch for {path}")
    if info.get("ids", ids) != ids:
        raise ValueError(f"Evaluation IDs differ for {path}")
    if "predictions_hash" in info and digest(read_json(path)) != info["predictions_hash"]:
        raise ValueError(f"Predictions changed since scoring: {path}")
    return info


def report(info, scores, path):
    """Append one compact row. Prompts, examples and raw outputs stay in the sidecar."""
    rows = history()
    fields = list(rows[0]) if rows else DEFAULT_FIELDS.split()
    settings = info.get("settings") or {}
    columns = """language run_id scope model_digest temperature top_p top_k repeat_penalty seed
                 num_ctx num_predict think components layout retry_temperature candidates
                 triggered identification_calls judge_calls truncated failures failure_pct executed_calls""".split()
    extra = [key for key in columns if key not in fields]
    if extra and rows:
        temp = CSV.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields + extra)
            writer.writeheader()
            for row in rows:
                writer.writerow({"language": "JA", "scope": "validation", **row})
        temp.replace(CSV)
    with CSV.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + extra, extrasaction="ignore")
        if not stream.tell():
            writer.writeheader()
        writer.writerow({"scope": "validation", **info, **settings, **settings.get("generator_options", {}),
                         **scores, "predictions": path.as_posix()})


DEFAULT_FIELDS = """model prompt_language shots avg_seconds sentences gated_bertscore removed not_removed
removal_pct entropy variety balance diversity_backend predictions model_mib gpu_mib cpu_mib gpu_pct
prompt_version retry_strategy max_retries actual_retries retry_seconds ollama_url inference_hardware
selection_strategy embedding_model embedding_revision avg_generation_seconds avg_retrieval_seconds
retrieval_setup_seconds architecture model_calls total_inference_seconds parse_success_pct
substring_match_pct fallback_count"""
