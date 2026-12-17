"""Run a Par-PARSEME configuration or comparison from the repository root."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from .experiments import MODELS, STAGES, Run, plan
from .src import decomposition, evaluation, inference, model, policy, results
from .src.dataset import DEFAULT_DATA, LANGUAGES, digest, read_json, write_json
from .src.preprocessing import full_split, prepare, released_inputs, validation_inputs
from .src.prompts import COMPONENTS, TERMS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", type=str.upper, choices=LANGUAGES, default="JA")
    parser.add_argument("--scope", choices=("validation", "full", "crossval"), default="validation")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default=model.MODEL)
    parser.add_argument("--ollama-url", type=model.endpoint, default=model.LOCAL)
    parser.add_argument("--experiment", choices=STAGES, default="single")
    parser.add_argument("--models", nargs="+", help="Sequential list for --experiment models")
    parser.add_argument("--prompt-lang", choices=("en", "ja"), default="en")
    parser.add_argument("--prompt", choices=("original", "generalized", *TERMS), default="original")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--selection", choices=("random", "similarity"), default="random")
    parser.add_argument("--architecture", choices=("direct", "structured", "chained"), default="direct")
    parser.add_argument("--retry", choices=("none", "conditional", "refine", "idiom", "conservative"), default="none")
    parser.add_argument("--components", nargs="+", choices=COMPONENTS)
    parser.add_argument("--layout", choices=("classic", "numbered"))
    parser.add_argument("--candidates", type=int, choices=(1, 3))
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--generation-seed", type=int)
    parser.add_argument("--context", dest="num_ctx", type=int)
    parser.add_argument("--output-tokens", dest="num_predict", type=int)
    parser.add_argument("--top-k", type=int)
    for name in ("temperature", "retry-temperature", "top-p", "repeat-penalty"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--max-retries", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, help="Fresh prediction file for an explicit repeat")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Split preparation only")
    parser.add_argument("--fraction", type=float, default=0.2, help="Split preparation only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--diagnose", type=Path)
    mode.add_argument("--show", type=Path)
    args = parser.parse_args(argv)
    if args.scope != "validation" and (args.limit is not None or args.experiment == "split"):
        parser.error("--limit and --experiment split require validation scope")
    if args.scope == "full" and (args.shots or args.experiment in ("shots", "similarity")):
        parser.error("Full evaluation forbids demonstrations. Use --scope crossval.")
    if args.models and args.experiment != "models":
        parser.error("--models requires --experiment models")
    if args.selection == "similarity" and not args.shots:
        parser.error("Choose --shots K or use --experiment similarity")
    if (args.seed, args.fraction) != (42, 0.2) and args.experiment != "split":
        parser.error("--seed and --fraction are split preparation options")
    if bool(args.max_retries) != (args.retry != "none"):
        parser.error("Use --retry conditional|refine with --max-retries 1|2")
    if args.shots < 0:
        parser.error("Shots must be nonnegative")
    if args.retry_temperature is not None and not args.max_retries:
        parser.error("--retry-temperature requires a retry strategy")
    if args.candidates == 3 and (args.max_retries or args.generation_seed is None):
        parser.error("Three candidates require --generation-seed and no retries")
    if (args.components or args.layout or args.candidates) and (
            args.architecture != "direct" or args.prompt_lang != "en" or args.experiment == "decomposition"):
        parser.error("Prompt components and candidate selection require direct English instructions")
    if args.prompt_lang == "ja" and (args.language != "JA" or args.prompt != "original" or args.max_retries):
        parser.error("Japanese instructions are only available for the original JA prompt")
    if args.architecture != "direct" and (args.shots or args.max_retries or args.prompt != "original"
                                          or args.prompt_lang != "en"):
        parser.error("Decomposition uses the original English control without examples or retries")
    if args.experiment != "single" and (args.shots or args.max_retries or args.output or args.prompt != "original"
                                        or args.prompt_lang != "en" or args.architecture != "direct"):
        parser.error("Experiment grids set their own prompt and strategy. Use single for custom runs.")
    return args


def decoding(args):
    names = (*model.OPTIONS, "retry_temperature", "components", "layout", "candidates", "think")
    values = dict(vars(args), seed=args.generation_seed)
    options = {k: values[k] for k in names if values[k] is not None}
    if not options and args.retry not in ("idiom", "conservative"):
        return None
    return options


def show(path, language, blind):
    if language == "JA":
        from pykakasi import kakasi
        converter = kakasi()
    for row in read_json(path):
        for text in (blind[row["source_sent_id"]], row["prediction"]):
            print(text)
            if language == "JA":
                print(" ".join(part["hepburn"] for part in converter.convert(text)))


def full_cache(run, split, blind, ids, rows):
    """Fold membership cannot affect a prompt without demonstrations."""
    if "folds" in split and not run.shots:
        full = full_split(blind, split["train_file_sha256"])
        dataset = digest([full, blind])
        path, _ = results.lookup(run, dataset, ids, rows)
        if path.exists():
            return path, dataset


def first_pass(run, dataset, ids, rows, tools, split, blind):
    """Reuse only a validated first pass for the same endpoint and prompt."""
    path, _ = results.lookup(run.control(), dataset, ids, rows)
    if not path.exists():
        cached = full_cache(run.control(), split, blind, ids, rows)
        if not cached:
            return None
        path, dataset = cached
    info = results.metadata(path, run.control(), dataset, ids)
    predictions = read_json(path)
    evaluation.validate_predictions(predictions, ids, tools)
    if info.get("avg_seconds") is not None:
        answers = {r["source_sent_id"]: r["prediction"] for r in predictions}
        # Retries must see the actual first response, even if standalone scoring used the source.
        for key in info.get("failed_predictions", {}):
            call = info["requests"][key][0]
            answers[key] = "" if call["truncated"] else call["raw"].strip()
        return answers, info


def generate(run, args, split, blind, ids, dataset, rows, checkpoint):
    """Build prompts from blind inputs and any permitted training examples."""
    if run.architecture == "roles":
        predictions, details = policy.generate(run, blind, ids, dataset, args.deadline)
        parameters = run.settings
    else:
        texts, details = inference.prompts(run, split, blind, ids)
        cached = None
        if run.max_retries:
            cached = first_pass(run, dataset, ids, rows, args.data_dir / "tools", split, blind)
        predictions, details = inference.generate(run, blind, texts, details, cached, args.verbose, checkpoint)
        details["prompts"] = texts
        parameters = {k: run.settings[k] for k in (*model.OPTIONS, "think") if k in run.settings}
        limit = decomposition.STRUCTURED_OUTPUT if run.architecture == "structured" else model.OUTPUT
        parameters.setdefault("num_predict", limit)
    info = dict(asdict(run), **details, sentences=len(ids), parameters=parameters,
                ids=ids, train_file_sha256=split["train_file_sha256"])
    return predictions, info


def execute(run, args, split, blind, ids, dataset, rows):
    """Cache lookup → blind prompts → inference → official scoring → CSV."""
    path, previous = results.lookup(run, dataset, ids, rows)
    print(run.model, run.prompt_version, run.architecture, run.shots, run.selection_strategy,
          run.retry_strategy, run.max_retries)
    if args.output:
        path, previous = args.output, None
        if path.exists() or path.with_suffix(".meta.json").exists():
            raise ValueError(f"Output already exists: {path}")
    if args.preview:
        texts, details = inference.prompts(run, split, blind, ids)
        return inference.preview(run, blind, texts, details)
    if previous:
        results.metadata(path, run, dataset, ids)
        evaluation.validate_predictions(read_json(path), ids, args.data_dir / "tools")
        print("Reusing", previous["gated_bertscore"], path)
        return previous
    source = None
    if not path.exists() and not args.output:
        source = full_cache(run, split, blind, ids, rows)
    if args.dry_run:
        if source:
            return print("Reuse full predictions", source[0])
        print("Evaluate" if path.exists() else "Generate and evaluate", path)
        return

    data = args.data_dir
    checkpoint = None
    if path.exists():
        info = results.metadata(path, run, dataset, ids)
    elif source:
        original, fingerprint = source
        info = results.metadata(original, run, fingerprint, ids)
        predictions = read_json(original)
        info["reused_from"] = original.as_posix()
        info["executed_calls"] = 0
    else:
        if run.architecture == "direct" and not args.output:
            checkpoint = path.with_suffix(".partial.json")
        predictions, info = generate(run, args, split, blind, ids, dataset, rows, checkpoint)
    if not path.exists():
        evaluation.validate_predictions(predictions, ids, data / "tools")
        info.update(scope=args.scope, dataset=dataset, run_id=results.run_id(run, dataset, ids),
                    predictions_hash=digest(predictions))
        write_json(path.with_suffix(".meta.json"), info)
        temp = path.with_suffix(".writing")
        write_json(temp, predictions)
        temp.replace(path)
        if checkpoint:
            checkpoint.unlink(missing_ok=True)
    scores = evaluation.evaluate(data, run.language, split, ids, path, items=bool(run.settings))
    results.report(info, scores, path)
    print(scores, "seconds/input:", info["avg_seconds"], path)
    return results.history()[-1]


def configure(run: Run, args) -> Run | None:
    """Resolve the current model digest before looking up any inference cache."""
    if args.preview:
        return run
    try:
        settings = model.configured(run.model, run.ollama_url, run.settings or {})
    except ConnectionError as error:
        raise RuntimeError(str(error)) from error
    except ValueError as error:
        if args.experiment == "models":
            print(f"Skipping {run.model} at {run.ollama_url}. {error}")
            return None
        raise RuntimeError(str(error)) from error
    return replace(run, settings=settings)


def main(argv=None):
    args = parse_args(argv)
    data, lang, stage = args.data_dir, args.language, args.experiment
    if stage == "split":
        if args.dry_run or args.preview:
            return print("Prepare", lang, "split", args.seed, args.fraction)
        return prepare(data, lang, args.seed, args.fraction)
    if args.scope == "validation":
        split, blind = validation_inputs(data, lang)
    else:
        print(lang, args.scope, "evaluation on the released training corpus")
        demos = args.shots or stage in ("shots", "similarity")
        split, blind = released_inputs(data, lang, args.scope, demos, save=not args.dry_run)
    dataset = digest([split, blind])
    ids = split["validation"]
    if args.limit is not None and not 1 <= args.limit <= len(ids):
        raise ValueError(f"Limit must be between 1 and {len(ids)}")
    if args.show:
        return show(args.show, lang, blind)
    if args.diagnose:
        return evaluation.diagnose(data, lang, split, args.diagnose)
    if args.evaluate or stage == "baseline":
        path = args.evaluate or data / "baseline-results" / lang / "test.system.json"
        if args.dry_run or args.preview:
            return print(path)
        print(evaluation.evaluate(data, lang, split, ids[:args.limit], path, not args.evaluate))
        return

    ids = ids[:args.limit]
    base = Run(language=lang, model=args.model, ollama_url=args.ollama_url,
               prompt_language=args.prompt_lang, prompt_version=args.prompt, shots=args.shots,
               selection_strategy=args.selection if args.shots else "none", architecture=args.architecture,
               retry_strategy=args.retry, max_retries=args.max_retries, settings=decoding(args))
    if stage != "models":
        base = configure(base, args)
    rows = results.history()
    winner = "original" if args.scope != "validation" else None
    if stage in ("shots", "retries") and not winner:
        controls = plan("prompts", base)
        scores = [results.lookup(c, dataset, ids, rows)[1] for c in controls]
        if all(scores):
            winner = max(scores, key=lambda row: float(row["gated_bertscore"]))["prompt_version"]
    print(lang, base.ollama_url, len(ids), "sentences")
    for run in plan(stage, base, args.models or MODELS, winner):
        if stage == "models":
            run = configure(run, args)
            if run is None:
                continue
        try:
            execute(run, args, split, blind, ids, dataset, rows)
        except model.ContextError as error:
            if stage not in ("shots", "similarity"):
                raise
            print(f"Skipping {run.shots} shots: {error}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
