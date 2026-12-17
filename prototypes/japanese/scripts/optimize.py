"""Sequential, zero-demonstration JA/FR development. No generation without --run."""
import argparse
import hashlib
import json
import logging
import os
import statistics
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from . import campaign
from .. import main
from ..experiments import Run
from ..src import diana, evaluation, inference, model, policy, results
from ..src.dataset import DEFAULT_DATA, RESULTS, digest, read_json, write_json
from ..src.preprocessing import released_inputs

PHASES = ("reference", "ablate", "retry", "decode", "interact", "select", "transfer", "route")
ROOT = RESULTS / "optimization"
LANGS = campaign.LANGS
REFERENCE = dict(temperature=.01, seed=42, num_predict=1500, think=False, prompt="diana", retry="diana", limit=2)
# Screen a few values first. Expand only axes with positive evidence.
AXES = {
    "temperature": ([0., .3, .7, 1.], [.01, .1, .5, .9, 1.2, 1.5]),
    "num_predict": ([192, 512], [128, 256, 1500]),
    "top_p": ([.8, .95, 1.], [.7, .9]),
    "top_k": ([20, 80], [10, 40]),
    "repeat_penalty": ([1., 1.1, 1.2], [1.05, 1.15]),
    "think": ([False, True], []),
}


def preflight(args):
    if evaluation.find_spec("diversutils") is not None:
        raise RuntimeError("The study requires the existing portable scorer for paired per-ID F1.")
    with urlopen(args.endpoint + "/api/version", timeout=10) as stream:
        version = json.load(stream)["version"]
    tags = model.tags(args.endpoint)
    servers = {}
    for name in dict.fromkeys([args.model, *args.alternatives]):
        if not tags.get(name):
            raise ValueError(f"{name} missing from {args.endpoint}")
        servers[name] = dict(model.describe(args.endpoint, name), digest=tags[name])
    data = {}
    for lang, count in LANGS.items():
        split, blind = released_inputs(DEFAULT_DATA, lang, "full", save=False)
        if len(blind) != count:
            raise ValueError(f"Unexpected {lang} ID count")
        data[lang] = digest([split, blind])
    files = [Path(p.__file__) for p in (policy, diana, evaluation)] + [
        Path(evaluation.__file__).with_name("portable.py"), DEFAULT_DATA / "tools/evaluate.py"]
    return dict(data=data, endpoint=args.endpoint, version=version, servers=servers,
                revision=digest([model.generation_revision(), *[p.read_text(encoding="utf8") for p in files]]))


def artifacts(path):
    files = [path, path.with_suffix(".meta.json"), path.with_suffix(".scores.json")]
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]


def evaluate_config(config, signature, deadline):
    """Reuse the existing full-scope lookup, prediction writer, scorer and CSV."""
    options = dict(config)
    name = options.pop("model")
    prompt = options.pop("prompt")
    limit = options.pop("limit")
    retry = options.pop("retry")
    models = {name, *(v for k, v in options.items() if k.endswith("_model"))}
    servers = {k: signature["servers"][k] for k in models}
    options.update(servers=servers, model_digest=servers[name]["digest"],
                   revision=signature["revision"], ollama_version=signature["version"])
    rows = {}
    for lang, count in LANGS.items():
        if time.monotonic() >= deadline:
            raise policy.BudgetExpired
        split, blind = released_inputs(DEFAULT_DATA, lang, "full", save=False)
        data = signature["data"][lang]
        ids = split["validation"]
        if digest([split, blind]) != data:
            raise ValueError("Corpus changed mid-study")
        run = Run(language=lang, model=name, ollama_url=signature["endpoint"], architecture="roles",
                  prompt_version=prompt, retry_strategy=retry, max_retries=limit, settings=options)
        cli = main.parse_args(["--language", lang, "--scope", "full"])
        cli.deadline = deadline
        start = time.monotonic()
        row = main.execute(run, cli, split, blind, ids, data, results.history())
        path = Path(row["predictions"])
        info = results.metadata(path, run, data, ids)
        evaluation.validate_predictions(read_json(path), ids, DEFAULT_DATA / "tools")
        scores = read_json(path.with_suffix(".scores.json"))
        if info["ids"] != ids or int(row["sentences"]) != count or set(scores) != set(ids):
            raise ValueError("Missing or incompatible predictions")
        passed = [v for v in scores.values() if v > 0]
        if len(passed) != int(row["removed"]) or abs(100*statistics.mean(scores.values()) - float(row["gated_bertscore"])) > .0051:
            raise ValueError("Incompatible per-ID scores")
        rows[lang] = dict(row, wall_seconds=time.monotonic()-start, calls_per_input=int(row["model_calls"])/count,
                          passing_f1=100*statistics.mean(passed) if passed else None, artifacts=artifacts(path),
                          **{k: info[k] for k in ("duplicates", "invalid_judgments", "inference_wall_seconds",
                                                  "load_seconds", "truncation_pct", "allocations", "calls_by_role")})
    return rows


def paired(trials):
    """Resample IDs within languages, keeping all seed pairs for an ID together."""
    rng = np.random.default_rng(42)
    boot = np.zeros(4000)
    for lang in LANGS:
        differences = []
        for before, after in trials:
            paths = [Path(x["rows"][lang]["predictions"]).with_suffix(".scores.json") for x in (before, after)]
            a, b = map(read_json, paths)
            if a.keys() != b.keys() or len(a) != LANGS[lang]:
                raise ValueError("Pairing requires complete matching IDs")
            differences.append([b[k]-a[k] for k in sorted(a)])
        delta = np.mean(differences, axis=0)
        boot += 50 * rng.choice(delta, (len(boot), len(delta))).mean(axis=1)
    return np.percentile(boot, [2.5, 97.5]).tolist()


def pareto(rows):
    def dominates(a, b):
        metrics = [(a["macro"], b["macro"]), (b["latency"], a["latency"]), (b["calls"], a["calls"])]
        return all(x >= y for x, y in metrics) and any(x > y for x, y in metrics)
    return [b for b in rows if not any(dominates(a, b) for a in rows)]


def save(folder, state):
    path = folder / "progress.json"
    write_json(path.with_suffix(".tmp"), state)
    inference._replace_checkpoint(path)
    rows = [r for r in state["runs"].values() if r["config"]["seed"] == 42]
    leaders = {r["name"] for r in pareto(rows)}
    lines = ["# JA/FR development on released training data", "",
             "Diana's reported 69.05 is external. Reference measures her policy on the configured service.",
             "Seed 42 screening. Pareto comparisons use recorded call times including original model loads.",
             "Resumed and cached wall times differ from cold runs. GPU figures are snapshots.", "",
             "|Configuration|JA|FR|Macro|s/input|Calls/input|Pareto|",
             "|---|---:|---:|---:|---:|---:|---|"]
    for r in sorted(rows, key=lambda x: -x["macro"]):
        lines.append(f"|{r['name']}|{r['JA']}|{r['FR']}|{r['macro']:.3f}|{r['latency']:.3f}|"
                     f"{r['calls']/sum(LANGS.values()):.2f}|{'yes' if r['name'] in leaders else ''}|")
    lines += ["", "## Incumbents", "", *[f"- {k} → {v}" for k, v in state["incumbents"].items()],
              "", "## Decisions", ""]
    lines += [f"- {key} — {v['decision']}, {v['winner']}, {v.get('evidence','')}"
              for key, v in state["decisions"].items()]
    lines += ["", "## Diagnostics by language and seed", "",
              "Truncation is per request. Failures count source fallbacks per input. Wall time includes evaluation and cache reads.",
              "See progress.json for exact settings, timings, model fingerprints, ID comparisons and seed evidence.", "",
              "|Run|Language|Gate|Removed %|Pass F1|Entropy / variety / balance|Failed %|Truncated %|Calls|Load s|Wall s|",
              "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in state["runs"].values():
        for lang, row in r["rows"].items():
            lines.append(f"|{r['name']}|{lang}|{r[lang]}|{row['removal_pct']}|{round(row['passing_f1'] or 0, 2)}|"
                         f"{row['entropy']} / {row['variety']} / {row['balance']}|{float(row['failure_pct']):.2f}|"
                         f"{row['truncation_pct']:.2f}|{row['model_calls']}|{row['load_seconds']:.2f}|{row['wall_seconds']:.1f}|")
    for key, item in state.get("complementarity", {}).items():
        lines += ["", f"{key} versus {item['base']} — {item['gains']} gains and {item['losses']} losses above 0.20 F1."]
    for key, reason in state.get("skipped", {}).items():
        lines += ["", f"Skipped {key} — {reason}"]
    if "order" in state:
        lines += ["", f"Reversing candidate order changed final choices on {state['order']}."]
    if "retry_changes" in state:
        lines += ["", "## Corrections relative to the same first pass", "",
                  "|Configuration|Triggered|Extra calls|Improved IDs|Degraded IDs|Macro change|",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, row in state["retry_changes"].items():
            lines.append(f"|{name}|{row['triggered']}|{row['calls']}|{row['up']}|{row['down']}|{row['delta']:.3f}|")
    lines += ["", state.get("status", "")]
    (folder / "report.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def axis(config, key, value):
    """Only generator decoding changes. Identification, correction and judging stay fixed."""
    options = dict(config.get("generator_options", {}))
    if value == config.get(key):
        options.pop(key, None)
    else:
        options[key] = value
    result = dict(config, generator_options=options)
    if not options:
        result.pop("generator_options")
    return result


def evidence(parent, challenger, test):
    """Confirm a lead on two paired seeds before promotion."""
    trials = [(parent, challenger)]
    for seed in (123, 456):
        trials.append(tuple(test(f"{r['name']}@{seed}", dict(r["config"], seed=seed))
                            for r in (parent, challenger)))
    gains = [b["macro"]-a["macro"] for a, b in trials]
    language_gains = {l: statistics.mean(b[l]-a[l] for a, b in trials) for l in LANGS}
    return dict(mean_gain=statistics.mean(gains), sd=statistics.stdev(gains), gains=language_gains,
                interval=paired(trials), seeds=[42, 123, 456],
                mean_macro=statistics.mean(b["macro"] for _, b in trials),
                sd_macro=statistics.stdev(b["macro"] for _, b in trials))

def retry_changes(c, runs, state):
    first = runs[digest(dict(c, limit=0, retry="none"))]
    tested = state["decisions"]["retry"]["tested"]
    state["retry_changes"] = {}
    for r in runs.values():
        if (r["name"] in tested or r["config"] == c) and r["config"]["limit"]:
            changes = campaign.paired_changes(first, r)
            delta = [v for lang in changes.values() for v in lang.values()]
            state["retry_changes"][r["name"]] = dict(
                triggered=sum(int(row["triggered"]) for row in r["rows"].values()),
                calls=r["calls"]-first["calls"], delta=r["macro"]-first["macro"],
                up=sum(v > 0 for v in delta), down=sum(v < 0 for v in delta))


def compare_models(current, models, runs, state):
    """Measure paired coverage offline before considering an expert."""
    c = current["config"]
    for m in models:
        if m == c["model"]:
            continue
        other = runs.get(digest(dict(c, model=m)))
        if not other:
            continue
        changes = campaign.paired_changes(current, other)
        gains = sum(v > .2 for lang in changes.values() for v in lang.values())
        losses = sum(v < -.2 for lang in changes.values() for v in lang.values())
        state.setdefault("complementarity", {})[m] = dict(base=current["name"], gains=gains, losses=losses, changes=changes)


def study(args, signature, folder, state, deadline):
    runs = state["runs"]
    reference = dict(REFERENCE, model=args.model)
    alternatives = list(args.alternatives)

    def test(name, config):
        key = digest(config)
        if key in runs:
            return runs[key]
        if deadline - time.monotonic() < 60:
            raise policy.BudgetExpired
        logging.info("Testing %s %s", name, config)
        start = time.monotonic()
        rows = evaluate_config(config, signature, deadline)
        result = campaign.summary(name.split("/")[0], name, config, rows)
        result["wall_seconds"] = time.monotonic()-start
        runs[key] = result
        save(folder, state)
        return result

    current = test("reference", reference)
    cheap = current
    state["incumbents"].update(quality=current["name"], efficiency=cheap["name"])

    def compare(stage, variants):
        """Freeze one parent per block. A single noisy maximum cannot win promotion."""
        nonlocal current, cheap
        parent = current
        decision = state["decisions"].get(stage)
        if decision:
            if decision["parent"] != digest(parent["config"]):
                raise ValueError(f"Changed incumbent for {stage}")
            current, cheap = runs[decision["quality"]], runs[decision["efficiency"]]
            state["incumbents"].update(quality=current["name"], efficiency=cheap["name"])
            return
        tested = []
        for label, cfg in variants:
            if cfg == parent["config"]:
                continue
            thinking = cfg.get("generator_options", {}).get("think", cfg["think"])
            if thinking and "thinking" not in signature["servers"][cfg["model"]]["capabilities"]:
                state.setdefault("skipped", {})[f"{stage}/{label}"] = "Thinking unsupported"
                continue
            tested.append(test(f"{stage}/{label}", cfg))
        winner = max([parent, *tested], key=lambda x: (x["macro"], -x["latency"], -x["calls"]))
        record = dict(parent=digest(parent["config"]), winner=winner["name"],
                      decision="retain", tested={r["name"]: r["macro"] for r in tested})
        if winner["macro"] >= parent["macro"] + .25:
            stats = record["evidence"] = evidence(parent, winner, test)
            if stats["interval"][0] > 0 and min(stats["gains"].values()) >= 0:
                current = winner
                record["decision"] = "promote"
        previous_cheap = cheap
        if current != parent:
            cheap = current
        efficient = min((r for r in [current, previous_cheap, parent, *tested] if r["macro"] >= current["macro"]-.5),
                        key=lambda r: (r["calls"], r["latency"], -r["macro"]))
        if efficient["calls"] < cheap["calls"] or efficient["latency"] < cheap["latency"]*.9:
            stats = record["efficiency_evidence"] = evidence(current, efficient, test)
            if stats["interval"][0] >= -.5 and min(stats["gains"].values()) >= -.5:
                cheap = efficient
        record.update(quality=digest(current["config"]), efficiency=digest(cheap["config"]))
        state["decisions"][stage] = record
        state["incumbents"].update(quality=current["name"], efficiency=cheap["name"])
        save(folder, state)

    if "ablate" in args.phases:
        direct = dict(reference, limit=0, retry="none")
        compare("ablate", [
            ("one", direct), ("strict", dict(reference, extraction="strict")),
            ("one-original", dict(direct, prompt="original")),
            ("original", dict(reference, prompt="original")),
            ("generate", dict(reference, api="generate")),
            ("192", dict(reference, num_predict=192)),
            ("2048", dict(reference, num_ctx=2048)),
            ("sampling", dict(reference, top_p=.9, top_k=40, repeat_penalty=1.1))])
    if "retry" in args.phases:
        c = current["config"]
        compare("retry", [(f"limit-{n}", dict(c, limit=n, retry="diana" if n else "none"))
                          for n in range(4)] + [
            ("grounded", dict(c, retry="grounded", limit=2)),
            ("alternative", dict(c, retry="alternative", limit=2, resample=True)),
            ("higher", dict(c, retry="diana", limit=2, resample=True, retry_options={"temperature": .5})),
            ("lower", dict(c, retry="diana", limit=2, retry_options={"temperature": 0.})),
            ("identify-0", dict(c, retry="diana", limit=2, identify_options={"temperature": 0.})),
            ("review", dict(c, retry="review", limit=1, judge=True)),
            ("preserve", dict(c, retry="diana", limit=2, judge=True))])
        retry_changes(c, runs, state)
    if "decode" in args.phases:
        for key, (coarse, fine) in AXES.items():
            c = current["config"]
            if key == "think" and "thinking" not in signature["servers"][c["model"]]["capabilities"]:
                continue
            def values(grid):
                base = c.get("generator_options", {}).get(key, c.get(key))
                variants = [(str(x), axis(c, key, x)) for x in grid if x != base]
                if grid is coarse and key in c and key not in ("think", "num_predict"):
                    variants.append(("inherited", axis(c, key, None)))
                return variants
            compare(key, values(coarse))
            if max(state["decisions"][key]["tested"].values(), default=0) >= runs[digest(c)]["macro"] + .25:
                c = current["config"]
                compare(key + "-fine", values(fine))
    if "interact" in args.phases:
        promising = {}
        for key in AXES:
            for label in (key, key+"-fine"):
                block = state["decisions"].get(label)
                if block and max(block["tested"].values(), default=0) >= runs[block["parent"]]["macro"] + .25:
                    best = next(r for r in runs.values() if r["name"] == block["winner"])
                    cfg = best["config"]
                    promising[key] = cfg.get("generator_options", {}).get(key, cfg.get(key))
        if len(promising) >= 2:
            c = current["config"]
            joint = c
            for key, value in promising.items():
                joint = axis(joint, key, value)
            compare("interact", [("joint", joint)])
    if "select" in args.phases:
        c = dict(current["config"], judge=True, limit=0, retry="none")
        variants = [(str(n), dict(c, candidates=n)) for n in (2, 3, 5)]
        variants += [("mixed", dict(c, candidates=3, mixed=True)),
                     ("judge-0", dict(c, candidates=3, judge_options={"temperature": 0.}))]
        variants += [(m, dict(c, candidates=3, judge_model=m)) for m in alternatives]
        one = dict(c)
        one.pop("judge")
        test("select/one", one)
        compare("select", variants)
        original = runs[digest(dict(c, candidates=3))]
        reverse = test("select/reverse", dict(c, candidates=3, reverse=True))
        state["order"] = {}
        for lang in LANGS:
            a, b = [read_json(Path(r["rows"][lang]["predictions"])) for r in (original, reverse)]
            state["order"][lang] = sum(x != y for x, y in zip(a, b, strict=True))
    if "transfer" in args.phases:
        c = current["config"]
        compare("transfer", [(m, dict(c, model=m)) for m in alternatives])
        c = current["config"]
        compare_models(current, alternatives + [args.model], runs, state)
        roles = ["retry"] if c["retry"] == "review" else ["identify", "retry"]
        compare("roles", [(m+"-"+role, dict(c, **{role+"_model": m}))
                          for m in alternatives + [args.model] if m != c["model"]
                          for role in roles if c["limit"]])
    if "route" in args.phases:
        for m, stats in state.get("complementarity", {}).items():
            if min(stats["gains"], stats["losses"]) >= 5:
                c = current["config"]
                compare("route-"+m, [(mode, dict(c, expert_model=m, routing=mode, judge=True))
                                     for mode in ("conditional", "ensemble")])
            else:
                state.setdefault("skipped", {})["route-"+m] = "Insufficient complementary coverage"


def launch(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma4:12b")
    parser.add_argument("--alternatives", nargs="*", default=["qwen3.5:9b", "gemma3:12b"])
    parser.add_argument("--endpoint", type=model.endpoint, default="http://localhost:11435")
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--run", action="store_true", help="Explicitly allow generation")
    args = parser.parse_args(argv)
    if not 0 < args.hours < float("inf"):
        parser.error("--hours must be finite and positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    signature = preflight(args)
    plan = dict(primary=args.model, alternatives=args.alternatives,
                code=digest(Path(__file__).read_text(encoding="utf-8")), signature=signature)
    folder = ROOT / digest(plan)[:16]
    path = folder / "progress.json"
    state = read_json(path) if path.exists() else dict(plan=plan, runs={}, decisions={}, incumbents={}, phases=[])
    if state["plan"] != plan:
        raise ValueError("Incompatible study")
    for key, run in state["runs"].items():
        if digest(run["config"]) != key or set(run["rows"]) != set(LANGS):
            raise ValueError("Incomplete or incompatible study entry")
        for row in run["rows"].values():
            if artifacts(Path(row["predictions"])) != row["artifacts"]:
                raise ValueError(f"Changed cached predictions or scores for {run['name']}")
    requested = set(args.phases) | {"reference"}
    if requested - {"reference"}:
        requested.add("ablate")
    if "route" in requested:
        requested.add("transfer")
    if "interact" in requested:
        requested.add("decode")
    phases = [p for p in PHASES if p in requested]
    if phases[:len(state["phases"])] != state["phases"]:
        parser.error("Extend the previous phase order without inserting an earlier phase")
    args.phases = phases
    print(folder, "completed:", len(state["runs"]), "phases:", phases)
    print(json.dumps(signature["servers"], indent=2))
    if not args.run:
        return print("Preflight only. No generation or scoring.")
    state["phases"] = phases
    folder.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(folder / "run.log", encoding="utf8"), logging.StreamHandler()])
    deadline = time.monotonic() + args.hours*3600
    state["status"] = "Running"
    try:
        for attempt in range(3):
            try:
                study(args, signature, folder, state, deadline)
                state["status"] = "Requested phases completed"
                break
            except (ConnectionError, TimeoutError) as error:
                if attempt == 2:
                    raise
                logging.warning("Connection error %s. Retrying in ten seconds.", error)
                time.sleep(10)
    except policy.BudgetExpired:
        state["status"] = "Paused for budget. Repeat the command to resume."
    except (Exception, KeyboardInterrupt) as error:
        state["status"] = f"Stopped: {type(error).__name__} {error}"
        raise
    finally:
        save(folder, state)
        logging.info("%s. Report %s", state["status"], folder / "report.md")


if __name__ == "__main__":
    launch()
