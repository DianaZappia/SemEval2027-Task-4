"""Sequential JA/FR development experiments. Run through overnight.ps1."""
import argparse
import logging
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError

from .. import main
from ..experiments import Run
from ..src import evaluation, inference, model, retrieval, results
from ..src.dataset import DEFAULT_DATA, RESULTS, digest, read_json, write_json
from ..src.preprocessing import released_inputs
from ..src.prompts import COMPONENTS, build_prompt

LANGS = {"JA": 128, "FR": 95}
ROOT = RESULTS / "overnight"
PHASES = "ABCDEFGHI"
log = logging.info


def atomic(path, data):
    write_json(path.with_suffix(".tmp"), data)
    inference._replace_checkpoint(path)


def baseline(lang):
    return DEFAULT_DATA / "baseline-results" / lang / "test.system.json"


def preflight(args):
    """Check resources offline. Only model inventory requests go to Ollama."""
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest", "discover",
                    "-s", "prototypes/japanese/tests"], check=True)
    if shutil.disk_usage(".").free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB free")
    import bert_score
    import ja_core_news_sm
    from transformers import AutoModel, AutoTokenizer

    ja_core_news_sm.load()
    for name, revision in (("bert-base-multilingual-cased", "main"), (retrieval.MODEL, retrieval.REVISION)):
        for loader in (AutoTokenizer, AutoModel):
            kwargs = {"use_fast": False} if loader == AutoTokenizer and revision == "main" else {}
            loader.from_pretrained(name, revision=revision, local_files_only=True, **kwargs)
    tools = DEFAULT_DATA / "tools"
    files = [tools / "evaluate.py", tools / "test.schema.json", tools / "test.system.schema.json"]
    signature = {}
    for lang, count in LANGS.items():
        split, blind = released_inputs(DEFAULT_DATA, lang, "crossval", save=False)
        if len(blind) != count:
            raise ValueError(f"{lang}: expected {count} inputs")
        evaluation.validate_predictions(read_json(baseline(lang)), sorted(blind), tools)
        signature[lang] = digest([split, blind, read_json(baseline(lang))])
        log("%s: %d IDs, folds %s", lang, count, list(map(len, split["folds"])))
    signature["tools"] = digest([p.read_text(encoding="utf-8") for p in files])
    if not callable(bert_score.score):
        raise RuntimeError("The official BERTScore function is unavailable")
    signature["endpoint"] = args.endpoint
    signature["generation"] = model.generation_revision()
    signature["plan"] = digest(Path(__file__).read_text(encoding="utf-8"))
    signature["embedding"] = [retrieval.MODEL, retrieval.REVISION]
    signature["models"] = {}
    tags = model.tags(args.endpoint)
    for name in (args.primary, args.secondary):
        if not tags.get(name):
            raise ValueError(f"Missing model or digest for {name} at {args.endpoint}")
        info = model.describe(args.endpoint, name)
        if name.startswith("qwen2.5:"):
            model.tokenizer()
        signature["models"][name] = dict(info, digest=tags[name])
        log("%s %s", name, signature["models"][name])
    return signature


def ranking(row):
    # Within a tenth of a point favour the cheaper system.
    return (-round(row["macro"], 1), row["latency"], row["calls"], len(row["name"]))


def best(rows):
    return min(rows, key=ranking)


def consistent(row, control):
    return all(row[k] >= control[k] for k in LANGS) and row["macro"] > control["macro"]


def combinations(singles, control):
    promising = sorted((r for r in singles if r["macro"] > control["macro"]),
                       key=lambda r: (not consistent(r, control), ranking(r)))
    groups = [("expert", "native", "lexicographer"), ("mwe-aware",),
              ("minimal", "balanced", "creative"), ("no-new-idioms", "preserve-entities", "preserve-language"),
              ("guided", "contextual"), ("verify",)]
    winners = [next((r["name"] for r in promising if r["name"] in group), None) for group in groups]
    seen = set()
    for indices in [(0, 1), (0, 4, 2), (0, 2, 3), (0, 1, 4, 5)]:
        names = tuple(winners[i] for i in indices if winners[i])
        if len(names) >= 2 and names not in seen:
            seen.add(names)
            yield list(names)


def language_run(args, config, lang, name, folder):
    """Use the normal execution and cache paths. Only archived scores need a separate index."""
    options = dict(config)
    shots = options.pop("shots", 0)
    scope = "crossval" if shots else "full"
    split, blind = released_inputs(DEFAULT_DATA, lang, scope, shots)
    ids = split["validation"]
    if name == "archive":
        path = folder / f"{lang}-archive.json"
        if not path.exists():
            scores = evaluation.evaluate(DEFAULT_DATA, lang, split, ids, baseline(lang), baseline=True)
            atomic(path, dict(scores, ids=ids, model="archived GPT-OSS-120B", scope=scope,
                              dataset=digest([split, blind]), predictions=str(baseline(lang))))
        return read_json(path)

    run = Run(language=lang, model=options.pop("model"), ollama_url=args.endpoint,
              shots=shots, selection_strategy=options.pop("selection", "none"),
              retry_strategy=options.pop("retry", "none"), max_retries=options.pop("limit", 0),
              settings=options)
    cli = main.parse_args(["--language", lang, "--scope", scope, "--data-dir", str(DEFAULT_DATA)])
    data = digest([split, blind])
    if model.tags(args.endpoint).get(run.model) != options["model_digest"]:
        raise RuntimeError(f"Model changed or unavailable: {run.model}")
    row = main.execute(run, cli, split, blind, ids, data, results.history())
    path = Path(row["predictions"])
    info = results.metadata(path, run, data, ids)
    if info["ids"] != ids or int(row["sentences"]) != len(ids):
        raise ValueError(f"Incomplete coverage for {lang}")
    evaluation.validate_predictions(read_json(path), ids, DEFAULT_DATA / "tools")
    return row


def paired_changes(control, current):
    """Count per-item gains/losses offline, never in the generation loop."""
    delta = {}
    for lang in LANGS:
        paths = [Path(row["rows"][lang]["predictions"]).with_suffix(".scores.json")
                 for row in (control, current)]
        if not all(p.exists() for p in paths):
            return {}
        before, after = map(read_json, paths)
        if before.keys() != after.keys():
            raise ValueError("Incompatible paired scores")
        delta[lang] = {k: after[k] - before[k] for k in before if abs(after[k] - before[k]) > 1e-6}
    return delta


def summary(phase, name, config, rows):
    scores = {k: float(rows[k]["gated_bertscore"]) for k in LANGS}
    if not all(math.isfinite(x) for x in scores.values()):
        raise ValueError("Invalid scores")
    latency = statistics.mean(float(r.get("avg_seconds", 0)) for r in rows.values())
    calls = sum(int(r.get("model_calls", 0)) for r in rows.values())
    return dict(phase=phase, name=name, config=config, rows=rows, **scores,
                macro=statistics.mean(scores.values()), latency=latency, calls=calls)


def record_report(folder, state):
    atomic(folder / "progress.json", state)
    rows = list(state["completed"].values())
    lines = ["# JA/FR development on the released training corpora", "",
             "Equal language weights. No independent test claims. Archive timing is unknown.",
             "Historical team-approx uses expert + grounded retry. See the separate Diana reproduction.",
             "Pass F1 is reconstructed from rounded gated scores. Times include reused first passes.",
             "Changes use a 0.000001 F1 tolerance. Counts cover all 223 inputs.", ""]
    lines.append("Deltas are macro points against the listed control. Raw calls, tokens, "
                 "failure counts and per-ID changes are in progress.json and prediction sidecars.")
    for phase, title in zip(PHASES + "*", ["References", "Temperature", "Prompt components",
            "Combinations", "Demonstrations", "Corrections", "Best of three", "Interactions",
            "Transfer", "Leaderboard"]):
        lines += [f"## {title}", "", "|Run|JA|FR|Macro|Control|Delta|Calls|Executed*|s/input|Retry triggers|Gains/losses|",
                  "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(rows, key=lambda x: -x["macro"]):
            reference = r["name"] in ("T0", "T0.01") and phase == "B"
            if phase not in ("*", r["phase"]) and not reference:
                continue
            changes = [v for d in r.get("changes", {}).values() for v in d.values()]
            gains, losses = sum(x > 0 for x in changes), sum(x < 0 for x in changes)
            paired = f"{gains}/{losses} ({losses/223:.1%} worse)" if r.get("changes") else "-"
            triggers = sum(int(x.get("triggered") or 0) for x in r["rows"].values())
            actual = sum(int(x.get("executed_calls") or 0) for x in r["rows"].values())
            lines.append(f"|{r['name']}|{r['JA']}|{r['FR']}|{r['macro']:.3f}|{r.get('control','-')}|{r.get('delta','-')}|"
                         f"{r['calls'] or '-'}|{actual}|{round(r['latency'],3) or '-'}|{triggers/223:.1%}|{paired}|")
        lines.append("")
    lines.append("*Executed counts calls to build the cached artifact, excluding reused first passes.")
    lines += ["## Language diagnostics", "", "|Run|Language|Removal %|Pass F1 ×100|GPU MiB|Retries|ID calls|Source fallbacks|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        for lang, v in r["rows"].items():
            passed = int(v["removed"])
            failed = int(v.get("failures") or 0)
            rate = f"{failed} ({failed / LANGS[lang]:.2%})" if r["calls"] else "-"
            f1 = round(r[lang] * LANGS[lang] / passed, 2) if passed else "-"
            lines.append(f"|{r['name']}|{lang}|{v['removal_pct']}|{f1}|{v.get('gpu_mib','-')}|"
                         f"{v.get('actual_retries','-')}|{v.get('identification_calls','-')}|{rate}|")
    lines += ["", "## Decisions and recommendations", ""]
    for key, name in state["selected"].items():
        lines.append(f"- {key} → {name}")
    if state.get("replicates"):
        lines.append("Seed stability (sample SD) " + str(state["replicates"]))
    primary = state.get("signature", {}).get("primary")
    candidates = [r for r in rows if r["calls"] and r["config"].get("model") == primary
                  and r["config"].get("seed") == 42 and r["name"] != "team-approx"]
    lines += ["", "## Efficiency and integration", "",
              "Each row below improves on every faster primary configuration. "
              "Compare the extra latency and calls before adopting a more complex strategy.", ""]
    high = -1
    for r in sorted(candidates, key=lambda r: (r["latency"], -r["macro"])):
        if r["macro"] > high:
            high = r["macro"]
            lines.append(f"- {r['name']} — {high:.3f}, {r['latency']:.3f} s/input, {r['calls']} calls")
    if candidates:
        top = max(x["macro"] for x in candidates)
        cheap = min((x for x in candidates if x["macro"] >= top - 0.5),
                    key=lambda x: (x["calls"], x["latency"]))
        lines += ["", f"Transfer {cheap['name']} as the lowest-call option within 0.5 points of the best.",
                  "Also transfer the selected universal prompt and original control. "
                  "Verify independently on held-out languages.", "", "~~~", str(cheap["config"]), "~~~"]
    if "transfer-T0" in state["completed"] and "T0" in state["completed"]:
        lines += ["", "## Change from each model's T0", ""]
        for r in rows:
            if r["phase"] == "I":
                source = state["completed"][r["name"].removeprefix("transfer-")]
                lines.append(f"- {source['name']} — primary {source['macro'] - state['completed']['T0']['macro']:+.3f}, "
                             f"secondary {r['macro'] - state['completed']['transfer-T0']['macro']:+.3f}")
    lines += ["", "## Universal templates", ""]
    for r in rows:
        if r["phase"] == "D" or r["name"] == state["selected"].get("Universal"):
            template = build_prompt("{sentence}", target="{language}", components=r["config"].get("components", []))
            lines += [r["name"], "~~~", template, "~~~"]
    lines += ["", "## Failed, skipped or pending", *[f"- {k} — {v}" for k, v in state["issues"].items()]]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def estimated_seconds(name, config):
    """Conservative scheduling estimates from the initial Qwen campaign."""
    estimate = 95 if name == "archive" else 245
    if config.get("shots"):
        estimate += 60 + config["shots"] * 9
    if config.get("candidates") == 3:
        estimate *= 4
    if config.get("retry") in ("idiom", "conservative", "refine"):
        estimate += 160
    return estimate


def demonstrations(args, control, universal, context, done, issues, offer):
    """Reserve time for correction trials before attempting large example sets."""
    prompt = universal["config"]
    shots = []
    reserve = 2300 if args.phase == "all" else 0
    for k in (1, 3, 5, 10, 20):
        for method in ("random", "similarity"):
            label = f"{method}-{k}"
            config = dict(prompt, shots=k, selection=method)
            row = offer("E", label, config, universal, reserve if k > 5 else 0)
            if not row and context and context >= 4096 and "Context limit" in issues.get(label, ""):
                large = offer("E", "control-4096", dict(prompt, num_ctx=4096), universal, reserve)
                if large:
                    if k > 5 and method + "-5" in done:
                        offer("E", method + "-5-4096", dict(config, shots=5, num_ctx=4096),
                              done[method + "-5"], reserve)
                    row = offer("E", label + "-4096", dict(config, num_ctx=4096), large, reserve)
            if row:
                shots.append(row)
    if shots:
        trial = best(shots)
        fmt = offer("E", "numbered-" + trial["name"], dict(trial["config"], layout="numbered"), trial, reserve)
        if fmt:
            shots.append(fmt)
        if trial["macro"] < universal["macro"] and prompt.get("components"):
            interaction = dict(trial["config"])
            interaction.pop("components")
            offer("E", "original-" + trial["name"], interaction, control, reserve)
    return shots


def corrections(prompt, universal, offer):
    """Only give a second retry to the strongest triggered strategies."""
    alternative = 0.5 if prompt["temperature"] == 0.3 else 0.3
    strategies = {"conditional": {}, "alternative": {"retry_temperature": alternative},
                  "idiom": {}, "conservative": {}, "refine": {}}
    attempts = []
    for strategy, extra in strategies.items():
        retry = "conditional" if strategy == "alternative" else strategy
        config = dict(prompt, retry=retry, limit=1, **extra)
        row = offer("F", strategy + "-1", config, universal)
        if row:
            attempts.append(row)
    for row in sorted(attempts.copy(), key=ranking)[:2]:
        if row["macro"] >= universal["macro"] and any(int(x["triggered"]) for x in row["rows"].values()):
            attempts.append(offer("F", row["name"][:-1] + "2", dict(row["config"], limit=2), universal))
    return attempts, len(strategies)


def optimize(args, signature, folder, state, deadline):
    done, selected, issues = state["completed"], state["selected"], state["issues"]

    def base(name):
        settings = model.configured(name, args.endpoint, dict(seed=42, num_predict=192,
                                    top_p=0.9, top_k=40, repeat_penalty=1.1), offline=True)
        return dict(settings, model=name, model_digest=signature["models"][name]["digest"])

    original = base(args.primary)
    if args.phase not in ("all", "A") and not all(k in done for k in ("T0", "T0.01")):
        raise ValueError("Run phase A first")
    if args.phase in ("D", "E", "F", "G", "H", "I") and "Individual" not in selected:
        raise ValueError("Run phase C before selecting a universal prompt")
    if args.phase in ("E", "F", "G", "H", "I") and "Universal" not in selected:
        raise ValueError("Run phase D first")
    if args.phase in ("G", "H", "I") and not all(key in selected for key in ("Demonstrations", "Correction")):
        raise ValueError("Run phases E and F before optional experiments")

    def remaining():
        return deadline - time.monotonic()

    def offer(phase, name, config, control=None, reserve=0):
        """One paired experiment. Preserve single-language progress via main.execute."""
        if name in done and done[name]["config"] == config:
            if all(Path(row["predictions"]).exists() for row in done[name]["rows"].values()):
                return done[name]
            raise ValueError(f"Missing prediction files for {name}. Restore them before resuming.")
        if args.phase not in ("all", phase):
            return None
        if name in done:
            raise ValueError(f"Changed selection for {name}. Run the complete campaign in a fresh directory.")
        estimate = estimated_seconds(name, config)
        if remaining() < estimate + reserve:
            issues[name] = "Skipped for time budget"
            log("SKIP %s (%d seconds left)", name, remaining())
            return None

        rows = {}
        try:
            for lang in LANGS:
                if remaining() < 0:
                    issues[name] = "Time limit between languages"
                    return None
                log("%s %s %s, %.1f minutes left", phase, name, lang, remaining() / 60)
                rows[lang] = language_run(args, config, lang, name, folder)
            item = summary(phase, name, config, rows)
            if control:
                item["delta"] = round(item["macro"] - control["macro"], 3)
                item["control"] = control["name"]
                if config.get("retry"):
                    item["changes"] = paired_changes(control, item)
            elif name == "T0" and "archive" in done:
                item["delta"] = round(item["macro"] - done["archive"]["macro"], 3)
                item["control"] = "archive"
            done[name] = item
            issues.pop(name, None)
            log("DONE %s JA %.2f FR %.2f macro %.3f", name, item["JA"], item["FR"], item["macro"])
            return item
        except model.ContextError as error:
            issues[name] = f"Context limit: {error}"
            log("SKIP %s %s", name, error)
        except (ConnectionError, URLError, TimeoutError) as error:
            issues[name] = f"Connection failed: {error}"
            raise
        except Exception as error:
            issues[name] = str(error)[:500]
            logging.exception("FAILED %s", name)
            raise
        finally:
            record_report(folder, state)

    def decide(label, group):
        options = [r for r in group if r]
        if not options:
            return None
        winner = best(options)
        selected[label] = winner["name"]
        state["decisions"][label] = {r["name"]: r["macro"] for r in options}
        log("%s -> %s", label, winner["name"])
        record_report(folder, state)
        return winner

    def required(label, row):
        if not row:
            raise ValueError(f"Missing {label}. Complete its prerequisite phase or resume with -Phase all.")
        return row

    offer("A", "archive", {})
    zero = offer("A", "T0", original)
    low = offer("A", "T0.01", dict(original, temperature=0.01), zero)
    offer("A", "team-approx", dict(original, temperature=0.01, components=["expert"],
                                   retry="idiom", limit=2), low)
    if args.phase == "A":
        return

    temperatures = [zero, low]
    for temp in (0.1, 0.3, 0.5, 0.7):
        temperatures.append(offer("B", f"T{temp}", dict(original, temperature=temp), zero))
    if not all(temperatures) and remaining() < 245:
        issues["C-I"] = "Temperature grid incomplete at time limit"
        return
    if not all(temperatures):
        raise ValueError("Temperature grid incomplete. Resume before selecting a prompt.")
    control = required("temperature comparison A/B", decide("Temperature", temperatures))
    stochastic = [r for r in temperatures[1:] if r]
    if stochastic:
        winner = best(stochastic)
        repeats = [winner] + [offer("B", f"{winner['name']}-seed{seed}", dict(winner["config"], seed=seed),
                                    reserve=10000 if args.phase == "all" else 0) for seed in (123, 456)]
        if all(repeats):
            values = [r["macro"] for r in repeats]
            state["replicates"] = dict(temperature=winner["name"], mean=statistics.mean(values),
                                       sd=statistics.stdev(values), scores=values)
    issues.pop("C-I", None)
    if args.phase == "B":
        return

    fixed = control["config"]
    singles = [offer("C", c, dict(fixed, components=[c]), control) for c in COMPONENTS]
    singles = [r for r in singles if r]
    decide("Individual", [control, *singles])
    if args.phase == "C":
        return
    if not singles:
        raise ValueError("Complete phase C before combining components")
    if len(singles) < len(COMPONENTS) and remaining() < 245:
        issues["D-I"] = "Time limit during ablation. Resume phase C first."
        return
    combos = [offer("D", "+".join(names), dict(fixed, components=names), control)
              for names in combinations(singles, control)]
    candidates = [r for r in singles + combos if r]
    stable = [r for r in candidates if consistent(r, control)]
    universal = decide("Universal", [control, *stable])
    if not combos and args.phase in ("all", "D"):
        issues["D"] = "No coherent combination supported by positive ablations"
    if args.phase == "D":
        return
    prompt = universal["config"]
    context = signature["models"][args.primary].get("context")
    shots = demonstrations(args, control, universal, context, done, issues, offer)
    few = decide("Demonstrations", [universal, *shots])
    if args.phase == "E":
        return

    attempts, strategy_count = corrections(prompt, universal, offer)
    correction = decide("Correction", [universal, *attempts])
    if args.phase == "F":
        return

    if len(attempts) < strategy_count or not shots or len(singles) != len(COMPONENTS):
        issues["G-I"] = "Primary demonstration or correction phase incomplete"
        return
    issues.pop("G-I", None)
    moderate = next((r for r in temperatures if r and r["config"]["temperature"] == 0.5), None)
    if prompt.get("components"):
        moderate = offer("G", "sample-1", dict(prompt, temperature=0.5), universal)
    if moderate:
        offer("G", "sample-3", dict(prompt, temperature=0.5, candidates=3), moderate)
    if args.phase == "G":
        return
    if consistent(few, universal) and consistent(correction, universal):
        combined = dict(few["config"])
        for key in ("retry", "limit", "retry_temperature"):
            if key in correction["config"]:
                combined[key] = correction["config"][key]
        offer("H", "combined", combined, few)
    else:
        issues["H"] = "No independent consistent gain from both few-shot and retry"
    pool = [r for r in done.values() if r["config"].get("model") == args.primary
            and r["config"]["seed"] == 42 and r["name"] != "team-approx"]
    decide("Single call", [r for r in pool if r["calls"] == sum(LANGS.values()) and not r["config"].get("retry")])
    overall = decide("Quality", pool)
    if args.phase == "H":
        return
    transferred = []
    for source in (zero, universal, overall):
        if not source or source["name"] in transferred:
            continue
        config = dict(source["config"])
        config.pop("tokenizer", None)
        secondary = base(args.secondary)
        for key in ("model", "model_digest", "tokenizer"):
            if key in secondary:
                config[key] = secondary[key]
        row = offer("I", "transfer-" + source["name"], config, done.get("transfer-T0"))
        if row:
            transferred.append(source["name"])


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", default="qwen2.5:14b")
    parser.add_argument("--secondary", default=model.MODEL)
    parser.add_argument("--endpoint", type=model.endpoint, default="http://localhost:11435")
    parser.add_argument("--phase", choices=["all", *PHASES], default="all")
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0 or args.primary == args.secondary:
        parser.error("Use positive hours and distinct models")
    deadline = time.monotonic() + args.hours * 3600
    ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "campaign.log", encoding="utf8"),
                                  logging.StreamHandler()])
    for attempt in range(3):
        try:
            signature = preflight(args)
            break
        except (ConnectionError, URLError, TimeoutError):
            if attempt == 2:
                logging.exception("Preflight failed after three attempts")
                raise
            time.sleep(10)
    if args.check_only:
        return log("Preflight passed. No generation or scoring requested.")
    signature.update(primary=args.primary, secondary=args.secondary, revision=1)
    folder = ROOT / digest(signature)[:16]
    # A migrated campaign can retain its original directory only for an exact signature.
    if not folder.exists():
        for path in ROOT.glob("*/progress.json"):
            if read_json(path)["signature"] == signature:
                folder = path.parent
                break
    folder.mkdir(exist_ok=True)
    log("Campaign directory %s", folder)
    progress = folder / "progress.json"
    state = read_json(progress) if progress.exists() else dict(signature=signature, completed={},
                                                              selected={}, decisions={}, issues={})
    if state["signature"] != signature:
        raise ValueError("Campaign signature mismatch")
    for key in ("stopped", "D-I", "C-I"):
        state["issues"].pop(key, None)
    try:
        for attempt in range(3):
            try:
                optimize(args, signature, folder, state, deadline)
                break
            except (ConnectionError, URLError, TimeoutError):
                if attempt == 2 or time.monotonic() >= deadline:
                    raise
                logging.exception("Connection interrupted. Retrying in 15 seconds.")
                time.sleep(15)
    except BaseException as error:
        state["issues"]["stopped"] = str(error) or type(error).__name__
        logging.exception("Campaign stopped")
        raise
    finally:
        record_report(folder, state)
        log("Report saved to %s", folder / "report.md")


if __name__ == "__main__":
    launch()
