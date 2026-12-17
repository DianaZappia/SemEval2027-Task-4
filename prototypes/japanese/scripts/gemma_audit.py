"""Offline JA/FR development diagnostics. Never call Ollama or feed scores into generation."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean

from ..experiments import Run
from ..src import evaluation, results, retry
from ..src.dataset import CACHE, DEFAULT_DATA, LANGUAGES, RESULTS, digest, read_json, write_json
from ..src.diana import last_line
from ..src.preprocessing import released_inputs
from ..src.prompts import build_prompt

OUT = CACHE / "gemma-audit"
MODEL = "gemma4:12b"
VERSION = "6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b"
TEMPS = (0., .01, .5, .7, .8, .9, 1., 1.1, 1.2, 1.5)


def table(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def rescore(lang, split, label, predictions):
    ids = split["validation"]
    path = OUT / lang / f"{label}.json"
    scores = path.with_suffix(".metrics.json")
    rows = [dict(source_sent_id=k, prediction=predictions[k]) for k in ids]
    fingerprint = digest([split, rows, (DEFAULT_DATA / "tools/evaluate.py").read_text(encoding="utf8")])
    if scores.exists() and read_json(scores)["fingerprint"] == fingerprint and read_json(path) == rows:
        return read_json(scores)
    write_json(path, rows)
    stats = evaluation.evaluate(DEFAULT_DATA, lang, split, ids, path, items=True)
    write_json(scores, dict(stats, fingerprint=fingerprint))
    print(lang, label, stats, flush=True)
    return stats


def audit(lang):
    split, blind = released_inputs(DEFAULT_DATA, lang, "full", save=False)
    ids = split["validation"]
    runs = {}
    target = LANGUAGES[lang]
    for row in results.history():
        if (row["language"], row["model"], row["model_digest"]) != (lang, MODEL, VERSION):
            continue
        if (row["scope"] != "full" or row["shots"] != "0" or row["retry_strategy"] != "none"
                or row["architecture"] != "direct"):
            continue
        temp = float(row["temperature"])
        if temp not in TEMPS or row["prompt_version"] != "original" or row["components"]:
            continue
        p = Path(row["predictions"])
        meta = read_json(p.with_suffix(".meta.json"))
        opts = dict(temperature=temp, top_p=.9, top_k=40, repeat_penalty=1.1, num_ctx=2048,
                    num_predict=192, seed=42, think=False)
        if meta["parameters"] != opts:
            continue
        run = Run(language=lang, model=MODEL, ollama_url="http://localhost:11435", settings=meta["settings"])
        if row["run_id"] != results.run_id(run, digest([split, blind]), ids):
            raise ValueError(f"{lang} {temp} incompatible run ID")
        results.metadata(p, run, digest([split, blind]), ids)
        predictions = read_json(p)
        evaluation.validate_predictions(predictions, ids, DEFAULT_DATA / "tools")
        pred = {r["source_sent_id"]: r["prediction"] for r in predictions}
        scores = read_json(p.with_suffix(".scores.json"))
        assert set(scores) == set(ids) == set(meta["requests"])
        assert abs(100 * mean(scores.values()) - float(row["gated_bertscore"])) < .0051
        assert sum(v > 0 for v in scores.values()) == int(row["removed"])
        raw = {}
        for k in ids:
            call, = meta["requests"][k]
            assert call["prompt"] == build_prompt(blind[k], target=target)
            assert call["temperature"] == temp and call["seed"] == 42 and call["step"] == "generate"
            raw[k] = call["raw"].strip()
        fallback = set(meta["failed_predictions"])
        invalid = {k for k in ids if retry.malformed(raw[k], target)}
        assert invalid == fallback and all(pred[k] == (blind[k] if k in fallback else raw[k]) for k in ids)
        last = {k: last_line(raw[k]) or blind[k] for k in ids}
        assert temp not in runs
        runs[temp] = (row, pred, scores, fallback, raw, last)
    assert set(runs) == set(TEMPS)
    pairs, items, changes, summary = [], [], [], []
    controls = RESULTS / "overnight/6cb9673eddb385dd/progress.json"
    old = read_json(controls)["completed"]
    comparisons = []
    for label in ("T0.01", "conservative-1"):
        row = old[label]["rows"][lang]
        path = Path(row["predictions"])
        info = read_json(path.with_suffix(".meta.json"))
        other = read_json(path.with_suffix(".scores.json"))
        assert info["dataset"] == digest([split, blind]) and set(other) == set(ids)
        assert info["model"] == "qwen2.5:14b" and row["run_id"] == info["run_id"]
        gemma = runs[.01][2]
        print(lang, label, "paired oracle", 100*mean(max(gemma[k], other[k]) for k in ids))
        for k in ids:
            comparisons.append(dict(lang=lang, id=k, qwen_control=label, gemma=gemma[k], qwen=other[k],
                                    gemma_only=gemma[k] > 0 == other[k], qwen_only=other[k] > 0 == gemma[k]))
    for a, b in combinations(TEMPS, 2):
        _, x, s, f, *_ = runs[a]
        _, y, t, g, *_ = runs[b]
        pairs.append(dict(lang=lang, a=a, b=b, n=len(ids), exact=sum(x[k] == y[k] for k in ids),
                          both_fallback=len(f & g), either_fallback=len(f | g),
                          both_gate_fail=sum(s[k] == t[k] == 0 for k in ids),
                          either_gate_fail=sum(min(s[k], t[k]) == 0 for k in ids)))
    oracle = {}
    for k in ids:
        best = max(TEMPS, key=lambda a: runs[a][2][k])
        oracle[k] = runs[best][1][k]
        items.append(dict(lang=lang, id=k, unique=len({v[1][k] for v in runs.values()}),
                          gate_passes=sum(v[2][k] > 0 for v in runs.values()),
                          fallbacks=sum(k in v[3] for v in runs.values()),
                          best_temperature=best, best_gate_f1=runs[best][2][k]))
    print(lang, "oracle", 100 * mean(x["best_gate_f1"] for x in items), flush=True)
    rescore(lang, split, "oracle-offline-only", oracle)
    for t in TEMPS:
        row, pred, scores, fallback, raw, last = runs[t]
        diff = [k for k in ids if pred[k] != last[k]]
        for k in diff:
            changes.append(dict(lang=lang, temperature=t, id=k, raw=raw[k], last_line=last[k],
                                first_line_copied=raw[k].splitlines()[0] == blind[k],
                                changed_from_fallback=k in fallback))
        stats = rescore(lang, split, f"last-{t}", last) if diff else row
        n = len(ids)
        summary.append(dict(lang=lang, temperature=t, n=n, original=row["gated_bertscore"],
                            replay=stats["gated_bertscore"], changed=len(diff),
                            multiline=sum(len(x.splitlines()) > 1 for x in raw.values()),
                            malformed=len(fallback), empty=sum(not x for x in raw.values()),
                            truncated=row["truncated"], fallback=len(fallback),
                            copies=sum(pred[k] == blind[k] for k in ids),
                            gate_fail=n-int(row["removed"]), removal=row["removal_pct"],
                            passing_f1=round(mean(v for v in scores.values() if v)*100, 3),
                            seconds=row["avg_seconds"], run_id=row["run_id"]))
    return summary, pairs, items, changes, comparisons


def candidate_oracle(folder):
    """Score the nested independent pools offline, after all five draws are frozen."""
    state = read_json(folder / "progress.json")
    run = next((r for r in state["runs"].values() if r["name"] == "select/5"), None)
    if not run:
        raise ValueError("Complete select/5 before computing its offline oracle")
    scores = {}
    for lang in ("JA", "FR"):
        split, blind = released_inputs(DEFAULT_DATA, lang, "full", save=False)
        path = Path(run["rows"][lang]["predictions"])
        info = read_json(path.with_suffix(".meta.json"))
        pool = info["candidates_by_id"]
        if info["dataset"] != digest([split, blind]) or pool.keys() != blind.keys() or any(len(v) != 5 for v in pool.values()):
            raise ValueError("Incompatible candidate pool")
        best = dict.fromkeys(blind, 0)
        for i in range(5):
            label = f"{info['run_id'][:16]}-draw-{i+1}"
            rescore(lang, split, label, {k: pool[k][i] or blind[k] for k in blind})
            draw = read_json(OUT / lang / f"{label}.scores.json")
            best = {k: max(v, draw[k]) for k, v in best.items()}
            if i+1 in (1, 2, 3, 5):
                scores.setdefault(i+1, {})[lang] = 100*mean(best.values())
    for n, pair in scores.items():
        print("Offline gold oracle", n, pair, "macro", mean(pair.values()))
    write_json(OUT / f"oracle-{folder.name}.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oracle", type=Path, help="Completed optimization directory with select/5")
    mode.add_argument("--diana", nargs=2, type=Path, metavar=("JA_JSON", "FR_JSON"))
    args = parser.parse_args()
    if args.oracle:
        return candidate_oracle(args.oracle)
    if args.diana:
        pair = []
        for lang, path in zip(("JA", "FR"), args.diana):
            split, _ = released_inputs(DEFAULT_DATA, lang, "full", save=False)
            rows = read_json(path)
            evaluation.validate_predictions(rows, split["validation"], DEFAULT_DATA / "tools")
            stats = rescore(lang, split, "diana-" + digest(rows)[:16],
                            {r["source_sent_id"]: r["prediction"] for r in rows})
            pair.append(float(stats["gated_bertscore"]))
        return print("JA / FR", pair, "macro", mean(pair))
    if not (RESULTS / "overnight/6cb9673eddb385dd/progress.json").exists():
        raise ValueError("Replaying raw requests needs the original campaign cache. "
                         "Use tests.test_publication to verify the published snapshot.")
    data = [audit(lang) for lang in ("JA", "FR")]
    for name, rows in zip(("sweep", "pairs", "by-id", "changed", "cross-model"), zip(*data)):
        table(name + ".csv", rows[0] + rows[1])


if __name__ == "__main__":
    main()
