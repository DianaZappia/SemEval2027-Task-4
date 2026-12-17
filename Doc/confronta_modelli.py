#!/usr/bin/env python3
"""Confronto di modelli (e di numero di esempi) con paraphrase_ro.py + evaluate_nodiv.py. Solo libreria standard. v1

Per ogni coppia (modello, shots) lancia paraphrase_ro.py (--mode one --retry R), poi evaluate_nodiv.py,
e scrive una riga in <out-dir>\\confronto_modelli.csv. Se il file .json di una coppia esiste gia' lo riusa
(si puo' interrompere e rilanciare). I modelli non installati in Ollama vengono saltati.

Esempio (PowerShell, da C:\\Users\\Roberto\\Desktop\\polito\\LLM4SE):
  python confronta_modelli.py --data "sharedtask-data-master-par-parseme\\sharedtask-data-master-par-parseme\\par-parseme\\RO\\train.json" `
     --tools "sharedtask-data-master-par-parseme\\sharedtask-data-master-par-parseme\\par-parseme\\tools" `
     --models qwen2.5:1.5b,qwen2.5:3b,qwen2.5:7b,qwen2.5:14b,gemma3:4b,gemma3:12b,gpt-oss:20b --shots-list 0,4
"""
import argparse, csv, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def installed(host):
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=10) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except Exception:
        return None  # non riesco a controllare: provo comunque


def safe(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def parse_eval(text):
    m1 = re.search(r"Average f-bertscore for the current system:\s*([\d.]+)", text)
    m2 = re.search(r"Number of evaluated elements:\s*(\d+)", text)
    m3 = re.search(r"Number of elements with a 0 score[^:]*:\s*(\d+)", text)
    if not (m1 and m2 and m3):
        return None
    return float(m1.group(1)), int(m2.group(1)), int(m3.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tools", required=True, help="cartella con evaluate_nodiv.py")
    ap.add_argument("--models", required=True, help="separati da virgola")
    ap.add_argument("--shots-list", default="0,4")
    ap.add_argument("--retry", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=0, help="quante frasi (0 = tutte)")
    ap.add_argument("--out-dir", default="confronto")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--no-eval", action="store_true", help="solo generazione (per prove)")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    data, tools = os.path.abspath(a.data), os.path.abspath(a.tools)
    have = installed(a.host)
    env = dict(os.environ, PYTHONUTF8="1")
    csv_path = os.path.join(a.out_dir, "confronto_modelli.csv")
    rows = []
    for model in [m.strip() for m in a.models.split(",") if m.strip()]:
        if have is not None and model not in have and (model + ":latest") not in have:
            print(f"== {model}: non installato (ollama pull {model}), salto", flush=True)
            continue
        for sh in [int(x) for x in a.shots_list.split(",")]:
            base = os.path.abspath(os.path.join(a.out_dir, f"{safe(model)}_s{sh}"))
            secs = ""
            if not os.path.exists(base + ".json"):
                cmd = [sys.executable, os.path.join(HERE, "paraphrase_ro.py"), "--data", data, "--model", model,
                       "--mode", "one", "--retry", str(a.retry), "--shots", str(sh), "--n", str(a.n),
                       "--temperature", str(a.temperature), "--seed", str(a.seed), "--host", a.host, "--out", base]
                if model.startswith("gpt-oss"):
                    cmd += ["--think", "low"]
                elif model.startswith("qwen3"):
                    cmd += ["--think", "off"]
                print(f"== {model} shots={sh}: genero...", flush=True)
                t0 = time.time()
                with open(base + ".log", "w", encoding="utf-8") as lg:
                    r = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env)
                secs = int(time.time() - t0)
                if r.returncode != 0 or not os.path.exists(base + ".json"):
                    print(f"   ERRORE (vedi {base}.log), salto", flush=True)
                    continue
            else:
                print(f"== {model} shots={sh}: file gia' presente, riuso", flush=True)
            res = None
            if not a.no_eval:
                ev = subprocess.run([sys.executable, "evaluate_nodiv.py", data, base + ".json"], cwd=tools,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
                res = parse_eval(ev.stdout + ev.stderr)
                if not res:
                    print("   valutazione non riuscita:", (ev.stdout + ev.stderr)[-300:], flush=True)
            row = {"modello": model, "shots": sh, "BERTScore": res[0] if res else "",
                   "valutate": res[1] if res else "", "zeri": res[2] if res else "",
                   "media_non_zero": "", "secondi": secs}
            rows.append(row)
            print("   ->", row, flush=True)
    # media sulle non-zero = BERTScore * N / valutate, con N = frasi totali (dal json)
    for r in rows:
        try:
            n_tot = len(json.load(open(os.path.join(a.out_dir, f"{safe(r['modello'])}_s{r['shots']}.json"), encoding="utf-8")))
            if r["valutate"]:
                r["media_non_zero"] = round(r["BERTScore"] * n_tot / r["valutate"], 1)
        except Exception:
            pass
    if rows:
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader(); w.writerows(rows)
        print("\n{:<22}{:>6}{:>11}{:>10}{:>7}{:>15}{:>9}".format("modello", "shots", "BERTScore", "valutate", "zeri", "media_non_zero", "secondi"))
        for r in sorted(rows, key=lambda r: (str(r["BERTScore"]) == "", -(r["BERTScore"] or 0))):
            print("{:<22}{:>6}{:>11}{:>10}{:>7}{:>15}{:>9}".format(r["modello"], r["shots"], r["BERTScore"], r["valutate"], r["zeri"], r["media_non_zero"], r["secondi"]))
        print("\nTabella salvata in", csv_path)


if __name__ == "__main__":
    main()
