#!/usr/bin/env python3
"""Confronto di modelli e parametri su TUTTE le lingue (macro-media). Solo libreria standard. v1

Per ogni combinazione (modello, shots, retry, temperatura) e per ogni lingua lancia paraphrase.py,
poi evaluate_nodiv.py, e alla fine stampa una tabella lingue x configurazioni con la MEDIA SULLE LINGUE
(e' la classifica generale di Codabench: BERTScore con filtro, macro-media tra le lingue).
Si puo' interrompere e rilanciare: i file gia' generati e le valutazioni gia' fatte vengono riusati.

Esempio (PowerShell, da C:\\Users\\Roberto\\Desktop\\polito\\LLM4SE), prova rapida con 1 frase su 4:
  python confronta_lingue.py --root "sharedtask-data-master-par-parseme\\sharedtask-data-master-par-parseme\\par-parseme" `
     --models gemma3:4b,gemma3:12b --every 4
Completo (tutte le frasi), piu' configurazioni:
  python confronta_lingue.py --root "..." --models gemma3:12b,gpt-oss:20b --retry-list 0,2 --temperatures 0.01,0.3
"""
import argparse, csv, itertools, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ALL = "EL,FA,FR,HE,JA,KA,LV,PL,PT,RO,SL,SV,UK"


def find_train(root, L):
    """Il file di train si chiama train.json (zip vecchio) o train.gold.json (release nuova)."""
    for name in ("train.json", "train.gold.json"):
        p = os.path.join(root, L, name)
        if os.path.exists(p):
            return p
    return None


def ensure_eval(tools):
    """Controlla che tools\\evaluate_nodiv.py esista; se manca lo crea da evaluate.py con make_evaluate_nodiv.py."""
    if os.path.exists(os.path.join(tools, "evaluate_nodiv.py")):
        return True
    mk = os.path.join(HERE, "make_evaluate_nodiv.py")
    if not os.path.exists(os.path.join(tools, "evaluate.py")):
        print(f"ERRORE: non trovo {os.path.join(tools, 'evaluate.py')}: --root deve puntare alla cartella par-parseme "
              "(quella con le cartelle delle lingue e 'tools'). I dati ufficiali non sono nel repo.", flush=True)
        return False
    if not os.path.exists(mk):
        print("ERRORE: manca make_evaluate_nodiv.py accanto agli script.", flush=True)
        return False
    print("evaluate_nodiv.py non c'e': lo creo da evaluate.py ...", flush=True)
    r = subprocess.run([sys.executable, mk], cwd=tools, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=dict(os.environ, PYTHONUTF8="1"))
    print("  " + (r.stdout + r.stderr).strip().replace("\n", "\n  "), flush=True)
    return os.path.exists(os.path.join(tools, "evaluate_nodiv.py"))


def installed(host):
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=10) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except Exception:
        return None


def safe(x):
    return re.sub(r"[^A-Za-z0-9.]+", "_", str(x)).strip("_")


def parse_eval(text):
    m1 = re.search(r"Average f-bertscore for the current system:\s*([\d.]+)", text)
    m2 = re.search(r"Number of evaluated elements:\s*(\d+)", text)
    m3 = re.search(r"Number of elements with a 0 score[^:]*:\s*(\d+)", text)
    if not (m1 and m2 and m3):
        return None
    return float(m1.group(1)), int(m2.group(1)), int(m3.group(1))


def fix_empty(gold_path, pred_path):
    """Una parafrasi vuota fa crollare il BERTScore (errore su 'build_inputs_with_special_tokens').
    La sostituisco con la frase originale: vale 0 (espressione non rimossa), come una risposta mancata."""
    gold = json.load(open(gold_path, encoding="utf-8"))
    pred = json.load(open(pred_path, encoding="utf-8"))
    key = "sent_id" if gold and "sent_id" in gold[0] else "source_sent_id"
    orig = {g[key]: (g["raw_text"] if "raw_text" in g else g["text"]) for g in gold}
    n = 0
    for p in pred:
        if not str(p.get("prediction", "")).strip():
            p["prediction"] = orig.get(p.get(key), "")
            n += 1
    if not n:
        return pred_path, 0
    out = pred_path[:-5] + "_eval.json"
    json.dump(pred, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="cartella par-parseme (con le cartelle delle lingue e tools)")
    ap.add_argument("--langs", default=ALL, help="codici separati da virgola (default: tutte e 13)")
    ap.add_argument("--models", required=True, help="separati da virgola")
    ap.add_argument("--mode", choices=["one", "official"], default="one",
                    help="one = il nostro prompt (default); official = prompt e parametri della baseline ufficiale "
                         "(messaggio di sistema + utente, temperatura 0.01, nessun retry, nessun esempio)")
    ap.add_argument("--prompts", default="",
                    help="scala dei prompt, con i parametri della baseline (esempi 0, retry 0, temperatura 0.01): livelli separati da virgola "
                         "tra scarno, medio, ufficiale, ufficiale_task, nostro, lingua (prompt ufficiale tradotto nella lingua delle frasi). 'ufficiale' = --mode official e 'nostro' = il nostro prompt "
                         "con retry 0 riusano i file gia' fatti")
    ap.add_argument("--shots-list", default="0")
    ap.add_argument("--retry-list", default="2")
    ap.add_argument("--temperatures", default=None,
                    help="separate da virgola (default 0.01). Con --mode official o --prompts il default resta 0.01 ma si puo' cambiare "
                         "(passo 'temperatura' dello studio)")
    ap.add_argument("--top-k", type=int, default=None, help="Ollama top_k (default del modello se manca)")
    ap.add_argument("--top-p", type=float, default=None, help="Ollama top_p (default del modello se manca)")
    ap.add_argument("--repeat-penalty", type=float, default=None, help="Ollama repeat_penalty (default del modello se manca)")
    ap.add_argument("--num-predict", type=int, default=1500, help="token massimi per frase (default 1500)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--every", type=int, default=1, help="una frase ogni K (4 = prova rapida)")
    ap.add_argument("--n", type=int, default=0, help="massimo frasi per lingua dopo --every (0 = tutte)")
    ap.add_argument("--out-dir", default="confronto_lingue")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--no-eval", action="store_true", help="solo generazione (per prove)")
    ap.add_argument("--report-only", action="store_true",
                    help="non genera nulla: valuta e mostra la tabella di quello che e' gia' stato generato")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    tools = os.path.join(root, "tools")
    langs = [x.strip().upper() for x in a.langs.split(",") if x.strip()]
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    shots = [int(x) for x in a.shots_list.split(",")]
    retries = [int(x) for x in a.retry_list.split(",")]
    temps = [float(x) for x in (a.temperatures or "0.01").split(",")]
    if a.mode == "official":
        if shots != [0] or retries != [0]:
            print("Modo official: forzo esempi=0 e retry=0 (come la baseline ufficiale); la temperatura resta quella data (default 0.01).", flush=True)
        shots, retries = [0], [0]
    levels = [x.strip() for x in a.prompts.split(",") if x.strip()]
    for lv in levels:
        if lv not in ("scarno", "medio", "ufficiale", "ufficiale_task", "nostro", "lingua"):
            sys.exit(f"Livello di prompt sconosciuto: {lv} (scarno, medio, ufficiale, ufficiale_task, nostro, lingua)")
    if levels:
        shots, retries = [0], [0]
        print(f"Scala dei prompt: forzo esempi=0 e retry=0; temperatura {temps} (default 0.01 come la baseline).", flush=True)

    def level_info(lv):
        """(modo per paraphrase.py, livello prompt, suffisso del nome file, testo aggiunto all'etichetta)."""
        if lv == "ufficiale" or (not lv and a.mode == "official"):
            return "official", None, "_official", " official"
        if lv == "nostro":
            return "one", None, "", ""
        if lv:
            return "prompt", lv, f"_p{lv}", f" prompt={lv}"
        return a.mode, None, "", ""     # il nome file cambia solo fuori dal modo 'one': i file vecchi restano validi

    # parametri aggiunti dopo: compaiono nel nome file e nell'etichetta solo se diversi dal default, cosi' i file vecchi restano validi
    xsuf, xlab = "", ""
    for val, nome, short in ((a.top_k, "topk", "k"), (a.top_p, "topp", "p"), (a.repeat_penalty, "rp", "rp")):
        if val is not None:
            xsuf += f"_{short}{val}"
            xlab += f" {nome}={val}"
    if a.num_predict != 1500:
        xsuf += f"_np{a.num_predict}"
        xlab += f" np={a.num_predict}"
    if a.seed != 42:
        xsuf += f"_seed{a.seed}"
        xlab += f" seed={a.seed}"
    if not a.no_eval and not ensure_eval(tools):
        sys.exit(1)
    os.makedirs(a.out_dir, exist_ok=True)
    have = installed(a.host)
    if have is None and not a.report_only:
        print(f"ATTENZIONE: Ollama non risponde su {a.host}. Avvialo (ollama serve) o controlla --host: "
              "senza, i file mancanti non possono essere generati.", flush=True)
    env = dict(os.environ, PYTHONUTF8="1")
    cache_path = os.path.join(a.out_dir, "valutazioni.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}

    # frasi usate: una ogni K (stesso insieme per generazione e per valutazione)
    gold_paths, sizes, train_paths = {}, {}, {}
    for L in list(langs):
        p = find_train(root, L)
        if p is None:
            print(f"Lingua {L}: non trovo {os.path.join(root, L, 'train.json')} (ne' train.gold.json): controlla --root, salto")
            langs.remove(L)
            continue
        train_paths[L] = p
        data = json.load(open(p, encoding="utf-8"))[::a.every]
        if a.n:
            data = data[: a.n]
        os.makedirs(os.path.join(a.out_dir, L), exist_ok=True)
        gp = os.path.join(a.out_dir, L, f"gold_e{a.every}_n{a.n}.json")
        json.dump(data, open(gp, "w", encoding="utf-8"), ensure_ascii=False)
        gold_paths[L], sizes[L] = os.path.abspath(gp), len(data)

    configs = [(m, s, r, t, lv) for m in models for lv in (levels or [""]) for s, r, t in itertools.product(shots, retries, temps)]
    total, k = len(configs) * len(langs), 0
    rows = []
    for (model, sh, rt, tp, lv) in configs:
        pmode, plevel, msuf, mlab = level_info(lv)
        msuf, mlab = msuf + xsuf, mlab + xlab
        if have is not None and model not in have and (model + ":latest") not in have:
            print(f"== {model}: non installato (ollama pull {model}), salto", flush=True)
            k += len(langs)
            continue
        label = f"{model} s{sh} r{rt} t{tp}" + mlab
        for L in langs:
            k += 1
            base = os.path.abspath(os.path.join(a.out_dir, L, f"{safe(model)}_s{sh}_r{rt}_t{tp}_e{a.every}_n{a.n}{msuf}"))
            secs = ""
            if not os.path.exists(base + ".json") and a.report_only:
                continue
            if not os.path.exists(base + ".json"):
                cmd = [sys.executable, os.path.join(HERE, "paraphrase.py"), "--data", train_paths[L],
                       "--lang", L, "--model", model, "--mode", pmode, "--retry", str(rt), "--shots", str(sh),
                       "--every", str(a.every), "--n", str(a.n), "--temperature", str(tp), "--seed", str(a.seed),
                       "--host", a.host, "--out", base]
                if plevel:
                    cmd += ["--prompt", plevel]
                if a.top_k is not None:
                    cmd += ["--top-k", str(a.top_k)]
                if a.top_p is not None:
                    cmd += ["--top-p", str(a.top_p)]
                if a.repeat_penalty is not None:
                    cmd += ["--repeat-penalty", str(a.repeat_penalty)]
                if a.num_predict != 1500:
                    cmd += ["--num-predict", str(a.num_predict)]
                if model.startswith("gpt-oss"):
                    cmd += ["--think", "low"]
                elif model.startswith(("qwen3", "gemma4")):
                    cmd += ["--think", "off"]
                print(f"[{k}/{total}] {label} | {L}: genero ({sizes[L]} frasi)...", flush=True)
                t0 = time.time()
                with open(base + ".log", "w", encoding="utf-8") as lg:
                    r = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env)
                secs = int(time.time() - t0)
                if r.returncode != 0 or not os.path.exists(base + ".json"):
                    print(f"   ERRORE (vedi {base}.log), salto", flush=True)
                    continue
            else:
                print(f"[{k}/{total}] {label} | {L}: file gia' presente, riuso", flush=True)
            res = cache.get(base)
            if res is None and not a.no_eval:
                pred_path, n_empty = fix_empty(gold_paths[L], base + ".json")
                if n_empty:
                    print(f"   {n_empty} parafrasi vuote sostituite con la frase originale (valgono 0)", flush=True)
                cmd = [sys.executable, "evaluate_nodiv.py", gold_paths[L], pred_path]
                if L == "JA":
                    cmd.append("--is_JA")
                ev = subprocess.run(cmd, cwd=tools, capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", env=env)
                res = parse_eval(ev.stdout + ev.stderr)
                if res:
                    cache[base] = res
                    json.dump(cache, open(cache_path, "w", encoding="utf-8"))
                else:
                    print("   valutazione non riuscita:", (ev.stdout + ev.stderr)[-250:].replace("\n", " "), flush=True)
            row = {"lingua": L, "configurazione": label, "modello": model, "shots": sh, "retry": rt,
                   "temperatura": tp, "seed": a.seed, "every": a.every, "frasi": sizes[L],
                   "BERTScore": res[0] if res else "", "valutate": res[1] if res else "",
                   "zeri": res[2] if res else "", "secondi": secs}
            rows.append(row)
            print("   ->", {x: row[x] for x in ("BERTScore", "valutate", "zeri", "secondi")}, flush=True)

    if not rows:
        return
    with open(os.path.join(a.out_dir, "risultati_lingue.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader(); w.writerows(rows)

    # tabella lingue x configurazioni, con macro-media
    labels = list(dict.fromkeys(r["configurazione"] for r in rows))
    table = []
    for lab in labels:
        sc = {r["lingua"]: r["BERTScore"] for r in rows if r["configurazione"] == lab and r["BERTScore"] != ""}
        mean = sum(sc.values()) / len(sc) if sc else None
        table.append((lab, sc, mean))
    table.sort(key=lambda x: -(x[2] if x[2] is not None else -1))
    cols = [L for L in langs]
    print("\n" + "configurazione".ljust(34) + "".join(L.rjust(7) for L in cols) + "  MEDIA  n.lingue")
    for lab, sc, mean in table:
        print(lab.ljust(34) + "".join((f"{sc[L]:.1f}" if L in sc else "-").rjust(7) for L in cols)
              + (f"{mean:7.2f}" if mean is not None else "      -") + f"  {len(sc)}/{len(cols)}")
    with open(os.path.join(a.out_dir, "pivot_lingue.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["configurazione"] + cols + ["media", "n_lingue"])
        for lab, sc, mean in table:
            w.writerow([lab] + [sc.get(L, "") for L in cols] + [round(mean, 2) if mean is not None else "", len(sc)])
    print("\nSalvati: " + os.path.join(a.out_dir, "risultati_lingue.csv") + "  e  " + os.path.join(a.out_dir, "pivot_lingue.csv"))
    print("Le medie sono confrontabili solo tra configurazioni con lo stesso numero di lingue.")


if __name__ == "__main__":
    main()
