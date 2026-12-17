#!/usr/bin/env python3
"""Combina i risultati GIA' GENERATI di due o piu' modelli: catena di riserva. Solo libreria standard. v1

Idea: per ogni frase si prende la parafrasi del primo modello della catena; se quella e' da scartare
(vuota, uguale all'originale, oppure contiene ancora l'espressione che il modello stesso ha individuato)
si passa alla parafrasi del modello successivo, e cosi' via. Se nessuno passa, resta quella del primo.
La regola NON usa il gold (vale anche sul test cieco): usa solo la frase originale, la parafrasi e
l'espressione trovata dal modello (colonna 'espressione_trovata_dal_modello' del .csv di ogni giro).
Non genera niente: legge i file di confronto_lingue (cartella --out-dir) e valuta con evaluate_nodiv.py.

Esempio (PowerShell, da C:\\Users\\Roberto\\Desktop\\polito\\LLM4SE), prima solo i conteggi (pochi secondi):
  python combina_modelli.py --root "sharedtask-data-master-par-parseme\\sharedtask-data-master-par-parseme\\par-parseme" `
     --chain gemma4:12b,ministral-3:14b --no-eval
Poi con la valutazione (BERTScore con filtro, tutte le lingue):
  python combina_modelli.py --root "..." --chain gemma4:12b,ministral-3:14b
Opzioni: --oracolo aggiunge la variante con il controllo che usa il gold (limite superiore, NON utilizzabile sul test).
"""
import argparse, csv, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paraphrase as P          # toks, still_there_wide, unchanged (stessi controlli del retry)
import confronta_lingue as C    # safe, parse_eval, fix_empty, ALL


def truthy(x):
    return str(x).strip().lower() == "true"


def load_run(out_dir, L, model, tag):
    base = os.path.abspath(os.path.join(out_dir, L, f"{C.safe(model)}_{tag}"))
    for ext in (".csv", ".json"):
        if not os.path.exists(base + ext):
            raise FileNotFoundError(base + ext)
    with open(base + ".csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    preds = json.load(open(base + ".json", encoding="utf-8"))
    if len(rows) != len(preds):
        raise ValueError(f"{base}: {len(rows)} righe nel csv e {len(preds)} nel json")
    return rows, preds


def motivo_scarto(row, pred, extra=()):
    """'' se la parafrasi va bene; altrimenti il motivo. Usa solo originale, parafrasi ed espressione trovata."""
    p = (pred or "").strip()
    if not p:
        return "vuota"
    if P.unchanged(row.get("originale", ""), p):
        return "uguale"
    f = (row.get("espressione_trovata_dal_modello") or "").strip()
    if f and P.still_there_wide(f, p):
        return "espressione"
    return ""


def motivo_scarto_incrociato(row, pred, extra=()):
    """Come 'auto', ma controlla anche con le espressioni individuate dagli ALTRI modelli della catena."""
    p = (pred or "").strip()
    if not p:
        return "vuota"
    if P.unchanged(row.get("originale", ""), p):
        return "uguale"
    for f in extra:
        f = (f or "").strip()
        if f and P.still_there_wide(f, p):
            return "espressione"
    return ""


def motivo_scarto_oracolo(row, pred, extra=()):
    """Come sopra, ma con il controllo 'largo' sull'espressione GOLD (solo per il limite superiore)."""
    p = (pred or "").strip()
    if not p:
        return "vuota"
    if P.unchanged(row.get("originale", ""), p):
        return "uguale"
    return "espressione" if truthy(row.get("ancora_presente_largo_auto")) else ""


def valuta(pred_json, gold_path, L, tools, env, cache, cache_path):
    key = pred_json[:-5]
    if key in cache:
        return cache[key]
    pred_path, n_empty = C.fix_empty(gold_path, pred_json)
    cmd = [sys.executable, "evaluate_nodiv.py", gold_path, pred_path]
    if L == "JA":
        cmd.append("--is_JA")
    ev = subprocess.run(cmd, cwd=tools, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    res = C.parse_eval(ev.stdout + ev.stderr)
    if res:
        cache[key] = res
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
    else:
        print("   valutazione non riuscita:", (ev.stdout + ev.stderr)[-250:].replace("\n", " "), flush=True)
    return res


def combina(runs, regola):
    """runs: lista di (rows, preds) nell'ordine della catena. Restituisce (testi scelti, indice del modello scelto)."""
    n = len(runs[0][0])
    for rows, preds in runs[1:]:
        for i in range(n):
            if rows[i].get("sent_id") != runs[0][0][i].get("sent_id"):
                raise ValueError("le righe dei modelli non sono nello stesso ordine")
    chosen, which = [], []
    for i in range(n):
        pick = 0
        for m, (rows, preds) in enumerate(runs):
            extra = [r[0][i].get("espressione_trovata_dal_modello") for r in runs]
            if not regola(rows[i], preds[i]["prediction"], extra):
                pick = m
                break
        else:
            pick = 0
        chosen.append(runs[pick][1][i]["prediction"])
        which.append(pick)
    return chosen, which


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="cartella par-parseme (con le lingue e tools)")
    ap.add_argument("--chain", required=True, help="modelli in ordine di priorita', separati da virgola")
    ap.add_argument("--langs", default=C.ALL)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--retry", type=int, default=2)
    ap.add_argument("--temperature", default="0.01", help="come nel nome dei file (0.01)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out-dir", default="confronto_lingue")
    ap.add_argument("--no-eval", action="store_true", help="solo conteggi, niente BERTScore")
    ap.add_argument("--incrociata", action="store_true", help="aggiunge la regola che controlla anche con le espressioni degli altri modelli")
    ap.add_argument("--oracolo", action="store_true", help="aggiunge la variante con controllo sul gold (limite superiore)")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    tools = os.path.join(root, "tools")
    if not a.no_eval and not C.ensure_eval(tools):
        sys.exit(1)
    chain = [m.strip() for m in a.chain.split(",") if m.strip()]
    if len(chain) < 2:
        sys.exit("--chain vuole almeno due modelli")
    langs = [x.strip().upper() for x in a.langs.split(",") if x.strip()]
    tag = f"s{a.shots}_r{a.retry}_t{a.temperature}_e{a.every}_n{a.n}"
    name = "+".join(C.safe(m) for m in chain)
    env = dict(os.environ, PYTHONUTF8="1")
    cache_path = os.path.join(a.out_dir, "valutazioni.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    regole = [("auto", motivo_scarto)] + ([("incrociata", motivo_scarto_incrociato)] if a.incrociata else []) + ([("oracolo", motivo_scarto_oracolo)] if a.oracolo else [])

    out_rows = []
    tab = {}   # (lingua, colonna) -> valore
    for L in langs:
        P.NOSPACE = L == "JA"
        try:
            runs = [load_run(a.out_dir, L, m, tag) for m in chain]
        except FileNotFoundError as e:
            print(f"{L}: manca {e}, salto", flush=True)
            continue
        gold_path = os.path.abspath(os.path.join(a.out_dir, L, f"gold_e{a.every}_n{a.n}.json"))
        # punteggi dei singoli modelli (dalla cache del confronto, o valutandoli)
        if not a.no_eval:
            for m in chain:
                key = os.path.abspath(os.path.join(a.out_dir, L, f"{C.safe(m)}_{tag}"))
                res = cache.get(key) or valuta(key + ".json", gold_path, L, tools, env, cache, cache_path)
                tab[(L, m)] = res[0] if res else None
        n = len(runs[0][0])
        for nome_regola, regola in regole:
            chosen, which = combina(runs, regola)
            primo = runs[0][0]
            cambiate = [i for i in range(n) if which[i] != 0]
            da_scartare = [i for i in range(n) if regola(primo[i], runs[0][1][i]["prediction"],
                           [r[0][i].get("espressione_trovata_dal_modello") for r in runs])]
            nessuno = [i for i in da_scartare if which[i] == 0]
            # controllo di precisione con il gold (solo per capire se la regola sceglie bene)
            veri = sum(1 for i in cambiate if truthy(primo[i].get("ancora_presente_largo_auto"))
                       and not truthy(runs[which[i]][0][i].get("ancora_presente_largo_auto")))
            inutili = sum(1 for i in cambiate if not truthy(primo[i].get("ancora_presente_largo_auto")))
            peggiori = sum(1 for i in cambiate if truthy(runs[which[i]][0][i].get("ancora_presente_largo_auto")))
            out = os.path.abspath(os.path.join(a.out_dir, L, f"combo_{name}_{nome_regola}_{tag}.json"))
            preds = [dict(p) for p in runs[0][1]]
            for i, t in enumerate(chosen):
                preds[i]["prediction"] = t
            json.dump(preds, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            res = None if a.no_eval else valuta(out, gold_path, L, tools, env, cache, cache_path)
            col = f"catena ({nome_regola})"
            tab[(L, col)] = res[0] if res else None
            zeri = res[2] if res else ""
            print(f"{L} [{nome_regola}] frasi {n}: il primo modello va scartato in {len(da_scartare)}, "
                  f"sostituite {len(cambiate)} (con espressione tolta davvero secondo il gold: {veri}; "
                  f"gia' a posto: {inutili}; ancora presente nel sostituto: {peggiori}); "
                  f"nessun modello passa: {len(nessuno)}"
                  + (f"; BERTScore {res[0]} (zeri {zeri})" if res else ""), flush=True)
            out_rows.append({"lingua": L, "regola": nome_regola, "frasi": n, "da_scartare": len(da_scartare),
                             "sostituite": len(cambiate), "sostituzioni_riuscite_gold": veri,
                             "sostituzioni_inutili": inutili, "ancora_presente_nel_sostituto": peggiori,
                             "nessuno_passa": len(nessuno), "BERTScore": res[0] if res else "",
                             "zeri": zeri})

    if not out_rows:
        return
    csv_path = os.path.join(a.out_dir, f"combo_{name}.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]), delimiter=";")
        w.writeheader(); w.writerows(out_rows)

    if not a.no_eval:
        cols = chain + [f"catena ({r[0]})" for r in regole]
        ls = [L for L in langs if any((L, c) in tab for c in cols)]
        print("\n" + "lingua".ljust(8) + "".join(c[:22].rjust(24) for c in cols))
        for L in ls:
            print(L.ljust(8) + "".join(("%.2f" % tab[(L, c)] if tab.get((L, c)) is not None else "-").rjust(24) for c in cols))
        print("MEDIA".ljust(8) + "".join(
            (("%.2f" % (sum(tab[(L, c)] for L in ls) / len(ls))) if all(tab.get((L, c)) is not None for L in ls) else "-").rjust(24)
            for c in cols))
        print(f"({len(ls)} lingue)")
    print(f"\nSalvato: {csv_path}")


if __name__ == "__main__":
    main()
