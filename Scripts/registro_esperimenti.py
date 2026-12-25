#!/usr/bin/env python3
"""Registro unico degli esperimenti: un solo CSV con media e punteggi per lingua di ogni step,
sempre confrontati con la baseline ufficiale, e i fallimenti segnati in modo esplicito. Solo libreria standard. v1

Come si usa (dopo ogni lancio di confronta_lingue.py, dalla stessa cartella da cui l'hai lanciato):

  1) la baseline ufficiale (--mode official), una volta per ogni modello:
     python registro_esperimenti.py --step 01_baseline --baseline --descrizione "prompt e parametri ufficiali"

  2) ogni esperimento successivo:
     python registro_esperimenti.py --step 02_prompt_scarno --descrizione "prompt minimo" --nota "..."
     python registro_esperimenti.py --step 07_retry --descrizione "retry 1,2,3" --filtro "r2"

  3) vedere lo stato e i fallimenti:
     python registro_esperimenti.py --mostra

Legge confronto_lingue\\risultati_lingue.csv (lo scrive confronta_lingue.py a ogni lancio: contiene SOLO le
configurazioni di quell'ultimo lancio) e aggiunge una riga per configurazione a registro_esperimenti.csv.
Per i parametri che confronta_lingue.py non scrive (top_k, top_p, livello del prompt...) usa --params "top_k=20".
Se rilanci lo stesso step con la stessa configurazione, la riga viene sostituita, non duplicata.

Come si decide l'esito (ricalcolato a ogni lancio, sempre contro la baseline dello STESSO modello):
  - il confronto e' sulle lingue presenti in entrambe e solo se --every e' uguale (una prova con --every 10 non si
    confronta con la baseline completa: risulta 'non confrontabile')
  - media: delta > soglia = migliora; delta < -soglia = peggiora; altrimenti 'nessun effetto' (soglia 0.5 punti)
  - per lingua: +-2 punti (la soglia e' una stima grossolana: il seed non e' mai stato variato, per una soglia vera
    servono 3 seed)
  - fallimento = si se: peggiora, nessun effetto, mancano lingue rispetto alla baseline, valutazione mancante, oppure
    lo segni tu con --fallimento "motivo" (es. "il modello riscrive la frase in un'altra lingua")
"valutate" = frasi con un BERTScore vero, "zeri" = frasi azzerate (idioma ancora presente): frasi totali = valutate + zeri.
Le colonne con i numeri usano il punto decimale (per Sheets: File > Importa, separatore ';').
"""
import argparse, csv, datetime, os, sys

LANGS = "EL FA FR HE JA KA LV PL PT RO SL SV UK".split()
BASE = ["step", "data", "descrizione", "baseline", "modello", "configurazione", "modo", "shots", "retry",
        "temperatura", "seed", "every", "params", "fallimento_manuale", "n_lingue", "media", "zeri", "valutate", "pct_zeri"]
DERIVED = ["delta_vs_baseline", "esito", "fallimento", "motivo_fallimento", "lingue_migliorate", "lingue_peggiorate", "nota"]
FIELDS = BASE + LANGS + DERIVED


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(v):
    return sum(v) / len(v) if v else None


def leggi_runs(path, filtro, escludi=""):
    if not os.path.exists(path):
        sys.exit(f"Non trovo {path}: lancia prima confronta_lingue.py (poi esegui questo dalla stessa cartella) o passa --runs.")
    groups = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            if filtro and filtro not in r["configurazione"]:
                continue
            if escludi and escludi in r["configurazione"]:
                continue
            k = (r["modello"], r["configurazione"], r["shots"], r["retry"], r["temperatura"], r["seed"], r["every"])
            groups.setdefault(k, []).append(r)
    return groups


def nuovo_record(k, rows, a):
    modello, conf, shots, retry, temp, seed, every = k
    rec = {c: "" for c in FIELDS}
    rec.update(step=a.step, data=datetime.date.today().isoformat(), descrizione=a.descrizione,
               baseline="si" if a.baseline else "", modello=modello, configurazione=conf,
               modo="official" if "official" in conf.split() else "prompt" if "prompt=" in conf else "nostro", shots=shots, retry=retry,
               temperatura=temp, seed=seed, every=every, params=a.params, fallimento_manuale=a.fallimento, nota=a.nota)
    sc = {}
    zeri = val = 0
    for r in rows:
        v = num(r["BERTScore"])
        if v is not None:
            sc[r["lingua"]] = v
            zeri += int(num(r["zeri"]) or 0)
            val += int(num(r["valutate"]) or 0)
    for L in LANGS:
        if L in sc:
            rec[L] = round(sc[L], 2)
    rec["n_lingue"] = len(sc)
    rec["media"] = round(mean(list(sc.values())), 2) if sc else ""
    rec["zeri"], rec["valutate"] = zeri, val
    rec["pct_zeri"] = round(100 * zeri / (zeri + val), 1) if (zeri + val) else ""   # frasi = valutate + zeri
    rec["_rows"] = len(rows)          # per accorgersi di lingue senza valutazione
    return rec


def chiave(r):
    return (r["step"], r["configurazione"], r["params"], str(r["every"]))


def ricalcola(righe, soglia, soglia_l):
    for r in righe:
        for c in DERIVED[:-1]:
            r[c] = ""
        base = [b for b in righe if b["baseline"] == "si" and b["modello"] == r["modello"]
                and str(b["every"]) == str(r["every"])]
        base = sorted(base, key=lambda b: b["data"])[-1] if base else None
        motivi = []
        if r["fallimento_manuale"]:
            motivi.append(r["fallimento_manuale"])
        if base is r:
            r["esito"] = "baseline"
            r["delta_vs_baseline"] = 0
            r["fallimento"] = "si" if motivi else "no"
            r["motivo_fallimento"] = "; ".join(motivi)
            continue
        if base is None:
            altri = any(b["baseline"] == "si" and b["modello"] == r["modello"] for b in righe)
            r["esito"] = "non confrontabile (--every diverso dalla baseline)" if altri else "senza baseline di questo modello"
        else:
            comuni = [L for L in LANGS if num(r[L]) is not None and num(base[L]) is not None]
            mancano = [L for L in LANGS if num(base[L]) is not None and num(r[L]) is None]
            if mancano:
                motivi.append("mancano lingue rispetto alla baseline: " + ",".join(mancano))
            if not comuni:
                r["esito"] = "non confrontabile (nessuna lingua in comune)"
            else:
                d = mean([num(r[L]) for L in comuni]) - mean([num(base[L]) for L in comuni])
                r["delta_vs_baseline"] = round(d, 2)
                r["esito"] = "migliora" if d > soglia else "peggiora" if d < -soglia else "nessun effetto"
                if len(comuni) < len([L for L in LANGS if num(base[L]) is not None]):
                    r["esito"] += f" (su {len(comuni)} lingue)"
                dl = {L: num(r[L]) - num(base[L]) for L in comuni}
                r["lingue_migliorate"] = ",".join(f"{L}{x:+.1f}" for L, x in dl.items() if x > soglia_l)
                r["lingue_peggiorate"] = ",".join(f"{L}{x:+.1f}" for L, x in dl.items() if x < -soglia_l)
                if r["esito"].startswith("peggiora"):
                    motivi.append(f"peggiora la media di {abs(d):.2f} punti")
                elif r["esito"].startswith("nessun"):
                    motivi.append(f"nessun effetto (delta {d:+.2f}, entro +-{soglia})")
        if r["_rows"] and int(r["n_lingue"] or 0) < int(r["_rows"]):
            motivi.append("valutazione mancante in alcune lingue")
        r["fallimento"] = "si" if motivi else "no"
        r["motivo_fallimento"] = "; ".join(motivi)


def carica(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        righe = list(csv.DictReader(fh, delimiter=";"))
    for r in righe:
        for c in FIELDS:
            r.setdefault(c, "")
        r["_rows"] = r["n_lingue"] or 0
    return righe


def salva(path, righe):
    cart = os.path.dirname(os.path.abspath(path))
    os.makedirs(cart, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter=";", extrasaction="ignore")
            w.writeheader()
            w.writerows(righe)
    except PermissionError:
        sys.exit(f"Non riesco a scrivere {path}: chiudilo se e' aperto in Excel e rilancia.")


def mostra(righe):
    if not righe:
        print("Registro vuoto.")
        return
    print("step".ljust(20) + "configurazione".ljust(34) + "media".rjust(7) + "delta".rjust(8) + "  esito".ljust(46) + "fallimento")
    for r in righe:
        print(r["step"][:19].ljust(20) + r["configurazione"][:33].ljust(34) + str(r["media"]).rjust(7)
              + str(r["delta_vs_baseline"]).rjust(8) + ("  " + r["esito"])[:45].ljust(46) + r["fallimento"])
    fall = [r for r in righe if r["fallimento"] == "si"]
    print(f"\nFALLIMENTI ({len(fall)}):")
    for r in fall:
        print(f" - [{r['step']}] {r['configurazione']}: {r['motivo_fallimento']}"
              + (f"  (peggiorano: {r['lingue_peggiorate']})" if r["lingue_peggiorate"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registro", default="registro_esperimenti.csv", help="il CSV unico (metti il percorso nel repo: Results\\Tables\\...)")
    ap.add_argument("--runs", default=os.path.join("confronto_lingue", "risultati_lingue.csv"))
    ap.add_argument("--step", help="nome dello step, es. 02_prompt_scarno")
    ap.add_argument("--descrizione", default="")
    ap.add_argument("--baseline", action="store_true", help="queste righe sono la baseline ufficiale del loro modello")
    ap.add_argument("--params", default="", help="parametri non scritti da confronta_lingue.py, es. 'top_k=20'")
    ap.add_argument("--fallimento", default="", help="segna come fallimento queste righe e spiega perche'")
    ap.add_argument("--nota", default="")
    ap.add_argument("--filtro", default="", help="prende solo le configurazioni la cui etichetta contiene questo testo")
    ap.add_argument("--escludi", default="", help="salta le configurazioni la cui etichetta contiene questo testo (es. 'official' per non duplicare la baseline)")
    ap.add_argument("--soglia", type=float, default=0.5, help="punti di media sotto i quali non c'e' effetto (default 0.5)")
    ap.add_argument("--soglia-lingua", type=float, default=2.0)
    ap.add_argument("--mostra", action="store_true", help="stampa il registro e i fallimenti, senza aggiungere nulla")
    a = ap.parse_args()

    righe = carica(a.registro)
    if not a.mostra:
        if not a.step:
            sys.exit("Serve --step (es. --step 02_prompt_scarno), oppure --mostra.")
        groups = leggi_runs(a.runs, a.filtro, a.escludi)
        if not groups:
            sys.exit("Nessuna configurazione trovata (controlla --runs e --filtro).")
        nuove = [nuovo_record(k, rows, a) for k, rows in groups.items()]
        if a.baseline:
            for r in nuove:
                if r["modo"] != "official":
                    print(f"ATTENZIONE: {r['configurazione']} e' segnata come baseline ma non e' --mode official.")
        vecchie = {chiave(r): i for i, r in enumerate(righe)}
        for r in nuove:
            k = chiave(r)
            if k in vecchie:
                righe[vecchie[k]] = r
            else:
                righe.append(r)
        print(f"Aggiunte/aggiornate {len(nuove)} righe allo step {a.step}.")
    ricalcola(righe, a.soglia, a.soglia_lingua)
    if not a.mostra:
        salva(a.registro, righe)
        print(f"Salvato: {os.path.abspath(a.registro)}")
    mostra(righe)


if __name__ == "__main__":
    main()
