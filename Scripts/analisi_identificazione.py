#!/usr/bin/env python3
"""Quanto bene i modelli individuano l'espressione, e cosa succede dopo. Solo libreria standard. v1

Non genera niente: legge i .csv gia' prodotti da confronta_lingue.py (cartella confronto_lingue\\<LINGUA>\\).
In ogni .csv ci sono l'espressione gold e quella trovata dal modello (colonna 'espressione_trovata_dal_modello',
riempita quando il giro usa il retry). Per ogni modello e lingua calcola:
  - identificazione giusta: almeno meta' delle parole del gold sono nell'espressione trovata (stessa regola di paraphrase.py)
  - identificazione esatta: stesse parole del gold
  - idioma ancora presente nella parafrasi finale (controllo 'largo' sul gold), separato per identificazione giusta / sbagliata
Serve a capire se i modelli sbagliano perche' non trovano l'espressione o perche' non sanno toglierla.
Il gold si usa SOLO per questa analisi, non per decidere niente.

Esempio (PowerShell, da C:\\Users\\Roberto\\Desktop\\polito\\LLM4SE):
  python analisi_identificazione.py
  python analisi_identificazione.py --models gemma4:12b,ministral-3:14b --langs RO,HE,PT
  python analisi_identificazione.py --esporta RO --model gemma4:12b     (elenco leggibile delle frasi sbagliate)
"""
import argparse, csv, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paraphrase as P
import confronta_lingue as C

TAG = "s0_r2_t0.01_e1_n0"


def truthy(x):
    return str(x).strip().lower() == "true"


def leggi(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def valuta_riga(r):
    """(ident_giusta, ident_esatta, idioma_presente) per una riga, o None se manca l'identificazione."""
    g = set(P.toks(r.get("espressione_gold", "")))
    f = set(P.toks(r.get("espressione_trovata_dal_modello", "")))
    if not g or not f:
        return None
    ok = len(g & f) / len(g) >= 0.5
    esatta = g == f
    resta = truthy(r.get("ancora_presente_largo_auto")) or P.unchanged(r.get("originale", ""), r.get("parafrasi_modello", ""))
    return ok, esatta, resta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="confronto_lingue")
    ap.add_argument("--langs", default=C.ALL)
    ap.add_argument("--models", default="", help="separati da virgola (default: tutti quelli trovati)")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--esporta", default="", help="codice lingua: scrive un elenco leggibile delle frasi in cui l'idioma resta")
    ap.add_argument("--model", default="gemma4:12b", help="modello per --esporta")
    a = ap.parse_args()

    langs = [x.strip().upper() for x in a.langs.split(",") if x.strip()]
    if a.models:
        models = [m.strip() for m in a.models.split(",") if m.strip()]
    else:
        names = set()
        for p in glob.glob(os.path.join(a.out_dir, "*", f"*_{a.tag}.csv")):
            names.add(os.path.basename(p)[: -len(f"_{a.tag}.csv")])
        models = sorted(names)
    if not models:
        sys.exit(f"Non trovo file *_{a.tag}.csv in {a.out_dir}\\<LINGUA>: lancia dalla cartella dove c'e' confronto_lingue.")

    righe, per_modello = [], {}
    for m in models:
        tot = {"n": 0, "ok": 0, "es": 0, "resta_ok": 0, "n_ok": 0, "resta_ko": 0, "n_ko": 0}
        for L in langs:
            p = os.path.join(a.out_dir, L, f"{C.safe(m)}_{a.tag}.csv")
            if not os.path.exists(p):
                continue
            P.NOSPACE = L == "JA"
            c = {"n": 0, "ok": 0, "es": 0, "resta_ok": 0, "n_ok": 0, "resta_ko": 0, "n_ko": 0}
            for r in leggi(p):
                v = valuta_riga(r)
                if v is None:
                    continue
                ok, es, resta = v
                c["n"] += 1; c["ok"] += ok; c["es"] += es
                if ok:
                    c["n_ok"] += 1; c["resta_ok"] += resta
                else:
                    c["n_ko"] += 1; c["resta_ko"] += resta
            if c["n"]:
                righe.append({"modello": m, "lingua": L, **c})
                for k in tot:
                    tot[k] += c[k]
        per_modello[m] = tot

    pct = lambda a_, b_: f"{100 * a_ / b_:5.1f}" if b_ else "    -"
    print("\nIDENTIFICAZIONE (percentuale di frasi in cui l'espressione trovata coincide almeno per meta' col gold)\n")
    print("modello".ljust(22) + "".join(L.rjust(6) for L in langs) + "   TUTTE")
    for m in models:
        cells = []
        for L in langs:
            r = next((x for x in righe if x["modello"] == m and x["lingua"] == L), None)
            cells.append((f"{100 * r['ok'] / r['n']:.0f}" if r else "-").rjust(6))
        t = per_modello[m]
        print(m[:21].ljust(22) + "".join(cells) + "   " + (pct(t["ok"], t["n"]) if t["n"] else "-"))

    print("\nCOSA SUCCEDE DOPO (su tutte le lingue): idioma ancora presente nella parafrasi finale\n")
    print("modello".ljust(22) + "frasi".rjust(7) + "ident.giusta".rjust(14) + "ident.esatta".rjust(14)
          + "resta|giusta".rjust(14) + "resta|sbagliata".rjust(17))
    for m in models:
        t = per_modello[m]
        if t["n"]:
            print(m[:21].ljust(22) + str(t["n"]).rjust(7) + (pct(t["ok"], t["n"]) + "%").rjust(14)
                  + (pct(t["es"], t["n"]) + "%").rjust(14) + (pct(t["resta_ok"], t["n_ok"]) + "%").rjust(14)
                  + (pct(t["resta_ko"], t["n_ko"]) + "%").rjust(17))
    print("\nLettura: 'resta|giusta' = quante volte l'idioma resta anche se l'espressione e' stata trovata bene (il modello non sa toglierla);"
          "\n'resta|sbagliata' = quante volte resta quando l'identificazione era sbagliata (il retry non puo' aiutare).")

    if righe:
        out = os.path.join(a.out_dir, "identificazione.csv")
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(righe[0]), delimiter=";")
            w.writeheader(); w.writerows(righe)
        print(f"\nSalvato: {out}")

    if a.esporta:
        L = a.esporta.upper()
        P.NOSPACE = L == "JA"
        p = os.path.join(a.out_dir, L, f"{C.safe(a.model)}_{a.tag}.csv")
        if not os.path.exists(p):
            sys.exit(f"manca {p}")
        out = os.path.join(a.out_dir, f"errori_{L}_{C.safe(a.model)}.csv")
        rows = []
        for r in leggi(p):
            v = valuta_riga(r)
            if v is None or not v[2]:
                continue
            rows.append({"sent_id": r.get("sent_id"), "originale": r.get("originale"),
                         "gold": r.get("espressione_gold"), "trovata_dal_modello": r.get("espressione_trovata_dal_modello"),
                         "identificazione": "giusta" if v[0] else "SBAGLIATA", "parafrasi": r.get("parafrasi_modello"),
                         "retry": r.get("tentativi_extra"), "tuo_giudizio": ""})
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["vuoto"], delimiter=";")
            w.writeheader(); w.writerows(rows)
        print(f"\n{len(rows)} frasi {L} con l'idioma ancora presente ({a.model}) -> {out} (colonna 'tuo_giudizio' da compilare)")


if __name__ == "__main__":
    main()
