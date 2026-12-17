#!/usr/bin/env python3
"""Controllo dell'ambiente prima di lanciare i giri. Solo libreria standard. v1

Dice cosa manca (Python, pacchetti, Ollama, modelli, dati, evaluate_nodiv.py) e come sistemarlo.
Non modifica niente, tranne con --fix: in quel caso crea evaluate_nodiv.py se manca.

  python scripts/setup_check.py --root "<percorso>/par-parseme" --models gemma4:12b,ministral-3:14b,ministral-3:3b
"""
import argparse, importlib.util, json, os, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ALL = "EL,FA,FR,HE,JA,KA,LV,PL,PT,RO,SL,SV,UK"
ok_all = True


def report(ok, text, hint=""):
    global ok_all
    ok_all = ok_all and ok
    print(("[OK]    " if ok else "[MANCA] ") + text)
    if not ok and hint:
        print("        -> " + hint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="cartella par-parseme (con le cartelle delle lingue e tools)")
    ap.add_argument("--models", default="gemma4:12b", help="modelli che vuoi usare, separati da virgola")
    ap.add_argument("--langs", default=ALL)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--fix", action="store_true", help="crea evaluate_nodiv.py se manca")
    a = ap.parse_args()

    report(sys.version_info >= (3, 8), f"Python {sys.version.split()[0]}", "serve Python 3.8 o piu' recente")

    for mod, pip in (("bert_score", "bert-score"), ("spacy", "spacy"), ("regex", "regex")):
        report(importlib.util.find_spec(mod) is not None, f"pacchetto {pip}", f"pip install {pip}   (oppure: pip install -r requirements.txt)")
    ja = a.langs.upper().find("JA") >= 0
    if ja:
        has_ja = importlib.util.find_spec("ja_core_news_sm") is not None
        report(has_ja, "modello spaCy ja_core_news_sm (serve per il giapponese)", "python -m spacy download ja_core_news_sm")

    have = None
    try:
        with urllib.request.urlopen(a.host + "/api/tags", timeout=10) as r:
            have = {m["name"] for m in json.load(r)["models"]}
        report(True, f"Ollama risponde su {a.host} ({len(have)} modelli installati)")
    except Exception:
        report(False, f"Ollama non risponde su {a.host}", "installalo da https://ollama.com e avvialo (ollama serve); serve solo per generare, non per valutare o fare le catene")
    if have is not None:
        for m in [x.strip() for x in a.models.split(",") if x.strip()]:
            report(m in have or (m + ":latest") in have, f"modello {m}", f"ollama pull {m}")

    root = os.path.abspath(a.root)
    tools = os.path.join(root, "tools")
    report(os.path.isdir(root), f"cartella dati {root}", "scarica sharedtask-data e punta --root a par-parseme (con le cartelle delle lingue e tools); i dati non sono nel repo")
    if os.path.isdir(root):
        missing = [L for L in a.langs.upper().split(",")
                   if not any(os.path.exists(os.path.join(root, L, n)) for n in ("train.json", "train.gold.json"))]
        report(not missing, "train.json / train.gold.json in ogni lingua" + (f" (mancano: {', '.join(missing)})" if missing else ""),
               "controlla --root e i nomi delle cartelle delle lingue")
        has_ev = os.path.exists(os.path.join(tools, "evaluate_nodiv.py"))
        if not has_ev and a.fix and os.path.exists(os.path.join(tools, "evaluate.py")):
            r = subprocess.run([sys.executable, os.path.join(HERE, "make_evaluate_nodiv.py")], cwd=tools,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            print("        " + (r.stdout + r.stderr).strip())
            has_ev = os.path.exists(os.path.join(tools, "evaluate_nodiv.py"))
        report(has_ev, "tools/evaluate_nodiv.py",
               "rilancia con --fix, oppure: cd tools; python <repo>/scripts/make_evaluate_nodiv.py (parte dall'evaluate.py ufficiale)")

    for f in ("paraphrase.py", "confronta_lingue.py", "combina_modelli.py", "make_evaluate_nodiv.py"):
        report(os.path.exists(os.path.join(HERE, f)), f"script {f} nella stessa cartella", "gli script devono stare tutti insieme")

    print("\n" + ("Tutto a posto: prova con la prova rapida di HOW_TO_USE.md." if ok_all
                  else "Sistema le voci [MANCA] e rilancia questo controllo."))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
