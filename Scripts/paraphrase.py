#!/usr/bin/env python3
"""Par-PARSEME (SemEval-2027 Task 4) con Ollama locale. Solo libreria standard. v7 (multilingua: --lang RO|JA|..., --every)

Modalita':
  --mode one  : un passo (come la baseline ufficiale): frase -> parafrasi
  --mode two  : due passi: 1) il modello individua l'espressione, 2) la parafrasa togliendola
  --mode official : prompt della baseline ufficiale RACAI (temperatura 0.01), da confrontare con 'one'

Esempi (PowerShell):
  python paraphrase.py --data RO\\train.json --model gpt-oss:20b --think low --mode one --n 10 --out r1
  python paraphrase.py --data RO\\train.json --model gpt-oss:20b --think low --mode two --n 10 --out r2

Output: <out>.json (formato ufficiale per evaluate.py) e <out>.csv (per la revisione manuale I/S/G 0-3).
"""
import argparse, csv, json, os, re, time, unicodedata, urllib.error, urllib.request

LANG_NAMES = {"EL": "Greek", "FA": "Persian", "FR": "French", "HE": "Hebrew", "JA": "Japanese",
              "KA": "Georgian", "LV": "Latvian", "PL": "Polish", "PT": "Portuguese", "RO": "Romanian",
              "SL": "Slovene", "SV": "Swedish", "UK": "Ukrainian", "EN": "English", "IT": "Italian"}
NOSPACE = False   # True per le lingue senza spazi tra le parole (giapponese): confronti a livello di carattere


def resolve_lang(lang, data_path):
    """--lang puo' essere un codice (RO), un nome (Romanian) o mancare (si usa la cartella del file dati)."""
    if lang:
        return LANG_NAMES.get(lang.upper(), lang)
    folder = os.path.basename(os.path.dirname(os.path.abspath(data_path))).upper()
    return LANG_NAMES.get(folder, "Romanian")


def localize(prompt, lang):
    p = prompt.replace("Romanian", lang)
    if lang != "Romanian":   # cose specifiche del rumeno
        p = p.replace(", with diacritics", "").replace(" with diacritics", "").replace(" such as 'a avea loc'", "")
    return p


def wlen(s):
    return len(s) // 2 if NOSPACE else len(s.split())

ONE = (
    "You are a Romanian language expert. Rewrite the sentence below so that it keeps "
    "exactly the same meaning but no longer contains any idiom or multiword expression "
    "(fixed phrase, compound noun, light-verb construction, idiomatic adjective phrase) "
    "from the original: replace it with different words. Change as little as possible of "
    "the rest. Keep correct Romanian grammar, with diacritics.\n"
    "Answer with the rewritten sentence only, no comments.\n\n"
    "Sentence: {s}\nRewritten:"
)
IDENT = (
    "The Romanian sentence below contains exactly one multiword expression (an idiom, "
    "a fixed compound noun, a light-verb construction such as 'a avea loc', or an idiomatic "
    "adjective phrase). Find it and copy it exactly as it appears in the sentence.\n"
    "Answer with the expression only, no comments.\n\n"
    "Sentence: {s}\nExpression:"
)
TWO = (
    "You are a Romanian language expert. In the sentence below, the expression \"{e}\" must "
    "be removed. Rewrite the sentence so that it keeps exactly the same meaning but does NOT "
    "contain that expression (you may reuse at most some of its words, never all of them). "
    "Do not use another idiom. Change as little as possible of the rest. Keep correct Romanian "
    "grammar, with diacritics.\nAnswer with the rewritten sentence only, no comments.\n\n"
    "Sentence: {s}\nRewritten:"
)


RETRY = (
    "You are a Romanian language expert. Original sentence:\n{s}\n\n"
    "Your previous rewrite was:\n{p}\n\n"
    "It is NOT acceptable: {why}\n"
    "Rewrite the ORIGINAL sentence again so that the expression \"{e}\" is gone: replace it "
    "(or just part of it) with different, ordinary words, or delete it if the sentence still "
    "makes sense. Do not use another idiom, fixed phrase or light-verb construction instead. "
    "Keep the same meaning, change as little as possible of the rest, correct Romanian with diacritics.\n"
    "Answer with the rewritten sentence only, no comments.\nRewritten:"
)

SHOTS_HEAD = (
    "Here are examples of correct rewrites from the same language (in each one the idiom or fixed "
    "expression has been replaced by ordinary, different words; even fixed terms, compound nouns and "
    "everyday collocations count as expressions and must be changed or removed):\n\n"
)

# Prompt della baseline ufficiale (racai-ai/mwe_baseline, templates/template_paraphrasing_*.txt)
OFFICIAL_SYS = (
    "You are a linguist specialized in identifying and working with multiword expressions. "
    "Multiword expressions are idiosyncratic interpretations that cross word boundaries. "
    "Named entities are not multiword expressions."
)
OFFICIAL_USER = (
    "Rephrase the following sentence in the {lang} language to remove multiword expressions. "
    "Keep the same meaning without multiword expressions. Preserve as many words as possible. "
    "Do not provide explanations. Respond only with the rephrased sentence. SENTENCE\n```{s}```\n"
)

# Scala dei prompt per lo studio (--mode prompt --prompt LIVELLO). I parametri sono quelli della baseline; cambia solo il testo.
# Il livello 'ufficiale' e' --mode official; il livello 'nostro' e' --mode one con --retry 0 (vedi confronta_lingue.py --prompts).
TASK_NOTE = ("The sentence contains exactly one idiomatic or multiword expression (an idiom, a fixed compound noun, "
             "a light-verb construction or an idiomatic adjective phrase). Replace it with different, ordinary words; "
             "do not use another idiom in its place. ")
PROMPT_LEVELS = {
    # livello: (messaggio di sistema o None, testo utente con {lang} e {s})
    "scarno": (None, "Paraphrase the following sentence in the {lang} language. "
                     "Respond only with the paraphrase. SENTENCE\n```{s}```\n"),
    "medio": (None, "Rephrase the following sentence in the {lang} language to remove multiword expressions. "
                    "Respond only with the rephrased sentence. SENTENCE\n```{s}```\n"),
    "ufficiale_task": (OFFICIAL_SYS, OFFICIAL_USER.replace("Respond only with the rephrased sentence.",
                                                          TASK_NOTE + "Respond only with the rephrased sentence.")),
}


def get_text(it):
    """Frase grezza: 'raw_text' nei file vecchi, 'text' nei file nuovi."""
    return it["raw_text"] if "raw_text" in it else it["text"]


def get_id_key(it):
    return "sent_id" if "sent_id" in it else "source_sent_id"


def norm(w):
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w]", "", w)


def toks(text):
    if NOSPACE:
        return [t for t in (norm(c) for c in text) if t]
    return [t for t in (norm(w) for w in text.split()) if t]


def gold_expr(item):
    ann = item.get("ann_text") or item.get("text", "")  # nei file nuovi l'annotato e' 'ann_text'
    return "; ".join(re.findall(r"\[\[(.*?)\]\]", ann))


def still_there(expr, pred):
    """Controllo grezzo: True se TUTTE le parole dell'espressione sono ancora nella frase."""
    t = toks(expr)
    if not t or not pred:
        return None
    if NOSPACE:
        return "".join(t) in "".join(toks(pred))
    words = set(toks(pred))
    return all(x in words for x in t)


def stems(text, k=5):
    if NOSPACE:
        s = "".join(toks(text))
        return [s[i:i + 2] for i in range(max(len(s) - 1, 1))] if s else []
    return [t[:k] for t in toks(text)]


def still_there_wide(expr, pred):
    """Controllo 'largo': confronta i primi 5 caratteri di ogni parola, cosi' prende anche le forme flesse."""
    if NOSPACE:
        return still_there(expr, pred)
    t = stems(expr)
    if not t or not pred:
        return None
    ps = set(stems(pred))
    return all(x in ps for x in t)


def unchanged(orig, pred):
    return toks(orig) == toks(pred)


def minimal_ref(it):
    """Parafrasi 'Minimal' di riferimento (formato vecchio: label 'Minimal: ...'; nuovo: paraphrases)."""
    for x in it.get("paraphrases", []) or []:
        if str(x.get("type", "")).lower().startswith("min"):
            return x.get("text", "")
    for x in it.get("label", []) or []:
        if x.lower().startswith("minimal:"):
            return x.split(":", 1)[1].strip()
    return ""


def build_pool(data):
    """Candidati per gli esempi: frasi corte con Minimal valida (diversa dall'originale, senza piu' l'espressione)."""
    pool = []
    for it in data:
        g, ref, s = gold_expr(it), minimal_ref(it), get_text(it)
        if not g or not ref or wlen(s) > 16 or unchanged(s, ref):
            continue
        if still_there_wide(g, ref):
            continue
        pool.append({"s": s, "ref": ref, "tipo": it.get("MWE_type", ""), "gold": g, "id": it.get(get_id_key(it))})
    return pool


def pick_shots(pool, cur_item, n):
    """n esempi diversi dalla frase corrente e senza le sue parole-espressione; un po' di tipi diversi (VID/NID/AdjID)."""
    cur_id, cur_g = cur_item.get(get_id_key(cur_item)), set(stems(gold_expr(cur_item)))
    ok = [e for e in pool if e["id"] != cur_id and e["s"] != get_text(cur_item)
          and not (cur_g and cur_g & set(stems(e["gold"])))]
    by = {}
    for e in ok:
        by.setdefault(e["tipo"], []).append(e)
    out, order = [], sorted(by)
    k = 0
    while len(out) < n and any(by.values()):
        t = order[k % len(order)]
        if by[t]:
            out.append(by[t].pop(0))
        k += 1
    return out


def shots_text(shots):
    return SHOTS_HEAD + "".join(f"Sentence: {e['s']}\nRewritten: {e['ref']}\n\n" for e in shots)


def chat(a, prompt, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": a.model, "stream": False,
            "options": {"temperature": a.temperature, "num_predict": 1500},
            "messages": msgs}
    if a.seed is not None:
        body["options"]["seed"] = a.seed
    if a.think in ("off", "false", "no"):
        body["think"] = False          # modelli che ragionano (es. qwen3): niente ragionamento
    elif a.think:
        body["think"] = a.think
    for attempt in range(2):
        req = urllib.request.Request(a.host + "/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.load(r)["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            if e.code == 400 and "think" in body:   # il modello non supporta 'think': riprova senza
                del body["think"]
                continue
            raise
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        if out:
            return out.splitlines()[-1].strip().strip('"')
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--mode", choices=["one", "two", "official", "prompt"], default="one",
                    help="official = prompt della baseline ufficiale (temperatura 0.01)")
    ap.add_argument("--prompt", choices=sorted(PROMPT_LEVELS), default="medio",
                    help="solo con --mode prompt: livello della scala dei prompt")
    ap.add_argument("--lang", default=None, help="codice (RO, JA, ...) o nome della lingua; se manca si ricava dalla cartella del file dati")
    ap.add_argument("--think", default="", help="gpt-oss: low | medium | high; modelli come qwen3: off")
    ap.add_argument("--n", type=int, default=10, help="quante frasi (0 = tutte)")
    ap.add_argument("--skip", type=int, default=0, help="salta le prime N frasi")
    ap.add_argument("--every", type=int, default=1, help="prende una frase ogni K (campione sparso, per prove piu' rapide)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--retry", type=int, default=0,
                    help="max nuovi tentativi se la parafrasi e' identica o contiene ancora l'espressione "
                         "individuata dal modello (NON usa il gold, funziona anche sul test cieco)")
    ap.add_argument("--shots", type=int, default=0,
                    help="quanti esempi 'frase -> Minimal' dal train mettere nel prompt (solo --mode one); 0 = nessuno")
    ap.add_argument("--seed", type=int, default=None, help="seed fisso per la replicabilita'")
    ap.add_argument("--temperature", type=float, default=None, help="default 0.3 (0.01 in mode official)")
    a = ap.parse_args()
    if a.temperature is None:
        a.temperature = 0.01 if a.mode in ("official", "prompt") else 0.3

    global ONE, IDENT, TWO, RETRY, SHOTS_HEAD, NOSPACE
    a.lang = resolve_lang(a.lang, a.data)
    NOSPACE = a.lang in ("Japanese", "Chinese")
    ONE, IDENT, TWO, RETRY, SHOTS_HEAD = (localize(p, a.lang) for p in (ONE, IDENT, TWO, RETRY, SHOTS_HEAD))
    print(f"Lingua: {a.lang}  modello: {a.model}  retry: {a.retry}  shots: {a.shots}  temp: {a.temperature}  seed: {a.seed}", flush=True)

    data = json.load(open(a.data, encoding="utf-8"))[a.skip:]
    if a.every > 1:
        data = data[::a.every]
    if a.n:
        data = data[: a.n]
    pool = build_pool(json.load(open(a.data, encoding="utf-8"))) if a.shots else []
    preds, rows, t0 = [], [], time.time()
    for i, it in enumerate(data, 1):
        s, gold = get_text(it), gold_expr(it)
        idk = get_id_key(it)
        found = ""
        if a.mode == "two":
            found = chat(a, IDENT.format(s=s))
            pred = chat(a, TWO.format(e=found, s=s))
        elif a.mode == "prompt":
            sp, up = PROMPT_LEVELS[a.prompt]
            pred = chat(a, up.format(lang=a.lang, s=s), system=sp)
        elif a.mode == "official":
            pred = chat(a, OFFICIAL_USER.format(lang=a.lang, s=s), system=OFFICIAL_SYS)
        else:
            prompt = ONE.format(s=s)
            if a.shots:
                prompt = shots_text(pick_shots(pool, it, a.shots)) + prompt
            pred = chat(a, prompt)
        tentativi = 0
        if a.retry:
            if not found:
                found = chat(a, IDENT.format(s=s))
            for _ in range(a.retry):
                if unchanged(s, pred):
                    why = "it is identical to the original sentence."
                elif found and still_there_wide(found, pred):
                    why = f"it still contains the expression \"{found}\"."
                else:
                    break
                tentativi += 1
                new = chat(a, RETRY.format(s=s, p=pred, why=why, e=found))
                if new:
                    pred = new
        # il controllo usa l'espressione gold se c'e' (train.json), altrimenti nulla
        check = still_there(gold, pred) if gold else None
        id_ok = None
        if a.mode == "two" and gold:
            g, f = set(toks(gold)), set(toks(found))
            id_ok = bool(g & f) and len(g & f) / max(len(g), 1) >= 0.5
        preds.append({idk: it[idk], "prediction": pred})
        rows.append({
            "n": a.skip + i, "sent_id": it[idk], "tipo": it.get("MWE_type", ""),
            "originale": s, "espressione_gold": gold, "espressione_trovata_dal_modello": found,
            "identificazione_ok_auto": id_ok, "parafrasi_modello": pred,
            "espressione_ancora_presente_auto": check,
            "ancora_presente_largo_auto": still_there_wide(gold, pred) if gold else None,
            "tentativi_extra": tentativi,
            "I_espressione_sparita_0_3": "", "S_resto_del_senso_0_3": "", "G_naturale_0_3": "",
        })
        print(f"[{i}/{len(data)}] {s[:70]}\n   gold: {gold} | trovata: {found}\n   -> {pred[:110]}  (ancora presente: {check})",
              flush=True)
    json.dump(preds, open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(a.out + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader(); w.writerows(rows)
    n = len(rows)
    print(f"\nFatto in {time.time()-t0:.0f}s su {n} frasi.")
    print("Espressione ancora presente (grezzo):", sum(r["espressione_ancora_presente_auto"] is True for r in rows), "/", n)
    print("Espressione ancora presente (largo, con flessioni):", sum(r["ancora_presente_largo_auto"] is True for r in rows), "/", n)
    print("Frasi con almeno un retry:", sum(r["tentativi_extra"] > 0 for r in rows))
    print("Parafrasi vuote:", sum(1 for r in rows if not r["parafrasi_modello"]))
    if a.mode == "two":
        print("Identificazione giusta (grezzo):", sum(r["identificazione_ok_auto"] is True for r in rows), "/", n)
    print(f"File: {a.out}.json  {a.out}.csv")


if __name__ == "__main__":
    main()
