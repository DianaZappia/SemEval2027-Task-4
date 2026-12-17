"""Crea evaluate_nodiv.py accanto a evaluate.py: stesso calcolo del BERTScore,
ma senza la parte di diversita' (che richiede diversutils, non installabile su Windows)
e senza il tokenizzatore giapponese (inutile per il rumeno).
Uso, dalla cartella tools:  python make_evaluate_nodiv.py
L'originale evaluate.py NON viene modificato."""
src = open("evaluate.py", encoding="utf-8").read()
reps = [
    ("import diversutils\n",
     "try:\n    import diversutils\nexcept ImportError:\n    diversutils = None\n"),
    ('ja_tokenizer = spacy.load("ja_core_news_sm")',
     'try:\n    ja_tokenizer = spacy.load("ja_core_news_sm")\nexcept Exception:\n    ja_tokenizer = None'),
    ("    evaluate_diversity(predictions, references_creative, references_minimal, original_texts)\n\n####",
     "    if diversutils is not None:\n        evaluate_diversity(predictions, references_creative, references_minimal, original_texts)\n    else:\n        print('\\n(Diversita non calcolata: diversutils non installato)')\n\n####"),
]
for old, new in reps:
    assert src.count(old) == 1, f"pezzo non trovato o ripetuto: {old[:40]!r}"
    src = src.replace(old, new)
open("evaluate_nodiv.py", "w", encoding="utf-8").write(src)
print("Creato evaluate_nodiv.py")
