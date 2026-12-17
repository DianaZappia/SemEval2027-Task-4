"""Diana's paraphrase.py v7, mode one, zero demonstrations. Blind text only."""
import re
import unicodedata


def last_line(raw):
    out = re.sub(r"<think>.*?</think>", "", raw.strip(), flags=re.S).strip()
    return out.splitlines()[-1].strip().strip('"') if out else ""


# Localized from Diana's ONE, IDENT and RETRY templates (SHA256 924624d50a38...).
ONE = (
    "You are a {language} language expert. Rewrite the sentence below so that it keeps "
    "exactly the same meaning but no longer contains any idiom or multiword expression "
    "(fixed phrase, compound noun, light-verb construction, idiomatic adjective phrase) "
    "from the original: replace it with different words. Change as little as possible of "
    "the rest. Keep correct {language} grammar.\n"
    "Answer with the rewritten sentence only, no comments.\n\n"
    "Sentence: {s}\nRewritten:"
)
IDENT = (
    "The {language} sentence below contains exactly one multiword expression (an idiom, "
    "a fixed compound noun, a light-verb construction, or an idiomatic "
    "adjective phrase). Find it and copy it exactly as it appears in the sentence.\n"
    "Answer with the expression only, no comments.\n\n"
    "Sentence: {s}\nExpression:"
)
RETRY = (
    "You are a {language} language expert. Original sentence:\n{s}\n\n"
    "Your previous rewrite was:\n{p}\n\n"
    "It is NOT acceptable: {why}\n"
    "Rewrite the ORIGINAL sentence again so that the expression \"{e}\" is gone: replace it "
    "(or just part of it) with different, ordinary words, or delete it if the sentence still "
    "makes sense. Do not use another idiom, fixed phrase or light-verb construction instead. "
    "Keep the same meaning, change as little as possible of the rest, correct {language}.\n"
    "Answer with the rewritten sentence only, no comments.\nRewritten:"
)


def tokens(text, language):
    parts = text if language in ("Japanese", "Chinese") else text.split()
    words = []
    for part in parts:
        letters = unicodedata.normalize("NFD", part.lower())
        word = re.sub(r"[^\w]", "", "".join(c for c in letters if unicodedata.category(c) != "Mn"))
        if word:
            words.append(word)
    return words


def reason(source, prediction, found, language):
    """Match Diana's unchanged and still_there_wide checks, including short prefixes."""
    current = tokens(prediction, language)
    if tokens(source, language) == current:
        return "it is identical to the original sentence."
    expression = tokens(found, language)
    if not expression or not prediction:
        return ""
    if language in ("Japanese", "Chinese"):
        present = "".join(expression) in "".join(current)
    else:
        present = {w[:5] for w in expression} <= {w[:5] for w in current}
    return f'it still contains the expression "{found}".' if present else ""


def payload(name, prompt, options, think, api="chat"):
    body = dict(model=name, stream=False, options=options)
    if think is not None:
        body["think"] = think
    if api == "chat":
        body["messages"] = [dict(role="user", content=prompt)]
    else:
        body.update(prompt=prompt, truncate=False, shift=False)
    return body
