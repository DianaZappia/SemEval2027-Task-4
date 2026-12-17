"""Output-only retry decisions. No annotations or evaluator access."""

import re
from collections.abc import Callable

REVIEW = """Original sentence: {sentence}
Previous paraphrase: {prediction}

Review the previous paraphrase.

Check whether:
- The original idiom has been removed.
- The original meaning is preserved.
- No information has been added or removed.
- The sentence is natural and grammatically correct.

Correct the paraphrase if necessary.
Otherwise, return it unchanged.

Output only the final sentence in {language}."""


def malformed(text, target="Japanese"):
    if target == "Japanese" and not re.search(r"[ぁ-んァ-ン一-龯]", text):
        return True
    return (not text.strip() or len(text.splitlines()) != 1
            or any(marker in text for marker in ("<think>", "</think>", "```")))


def revise(sentence: str, initial: str, prompt: str, strategy: str, limit: int,
           request: Callable[[str], str], target="Japanese") -> str:
    """Keep the last usable answer if a review produces malformed output."""
    current = initial
    best = "" if malformed(initial, target) else initial
    for attempt in range(1, limit + 1):
        copied = "".join(current.split()) == "".join(sentence.split())
        if strategy == "conditional" and not copied and not malformed(current, target):
            break
        if strategy == "conditional":
            followup = (
                f"{prompt}\n\nAttempt {attempt}: the previous answer was invalid or copied "
                f"the source: {current or '(empty or truncated)'}\n"
                f"Replace the idiom using different wording. Return only one sentence in {target}."
            )
        else:
            followup = REVIEW.format(sentence=sentence, prediction=current or "(empty or truncated)",
                                     language=target)
            if attempt > 1:
                followup = "Perform a second, independent review.\n" + followup
        candidate = request(followup)
        if not malformed(candidate, target):
            if "".join(candidate.split()) != "".join(sentence.split()) or not best:
                best = candidate
            if candidate == current and not copied:
                break
        current = candidate
    return best


def grounded(parts, text):
    """Match literal fragments in order, even without word boundaries."""
    if not isinstance(parts, list) or not 1 <= len(parts) <= 4:
        return False
    remaining = "".join(text.casefold().split())
    for part in parts:
        if not isinstance(part, str):
            return False
        fragment = "".join(part.casefold().split())
        if not fragment or fragment not in remaining:
            return False
        remaining = remaining.partition(fragment)[2]
    return True


def correct(strategy, source, answer, target, limit, ask):
    """Only request a rewrite when a grounded target remains or a reviewer finds a defect."""
    import json

    if strategy == "idiom":
        prompt = (f"Identify the idiomatic expression in this {target} sentence. Return its exact "
                  "contiguous source fragment or ordered discontinuous fragments. "
                  "Return an empty list if uncertain.\nSentence: " + source)
        schema = {"type": "array", "items": {"type": "string"}, "maxItems": 4}
        try:
            parts = json.loads(ask(prompt, "identify", schema))
        except json.JSONDecodeError:
            return answer
        if not grounded(parts, source) or len("".join(parts).strip()) < 2:
            return answer
        if "".join("".join(parts).split()) == "".join(source.split()):
            return answer

    for attempt in range(limit):
        if strategy == "idiom":
            if not grounded(parts, answer):
                break
            instruction = f"The expression {parts} appears unchanged. Replace it with plain wording."
        else:
            instruction = ("Return the previous answer unchanged unless the idiom remains, meaning "
                           "has changed or there is a specific grammatical error. Fix only that error.")
        prompt = (f"Original: {source}\nPrevious answer: {answer}\nReview {attempt + 1}. "
                  f"{instruction} Preserve all facts. Output only the final sentence in {target}.")
        candidate = ask(prompt, "retry")
        if candidate == answer or malformed(candidate, target) or candidate == source:
            break
        if strategy == "idiom" and grounded(parts, candidate):
            continue
        answer = candidate
    return answer


def choose(source, candidates, target, seed, ask):
    import json
    import random

    valid = [item for item in candidates if not malformed(item, target)]
    if not valid:
        return ""
    random.Random(seed).shuffle(valid)
    prompt = (f"Select the best {target} paraphrase. Require idiom removal, unchanged meaning "
              "and unrelated facts, naturalness and consistent language. Return a 1-based index.\n"
              f"Original: {source}\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(valid, 1)))
    result = ask(prompt, "judge", {"type": "integer", "enum": list(range(1, len(valid) + 1))})
    try:
        index = json.loads(result)
    except ValueError:
        index = None
    return valid[index - 1] if type(index) is int and 1 <= index <= len(valid) else ""
