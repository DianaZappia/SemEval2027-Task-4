"""English instructions with a configurable target, and the original Japanese control."""

TERMS = {
    "mwe": "multiword expression",
    "lexicalized": "lexicalized expression",
    "task-aware": "non-compositional multiword expression, such as a conventional compound or figurative expression",
}
GENERALIZED = """The following sentence in {language} contains an idiomatic expression.

Rewrite the sentence by replacing the idiom with a literal expression that conveys the same contextual meaning.

Requirements:
- Preserve the original meaning.
- Do not introduce or remove information.
- Modify only what is necessary.
- Do not introduce new idiomatic expressions.
- Preserve grammatical correctness, fluency and register.

Return only the paraphrased sentence in {language}."""


def build_prompt(sentence: str, examples: tuple[tuple[str, str], ...] = (),
                 language: str = "en", version: str = "original", target="Japanese",
                 components=(), layout="classic") -> str:
    if language == "en":
        instruction = (
            f"The following {target} sentence contains one idiom. Rewrite it without "
            "the original idiom, preserving both its meaning and the meaning of the "
            "rest of the sentence. Keep the grammar, naturalness and register intact. "
            f"Output only the paraphrased sentence in {target}.\n\n"
        )
        if version == "generalized":
            instruction = GENERALIZED.format(language=target) + "\n\n"
        elif version in TERMS:
            instruction = instruction.replace("idiom", TERMS[version], 1)
            instruction = instruction.replace("original idiom", "original expression" if version == "task-aware"
                                              else "original " + TERMS[version])
        source_label, target_label = "Original: ", "Paraphrase:"
        separator = " "
    elif language == "ja":
        instruction = (
            "次の日本語の文には慣用表現が一つ含まれています。"
            "元の慣用表現を取り除き、その意味と文の残りの意味を保ったまま言い換えてください。"
            "文法、自然さ、文体を保ち、日本語の言い換え文だけを出力してください。\n\n"
        )
        source_label, target_label = "原文：", "言い換え："
        separator = ""
    else:
        raise ValueError(f"Unknown prompt language: {language}")

    if components:
        extra = "\n".join(COMPONENTS[name].format(language=target) for name in components)
        instruction = extra + "\n" + instruction
    if examples and layout == "numbered":
        blocks = [f"Example {i}\nInput: {x}\nOutput: {y}" for i, (x, y) in enumerate(examples, 1)]
        return instruction + "\n\n".join(blocks) + f"\n\nNow rewrite this input: {sentence}\nOutput:"
    demonstrations = "".join(
        f"{source_label}{source}\n{target_label}{separator}{target}\n\n"
        for source, target in examples
    )
    ending = f"\n{target_label}" if examples else ""
    return f"{instruction}{demonstrations}{source_label}{sentence}{ending}"


def first_prompt(sentence, architecture, target="Japanese"):
    if architecture == "direct":
        return build_prompt(sentence, target=target)
    instruction = (
        f"The following {target} sentence contains one idiom. Return only a JSON object "
        f"with {target} string values.\n"
        "idiom: Identify the idiom using its wording in the original sentence.\n"
        f"meaning: Briefly express its contextual meaning in plain, non-idiomatic {target}.\n"
    )
    if architecture == "structured":
        instruction += (
            f"paraphrase: Rewrite the complete {target} sentence by replacing the idiom "
            "with its contextual meaning. iPreserve all other meaning, grammar, naturalness "
            "and register.\n"
        )
    return f"{instruction}\nOriginal: {sentence}"


def second_prompt(sentence, idiom, meaning, target="Japanese"):
    return (
        f"Rewrite the complete {target} sentence by replacing the predicted idiom with "
        "its contextual meaning. Preserve all other meaning, grammar, naturalness and "
        f"register. Output only the paraphrased sentence in {target}.\n\n"
        f"Original: {sentence}\nPredicted idiom: {idiom}\nContextual meaning: {meaning}"
    )

COMPONENTS = {
    "expert": "You are an expert linguist specializing in {language}, with extensive knowledge of its idiomatic expressions.",
    "native": "You are a native speaker of {language}, with an excellent understanding of its natural usage and idiomatic expressions.",
    "lexicographer": "You are an expert in {language} lexicography, semantics and lexicalized expressions.",
    "mwe-aware": "The target may be a multiword expression, including a conventional compound, fixed expression, light-verb construction or figurative expression. It need not be figurative.",
    "minimal": "Modify only the target expression and make any surrounding grammatical adjustments strictly necessary.",
    "balanced": "Prefer local changes, but restructure surrounding words when necessary to preserve meaning and naturalness.",
    "creative": "You may restructure the sentence freely, provided that its original meaning and factual information are preserved.",
    "no-new-idioms": "Do not replace the target expression with another idiomatic expression.",
    "preserve-entities": "Preserve names, titles, dates, numbers and factual information unless modifying them is necessary to paraphrase the target expression.",
    "preserve-language": "Preserve the original language and writing system. Do not introduce unnecessary foreign-language words.",
    "guided": "Identify the target expression, determine its contextual meaning, and replace it with an equivalent ordinary expression. Return only the final sentence.",
    "contextual": "Determine what the expression communicates in its context rather than relying on the literal meaning of its individual words.",
    "verify": "Before returning your answer, verify that the target expression has been removed, the original meaning is preserved, and the result is natural in {language}.",
}
