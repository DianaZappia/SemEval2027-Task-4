"""Generate one Japanese paraphrase through local Ollama."""

import json
from urllib.error import URLError
from urllib.request import Request, urlopen


def build_prompt(sentence: str, examples: tuple[tuple[str, str], ...] = ()) -> str:
    instruction = (
        "次の日本語の文には慣用表現が一つ含まれています。"
        "元の慣用表現を取り除き、その意味と文の残りの意味を保ったまま言い換えてください。"
        "文法、自然さ、文体を保ち、日本語の言い換え文だけを出力してください。\n\n"
    )
    demonstrations = "".join(f"原文：{source}\n言い換え：{target}\n\n"
                             for source, target in examples)
    ending = "\n言い換え：" if examples else ""
    return f"{instruction}{demonstrations}原文：{sentence}{ending}"


def paraphrase(sentence: str, model: str = "qwen2.5:3b",
               examples: tuple[tuple[str, str], ...] = ()) -> str:
    prompt = build_prompt(sentence, examples)
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 192}}
    request = Request("http://127.0.0.1:11434/api/generate",
                      data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Ollama request failed for {model}: {error}") from error
    prediction = result["response"].strip()
    if not prediction or result.get("done_reason") == "length":
        raise RuntimeError("Ollama returned an empty or truncated paraphrase")
    return prediction
