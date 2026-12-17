"""An immutable run description and small, explicit experiment grids."""

from dataclasses import dataclass, replace

from .src.model import LOCAL, MODEL
from .src.prompts import TERMS

MODELS = (MODEL, "qwen2.5:14b", "qwen3:8b", "qwen3:14b", "gemma3:12b")
STAGES = ("single", "models", "prompts", "terminology", "shots", "similarity",
          "retries", "decomposition", "split", "baseline")


@dataclass(frozen=True)
class Run:
    language: str = "JA"
    model: str = MODEL
    ollama_url: str = LOCAL
    prompt_language: str = "en"
    prompt_version: str = "original"
    shots: int = 0
    selection_strategy: str = "none"
    architecture: str = "direct"
    retry_strategy: str = "none"
    max_retries: int = 0

    # Empty settings retain the historical run fingerprint.
    settings: dict | None = None

    def control(self):
        settings = dict(self.settings or {})
        settings.pop("retry_temperature", None)
        return replace(self, retry_strategy="none", max_retries=0, settings=settings or None)


def plan(stage, base, models=MODELS, winner=None):
    """Vary a single factor. Only random shots and retries use the winning prompt."""
    if stage == "single":
        return [base]
    if stage == "models":
        return [replace(base, model=name) for name in models]
    if stage in ("prompts", "terminology"):
        variants = TERMS if stage == "terminology" else ["generalized"]
        return [base] + [replace(base, prompt_version=v) for v in variants]
    if stage == "decomposition":
        return [base] + [replace(base, architecture=a) for a in ("structured", "chained")]
    if stage in ("retries", "shots"):
        if not winner:
            raise ValueError("Complete the prompts experiment on this endpoint first")
        base = replace(base, prompt_version=winner)
    if stage == "retries":
        return [base] + [replace(base, retry_strategy=s, max_retries=n)
                         for s in ("conditional", "refine") for n in (1, 2)]
    if stage in ("shots", "similarity"):
        strategy = "random" if stage == "shots" else "similarity"
        return [base] + [replace(base, shots=k, selection_strategy=strategy)
                         for k in (1, 3, 5, 10, 20)]
    raise ValueError(f"Unknown experiment: {stage}")
