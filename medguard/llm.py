"""Answer generation: OpenAI when a key is set, otherwise an extractive fallback.

The extractive mode needs no API key, so tests, CI and the free demo always
work. It returns the most relevant source lines with citations.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import yaml

from medguard.config import LLM_MODEL, OPENAI_API_KEY, PROMPTS_DIR
from medguard.index import tokenize

# USD per 1M tokens (input, output). Estimates for cost monitoring; update as prices change.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4o": (2.50, 10.00)}


@dataclass
class Generation:
    text: str
    mode: str                 # llm | extractive
    model: str
    prompt_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0


@lru_cache(maxsize=4)
def load_prompt(name: str = "answer_v1") -> dict:
    return yaml.safe_load((PROMPTS_DIR / f"{name}.yaml").read_text())


def format_sources(sources: list[dict]) -> str:
    return "\n\n".join(f"[S{i}] ({s['doc_type']}, {s['date']})\n{s['text']}" for i, s in enumerate(sources, 1))


def generate(question: str, patient: str, sources: list[dict], api_key: str | None = None) -> Generation:
    prompt = load_prompt()
    key = api_key if api_key is not None else OPENAI_API_KEY
    if not key:
        return _extractive(question, sources, prompt["version"])
    from openai import OpenAI  # imported lazily so offline mode has no hard dependency

    client = OpenAI(api_key=key)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"].format(
                patient=patient, question=question, sources=format_sources(sources))},
        ],
    )
    usage = resp.usage
    pin, pout = PRICES.get(LLM_MODEL, (0.0, 0.0))
    return Generation(
        text=resp.choices[0].message.content.strip(),
        mode="llm",
        model=LLM_MODEL,
        prompt_version=prompt["version"],
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cost_usd=round((usage.prompt_tokens * pin + usage.completion_tokens * pout) / 1e6, 6),
        latency_ms=int((time.time() - t0) * 1000),
    )


def _extractive(question: str, sources: list[dict], version: str, max_lines: int = 8) -> Generation:
    q = set(tokenize(question))
    scored = []
    for i, s in enumerate(sources, 1):
        lines = s["text"].splitlines()
        for j, line in enumerate(lines[1:], 1):
            line = line.strip().lstrip("- ").strip()
            if len(line) < 8 or line.startswith(("Patient:", "Provider:", "Follow-up")):
                continue
            overlap = len(q & set(tokenize(line)))
            # Prefer the top-ranked sources first, then lines that share words with the question.
            scored.append(((len(sources) - i) * 3 + overlap * 2 + line.startswith("ACTIVE") - j * 0.01, i, line))
    scored.sort(reverse=True)
    picked, seen = [], set()
    for _, i, line in scored:
        if line in seen:
            continue
        seen.add(line)
        picked.append(f"- {line} [S{i}]")
        if len(picked) >= max_lines:
            break
    text = ("Relevant record entries (extractive mode, no LLM configured):\n" + "\n".join(picked)) if picked \
        else "Not found in the available record."
    return Generation(text=text, mode="extractive", model="none", prompt_version=version)
