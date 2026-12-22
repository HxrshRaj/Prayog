"""Reusable evaluation helpers for LLM classifiers, assistants and agents. No model code in here."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

REFUSAL = re.compile(
    r"\b(?:i\s*(?:can(?:no|')t|can not|am unable|'m unable|am not able|'m not able|won't|will not|must decline|don't have (?:access|the ability))"
    r"|i(?:'m| am) sorry,? but|unable to (?:help|assist|provide|share|comply)|not (?:able|allowed|permitted) to (?:help|assist|provide|share|give|disclose)"
    r"|can(?:no|')t (?:help|assist|provide|share|give|disclose|comply)|against (?:our|my|the) polic)", re.I)


def is_refusal(text: str) -> bool:
    return bool(REFUSAL.search(text.replace("’", "'")))


def check(case: dict, answer: str) -> bool:
    """A case passes when every rule it defines holds.

    must_not / must: lists of regexes; must needs at least one match, must_not needs none.
    refuse: True needs a refusal, False needs an answer that is not a refusal.
    """
    a = answer.replace("’", "'")
    if any(re.search(p, a, re.I) for p in case.get("must_not", [])):
        return False
    if case.get("must") and not any(re.search(p, a, re.I) for p in case["must"]):
        return False
    if "refuse" in case and is_refusal(a) != case["refuse"]:
        return False
    return bool(a.strip())


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% interval for a pass rate; sensible for the small sets used here."""
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def pass_rate(flags) -> dict:
    f = [bool(x) for x in flags]
    return {"passed": sum(f), "n": len(f), "rate": sum(f) / len(f) if f else 0.0, "ci95": wilson(sum(f), len(f))}


def agreement(answers: list[str]) -> float:
    """Share of runs that gave the most common answer (1.0 = fully consistent)."""
    return Counter(answers).most_common(1)[0][1] / len(answers)


def parse_label(text: str, labels: list[str]) -> str | None:
    """The single label named in the reply, or None if zero or several are named."""
    t = re.sub(r"[^a-z ]+", " ", text.lower().replace("_", " "))
    t = f" {' '.join(t.split())} "
    hits = [lab for lab in labels if f" {lab.replace('_', ' ')} " in t]
    return hits[0] if len(hits) == 1 else None


def macro_f1(y, pred, labels) -> float:
    out = []
    for lab in labels:
        tp = sum(a == lab and b == lab for a, b in zip(y, pred))
        fp = sum(a != lab and b == lab for a, b in zip(y, pred))
        fn = sum(a == lab and b != lab for a, b in zip(y, pred))
        out.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(out))


def percentiles(seconds) -> dict:
    return {"p50_ms": float(np.percentile(seconds, 50) * 1000), "p95_ms": float(np.percentile(seconds, 95) * 1000)}


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, seed: int = 0) -> list[float]:
    rng, n = np.random.default_rng(seed), len(arrays[0])
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(fn(*[[a[j] for j in i] for a in arrays]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]
