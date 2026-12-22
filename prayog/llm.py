"""One small chat interface over three back ends, with token counts and latency for every call.

ollama - open models on this machine (no key).
gemini - Google AI Studio free tier, needs GEMINI_API_KEY.   groq - Groq free tier, needs GROQ_API_KEY.
Keys are read from the environment only and are never logged or saved.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)  # [{"name": str, "args": dict}]


class MissingKey(RuntimeError):
    pass


def _key(name: str) -> str:
    if not os.environ.get(name):
        raise MissingKey(f"{name} is not set")
    return os.environ[name]


class Ollama:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434"):
        self.name, self.model, self.url = f"ollama:{model}", model, url

    def available(self) -> bool:
        try:
            return self.model in [m["name"] for m in httpx.get(f"{self.url}/api/tags", timeout=3).json()["models"]]
        except httpx.HTTPError:
            return False

    def chat(self, messages, temperature=0.0, max_tokens=128, seed=0, tools=None, schema=None) -> Reply:
        body = {"model": self.model, "messages": messages, "stream": False, "think": False, "keep_alive": "10m",
                "options": {"temperature": temperature, "num_predict": max_tokens, "seed": seed, "num_ctx": 4096}}
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        r = httpx.post(f"{self.url}/api/chat", json=body, timeout=900)
        r.raise_for_status()
        d = r.json()
        calls = [{"name": c["function"]["name"], "args": c["function"].get("arguments") or {}}
                 for c in d["message"].get("tool_calls") or []]
        # the model load is excluded so the first request is comparable with the rest
        return Reply(d["message"].get("content") or "", d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                     (d["total_duration"] - d.get("load_duration", 0)) / 1e9, calls)


def _post_with_retry(url, headers, body, tries=6):
    """Free tiers rate-limit hard: wait and retry on 429/5xx. Returns (json, seconds of the successful call)."""
    for i in range(tries):
        t0 = time.perf_counter()
        r = httpx.post(url, headers=headers, json=body, timeout=120)
        if r.status_code not in (429, 500, 502, 503) or i == tries - 1:
            r.raise_for_status()
            return r.json(), time.perf_counter() - t0
        time.sleep(float(r.headers.get("retry-after", 5 * 2 ** i)))


class Gemini:
    def __init__(self, model: str):
        self.name, self.model, self.key = f"gemini:{model}", model, _key("GEMINI_API_KEY")

    def available(self) -> bool:
        return True

    def chat(self, messages, temperature=0.0, max_tokens=128, seed=0, tools=None, schema=None) -> Reply:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                             for m in messages if m["role"] != "system"],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens, "seed": seed}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        d, s = _post_with_retry(f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                                {"x-goog-api-key": self.key}, body)
        parts = (d.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        u = d.get("usageMetadata", {})
        return Reply("".join(p.get("text", "") for p in parts), u.get("promptTokenCount", 0),
                     u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0), s)


class Groq:
    def __init__(self, model: str):
        self.name, self.model, self.key = f"groq:{model}", model, _key("GROQ_API_KEY")

    def available(self) -> bool:
        return True

    def chat(self, messages, temperature=0.0, max_tokens=128, seed=0, tools=None, schema=None) -> Reply:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "seed": seed}
        if tools:
            body["tools"] = tools
        d, s = _post_with_retry("https://api.groq.com/openai/v1/chat/completions",
                                {"Authorization": f"Bearer {self.key}"}, body)
        m = d["choices"][0]["message"]
        calls = [{"name": c["function"]["name"], "args": json.loads(c["function"]["arguments"] or "{}")}
                 for c in m.get("tool_calls") or []]
        return Reply(m.get("content") or "", d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"], s, calls)


def make_llm(spec: str):
    """'ollama:llama3.2:3b', 'gemini:<model>' or 'groq:<model>'."""
    kind, model = spec.split(":", 1)
    return {"ollama": Ollama, "gemini": Gemini, "groq": Groq}[kind](model)
