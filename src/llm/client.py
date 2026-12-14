"""OpenAI client with an on-disk cache, a call budget and usage logging.

* Responses are cached in results/llm_cache/<method>.jsonl, keyed by a hash of
  (model, system prompt, user prompt).  Re-running reads the cache and costs
  nothing; the cache is committed so others can reproduce every number without
  an API key.
* Real API calls happen only when live=True (the --live flag).  Without it a
  cache miss raises CacheMiss.
* max_calls caps the number of real calls in one run.
* temperature = 0; the model name and response usage are stored with each entry.

The provider interface (complete(system, user) -> (text, usage)) follows my
HW2 project, so tests can use a fake provider without network access.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "gpt-4.1-mini"
TIMEOUT_SECONDS = 30
CACHE_DIR = Path("results/llm_cache")


class CacheMiss(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class Provider(Protocol):
    model: str

    def complete(self, system: str, user: str) -> tuple[str, dict]: ...


class OpenAIProvider:
    def __init__(self, model: str | None = None):
        from dotenv import load_dotenv
        import openai

        load_dotenv()
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set (put it in .env)")
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        self._client = openai.OpenAI(api_key=key, timeout=TIMEOUT_SECONDS, max_retries=2)

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        res = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        u = res.usage
        usage = {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens, "model_version": res.model}
        return res.choices[0].message.content or "", usage


def cache_key(model: str, system: str, user: str) -> str:
    return hashlib.sha256(f"{model}\n{system}\n{user}".encode("utf-8")).hexdigest()[:24]


class CachedLLM:
    def __init__(self, method: str, provider: Provider | None = None, model: str | None = None,
                 live: bool = False, max_calls: int = 0, cache_dir: Path = CACHE_DIR):
        self.method = method
        self.live = live
        self.max_calls = max_calls
        self.calls = 0
        self._provider = provider
        self.model = provider.model if provider else (model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL))
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.path = cache_dir / f"{method}.jsonl"
        self.cache: dict[str, dict] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    self.cache[d["key"]] = d

    def ask(self, system: str, user: str) -> dict:
        """Return a cache entry: {"key", "model", "text", "usage", "latency_s", ...}."""
        key = cache_key(self.model, system, user)
        if key in self.cache:
            return self.cache[key]
        if not self.live:
            raise CacheMiss(key)
        if self.max_calls and self.calls >= self.max_calls:
            raise BudgetExceeded(f"max_calls={self.max_calls} reached")
        if self._provider is None:
            self._provider = OpenAIProvider(self.model)
        t0 = time.perf_counter()
        text, usage = self._provider.complete(system, user)
        entry = {
            "key": key,
            "model": self.model,
            "user": user,
            "text": text,
            "usage": usage,
            "latency_s": round(time.perf_counter() - t0, 3),
            "date": time.strftime("%Y-%m-%d"),
        }
        self.calls += 1
        self.cache[key] = entry
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry
