"""OpenAI-compatible chat client.

Works with any server that speaks the OpenAI /v1/chat/completions protocol:
  * Ollama (default, local, free):  P2C_BASE_URL=http://localhost:11434/v1
  * Groq / OpenRouter / Together / LM Studio / vLLM: set base URL, key, model
  * Anthropic's OpenAI-compatible endpoint: https://api.anthropic.com/v1/

Configuration comes from environment variables (or a .env file):
  P2C_BASE_URL, P2C_MODEL, P2C_API_KEY, P2C_TEMPERATURE
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv():
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


@dataclass
class LLMConfig:
    base_url: str = field(default_factory=lambda: os.getenv("P2C_BASE_URL", "http://localhost:11434/v1"))
    model: str = field(default_factory=lambda: os.getenv("P2C_MODEL", "qwen2.5-coder:7b"))
    api_key: str = field(default_factory=lambda: os.getenv("P2C_API_KEY", "ollama"))
    temperature: float = field(default_factory=lambda: float(os.getenv("P2C_TEMPERATURE", "0.2")))
    max_tokens: int = 1500
    timeout: float = 180.0


class LLM:
    def __init__(self, config: LLMConfig | None = None):
        from openai import OpenAI

        self.config = config or LLMConfig()
        self.client = OpenAI(base_url=self.config.base_url, api_key=self.config.api_key, timeout=self.config.timeout)
        self.calls = 0
        self.seconds = 0.0

    @property
    def label(self) -> str:
        return f"{self.config.model} @ {self.config.base_url}"

    def chat(self, messages: list[dict], json_mode: bool = False, seed: int | None = None) -> str:
        kwargs = dict(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if seed is not None:
            kwargs["seed"] = seed
        t0 = time.time()
        for attempt in range(3):
            try:
                r = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # rate limits / transient network errors
                msg = str(e).lower()
                if json_mode and "response_format" in msg:
                    kwargs.pop("response_format", None)  # server doesn't support JSON mode
                    continue
                if attempt == 2 or not any(s in msg for s in ("rate", "429", "timeout", "connection", "503", "502")):
                    raise
                time.sleep(5 * (attempt + 1))
        self.calls += 1
        self.seconds += time.time() - t0
        return r.choices[0].message.content or ""
