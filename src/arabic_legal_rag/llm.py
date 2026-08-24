"""Thin Ollama wrapper.

Kept deliberately small: one class, JSON-mode support, retries. No LangChain
abstraction over it, because the only things this project needs from an LLM are
"generate text" and "generate parseable JSON", and wrapping two method calls in
a framework buys indirection instead of capability.

Everything runs locally against Ollama — the $0 budget constraint is a hard one,
so there is no cloud fallback path to accidentally depend on.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Iterator

from . import config as C


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0


class OllamaLLM:
    def __init__(
        self,
        model: str = C.GEN_MODEL,
        host: str = C.OLLAMA_HOST,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        timeout: float = 180.0,
    ) -> None:
        import ollama

        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._client = ollama.Client(host=host, timeout=timeout)

    # ------------------------------------------------------------------

    def _options(self, temperature: float | None, max_tokens: int | None) -> dict:
        opts: dict[str, Any] = {
            "temperature": self.temperature if temperature is None else temperature,
            "num_ctx": self.num_ctx,
        }
        if max_tokens:
            opts["num_predict"] = max_tokens
        return opts

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        t0 = time.time()
        try:
            resp = self._client.chat(
                model=self.model,
                messages=messages,
                options=self._options(temperature, max_tokens),
                format="json" if json_mode else None,
            )
        except Exception as exc:  # ollama raises a variety of transport errors
            raise LLMError(f"ollama call failed for {self.model}: {exc}") from exc

        return LLMResponse(
            text=resp["message"]["content"],
            model=self.model,
            prompt_tokens=resp.get("prompt_eval_count"),
            completion_tokens=resp.get("eval_count"),
            latency_s=time.time() - t0,
        )

    def stream(
        self,
        prompt: str,
        system: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        for part in self._client.chat(
            model=self.model,
            messages=messages,
            options=self._options(temperature, max_tokens),
            stream=True,
        ):
            token = part.get("message", {}).get("content", "")
            if token:
                yield token

    # ------------------------------------------------------------------

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 2,
    ) -> dict:
        """Generate and parse JSON, retrying on malformed output.

        Ollama's ``format="json"`` constrains decoding but a 7B model still
        occasionally emits prose around the object, so the fallback extracts the
        outermost braces before giving up.
        """
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            resp = self.generate(
                prompt,
                system,
                temperature=temperature if attempt == 0 else 0.2,
                max_tokens=max_tokens,
                json_mode=True,
            )
            try:
                return json.loads(resp.text)
            except json.JSONDecodeError as exc:
                last_error = exc
                match = re.search(r"\{.*\}", resp.text, re.DOTALL)
                if match:
                    try:
                        return json.loads(match.group(0))
                    except json.JSONDecodeError:
                        pass
        raise LLMError(f"could not parse JSON from {self.model}: {last_error}")

    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        try:
            names = {m.get("model", "") for m in self._client.list().get("models", [])}
            return any(n.startswith(self.model.split(":")[0]) for n in names)
        except Exception:
            return False


def get_llm(model: str | None = None, **kwargs) -> OllamaLLM:
    return OllamaLLM(model=model or C.GEN_MODEL, **kwargs)
