"""LLM client with a small, provider-agnostic surface.

Exposes a single :meth:`LLMClient.complete` method that returns raw model text.
The rest of the pipeline (``extract.py``) is responsible for JSON parsing,
schema validation, and the one-shot repair retry, which keeps this module thin
and easy to mock in tests (any object with a ``complete`` method, a ``model``
attribute, and a ``calls`` counter works as a drop-in).

Guardrails required by the assignment live here:
  * **Bounded calls** — every ``complete`` counts against ``max_calls`` and raises
    once the budget is exhausted.
  * **Timeouts** — a per-request timeout is passed to the underlying SDK.
  * **Determinism** — ``temperature=0`` and a bounded ``max_tokens``.

Configuration is read from environment variables (see ``.env.example``); explicit
constructor arguments win over the environment for testability.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

log = logging.getLogger("evidence_extractor")


class LLMError(RuntimeError):
    """Base error for any LLM-related failure (config, transport, budget)."""


class LLMCallBudgetError(LLMError):
    """Raised when a call would exceed ``LLM_MAX_CALLS``."""


_DEFAULTS = {
    "provider": "openai",
    "model": "gpt-4o-mini",
    "timeout_sec": 30.0,
    "max_calls": 10,
    "max_tokens": 1500,
}


class LLMClient:
    """Thin wrapper over OpenAI (default) or Anthropic chat completions."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_calls: Optional[int] = None,
        max_tokens: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER") or _DEFAULTS["provider"]).lower()
        self.model = model or os.getenv("LLM_MODEL") or _DEFAULTS["model"]
        self.timeout = float(timeout or os.getenv("LLM_TIMEOUT_SEC") or _DEFAULTS["timeout_sec"])
        self.max_calls = int(max_calls or os.getenv("LLM_MAX_CALLS") or _DEFAULTS["max_calls"])
        self.max_tokens = int(max_tokens or os.getenv("LLM_MAX_TOKENS") or _DEFAULTS["max_tokens"])
        self._api_key = api_key
        self._client = None  # lazily constructed so importing never needs a key
        self.calls = 0

    # -- public API ---------------------------------------------------------

    def complete(self, system: str, user: str, *, json_mode: bool = True) -> str:
        """Run one chat completion and return the raw text content.

        Counts against the call budget *before* dispatching so a runaway loop
        cannot exceed ``max_calls`` regardless of transport behaviour.
        """
        if self.calls >= self.max_calls:
            raise LLMCallBudgetError(
                f"LLM call budget exhausted (LLM_MAX_CALLS={self.max_calls})"
            )
        self.calls += 1
        log.info(
            "  -> LLM call #%d/%d | provider=%s model=%s | prompt=%d chars, json_mode=%s",
            self.calls, self.max_calls, self.provider, self.model, len(system) + len(user), json_mode,
        )

        if self.provider == "openai":
            text = self._complete_openai(system, user, json_mode)
        elif self.provider == "anthropic":
            text = self._complete_anthropic(system, user, json_mode)
        else:
            raise LLMError(
                f"Unsupported LLM_PROVIDER '{self.provider}' (expected 'openai' or 'anthropic')"
            )
        log.info("  <- LLM call #%d returned %d chars", self.calls, len(text))
        return text

    # -- providers ----------------------------------------------------------

    def _complete_openai(self, system: str, user: str, json_mode: bool) -> str:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - env-dependent
                raise LLMError("openai package not installed; run pip install -r requirements.txt") from exc
            key = self._api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise LLMError("OPENAI_API_KEY is not set")
            self._client = OpenAI(api_key=key, timeout=self.timeout)

        kwargs = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            # Forces syntactically valid JSON; the word "JSON" must appear in the
            # prompt, which our templates guarantee.
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # normalise SDK/transport errors
            raise LLMError(f"OpenAI request failed: {exc}") from exc
        return response.choices[0].message.content or ""

    def _complete_anthropic(self, system: str, user: str, json_mode: bool) -> str:
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError as exc:  # pragma: no cover - env-dependent
                raise LLMError("anthropic package not installed; run pip install -r requirements.txt") from exc
            key = self._api_key or os.getenv("ANTHROPIC_API_KEY")
            if not key:
                raise LLMError("ANTHROPIC_API_KEY is not set")
            self._client = Anthropic(api_key=key, timeout=self.timeout)

        # Anthropic has no JSON response-format flag; the prompt instructs the
        # model to emit JSON only, and extract.py parses/repairs it.
        try:
            response = self._client.messages.create(
                model=self.model,
                system=system,
                max_tokens=self.max_tokens,
                temperature=0,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc
        return "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
