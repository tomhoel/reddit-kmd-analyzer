"""
Ollama / Llama3 integration for local LLM inference.

All LLM calls are made to a locally running Ollama instance.
No data leaves the machine — suitable for sensitive research data.

Requirements:
  - Ollama running: `ollama serve`
  - Model pulled:   `ollama pull llama3`
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

import requests
from requests import RequestException

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "llama3"
_GENERATE_ENDPOINT = "/api/generate"
_TAGS_ENDPOINT = "/api/tags"
_CHAT_ENDPOINT = "/api/chat"


class OllamaClient:
    """
    HTTP client for the local Ollama inference server.

    Usage::

        client = OllamaClient(model="llama3")
        response = client.generate("Analyse this text: ...")
    """

    def __init__(
        self,
        base_url: str = _DEFAULT_BASE_URL,
        model: str = _DEFAULT_MODEL,
        fallback_model: Optional[str] = None,
        timeout: int = 60,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        """
        Args:
            base_url:       Ollama server URL.
            model:          Primary model name (e.g. "llama3", "llama3.1").
            fallback_model: Model to try if primary is unavailable.
            timeout:        HTTP timeout in seconds.
            temperature:    Sampling temperature (low = deterministic).
            max_tokens:     Maximum output tokens.
        """
        self._base = base_url.rstrip("/")
        self._model = model
        self._fallback = fallback_model
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._active_model: Optional[str] = None
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Check if Ollama is running and the model is loaded."""
        try:
            resp = self._session.get(f"{self._base}{_TAGS_ENDPOINT}", timeout=5)
            return resp.status_code == 200
        except RequestException:
            return False

    def available_models(self) -> list[str]:
        """Return list of locally available model names."""
        try:
            resp = self._session.get(f"{self._base}{_TAGS_ENDPOINT}", timeout=10)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except RequestException as exc:
            logger.warning("Could not list Ollama models: %s", exc)
            return []

    def resolve_model(self) -> str:
        """
        Determine which model to use, falling back as needed.

        Returns:
            Model name string.

        Raises:
            RuntimeError: If no usable model is found.
        """
        if self._active_model:
            return self._active_model

        available = self.available_models()
        if not available:
            raise RuntimeError(
                "Ollama is not running or has no models. "
                "Run `ollama serve` and `ollama pull llama3`."
            )

        # Try exact match first
        for candidate in [self._model, self._fallback]:
            if candidate and any(
                m == candidate or m.startswith(f"{candidate}:") for m in available
            ):
                self._active_model = candidate
                logger.info("Using Ollama model: %s", candidate)
                return candidate

        # Use first available as last resort
        self._active_model = available[0]
        logger.warning(
            "Preferred model '%s' not found. Using '%s' instead.",
            self._model,
            self._active_model,
        )
        return self._active_model

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        json_output: bool = False,
        retries: int = 2,
    ) -> str:
        """
        Send a prompt to Ollama and return the generated text.

        Args:
            prompt:      User prompt string.
            system:      Optional system prompt.
            json_output: Request JSON-formatted output from the model.
            retries:     Number of retry attempts on failure.

        Returns:
            Generated text string.

        Raises:
            RuntimeError: If all retries fail.
        """
        model = self.resolve_model()

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }
        if system:
            payload["system"] = system
        if json_output:
            payload["format"] = "json"

        for attempt in range(retries + 1):
            try:
                resp = self._session.post(
                    f"{self._base}{_GENERATE_ENDPOINT}",
                    json=payload,
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                result = resp.json()
                text = result.get("response", "").strip()
                logger.debug(
                    "LLM generate: model=%s tokens_eval=%s",
                    model,
                    result.get("eval_count", "?"),
                )
                return text

            except (RequestException, json.JSONDecodeError) as exc:
                logger.warning("Ollama attempt %d failed: %s", attempt + 1, exc)
                if attempt < retries:
                    time.sleep(2**attempt)

        raise RuntimeError(f"Ollama generate failed after {retries + 1} attempts.")

    def chat(
        self,
        messages: list[dict[str, str]],
        json_output: bool = False,
        retries: int = 2,
    ) -> str:
        """
        Multi-turn chat completion via Ollama's /api/chat endpoint.

        Args:
            messages:    List of {"role": "user"|"assistant"|"system", "content": "..."}.
            json_output: Request JSON output.
            retries:     Retry attempts on failure.

        Returns:
            Assistant response string.
        """
        model = self.resolve_model()

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }
        if json_output:
            payload["format"] = "json"

        for attempt in range(retries + 1):
            try:
                resp = self._session.post(
                    f"{self._base}{_CHAT_ENDPOINT}",
                    json=payload,
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                result = resp.json()
                return result.get("message", {}).get("content", "").strip()

            except (RequestException, json.JSONDecodeError) as exc:
                logger.warning("Ollama chat attempt %d failed: %s", attempt + 1, exc)
                if attempt < retries:
                    time.sleep(2**attempt)

        raise RuntimeError(f"Ollama chat failed after {retries + 1} attempts.")

    def batch_generate(
        self,
        prompts: list[str],
        system: Optional[str] = None,
        json_output: bool = False,
    ) -> list[str]:
        """
        Generate responses for a list of prompts sequentially.

        Ollama does not support true batching; this is sequential.

        Args:
            prompts:     List of prompt strings.
            system:      Shared system prompt.
            json_output: Request JSON output for each call.

        Returns:
            List of response strings (same order as prompts).
        """
        results: list[str] = []
        for i, prompt in enumerate(prompts):
            logger.debug("Batch generate %d/%d.", i + 1, len(prompts))
            try:
                text = self.generate(prompt, system=system, json_output=json_output)
                results.append(text)
            except RuntimeError as exc:
                logger.error("Batch item %d failed: %s", i, exc)
                results.append("")  # placeholder so indices stay aligned
        return results


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def make_llm_client(full_config: dict):
    """
    Build the appropriate LLM client based on config.yaml's llm.provider field.

    Reads:
      llm.provider  — "gemini", "openai", or "ollama" (default: "ollama")
      gemini.*      — Gemini settings (API key from GEMINI_API_KEY env var)
      openai.*      — OpenAI settings (API key from OPENAI_API_KEY env var)
      ollama.*      — Ollama settings

    Args:
        full_config: The entire loaded config dict (not just one sub-section).

    Returns:
        A GeminiClient, OpenAIClient, or OllamaClient instance.
    """
    provider = full_config.get("llm", {}).get("provider", "ollama").lower()

    if provider == "gemini":
        from analyzer.gemini_client import GeminiClient

        cfg = full_config.get("gemini", {})
        logger.info("LLM provider: Gemini (%s)", cfg.get("model", "gemini-2.0-flash"))
        return GeminiClient(
            model=cfg.get("model", "gemini-2.0-flash"),
            temperature=cfg.get("temperature", 0.1),
            max_tokens=cfg.get("max_tokens", 1024),
        )

    if provider == "openai":
        from analyzer.openai_client import OpenAIClient

        cfg = full_config.get("openai", {})
        logger.info("LLM provider: OpenAI (%s)", cfg.get("model", "gpt-4o-mini"))
        return OpenAIClient(
            model=cfg.get("model", "gpt-4o-mini"),
            temperature=cfg.get("temperature", 0.1),
            max_tokens=cfg.get("max_tokens", 1024),
        )

    # Default: Ollama
    cfg = full_config.get("ollama", {})
    logger.info("LLM provider: Ollama (%s)", cfg.get("model", _DEFAULT_MODEL))
    return OllamaClient(
        base_url=cfg.get("base_url", _DEFAULT_BASE_URL),
        model=cfg.get("model", _DEFAULT_MODEL),
        fallback_model=cfg.get("fallback_model"),
        timeout=cfg.get("timeout", 60),
        temperature=cfg.get("temperature", 0.1),
        max_tokens=cfg.get("max_tokens", 1024),
    )
