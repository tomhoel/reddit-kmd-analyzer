"""
OpenAI GPT-4o-mini client — drop-in replacement for OllamaClient.

Handles free-tier rate limits (3 RPM) by reading the Retry-After header
and waiting exactly as long as OpenAI asks before retrying.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from openai import OpenAI, RateLimitError, APIError, APIStatusError

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gpt-4o-mini"
# Free tier: 3 requests/minute = 1 request per 20s minimum
_FREE_TIER_MIN_INTERVAL = 22.0  # slightly over 20s to be safe


class OpenAIClient:
    """
    OpenAI API client with rate-limit awareness.

    On a free-tier key (3 RPM), enforces a minimum 22s gap between
    requests and reads Retry-After headers on 429s.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        timeout: int = 60,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        retries: int = 6,
        min_interval: float = _FREE_TIER_MIN_INTERVAL,
    ) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "No OpenAI API key found. Set the OPENAI_API_KEY environment variable:\n"
                "  export OPENAI_API_KEY='sk-proj-...'"
            )

        self._client = OpenAI(api_key=key, timeout=timeout, max_retries=0)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._retries = retries
        self._min_interval = min_interval
        self._last_request_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        return True

    def resolve_model(self) -> str:
        return self._model

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        json_output: bool = False,
        retries: int = 0,
    ) -> str:
        """Send a prompt, respecting rate limits via Retry-After headers."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if json_output:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(self._retries):
            # Enforce minimum gap between requests for free-tier accounts
            self._wait_for_rate_limit()

            try:
                resp = self._client.chat.completions.create(**kwargs)
                self._last_request_time = time.monotonic()
                text = resp.choices[0].message.content or ""
                logger.debug(
                    "OpenAI ok: model=%s tokens=%s",
                    self._model,
                    resp.usage.total_tokens if resp.usage else "?",
                )
                return text.strip()

            except APIStatusError as exc:
                self._last_request_time = time.monotonic()
                if exc.status_code == 429:
                    # Read Retry-After from headers if present
                    retry_after = self._parse_retry_after(exc)
                    logger.warning(
                        "429 rate limit — waiting %.0fs (attempt %d/%d).",
                        retry_after,
                        attempt + 1,
                        self._retries,
                    )
                    time.sleep(retry_after)
                    continue
                elif exc.status_code >= 500:
                    wait = 2**attempt
                    logger.warning(
                        "OpenAI %d error, retrying in %ds.", exc.status_code, wait
                    )
                    time.sleep(wait)
                    continue
                else:
                    raise

            except RateLimitError as exc:
                self._last_request_time = time.monotonic()
                retry_after = self._parse_retry_after(exc)
                logger.warning(
                    "RateLimitError — waiting %.0fs (attempt %d/%d).",
                    retry_after,
                    attempt + 1,
                    self._retries,
                )
                time.sleep(retry_after)

            except APIError as exc:
                self._last_request_time = time.monotonic()
                logger.warning("OpenAI API error (attempt %d): %s", attempt + 1, exc)
                if attempt == self._retries - 1:
                    raise
                time.sleep(2**attempt)

        raise RuntimeError(f"OpenAI generate failed after {self._retries} attempts.")

    def batch_generate(
        self,
        prompts: list[str],
        system: Optional[str] = None,
        json_output: bool = False,
    ) -> list[str]:
        return [
            self.generate(p, system=system, json_output=json_output) for p in prompts
        ]

    def chat(
        self,
        messages: list[dict[str, str]],
        json_output: bool = False,
        retries: int = 0,
    ) -> str:
        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if json_output:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(self._retries):
            self._wait_for_rate_limit()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                self._last_request_time = time.monotonic()
                return (resp.choices[0].message.content or "").strip()
            except APIStatusError as exc:
                self._last_request_time = time.monotonic()
                if exc.status_code == 429:
                    time.sleep(self._parse_retry_after(exc))
                    continue
                raise
            except RateLimitError as exc:
                self._last_request_time = time.monotonic()
                time.sleep(self._parse_retry_after(exc))

        raise RuntimeError("OpenAI chat failed.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _wait_for_rate_limit(self) -> None:
        """Sleep until the minimum inter-request interval has elapsed."""
        elapsed = time.monotonic() - self._last_request_time
        gap = self._min_interval - elapsed
        if gap > 0:
            logger.debug("Rate limit gap: sleeping %.1fs.", gap)
            time.sleep(gap)

    @staticmethod
    def _parse_retry_after(exc: Exception) -> float:
        """
        Extract the Retry-After wait time from an exception.
        Falls back to 60s if the header is missing.
        """
        # openai SDK exceptions expose response headers via .response
        try:
            headers = exc.response.headers  # type: ignore[union-attr]
            val = headers.get("retry-after") or headers.get("Retry-After")
            if val:
                return float(val) + 1.0  # +1s buffer
        except Exception:
            pass
        return 60.0  # safe default for free tier
