"""
Google Gemini integration for LLM inference.

Uses the google-genai SDK (the current, non-deprecated SDK) to call Gemini models.
The API key is read from the GEMINI_API_KEY environment variable.

Requirements:
  pip install google-genai
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-2.0-flash"


class GeminiClient:
    """
    Client for Google Gemini inference via the google-genai SDK.

    Usage::

        client = GeminiClient(model="gemini-2.0-flash")
        response = client.generate("Analyse this text: ...")
    """

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        api_key: Optional[str] = None,
    ) -> None:
        """
        Args:
            model:       Gemini model name (e.g. \"gemini-2.0-flash\").
            temperature: Sampling temperature (low = deterministic).
            max_tokens:  Maximum output tokens.
            api_key:     API key (defaults to GEMINI_API_KEY env var).
        """
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "google-genai is not installed. Run: pip install google-genai"
            ) from exc

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "Gemini API key not found. "
                "Set the GEMINI_API_KEY environment variable."
            )

        self._client = genai.Client(api_key=key)
        self._types = types
        self._model_name = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def _config(self) -> object:
        return self._types.GenerateContentConfig(
            temperature=self._temperature,
            max_output_tokens=self._max_tokens,
            automatic_function_calling=self._types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

    # ------------------------------------------------------------------
    # Public API (mirrors OllamaClient interface)
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Check if the Gemini API is reachable with a minimal call."""
        try:
            self._client.models.generate_content(
                model=self._model_name,
                contents="ping",
                config=self._types.GenerateContentConfig(max_output_tokens=1),
            )
            return True
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        json_output: bool = False,
        retries: int = 2,
    ) -> str:
        """
        Send a prompt to Gemini and return the generated text.

        Args:
            prompt:      User prompt string.
            system:      Optional system instruction.
            json_output: If True, appends a JSON-format instruction to the prompt.
            retries:     Number of retry attempts on failure.

        Returns:
            Generated text string.

        Raises:
            RuntimeError: If all retries fail.
        """
        full_prompt = prompt
        if json_output:
            full_prompt += "\n\nRespond with valid JSON only. No markdown, no explanation."

        config = self._types.GenerateContentConfig(
            temperature=self._temperature,
            max_output_tokens=self._max_tokens,
            system_instruction=system,
            automatic_function_calling=self._types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

        for attempt in range(retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=full_prompt,
                    config=config,
                )
                text = response.text.strip()
                logger.debug(
                    "Gemini generate: model=%s chars=%d",
                    self._model_name,
                    len(text),
                )
                return text
            except Exception as exc:
                logger.warning("Gemini attempt %d failed: %s", attempt + 1, exc)
                if attempt < retries:
                    time.sleep(2**attempt)

        raise RuntimeError(f"Gemini generate failed after {retries + 1} attempts.")

    def chat(
        self,
        messages: list[dict[str, str]],
        json_output: bool = False,
        retries: int = 2,
    ) -> str:
        """
        Multi-turn chat completion via Gemini.

        Args:
            messages:    List of {\"role\": \"user\"|\"model\"|\"assistant\", \"content\": \"...\"}.
                         Note: Gemini uses \"model\" instead of \"assistant\".
            json_output: Request JSON output.
            retries:     Retry attempts on failure.

        Returns:
            Assistant response string.
        """
        # Build history and extract last user message
        history = []
        system_parts = []
        last_user_msg = ""

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                system_parts.append(content)
                continue
            if role == "assistant":
                role = "model"

            history.append(
                self._types.Content(
                    role=role,
                    parts=[self._types.Part(text=content)],
                )
            )
            if role == "user":
                last_user_msg = content

        # Last message is the current turn — remove from history
        chat_history = history[:-1] if len(history) > 1 else []
        current_msg = last_user_msg
        if json_output:
            current_msg += "\n\nRespond with valid JSON only. No markdown, no explanation."

        config = self._types.GenerateContentConfig(
            temperature=self._temperature,
            max_output_tokens=self._max_tokens,
            system_instruction="\n".join(system_parts) if system_parts else None,
            automatic_function_calling=self._types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

        for attempt in range(retries + 1):
            try:
                chat = self._client.chats.create(
                    model=self._model_name,
                    history=chat_history,
                    config=config,
                )
                response = chat.send_message(current_msg)
                return response.text.strip()
            except Exception as exc:
                logger.warning("Gemini chat attempt %d failed: %s", attempt + 1, exc)
                if attempt < retries:
                    time.sleep(2**attempt)

        raise RuntimeError(f"Gemini chat failed after {retries + 1} attempts.")

    def batch_generate(
        self,
        prompts: list[str],
        system: Optional[str] = None,
        json_output: bool = False,
    ) -> list[str]:
        """
        Generate responses for a list of prompts sequentially.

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
                results.append("")
        return results
