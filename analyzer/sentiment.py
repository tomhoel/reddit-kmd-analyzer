"""
Sentiment analysis and agreement/disagreement detection for Reddit comments.

Two analysis modes:
  1. Standalone sentiment: positive / negative / neutral for a comment.
  2. Agreement detection:  does this comment agree or disagree with its
     parent comment or post?

Both use the local Llama3 model via Ollama.  For speed, the agreement
detection is combined with sentiment in a single LLM call.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional
from models.schemas import SentimentLabel, SentimentResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert at analysing sentiment and conversational
dynamics in Norwegian Reddit discussions about politics and local elections.

You must respond ONLY with valid JSON — no markdown, no extra text.
"""

_SENTIMENT_TEMPLATE = """Analyse the sentiment of this Reddit comment and whether
it agrees or disagrees with its parent context (if provided).

COMMENT:
{comment}

PARENT CONTEXT (the text this comment is replying to):
{parent}

Respond with this exact JSON structure:
{{
  "sentiment": "<positive|negative|neutral>",
  "sentiment_score": <float -1.0 to +1.0, where -1=very negative, +1=very positive>,
  "agrees_with_parent": <true|false|null>,
  "agreement_confidence": <float 0.0-1.0>,
  "brief_reason": "<one sentence explanation>"
}}

Guidelines:
- sentiment_score: -1.0 = extreme negativity, 0.0 = neutral, +1.0 = extreme positivity
- agrees_with_parent: true if the comment generally supports/agrees with the parent,
  false if it challenges/disagrees, null if parent is N/A or there is no clear stance
- Political criticism of parties/policies is NOT automatically negative — consider the emotional tone
- Norwegian language: accept bokmål, nynorsk, dialects
"""

_BATCH_SENTIMENT_TEMPLATE = """Analyse the sentiment and agreement for each Reddit
comment below. Return a JSON array with one object per comment, same order as input.

Each object must have:
  "index": <int>,
  "sentiment": "<positive|negative|neutral>",
  "sentiment_score": <float -1.0 to +1.0>,
  "agrees_with_parent": <true|false|null>,
  "agreement_confidence": <float 0.0-1.0>

Comments:
{comments_json}

Respond with ONLY the JSON array.
"""


# ---------------------------------------------------------------------------
# Analyser class
# ---------------------------------------------------------------------------


class SentimentAnalyser:
    """
    Analyses sentiment and agreement/disagreement in Reddit comments.

    Usage::

        analyser = SentimentAnalyser(llm_client)
        result = analyser.analyse(
            comment_id="abc",
            body="Dette er et godt forslag!",
            parent_text="Vi bør bygge flere boliger.",
        )
        print(result.label, result.score, result.agrees_with_parent)
    """

    def __init__(self, llm: Any) -> None:
        """
        Args:
            llm: LLM client (OllamaClient or OpenAIClient).
        """
        self._llm = llm

    # ------------------------------------------------------------------
    # Single comment
    # ------------------------------------------------------------------

    def analyse(
        self,
        comment_id: str,
        body: str,
        parent_text: Optional[str] = None,
    ) -> SentimentResult:
        """
        Analyse sentiment and agreement for a single comment.

        Args:
            comment_id:  Unique identifier for the result object.
            body:        Comment text.
            parent_text: Optional parent comment/post text.

        Returns:
            SentimentResult with label, score, and agreement flag.
        """
        if not body.strip():
            return self._neutral_result(comment_id)

        prompt = _SENTIMENT_TEMPLATE.format(
            comment=body[:2000],
            parent=(parent_text or "N/A")[:500],
        )

        try:
            raw = self._llm.generate(prompt, system=_SYSTEM_PROMPT, json_output=True)
            return self._parse_result(comment_id, raw)
        except Exception as exc:
            logger.warning("Sentiment analysis failed for %s: %s", comment_id, exc)
            return self._neutral_result(comment_id)

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def analyse_batch(
        self,
        items: list[dict],
    ) -> list[SentimentResult]:
        """
        Analyse sentiment for a batch of comments.

        Args:
            items: List of dicts with 'id', 'body', and optionally 'parent_text'.

        Returns:
            List of SentimentResult in the same order.
        """
        if not items:
            return []

        comments_for_llm = [
            {
                "index": i,
                "comment": item.get("body", "")[:1500],
                "parent": (item.get("parent_text") or "N/A")[:300],
            }
            for i, item in enumerate(items)
        ]

        prompt = _BATCH_SENTIMENT_TEMPLATE.format(
            comments_json=json.dumps(comments_for_llm, ensure_ascii=False, indent=2)
        )

        try:
            raw = self._llm.generate(prompt, system=_SYSTEM_PROMPT, json_output=True)
            return self._parse_batch(raw, items)
        except Exception as exc:
            logger.warning(
                "Batch sentiment failed: %s — falling back to individual.", exc
            )
            return [
                self.analyse(item["id"], item.get("body", ""), item.get("parent_text"))
                for item in items
            ]

    # ------------------------------------------------------------------
    # Agreement helpers
    # ------------------------------------------------------------------

    @staticmethod
    def compute_echo_chamber_score(results: list[SentimentResult]) -> float:
        """
        Compute an echo-chamber score from a list of comment sentiments.

        Echo chamber score = fraction of comments that agree with their parent.
        High values (>0.7) indicate low diversity of opinion.

        Args:
            results: List of SentimentResult for a post's comment thread.

        Returns:
            Float 0.0–1.0.
        """
        with_agreement = [r for r in results if r.agrees_with_parent is not None]
        if not with_agreement:
            return 0.5  # Neutral when no data

        agreeing = sum(1 for r in with_agreement if r.agrees_with_parent is True)
        return agreeing / len(with_agreement)

    @staticmethod
    def average_sentiment(results: list[SentimentResult]) -> float:
        """
        Compute mean sentiment score across a set of results.

        Args:
            results: List of SentimentResult.

        Returns:
            Mean score in range [-1.0, 1.0].
        """
        if not results:
            return 0.0
        return sum(r.score for r in results) / len(results)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _parse_result(self, comment_id: str, raw_text: str) -> SentimentResult:
        """Parse a single-comment JSON response from the LLM."""
        clean = raw_text.strip()
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)

        data = json.loads(clean)

        label_str = data.get("sentiment", "neutral").lower()
        label = (
            SentimentLabel(label_str)
            if label_str in ("positive", "negative", "neutral")
            else SentimentLabel.NEUTRAL
        )
        score = float(data.get("sentiment_score", 0.0))
        score = max(-1.0, min(1.0, score))  # clamp

        agrees_raw = data.get("agrees_with_parent")
        if agrees_raw is None:
            agrees = None
        else:
            agrees = bool(agrees_raw)

        return SentimentResult(
            comment_id=comment_id,
            label=label,
            score=score,
            agrees_with_parent=agrees,
        )

    def _parse_batch(
        self,
        raw_text: str,
        items: list[dict],
    ) -> list[SentimentResult]:
        """Parse a batch JSON response."""
        clean = raw_text.strip()
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)

        logger.debug("Batch sentiment raw response: %s", clean[:500])

        parsed = json.loads(clean)

        # Normalise whatever shape Llama3 returned into a list of dicts.
        if isinstance(parsed, list):
            batch = parsed
        elif isinstance(parsed, dict):
            # Case 1: wrapped array  {"results": [...]}
            list_val = next((v for v in parsed.values() if isinstance(v, list)), None)
            if list_val is not None:
                batch = list_val
            # Case 2: single object returned instead of a one-element array
            # Detect by checking for known sentiment keys in the dict itself
            elif "sentiment" in parsed or "sentiment_score" in parsed:
                logger.debug(
                    "Sentiment: model returned single object, wrapping in list."
                )
                batch = [parsed]
            else:
                raise ValueError(
                    f"Expected JSON array, got dict with keys: {list(parsed.keys())}"
                )
        else:
            raise ValueError(f"Expected JSON array, got {type(parsed).__name__}")

        results: list[SentimentResult] = [
            self._neutral_result(item["id"]) for item in items
        ]

        for entry in batch:
            idx = entry.get("index", -1)
            if idx < 0 or idx >= len(items):
                continue
            item = items[idx]
            label_str = entry.get("sentiment", "neutral").lower()
            label = (
                SentimentLabel(label_str)
                if label_str in ("positive", "negative", "neutral")
                else SentimentLabel.NEUTRAL
            )
            score = float(entry.get("sentiment_score", 0.0))
            score = max(-1.0, min(1.0, score))
            agrees_raw = entry.get("agrees_with_parent")
            agrees = None if agrees_raw is None else bool(agrees_raw)

            results[idx] = SentimentResult(
                comment_id=item["id"],
                label=label,
                score=score,
                agrees_with_parent=agrees,
            )

        return results

    # ------------------------------------------------------------------
    # Sentinel
    # ------------------------------------------------------------------

    @staticmethod
    def _neutral_result(comment_id: str) -> SentimentResult:
        return SentimentResult(
            comment_id=comment_id,
            label=SentimentLabel.NEUTRAL,
            score=0.0,
            agrees_with_parent=None,
        )
