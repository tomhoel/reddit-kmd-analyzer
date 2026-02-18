"""
LLM-based hate speech detection for Norwegian political discourse.

Uses a locally running Llama3 model (via Ollama) to classify Reddit
comments into hate speech categories relevant to municipal elections.

Categories:
  PERSON_ATTACK     – Personal attack on a named individual
  GROUP_HOSTILITY   – Hostility toward an ethnic, religious, or political group
  POLITICAL_TOXICITY – Toxic political rhetoric (demonisation, dehumanisation)
  THREATS           – Explicit or implied threats of harm
  DISINFORMATION    – Knowingly false political claims
  CLEAN             – No hate speech detected
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from analyzer.llm_client import OllamaClient
from models.schemas import HateAnalysisResult, HateCategory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert analyst specialising in detecting hate speech
and political toxicity in Norwegian online discourse, particularly Reddit discussions
about local elections (kommunevalg) and politics.

Your task is to classify a given comment into EXACTLY ONE of these categories:
  PERSON_ATTACK     – Direct personal attack on a named politician or public figure
  GROUP_HOSTILITY   – Hostility, dehumanisation, or slurs toward ethnic, religious, or political groups
  POLITICAL_TOXICITY – Toxic political rhetoric: extreme demonisation, threats to democracy, dehumanisation
  THREATS           – Explicit or implicit threats of violence or harm
  DISINFORMATION    – Demonstrably false political claims presented as fact
  CLEAN             – None of the above; normal political disagreement or commentary

Rules:
- Normal political criticism, sarcasm, and strong disagreement are NOT hate speech.
- Focus on whether the comment TARGETS a person or group with hostility, not just negativity.
- Norwegian language: consider bokmål, nynorsk, and dialect.
- If unsure, lean toward CLEAN — false positives are harmful.
- Respond ONLY with valid JSON, no additional text.
"""

_CLASSIFICATION_TEMPLATE = """Classify this Reddit comment:

COMMENT:
{comment}

CONTEXT (parent text, if available):
{parent_context}

Respond with this exact JSON structure:
{{
  "category": "<one of: PERSON_ATTACK|GROUP_HOSTILITY|POLITICAL_TOXICITY|THREATS|DISINFORMATION|CLEAN>",
  "hate_score": <float 0.0-1.0, where 0=clean, 1=extreme hate>,
  "confidence": <float 0.0-1.0>,
  "explanation": "<one sentence in English explaining the classification>",
  "entities_mentioned": ["<name or group mentioned>", ...]
}}
"""

_BATCH_TEMPLATE = """Classify each Reddit comment below. Respond with a JSON array,
one object per comment, in the same order.

Each object must have:
  "index": <integer, 0-based>,
  "category": "<PERSON_ATTACK|GROUP_HOSTILITY|POLITICAL_TOXICITY|THREATS|DISINFORMATION|CLEAN>",
  "hate_score": <float 0.0-1.0>,
  "confidence": <float 0.0-1.0>,
  "explanation": "<one sentence>",
  "entities_mentioned": [...]

Comments:
{comments_json}

Respond with ONLY the JSON array.
"""


# ---------------------------------------------------------------------------
# Detector class
# ---------------------------------------------------------------------------


class HateDetector:
    """
    Classifies Reddit comments for hate speech using a local LLM.

    Usage::

        detector = HateDetector(llm_client)
        result = detector.classify("abc", "Alle innvandrere bør kastes ut av landet")
        print(result.category, result.hate_score)
    """

    def __init__(
        self,
        llm: Any,
        hate_threshold: float = 0.6,
        min_comment_length: int = 10,
    ) -> None:
        """
        Args:
            llm:                Configured OllamaClient.
            hate_threshold:     Score above which a comment is flagged.
            min_comment_length: Skip comments shorter than this.
        """
        self._llm = llm
        self._threshold = hate_threshold
        self._min_len = min_comment_length

    # ------------------------------------------------------------------
    # Single comment
    # ------------------------------------------------------------------

    def classify(
        self,
        comment_id: str,
        body: str,
        parent_text: Optional[str] = None,
    ) -> HateAnalysisResult:
        """
        Classify a single comment for hate speech.

        Args:
            comment_id:   Unique comment identifier (for the result object).
            body:         Comment text.
            parent_text:  Optional parent comment/post text for context.

        Returns:
            HateAnalysisResult with classification details.
        """
        if len(body.strip()) < self._min_len:
            return self._clean_result(comment_id, "Too short to classify.")

        if self._is_clearly_clean(body):
            return self._clean_result(
                comment_id, "Pattern-based pre-screen: clearly clean."
            )

        prompt = _CLASSIFICATION_TEMPLATE.format(
            comment=body[:2000],
            parent_context=(parent_text or "N/A")[:500],
        )

        try:
            raw = self._llm.generate(prompt, system=_SYSTEM_PROMPT, json_output=True)
            return self._parse_single_result(comment_id, raw)
        except (RuntimeError, json.JSONDecodeError, KeyError) as exc:
            logger.warning("classify failed for comment %s: %s", comment_id, exc)
            return self._error_result(comment_id, str(exc))

    # ------------------------------------------------------------------
    # Batch classification
    # ------------------------------------------------------------------

    def classify_batch(
        self,
        items: list[dict],
    ) -> list[HateAnalysisResult]:
        """
        Classify a batch of comments, preferring a single LLM call.

        Args:
            items: List of dicts with keys 'id', 'body', and optionally
                   'parent_text'.

        Returns:
            List of HateAnalysisResult (same order as input).
        """
        if not items:
            return []

        # Pre-screen trivially clean items to save LLM time.
        # results[i] stays None until filled.
        results: list[Optional[HateAnalysisResult]] = [None] * len(items)
        # to_classify maps batch_index → (original_index, item)
        to_classify: list[tuple[int, dict]] = []

        for orig_i, item in enumerate(items):
            body = item.get("body", "")
            if len(body.strip()) < self._min_len or self._is_clearly_clean(body):
                results[orig_i] = self._clean_result(
                    item["id"], "Pre-screened as clean."
                )
            else:
                to_classify.append((orig_i, item))

        if not to_classify:
            return [r for r in results if r is not None]

        # Build batch prompt using sequential 0-based index for the LLM
        comments_for_llm = [
            {
                "index": batch_idx,
                "comment": item["body"][:1500],
                "parent": (item.get("parent_text") or "N/A")[:300],
            }
            for batch_idx, (_, item) in enumerate(to_classify)
        ]

        prompt = _BATCH_TEMPLATE.format(
            comments_json=json.dumps(comments_for_llm, ensure_ascii=False, indent=2)
        )

        try:
            raw = self._llm.generate(prompt, system=_SYSTEM_PROMPT, json_output=True)
            parsed = self._parse_batch_result(raw, to_classify)
            # parsed is a list indexed by batch position
            for batch_idx, (orig_i, _) in enumerate(to_classify):
                if batch_idx < len(parsed):
                    results[orig_i] = parsed[batch_idx]

        except Exception as exc:
            logger.warning(
                "Batch classify failed: %s — falling back to individual.", exc
            )
            for orig_i, item in to_classify:
                results[orig_i] = self.classify(
                    item["id"],
                    item.get("body", ""),
                    item.get("parent_text"),
                )

        return [
            r if r is not None else self._error_result(items[i]["id"], "Unknown")
            for i, r in enumerate(results)
        ]

    def classify_batch_simple(
        self,
        items: list[dict],
    ) -> list[HateAnalysisResult]:
        """
        Classify comments individually (safer but slower than classify_batch).

        Args:
            items: List of {'id', 'body', 'parent_text'?}.

        Returns:
            List of HateAnalysisResult.
        """
        return [
            self.classify(
                item["id"],
                item.get("body", ""),
                item.get("parent_text"),
            )
            for item in items
        ]

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_single_result(
        self, comment_id: str, raw_text: str
    ) -> HateAnalysisResult:
        """Parse a single-comment JSON response from the LLM."""
        clean = raw_text.strip()
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)

        data = json.loads(clean)
        category = HateCategory(data.get("category", "CLEAN").upper())
        hate_score = float(data.get("hate_score", 0.0))
        confidence = float(data.get("confidence", 0.5))
        explanation = str(data.get("explanation", ""))
        entities = [str(e) for e in data.get("entities_mentioned", [])]

        return HateAnalysisResult(
            comment_id=comment_id,
            hate_score=hate_score,
            category=category,
            confidence=confidence,
            explanation=explanation,
            entities_mentioned=entities,
        )

    def _parse_batch_result(
        self,
        raw_text: str,
        to_classify: list[tuple[int, dict]],
    ) -> list[HateAnalysisResult]:
        """
        Parse a batch JSON response.

        Returns a list indexed by batch position (not original position).
        """
        clean = raw_text.strip()
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)

        logger.debug("Batch hate raw response: %s", clean[:500])

        parsed = json.loads(clean)

        # Normalise whatever shape Llama3 returned into a list of dicts.
        if isinstance(parsed, list):
            batch = parsed
        elif isinstance(parsed, dict):
            # Case 1: wrapped array  {"results": [...]}
            list_val = next((v for v in parsed.values() if isinstance(v, list)), None)
            if list_val is not None:
                batch = list_val
            # Case 2: single object — model skipped the array wrapper
            elif "category" in parsed or "hate_score" in parsed:
                logger.debug("Hate: model returned single object, wrapping in list.")
                batch = [parsed]
            else:
                raise ValueError(
                    f"Expected JSON array, got dict with keys: {list(parsed.keys())}"
                )
        else:
            raise ValueError(f"Expected JSON array, got {type(parsed).__name__}")

        # Build a map: batch_index → entry
        entry_by_idx: dict[int, dict] = {
            e.get("index", i): e for i, e in enumerate(batch)
        }

        results: list[HateAnalysisResult] = []
        for batch_idx, (_, item) in enumerate(to_classify):
            entry = entry_by_idx.get(batch_idx, {})
            try:
                category = HateCategory(entry.get("category", "CLEAN").upper())
            except ValueError:
                category = HateCategory.CLEAN
            results.append(
                HateAnalysisResult(
                    comment_id=item["id"],
                    hate_score=float(entry.get("hate_score", 0.0)),
                    category=category,
                    confidence=float(entry.get("confidence", 0.5)),
                    explanation=str(entry.get("explanation", "")),
                    entities_mentioned=[
                        str(e) for e in entry.get("entities_mentioned", [])
                    ],
                )
            )
        return results

    # ------------------------------------------------------------------
    # Pre-screening helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_clearly_clean(text: str) -> bool:
        """
        Fast pattern-based pre-screen for obviously clean content.
        Returns True if the comment is almost certainly clean,
        skipping the expensive LLM call.
        """
        t = text.strip().lower()
        if len(t) < 15:
            return True
        # Pure links
        if t.startswith(("http://", "https://", "www.")):
            return True
        return False

    # ------------------------------------------------------------------
    # Sentinel results
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_result(comment_id: str, reason: str) -> HateAnalysisResult:
        return HateAnalysisResult(
            comment_id=comment_id,
            hate_score=0.0,
            category=HateCategory.CLEAN,
            confidence=0.95,
            explanation=reason,
        )

    @staticmethod
    def _error_result(comment_id: str, reason: str) -> HateAnalysisResult:
        return HateAnalysisResult(
            comment_id=comment_id,
            hate_score=0.0,
            category=HateCategory.CLEAN,
            confidence=0.0,
            explanation=f"Error during analysis: {reason}",
        )
