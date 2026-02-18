"""
Topic risk scoring engine.

Aggregates hate detector and sentiment results to compute a composite
risk score (0–100) for a keyword / topic within a dataset.

Metrics computed:
  toxicity_rate      – % of comments classified as hateful
  engagement_velocity – comments per day
  echo_chamber_score  – fraction of comments that agree with their parent
  target_intensity    – how frequently specific entities are targeted
  risk_score          – weighted composite (0–100)
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from models.schemas import (
    HateAnalysisResult,
    HateCategory,
    SentimentResult,
    TopicScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Weight constants for composite risk score
# ---------------------------------------------------------------------------

_W_TOXICITY = 0.45  # Toxicity rate (heaviest weight)
_W_ENGAGEMENT = 0.15  # Engagement velocity
_W_ECHO = 0.20  # Echo chamber score
_W_TARGET = 0.20  # Target intensity


class TopicAnalyzer:
    """
    Computes risk scores for a topic / keyword based on collected data.

    Usage::

        analyzer = TopicAnalyzer()
        score = analyzer.analyze(
            keyword="kommunevalg",
            posts=[...],          # list of post dicts from storage
            comments=[...],       # list of comment dicts from storage
            hate_results=[...],   # HateAnalysisResult list
            sentiment_results=[...],  # SentimentResult list
        )
        print(score.risk_score, score.risk_level)
    """

    def __init__(
        self,
        hate_threshold: float = 0.6,
        high_risk_threshold: float = 70.0,
        medium_risk_threshold: float = 40.0,
    ) -> None:
        self._hate_threshold = hate_threshold
        self._high_risk = high_risk_threshold
        self._medium_risk = medium_risk_threshold

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def analyze(
        self,
        keyword: str,
        posts: list[dict],
        comments: list[dict],
        hate_results: list[HateAnalysisResult],
        sentiment_results: list[SentimentResult],
    ) -> TopicScore:
        """
        Compute the full risk score for a keyword and its associated data.

        Args:
            keyword:          The search term or topic keyword.
            posts:            Post dicts from the storage layer.
            comments:         Comment dicts from the storage layer.
            hate_results:     LLM hate analysis results for the comments.
            sentiment_results: LLM sentiment results for the comments.

        Returns:
            TopicScore with all sub-metrics and composite risk score.
        """
        logger.info(
            "Scoring topic '%s': %d posts, %d comments, %d analysed.",
            keyword,
            len(posts),
            len(comments),
            len(hate_results),
        )

        # --- Toxicity rate ---
        toxicity_rate = self._compute_toxicity_rate(hate_results)

        # --- Engagement velocity (comments per day) ---
        engagement_velocity = self._compute_engagement_velocity(comments)

        # --- Echo chamber score ---
        echo_chamber_score = self._compute_echo_chamber(sentiment_results)

        # --- Target intensity ---
        target_intensity, top_entities = self._compute_target_intensity(hate_results)

        # --- Category breakdown ---
        top_categories = self._compute_category_breakdown(hate_results)

        # --- Composite risk score ---
        risk_score = self._composite_score(
            toxicity_rate,
            engagement_velocity,
            echo_chamber_score,
            target_intensity,
        )

        logger.info(
            "Topic '%s' risk score: %.1f (%s). Toxicity=%.1f%%, Echo=%.2f, Target=%.2f",
            keyword,
            risk_score,
            self._risk_level(risk_score),
            toxicity_rate * 100,
            echo_chamber_score,
            target_intensity,
        )

        return TopicScore(
            keyword=keyword,
            post_count=len(posts),
            comment_count=len(comments),
            toxicity_rate=toxicity_rate,
            engagement_velocity=engagement_velocity,
            echo_chamber_score=echo_chamber_score,
            target_intensity=target_intensity,
            risk_score=risk_score,
            top_categories=top_categories,
            top_entities=top_entities[:10],
        )

    # ------------------------------------------------------------------
    # Sub-metric calculators
    # ------------------------------------------------------------------

    def _compute_toxicity_rate(self, results: list[HateAnalysisResult]) -> float:
        """
        Fraction of analysed comments classified as hateful.

        Returns:
            Float 0.0–1.0.
        """
        if not results:
            return 0.0
        hateful = sum(1 for r in results if r.hate_score >= self._hate_threshold)
        return hateful / len(results)

    @staticmethod
    def _compute_engagement_velocity(comments: list[dict]) -> float:
        """
        Comments per day over the period covered by the dataset.

        Returns:
            Float comments/day.  Returns 0 for empty or single-point datasets.
        """
        if len(comments) < 2:
            return 0.0

        timestamps = [c.get("created_utc", 0) for c in comments if c.get("created_utc")]
        if not timestamps:
            return 0.0

        min_ts = min(timestamps)
        max_ts = max(timestamps)
        days = max(1, (max_ts - min_ts) / 86400)
        return len(comments) / days

    @staticmethod
    def _compute_echo_chamber(sentiment_results: list[SentimentResult]) -> float:
        """
        Fraction of comments that agree with their parent.

        High values (>0.7) suggest an echo chamber with little disagreement.

        Returns:
            Float 0.0–1.0.  0.5 = neutral (no agreement data).
        """
        with_data = [r for r in sentiment_results if r.agrees_with_parent is not None]
        if not with_data:
            return 0.5
        agreeing = sum(1 for r in with_data if r.agrees_with_parent is True)
        return agreeing / len(with_data)

    @staticmethod
    def _compute_target_intensity(
        results: list[HateAnalysisResult],
    ) -> tuple[float, list[str]]:
        """
        Measure how frequently specific entities appear in hateful comments.

        Returns:
            Tuple of (intensity score 0.0–1.0, sorted entity list by frequency).
        """
        if not results:
            return 0.0, []

        hateful = [r for r in results if r.hate_score >= 0.6]
        if not hateful:
            return 0.0, []

        entity_counter: Counter = Counter()
        for result in hateful:
            for entity in result.entities_mentioned:
                if entity.strip():
                    entity_counter[entity.strip()] += 1

        if not entity_counter:
            return 0.0, []

        # Intensity = most-mentioned entity count / total hateful comments
        top_count = entity_counter.most_common(1)[0][1]
        intensity = min(1.0, top_count / len(hateful))

        top_entities = [entity for entity, _ in entity_counter.most_common(20)]
        return intensity, top_entities

    @staticmethod
    def _compute_category_breakdown(
        results: list[HateAnalysisResult],
    ) -> dict[str, int]:
        """
        Count occurrences of each hate category in the results.

        Returns:
            Dict {category_name: count}, excluding CLEAN.
        """
        counter: Counter = Counter()
        for r in results:
            if r.category != HateCategory.CLEAN:
                counter[r.category.value] += 1
        return dict(counter.most_common())

    # ------------------------------------------------------------------
    # Composite scoring
    # ------------------------------------------------------------------

    def _composite_score(
        self,
        toxicity_rate: float,
        engagement_velocity: float,
        echo_chamber_score: float,
        target_intensity: float,
    ) -> float:
        """
        Combine sub-metrics into a single 0–100 risk score.

        Engagement velocity is normalised using a logarithmic scale
        so that very busy threads don't dominate the score.

        Args:
            toxicity_rate:      0–1
            engagement_velocity: comments/day (unbounded)
            echo_chamber_score: 0–1
            target_intensity:   0–1

        Returns:
            Risk score 0–100.
        """
        # Normalise engagement velocity: log scale, cap at 1000 comments/day
        norm_engagement = min(1.0, math.log1p(engagement_velocity) / math.log1p(1000))

        composite = (
            _W_TOXICITY * toxicity_rate
            + _W_ENGAGEMENT * norm_engagement
            + _W_ECHO * echo_chamber_score
            + _W_TARGET * target_intensity
        )

        # Scale to 0–100 and round to 1 decimal
        return round(composite * 100, 1)

    def _risk_level(self, score: float) -> str:
        if score >= self._high_risk:
            return "HIGH"
        if score >= self._medium_risk:
            return "MEDIUM"
        return "LOW"

    # ------------------------------------------------------------------
    # Alert generation
    # ------------------------------------------------------------------

    def generate_alert(self, score: TopicScore) -> Optional[dict]:
        """
        Generate an alert dict if the risk score exceeds the high threshold.

        Args:
            score: Computed TopicScore.

        Returns:
            Alert dict with details, or None if no alert needed.
        """
        if score.risk_score < self._high_risk:
            return None

        return {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "keyword": score.keyword,
            "risk_score": score.risk_score,
            "risk_level": score.risk_level,
            "toxicity_rate_pct": round(score.toxicity_rate * 100, 1),
            "comment_count": score.comment_count,
            "top_entities": score.top_entities[:5],
            "top_categories": score.top_categories,
            "message": (
                f"HIGH RISK ALERT: keyword '{score.keyword}' has a risk score of "
                f"{score.risk_score}/100 with {score.toxicity_rate * 100:.1f}% toxic comments."
            ),
        }

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------

    @staticmethod
    def compute_trend(
        current_score: TopicScore,
        previous_score: Optional[TopicScore],
    ) -> dict:
        """
        Compare current vs previous score to identify trends.

        Args:
            current_score:  Latest TopicScore.
            previous_score: Prior TopicScore for the same keyword (or None).

        Returns:
            Dict with delta values and direction ('up', 'down', 'stable').
        """
        if previous_score is None:
            return {"direction": "new", "delta": 0.0}

        delta = current_score.risk_score - previous_score.risk_score
        if delta > 5:
            direction = "up"
        elif delta < -5:
            direction = "down"
        else:
            direction = "stable"

        return {
            "direction": direction,
            "delta": round(delta, 1),
            "toxicity_delta": round(
                (current_score.toxicity_rate - previous_score.toxicity_rate) * 100, 1
            ),
            "velocity_delta": round(
                current_score.engagement_velocity - previous_score.engagement_velocity,
                1,
            ),
        }
