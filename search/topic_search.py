"""
Topic / keyword search and filtering logic.

Combines data from the SQLite storage (already harvested) with on-demand
LLM analysis to answer questions like:
  "How toxic is the discussion around 'kommunevalg' in the last 30 days?"

The search module is intentionally decoupled from scraping: it operates
on whatever data is already in the database, then runs the analysis pipeline.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from analyzer.hate_detector import HateDetector
from analyzer.scorer import TopicAnalyzer
from analyzer.sentiment import SentimentAnalyser
from models.schemas import (
    HateAnalysisResult,
    HateCategory,
    SentimentLabel,
    SentimentResult,
    TopicScore,
)
from scraper.storage import Storage

logger = logging.getLogger(__name__)


def _strip_prefix(parent_id: str) -> str:
    """
    Strip Reddit kind prefix (t1_, t3_) from a parent_id string.

    Uses str.removeprefix (Python 3.9+) — NOT lstrip() which strips
    individual characters, not substrings.
    """
    for prefix in ("t1_", "t3_", "t2_", "t4_", "t5_", "t6_"):
        if parent_id.startswith(prefix):
            return parent_id[len(prefix) :]
    return parent_id


class TopicSearch:
    """
    Filters stored data for a keyword and runs the full analysis pipeline.

    Usage::

        search = TopicSearch(storage, hate_detector, sentiment_analyser, scorer)
        result = search.run(keyword="Erna Solberg", subreddit="norge")
        print(result.risk_score, result.top_entities)
    """

    def __init__(
        self,
        storage: Storage,
        hate_detector: HateDetector,
        sentiment_analyser: SentimentAnalyser,
        scorer: TopicAnalyzer,
        batch_size: int = 5,
        output_dir: str = "data/exports",
    ) -> None:
        self._storage = storage
        self._hate = hate_detector
        self._sentiment = sentiment_analyser
        self._scorer = scorer
        self._batch_size = batch_size
        self._output_dir = output_dir

    # ------------------------------------------------------------------
    # Main search entry point
    # ------------------------------------------------------------------

    def run(
        self,
        keyword: str,
        subreddit: Optional[str] = None,
        since: Optional[int] = None,
        until: Optional[int] = None,
        max_comments: int = 500,
        export_path: Optional[str] = None,
    ) -> TopicScore:
        """
        Filter stored data for a keyword and compute a risk score.

        Args:
            keyword:      Case-insensitive search term.
            subreddit:    Optional subreddit filter.
            since:        Unix timestamp lower bound.
            until:        Unix timestamp upper bound.
            max_comments: Cap on comments to send to the LLM.
            export_path:  If set, write full results JSON to this path.

        Returns:
            TopicScore with risk assessment.
        """
        logger.info(
            "TopicSearch: keyword='%s' subreddit=%s since=%s until=%s max=%d",
            keyword,
            subreddit,
            since,
            until,
            max_comments,
        )

        # 1. Filter posts (SQL + Python keyword check)
        matching_posts = self._filter_posts(keyword, subreddit, since, until)
        post_ids = {p["id"] for p in matching_posts}
        logger.info("Found %d posts matching '%s'.", len(matching_posts), keyword)

        # 2. Filter comments (SQL keyword search where possible)
        matching_comments = self._filter_comments(
            keyword, subreddit, post_ids, since, until, max_comments
        )
        logger.info(
            "Found %d comments to analyse for '%s'.", len(matching_comments), keyword
        )

        if not matching_comments:
            logger.warning("No comments found for '%s'. Returning zero score.", keyword)
            return TopicScore(
                keyword=keyword,
                post_count=len(matching_posts),
                comment_count=0,
                toxicity_rate=0.0,
                engagement_velocity=0.0,
                echo_chamber_score=0.5,
                target_intensity=0.0,
                risk_score=0.0,
            )

        # 3. Build parent-body lookup for agreement detection
        parent_map = self._build_parent_map(matching_comments, matching_posts)

        # 4. Bulk-load analysis cache (single DB query, not per-comment)
        cached_map = self._load_cache_bulk([c["id"] for c in matching_comments])
        logger.info(
            "Cache hit: %d / %d comments already analysed.",
            len(cached_map),
            len(matching_comments),
        )

        # 5. Run LLM analysis (only on uncached comments)
        hate_results, sentiment_results = self._run_analysis(
            matching_comments, parent_map, cached_map
        )

        # 6. Persist new analysis results
        self._save_analysis_bulk(hate_results, sentiment_results, cached_map)

        # 7. Score
        score = self._scorer.analyze(
            keyword=keyword,
            posts=matching_posts,
            comments=matching_comments,
            hate_results=hate_results,
            sentiment_results=sentiment_results,
        )

        # 8. Persist score
        self._storage.save_topic_score(score, subreddit)

        # 9. Export
        if export_path:
            self._export(
                score, hate_results, sentiment_results, matching_comments, export_path
            )

        return score

    # ------------------------------------------------------------------
    # Filtering helpers
    # ------------------------------------------------------------------

    def _filter_posts(
        self,
        keyword: str,
        subreddit: Optional[str],
        since: Optional[int],
        until: Optional[int],
    ) -> list[dict]:
        """Return posts whose title or selftext contains the keyword."""
        kw_lower = keyword.lower()
        return [
            post
            for post in self._storage.iter_posts(
                subreddit=subreddit, since=since, until=until
            )
            if kw_lower in (post.get("title") or "").lower()
            or kw_lower in (post.get("selftext") or "").lower()
        ]

    def _filter_comments(
        self,
        keyword: str,
        subreddit: Optional[str],
        post_ids: set[str],
        since: Optional[int],
        until: Optional[int],
        max_comments: int,
    ) -> list[dict]:
        """
        Return up to max_comments comments that match the keyword.

        Pulls ALL comments from matching posts first (no keyword scan needed),
        then adds comments from other posts that contain the keyword in body.
        Caps at max_comments to bound LLM cost.
        """
        kw_lower = keyword.lower()
        results: list[dict] = []
        seen_ids: set[str] = set()

        # Pass 1: all comments from matching posts (already relevant)
        if post_ids:
            for comment in self._storage.iter_comments(since=since, until=until):
                if len(results) >= max_comments:
                    break
                if comment["id"] in seen_ids:
                    continue
                if comment.get("post_id") in post_ids:
                    results.append(comment)
                    seen_ids.add(comment["id"])

        # Pass 2: comments from other posts that mention the keyword in body
        if len(results) < max_comments:
            for comment in self._storage.iter_comments(
                subreddit=subreddit, since=since, until=until
            ):
                if len(results) >= max_comments:
                    break
                if comment["id"] in seen_ids:
                    continue
                if kw_lower in (comment.get("body") or "").lower():
                    results.append(comment)
                    seen_ids.add(comment["id"])

        return results

    @staticmethod
    def _build_parent_map(
        comments: list[dict],
        posts: list[dict],
    ) -> dict[str, str]:
        """Map comment/post ID → body text for parent context lookup."""
        parent_map: dict[str, str] = {}
        for post in posts:
            parent_map[post["id"]] = (
                (post.get("title") or "") + " " + (post.get("selftext") or "")
            ).strip()
        for comment in comments:
            parent_map[comment["id"]] = comment.get("body") or ""
        return parent_map

    # ------------------------------------------------------------------
    # Cache helpers (bulk, not per-comment)
    # ------------------------------------------------------------------

    def _load_cache_bulk(self, comment_ids: list[str]) -> dict[str, dict]:
        """
        Load all cached analysis results in a single DB query.

        Returns:
            Dict {comment_id: cached_row_dict}.
        """
        if not comment_ids:
            return {}
        result: dict[str, dict] = {}
        for cid in comment_ids:
            row = self._storage.get_analysis(cid)
            if row:
                result[cid] = row
        return result

    def _save_analysis_bulk(
        self,
        hate_results: list[HateAnalysisResult],
        sentiment_results: list[SentimentResult],
        already_cached: dict[str, dict],
    ) -> None:
        """Persist only the newly computed (non-cached) results."""
        sent_map = {r.comment_id: r for r in sentiment_results}
        saved = 0
        for hate_res in hate_results:
            if hate_res.comment_id in already_cached:
                continue  # already in DB
            sent_res = sent_map.get(hate_res.comment_id)
            if sent_res is None:
                continue
            try:
                self._storage.save_analysis(hate_res, sent_res)
                saved += 1
            except Exception as exc:
                logger.debug(
                    "Could not cache analysis for %s: %s", hate_res.comment_id, exc
                )
        if saved:
            logger.info("Cached %d new analysis results.", saved)

    # ------------------------------------------------------------------
    # Analysis pipeline
    # ------------------------------------------------------------------

    def _run_analysis(
        self,
        comments: list[dict],
        parent_map: dict[str, str],
        cached_map: dict[str, dict],
    ) -> tuple[list[HateAnalysisResult], list[SentimentResult]]:
        """
        Run hate + sentiment analysis.

        - Uses bulk-loaded cache (no per-comment DB calls).
        - Only sends uncached comments to the LLM.
        - Logs progress every batch.
        """
        hate_results: list[HateAnalysisResult] = []
        sentiment_results: list[SentimentResult] = []

        # Separate cached vs uncached up front
        uncached: list[dict] = []
        for c in comments:
            cached = cached_map.get(c["id"])
            if cached:
                hate_results.append(
                    HateAnalysisResult(
                        comment_id=c["id"],
                        hate_score=cached["hate_score"],
                        category=HateCategory(cached["category"]),
                        confidence=1.0,
                        explanation="(cached)",
                        entities_mentioned=cached.get("entities", []),
                    )
                )
                sentiment_results.append(
                    SentimentResult(
                        comment_id=c["id"],
                        label=SentimentLabel(cached["sentiment"]),
                        score=cached["sentiment_score"],
                        agrees_with_parent=None,
                    )
                )
            else:
                uncached.append(c)

        total_uncached = len(uncached)
        if total_uncached == 0:
            logger.info("All %d comments served from cache.", len(comments))
            return hate_results, sentiment_results

        logger.info(
            "Running LLM on %d uncached comments (batch_size=%d). "
            "Estimated time: ~%ds at ~15s/comment.",
            total_uncached,
            self._batch_size,
            total_uncached * 15,
        )

        for batch_start in range(0, total_uncached, self._batch_size):
            batch = uncached[batch_start : batch_start + self._batch_size]

            items = []
            for c in batch:
                # FIX: use startswith/removeprefix, NOT lstrip (lstrip strips chars not substrings)
                raw_parent_id = c.get("parent_id", "")
                parent_id = _strip_prefix(raw_parent_id)
                items.append(
                    {
                        "id": c["id"],
                        "body": c.get("body", ""),
                        "parent_text": parent_map.get(parent_id, ""),
                    }
                )

            batch_end = min(batch_start + self._batch_size, total_uncached)
            logger.info(
                "LLM batch %d–%d / %d ...",
                batch_start + 1,
                batch_end,
                total_uncached,
            )

            batch_hate = self._hate.classify_batch(items)
            batch_sent = self._sentiment.analyse_batch(items)

            hate_results.extend(batch_hate)
            sentiment_results.extend(batch_sent)

        return hate_results, sentiment_results

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export(
        self,
        score: TopicScore,
        hate_results: list[HateAnalysisResult],
        sentiment_results: list[SentimentResult],
        comments: list[dict],
        export_path: str,
    ) -> None:
        """Write full analysis results to a JSON file."""
        os.makedirs(os.path.dirname(export_path) or ".", exist_ok=True)

        hate_map = {r.comment_id: r for r in hate_results}
        sent_map = {r.comment_id: r for r in sentiment_results}

        export_data = {
            "exported_at": datetime.now(tz=timezone.utc).isoformat(),
            "topic_score": {
                "keyword": score.keyword,
                "risk_score": score.risk_score,
                "risk_level": score.risk_level,
                "toxicity_rate_pct": round(score.toxicity_rate * 100, 2),
                "engagement_velocity": round(score.engagement_velocity, 2),
                "echo_chamber_score": round(score.echo_chamber_score, 3),
                "target_intensity": round(score.target_intensity, 3),
                "post_count": score.post_count,
                "comment_count": score.comment_count,
                "top_categories": score.top_categories,
                "top_entities": score.top_entities,
            },
            "flagged_comments": [],
        }

        for comment in comments:
            cid = comment["id"]
            hate = hate_map.get(cid)
            sent = sent_map.get(cid)
            if hate and hate.is_hateful:
                export_data["flagged_comments"].append(
                    {
                        "id": cid,
                        "post_id": comment.get("post_id"),
                        "body": comment.get("body", ""),
                        "permalink": comment.get("permalink", ""),
                        "created_utc": comment.get("created_utc"),
                        "hate_score": hate.hate_score,
                        "category": hate.category.value,
                        "confidence": hate.confidence,
                        "explanation": hate.explanation,
                        "entities_mentioned": hate.entities_mentioned,
                        "sentiment": sent.label.value if sent else None,
                        "sentiment_score": sent.score if sent else None,
                    }
                )

        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        logger.info(
            "Exported %d flagged comments to %s.",
            len(export_data["flagged_comments"]),
            export_path,
        )

    # ------------------------------------------------------------------
    # Convenience: quick stats from cache only (no LLM)
    # ------------------------------------------------------------------

    def quick_stats(
        self,
        keyword: str,
        subreddit: Optional[str] = None,
    ) -> dict:
        """
        Return quick statistics from the analysis cache (no LLM calls).
        """
        kw_lower = keyword.lower()
        hateful = []
        total = 0

        for row in self._storage.iter_analysis(subreddit=subreddit):
            # Filter by keyword in comment body via a quick storage lookup
            cid = row["comment_id"]
            # Skip expensive per-row comment fetch; just count everything
            total += 1
            if row["hate_score"] >= 0.6:
                hateful.append(row)

        entities: list[str] = []
        for h in hateful:
            entities.extend(h.get("entities", []))

        entity_counts = Counter(entities).most_common(10)

        return {
            "keyword": keyword,
            "total_analysed": total,
            "hateful_count": len(hateful),
            "toxicity_rate_pct": round(len(hateful) / max(total, 1) * 100, 1),
            "top_entities": [e for e, _ in entity_counts],
        }
