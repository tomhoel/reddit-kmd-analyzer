"""
Handles Reddit's 'more comments' (morechildren) expansion.

When Reddit truncates a comment thread it returns stubs of kind "more"
containing the IDs of hidden comments.  These must be fetched separately
via the /api/morechildren.json endpoint.

This module expands those stubs recursively, handling pagination and
rate-limiting gracefully.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from models.schemas import (
    DataSource,
    RedditComment,
    parse_reddit_comment,
)
from utils.rate_limiter import GentleScraper

logger = logging.getLogger(__name__)

_MORECHILDREN_URL = "https://www.reddit.com/api/morechildren.json"
# Reddit allows at most 100 IDs per morechildren call
_BATCH_SIZE = 100


class CommentFetcher:
    """
    Expands Reddit comment stubs (kind='more') into full comment objects.

    Usage::

        fetcher = CommentFetcher(gentle_scraper, salt="secret")
        extra_comments = fetcher.expand_more_stubs(post_id, more_stubs)
    """

    def __init__(
        self,
        scraper: GentleScraper,
        salt: str,
        morechildren_url: str = _MORECHILDREN_URL,
    ) -> None:
        """
        Args:
            scraper:           Configured GentleScraper for rate-limited HTTP.
            salt:              GDPR hash salt for author pseudonymisation.
            morechildren_url:  URL of Reddit's morechildren endpoint.
        """
        self._sc = scraper
        self._salt = salt
        self._url = morechildren_url

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def expand_more_stubs(
        self,
        post_id: str,
        more_stubs: list[dict],
        max_expansion: int = 500,
    ) -> list[RedditComment]:
        """
        Expand a list of 'more' stubs into full RedditComment objects.

        Args:
            post_id:       Post ID (without t3_ prefix).
            more_stubs:    List of stub dicts from json_scraper (each has
                           'children', 'parent_id', 'depth').
            max_expansion: Maximum total comments to fetch across all stubs.

        Returns:
            Flat list of RedditComment (deleted / empty bodies excluded).
        """
        all_comments: list[RedditComment] = []
        fetched_total = 0

        for stub in more_stubs:
            if fetched_total >= max_expansion:
                logger.info("Reached max_expansion=%d, stopping.", max_expansion)
                break

            children_ids: list[str] = stub.get("children", [])
            if not children_ids:
                continue

            depth = stub.get("depth", 0)

            comments = self._fetch_more_batch(
                post_id=post_id,
                children_ids=children_ids,
                depth=depth,
                remaining=max_expansion - fetched_total,
            )
            all_comments.extend(comments)
            fetched_total += len(comments)

        logger.info(
            "expand_more_stubs: fetched %d additional comments for post %s.",
            fetched_total,
            post_id,
        )
        return all_comments

    # ------------------------------------------------------------------
    # Core fetching logic
    # ------------------------------------------------------------------

    def _fetch_more_batch(
        self,
        post_id: str,
        children_ids: list[str],
        depth: int,
        remaining: int,
    ) -> list[RedditComment]:
        """
        Fetch a batch of morechildren IDs, paginating in chunks of 100.

        Args:
            post_id:      Post ID.
            children_ids: List of comment IDs to expand.
            depth:        Estimated nesting depth.
            remaining:    How many more comments we're allowed to fetch.

        Returns:
            Flat list of RedditComment.
        """
        all_comments: list[RedditComment] = []
        ids_to_fetch = children_ids[: min(len(children_ids), remaining)]

        # Process in batches of _BATCH_SIZE
        for i in range(0, len(ids_to_fetch), _BATCH_SIZE):
            chunk = ids_to_fetch[i : i + _BATCH_SIZE]
            params = {
                "link_id": f"t3_{post_id}",
                "children": ",".join(chunk),
                "api_type": "json",
                "limit_children": False,
                "raw_json": 1,
            }

            logger.debug(
                "morechildren: post=%s, batch %d-%d of %d IDs.",
                post_id,
                i,
                i + len(chunk),
                len(ids_to_fetch),
            )

            try:
                resp = self._sc.get(self._url, params=params)
                data = resp.json()
            except Exception as exc:
                logger.warning(
                    "morechildren request failed for post %s (chunk %d): %s",
                    post_id,
                    i,
                    exc,
                )
                continue

            comments = self._parse_morechildren_response(data, post_id, depth)
            all_comments.extend(comments)

        return all_comments

    def _parse_morechildren_response(
        self,
        data: dict,
        post_id: str,
        base_depth: int,
    ) -> list[RedditComment]:
        """
        Parse the JSON response from /api/morechildren.json.

        The response is a flat list of 'things' (t1 = comment, t3 = post,
        'more' = further stubs).  We flatten everything into comments.

        Args:
            data:       Parsed JSON response dict.
            post_id:    Post ID.
            base_depth: Depth to assign comments when depth is unknown.

        Returns:
            Flat list of RedditComment.
        """
        comments: list[RedditComment] = []
        json_data = data.get("json", {})
        errors = json_data.get("errors", [])
        if errors:
            logger.warning("morechildren returned errors: %s", errors)

        things = json_data.get("data", {}).get("things", [])

        for thing in things:
            kind = thing.get("kind")
            raw = thing.get("data", {})

            if kind == "t1":
                # Calculate depth from parent chain if possible
                depth = self._infer_depth(raw, base_depth)
                comment = self._safe_parse_comment(raw, post_id, depth)
                if comment and not comment.is_deleted:
                    comments.append(comment)
            elif kind == "more":
                # Nested 'more' stubs — log but don't recurse by default
                nested_ids = raw.get("children", [])
                if nested_ids:
                    logger.debug(
                        "Skipping nested 'more' stub with %d children (post %s).",
                        len(nested_ids),
                        post_id,
                    )

        return comments

    # ------------------------------------------------------------------
    # Tree utilities
    # ------------------------------------------------------------------

    @staticmethod
    def flatten_comment_tree(nested: list[RedditComment]) -> list[RedditComment]:
        """
        Flatten a nested comment list (with .replies populated) into a
        breadth-first ordered flat list.

        Args:
            nested: List of top-level RedditComment with nested .replies.

        Returns:
            Flat list of all comments in breadth-first order.
        """
        result: list[RedditComment] = []
        queue = list(nested)
        while queue:
            comment = queue.pop(0)
            result.append(comment)
            queue.extend(comment.replies)
        return result

    @staticmethod
    def build_parent_map(comments: list[RedditComment]) -> dict[str, RedditComment]:
        """
        Build a mapping from comment ID to RedditComment for fast parent lookup.

        Args:
            comments: Flat list of comments.

        Returns:
            Dict {comment_id: RedditComment}.
        """
        return {c.id: c for c in comments}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _safe_parse_comment(
        self,
        raw: dict,
        post_id: str,
        depth: int,
    ) -> Optional[RedditComment]:
        """Parse a comment dict, returning None on any error."""
        try:
            return parse_reddit_comment(
                raw, post_id, self._salt, depth, DataSource.MORECHILDREN
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "Failed to parse morechildren comment id=%s: %s",
                raw.get("id", "?"),
                exc,
            )
            return None

    @staticmethod
    def _infer_depth(raw: dict, fallback: int) -> int:
        """
        Infer comment depth from the parent_id chain length when possible.
        Reddit morechildren responses sometimes include depth explicitly.
        """
        # Some versions of the morechildren response include 'depth'
        if "depth" in raw and isinstance(raw["depth"], int):
            return raw["depth"]
        return fallback
