"""
Pushshift / PullPush client for bulk historical Reddit data.

Pushshift (now served at api.pullpush.io) provides bulk access to
Reddit posts and comments going back years, without authentication.
It is ideal for historical data (older than 30 days) because:
  - No rate limits (but be polite: use 0.5 s delay)
  - Returns up to 1000 items per request
  - Flat structure (comments separate from posts)
  - Supports full-text search on titles and bodies

Limitation: PullPush may lag real-time Reddit by 6–12 months.
Use json_scraper.py for the last 30 days.
"""

from __future__ import annotations

import logging
import time
from typing import Iterator, Optional

from models.schemas import (
    DataSource,
    RedditComment,
    RedditPost,
    parse_reddit_comment,
    parse_reddit_post,
)
from utils.rate_limiter import GentleScraper

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.pullpush.io"
_MAX_PER_REQUEST = 1000
_POLITE_DELAY = 0.5  # seconds between Pushshift requests


class PushshiftClient:
    """
    Fetches historical Reddit data from the PullPush / Pushshift API.

    Usage::

        client = PushshiftClient(scraper, salt="secret")
        for comment in client.iter_comments(subreddit="norge", since=ts, until=ts2):
            storage.save_comment(comment)
    """

    def __init__(
        self,
        scraper: GentleScraper,
        salt: str,
        base_url: str = _DEFAULT_BASE_URL,
        delay: float = _POLITE_DELAY,
    ) -> None:
        """
        Args:
            scraper:  GentleScraper for HTTP (handles User-Agent etc.).
            salt:     GDPR hash salt.
            base_url: PullPush base URL.
            delay:    Minimum delay between requests (be polite).
        """
        self._sc = scraper
        self._salt = salt
        self._base = base_url.rstrip("/")
        self._delay = delay
        self._last_request: float = 0.0

    # ------------------------------------------------------------------
    # Posts
    # ------------------------------------------------------------------

    def fetch_posts(
        self,
        subreddit: str,
        since: Optional[int] = None,
        until: Optional[int] = None,
        keyword: Optional[str] = None,
        limit: int = _MAX_PER_REQUEST,
        sort_type: str = "created_utc",
        sort: str = "asc",
    ) -> tuple[list[RedditPost], Optional[int]]:
        """
        Fetch a batch of historical posts from Pushshift.

        Args:
            subreddit: Subreddit name (without r/).
            since:     Unix timestamp — only return posts after this time.
            until:     Unix timestamp — only return posts before this time.
            keyword:   Optional keyword to search in post title.
            limit:     Items per request (max 1000).
            sort_type: Field to sort by.
            sort:      'asc' or 'desc'.

        Returns:
            Tuple of (list[RedditPost], oldest_timestamp_in_batch or None).
            The oldest_timestamp can be used as 'until' in the next call
            when paginating backwards.
        """
        url = f"{self._base}/reddit/submission/search"
        params: dict = {
            "subreddit": subreddit,
            "limit": min(limit, _MAX_PER_REQUEST),
            "sort_type": sort_type,
            "sort": sort,
        }
        if since is not None:
            params["after"] = since
        if until is not None:
            params["before"] = until
        if keyword:
            params["title"] = keyword

        self._polite_wait()
        logger.info(
            "Pushshift posts: /r/%s since=%s until=%s keyword=%s",
            subreddit,
            since,
            until,
            keyword,
        )

        try:
            resp = self._sc.get(url, params=params, json_mode=False)
            raw_list = resp.json().get("data", [])
        except Exception as exc:
            logger.error("Pushshift posts request failed: %s", exc)
            return [], None

        posts: list[RedditPost] = []
        oldest_ts: Optional[int] = None

        for raw in raw_list:
            try:
                post = parse_reddit_post(raw, self._salt, DataSource.PUSHSHIFT)
                posts.append(post)
                if oldest_ts is None or post.created_utc < oldest_ts:
                    oldest_ts = post.created_utc
            except (KeyError, ValueError) as exc:
                logger.warning("Could not parse Pushshift post: %s", exc)

        logger.info("Pushshift returned %d posts for /r/%s.", len(posts), subreddit)
        return posts, oldest_ts

    def iter_posts(
        self,
        subreddit: str,
        since: int,
        until: int,
        keyword: Optional[str] = None,
        max_items: int = 50_000,
    ) -> Iterator[RedditPost]:
        """
        Iterate over all historical posts in a time range, paginating.

        Args:
            subreddit: Subreddit name.
            since:     Start timestamp (inclusive).
            until:     End timestamp (inclusive).
            keyword:   Optional title keyword filter.
            max_items: Safety cap on total items.

        Yields:
            RedditPost instances.
        """
        collected = 0
        current_since = since

        while collected < max_items:
            batch, oldest_ts = self.fetch_posts(
                subreddit=subreddit,
                since=current_since,
                until=until,
                keyword=keyword,
                sort="asc",
            )

            if not batch:
                logger.info("Pushshift: no more posts for /r/%s.", subreddit)
                break

            for post in batch:
                if post.created_utc > until:
                    return
                yield post
                collected += 1

            # Advance the window: next batch starts after the newest in this one
            newest_ts = max(p.created_utc for p in batch)
            if newest_ts <= current_since:
                # No progress — stop to avoid infinite loop
                break
            current_since = newest_ts + 1

            if len(batch) < _MAX_PER_REQUEST:
                break  # last page

    # ------------------------------------------------------------------
    # Comments
    # ------------------------------------------------------------------

    def fetch_comments(
        self,
        subreddit: Optional[str] = None,
        post_id: Optional[str] = None,
        since: Optional[int] = None,
        until: Optional[int] = None,
        keyword: Optional[str] = None,
        limit: int = _MAX_PER_REQUEST,
        sort: str = "asc",
    ) -> tuple[list[RedditComment], Optional[int]]:
        """
        Fetch a batch of historical comments from Pushshift.

        Args:
            subreddit: Filter by subreddit (without r/).
            post_id:   Filter to a specific post (without t3_ prefix).
            since:     Unix timestamp lower bound.
            until:     Unix timestamp upper bound.
            keyword:   Optional body keyword filter.
            limit:     Items per request (max 1000).
            sort:      'asc' or 'desc'.

        Returns:
            Tuple of (list[RedditComment], newest_timestamp_in_batch or None).
        """
        url = f"{self._base}/reddit/comment/search"
        params: dict = {
            "limit": min(limit, _MAX_PER_REQUEST),
            "sort_type": "created_utc",
            "sort": sort,
        }
        if subreddit:
            params["subreddit"] = subreddit
        if post_id:
            params["link_id"] = post_id
        if since is not None:
            params["after"] = since
        if until is not None:
            params["before"] = until
        if keyword:
            params["body"] = keyword

        self._polite_wait()
        logger.info(
            "Pushshift comments: /r/%s post_id=%s since=%s until=%s",
            subreddit,
            post_id,
            since,
            until,
        )

        try:
            resp = self._sc.get(url, params=params, json_mode=False)
            raw_list = resp.json().get("data", [])
        except Exception as exc:
            logger.error("Pushshift comments request failed: %s", exc)
            return [], None

        comments: list[RedditComment] = []
        newest_ts: Optional[int] = None

        for raw in raw_list:
            try:
                # Pushshift comments use 'link_id' (t3_xxx) as the post ref
                raw_post_id = raw.get("link_id", "").lstrip("t3_") or raw.get(
                    "link_id", ""
                )
                comment = parse_reddit_comment(
                    raw,
                    post_id=raw_post_id,
                    salt=self._salt,
                    depth=0,  # Pushshift doesn't provide depth
                    source=DataSource.PUSHSHIFT,
                )
                comments.append(comment)
                if newest_ts is None or comment.created_utc > newest_ts:
                    newest_ts = comment.created_utc
            except (KeyError, ValueError) as exc:
                logger.warning("Could not parse Pushshift comment: %s", exc)

        logger.info(
            "Pushshift returned %d comments for /r/%s.", len(comments), subreddit
        )
        return comments, newest_ts

    def iter_comments(
        self,
        subreddit: str,
        since: int,
        until: int,
        keyword: Optional[str] = None,
        post_id: Optional[str] = None,
        max_items: int = 100_000,
    ) -> Iterator[RedditComment]:
        """
        Iterate over all historical comments in a time range.

        Args:
            subreddit: Subreddit name.
            since:     Start timestamp.
            until:     End timestamp.
            keyword:   Optional body keyword filter.
            post_id:   Optional post ID to fetch comments only from that post.
            max_items: Safety cap.

        Yields:
            RedditComment instances.
        """
        collected = 0
        current_since = since

        while collected < max_items:
            batch, newest_ts = self.fetch_comments(
                subreddit=subreddit,
                post_id=post_id,
                since=current_since,
                until=until,
                keyword=keyword,
                sort="asc",
            )

            if not batch:
                logger.info("Pushshift: no more comments for /r/%s.", subreddit)
                break

            for comment in batch:
                if comment.created_utc > until:
                    return
                yield comment
                collected += 1

            if newest_ts is None or newest_ts <= current_since:
                break
            current_since = newest_ts + 1

            if len(batch) < _MAX_PER_REQUEST:
                break

    # ------------------------------------------------------------------
    # Combined search (posts + comments)
    # ------------------------------------------------------------------

    def search_keyword(
        self,
        subreddit: str,
        keyword: str,
        since: int,
        until: int,
        max_posts: int = 5_000,
        max_comments: int = 20_000,
    ) -> tuple[list[RedditPost], list[RedditComment]]:
        """
        Search posts and comments for a keyword in a time range.

        Args:
            subreddit:    Subreddit name.
            keyword:      Keyword to search for.
            since:        Start timestamp.
            until:        End timestamp.
            max_posts:    Post cap.
            max_comments: Comment cap.

        Returns:
            Tuple of (posts, comments) containing the keyword.
        """
        logger.info(
            "Pushshift keyword search '%s' in /r/%s (%d → %d).",
            keyword,
            subreddit,
            since,
            until,
        )

        posts = list(
            self.iter_posts(
                subreddit, since, until, keyword=keyword, max_items=max_posts
            )
        )
        comments = list(
            self.iter_comments(
                subreddit, since, until, keyword=keyword, max_items=max_comments
            )
        )

        logger.info(
            "Keyword search '%s': found %d posts, %d comments.",
            keyword,
            len(posts),
            len(comments),
        )
        return posts, comments

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _polite_wait(self) -> None:
        """Enforce minimum delay between Pushshift requests."""
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._delay:
            time.sleep(self._delay - elapsed)
        self._last_request = time.monotonic()
