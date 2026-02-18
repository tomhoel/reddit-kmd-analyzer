"""
Core Reddit scraper using public .json endpoints — no API keys required.

Reddit exposes JSON for every page by appending ".json" to the URL.
This module harvests posts and comments via those endpoints while
applying polite rate-limiting and User-Agent rotation.

Endpoints used:
  https://www.reddit.com/r/{sub}.json          – listing of recent posts
  https://www.reddit.com/r/{sub}/comments/{id}.json – post + comment tree
"""

from __future__ import annotations

import logging
from typing import Generator, Iterator, Optional

from models.schemas import (
    DataSource,
    RedditComment,
    RedditPost,
    parse_reddit_comment,
    parse_reddit_post,
)
from utils.rate_limiter import GentleScraper

logger = logging.getLogger(__name__)

# Reddit returns at most 100 items per listing page; 25 is the safe default
_DEFAULT_PAGE_LIMIT = 25
_MAX_PAGE_LIMIT = 100


class RedditJsonScraper:
    """
    Fetches Reddit submissions and comments via the unauthenticated .json API.

    All data is fetched without OAuth.  The only credential required is a
    descriptive User-Agent (handled by GentleScraper / HeaderRotator).

    Usage::

        scraper = RedditJsonScraper(gentle_scraper, salt="secret", base_url="https://www.reddit.com")
        for post in scraper.iter_subreddit_posts("norge", days=7):
            comments = scraper.fetch_post_comments(post.id, "norge")
    """

    def __init__(
        self,
        scraper: GentleScraper,
        salt: str,
        base_url: str = "https://www.reddit.com",
    ) -> None:
        """
        Args:
            scraper:  Configured GentleScraper (handles delays + retries).
            salt:     GDPR hash salt for author pseudonymisation.
            base_url: Reddit base URL (overridable for testing).
        """
        self._sc = scraper
        self._salt = salt
        self._base = base_url.rstrip("/")

    # ------------------------------------------------------------------
    # Post listing
    # ------------------------------------------------------------------

    def fetch_subreddit_posts(
        self,
        subreddit: str,
        after: Optional[str] = None,
        limit: int = _DEFAULT_PAGE_LIMIT,
        sort: str = "new",
    ) -> tuple[list[RedditPost], Optional[str]]:
        """
        Fetch one page of posts from a subreddit.

        Args:
            subreddit: Subreddit name (without r/ prefix).
            after:     Pagination token from the previous call ('after' field).
            limit:     Number of posts to request (max 100).
            sort:      Listing sort order: 'new', 'hot', 'top', 'rising'.

        Returns:
            Tuple of (list of RedditPost, next 'after' token or None).
        """
        limit = min(limit, _MAX_PAGE_LIMIT)
        url = f"{self._base}/r/{subreddit}/{sort}.json"
        params: dict = {"limit": limit, "raw_json": 1}
        if after:
            params["after"] = after

        logger.info(
            "Fetching /r/%s (%s) after=%s limit=%d", subreddit, sort, after, limit
        )

        try:
            resp = self._sc.get(url, params=params)
            data = resp.json()
        except Exception as exc:
            logger.error("Failed to fetch /r/%s: %s", subreddit, exc)
            return [], None

        listing = data.get("data", {})
        children = listing.get("children", [])
        next_after: Optional[str] = listing.get("after")

        posts: list[RedditPost] = []
        for child in children:
            if child.get("kind") != "t3":
                continue
            try:
                post = parse_reddit_post(
                    child["data"], self._salt, DataSource.JSON_ENDPOINT
                )
                posts.append(post)
            except (KeyError, ValueError) as exc:
                logger.warning("Could not parse post: %s", exc)

        logger.info(
            "Fetched %d posts from /r/%s, next_after=%s",
            len(posts),
            subreddit,
            next_after,
        )
        return posts, next_after

    def iter_subreddit_posts(
        self,
        subreddit: str,
        max_posts: int = 500,
        sort: str = "new",
        until_timestamp: Optional[int] = None,
    ) -> Iterator[RedditPost]:
        """
        Iterate over posts from a subreddit, paginating automatically.

        Args:
            subreddit:       Subreddit name.
            max_posts:       Maximum number of posts to yield.
            sort:            Listing sort order.
            until_timestamp: Stop when post.created_utc < this value.

        Yields:
            RedditPost instances one at a time.
        """
        after: Optional[str] = None
        collected = 0

        while collected < max_posts:
            batch, after = self.fetch_subreddit_posts(
                subreddit,
                after=after,
                limit=min(_MAX_PAGE_LIMIT, max_posts - collected),
                sort=sort,
            )

            if not batch:
                logger.info("No more posts for /r/%s.", subreddit)
                break

            for post in batch:
                if until_timestamp and post.created_utc < until_timestamp:
                    logger.info(
                        "Reached timestamp cutoff (%d) for /r/%s.",
                        until_timestamp,
                        subreddit,
                    )
                    return
                yield post
                collected += 1
                if collected >= max_posts:
                    return

            if not after:
                break

        logger.info(
            "Finished iterating /r/%s: %d posts collected.", subreddit, collected
        )

    # ------------------------------------------------------------------
    # Post + comments
    # ------------------------------------------------------------------

    def fetch_post_comments(
        self,
        post_id: str,
        subreddit: str,
        sort: str = "confidence",
    ) -> tuple[RedditPost, list[RedditComment], list[dict]]:
        """
        Fetch a post and its visible comment tree.

        Reddit's .json endpoint returns a two-element array:
          [0] = post listing  (one item)
          [1] = comment listing (may contain 'more' stubs)

        The 'more' stubs are returned as placeholders; use CommentFetcher
        to expand them into real comments.

        Args:
            post_id:    Reddit post ID (e.g. "abc123").
            subreddit:  Subreddit name.
            sort:       Comment sort order: 'confidence', 'top', 'new', 'old'.

        Returns:
            Tuple of (RedditPost, flat list of RedditComment).

        Raises:
            ValueError: If the response format is unexpected.
        """
        url = f"{self._base}/r/{subreddit}/comments/{post_id}.json"
        params = {"sort": sort, "limit": 500, "raw_json": 1, "depth": 10}

        logger.info("Fetching comments for post %s in /r/%s", post_id, subreddit)

        try:
            resp = self._sc.get(url, params=params)
            data = resp.json()
        except Exception as exc:
            logger.error("Failed to fetch comments for post %s: %s", post_id, exc)
            raise

        if not isinstance(data, list) or len(data) < 2:
            raise ValueError(f"Unexpected response format for post {post_id}")

        # Parse post
        post_listing = data[0].get("data", {}).get("children", [])
        if not post_listing:
            raise ValueError(f"No post data returned for {post_id}")
        post = parse_reddit_post(
            post_listing[0]["data"], self._salt, DataSource.JSON_ENDPOINT
        )

        # Parse comment tree
        comment_tree = data[1].get("data", {}).get("children", [])
        comments, more_stubs = self._parse_comment_listing(
            comment_tree, post_id, depth=0
        )

        logger.info(
            "Post %s: %d visible comments, %d 'more' stubs.",
            post_id,
            len(comments),
            len(more_stubs),
        )
        return post, comments, more_stubs

    # ------------------------------------------------------------------
    # Comment tree parsing
    # ------------------------------------------------------------------

    def _parse_comment_listing(
        self,
        children: list[dict],
        post_id: str,
        depth: int = 0,
    ) -> tuple[list[RedditComment], list[dict]]:
        """
        Recursively parse a list of comment children from the Reddit JSON.

        Args:
            children: Raw 'children' list from Reddit JSON.
            post_id:  Parent post ID.
            depth:    Current nesting depth.

        Returns:
            Tuple of (flat list of RedditComment, list of 'more' stub dicts).
        """
        comments: list[RedditComment] = []
        more_stubs: list[dict] = []

        for child in children:
            kind = child.get("kind")
            raw = child.get("data", {})

            if kind == "t1":
                # Regular comment
                comment = self._parse_single_comment(raw, post_id, depth)
                if comment and not comment.is_deleted:
                    comments.append(comment)

                # Recurse into replies
                replies_data = raw.get("replies")
                if replies_data and isinstance(replies_data, dict):
                    reply_children = replies_data.get("data", {}).get("children", [])
                    sub_comments, sub_more = self._parse_comment_listing(
                        reply_children, post_id, depth + 1
                    )
                    comments.extend(sub_comments)
                    more_stubs.extend(sub_more)

            elif kind == "more":
                # Truncated comments — store stub for later expansion
                children_ids = raw.get("children", [])
                if children_ids:
                    more_stubs.append(
                        {
                            "parent_id": raw.get("parent_id", f"t3_{post_id}"),
                            "children": children_ids,
                            "count": raw.get("count", len(children_ids)),
                            "depth": depth,
                        }
                    )
                    logger.debug(
                        "Found 'more' stub with %d child IDs at depth %d.",
                        len(children_ids),
                        depth,
                    )

        return comments, more_stubs

    def _parse_single_comment(
        self,
        raw: dict,
        post_id: str,
        depth: int,
    ) -> Optional[RedditComment]:
        """
        Parse a single comment dict into a RedditComment.

        Args:
            raw:     Raw 'data' dict for the comment.
            post_id: Parent post ID.
            depth:   Nesting depth.

        Returns:
            RedditComment or None if parsing fails.
        """
        try:
            return parse_reddit_comment(
                raw, post_id, self._salt, depth, DataSource.JSON_ENDPOINT
            )
        except (KeyError, TypeError) as exc:
            logger.warning(
                "Failed to parse comment: %s – raw_id=%s", exc, raw.get("id", "?")
            )
            return None

    # ------------------------------------------------------------------
    # Search (client-side, since Reddit search .json is unreliable)
    # ------------------------------------------------------------------

    def search_posts_in_subreddit(
        self,
        subreddit: str,
        keyword: str,
        max_posts: int = 200,
    ) -> list[RedditPost]:
        """
        Fetch recent posts and filter client-side for a keyword.

        Reddit's search .json endpoint is notoriously unreliable for
        smaller subreddits.  We fetch recent posts and filter locally.

        Args:
            subreddit: Subreddit name.
            keyword:   Case-insensitive keyword to search for.
            max_posts: Maximum posts to scan.

        Returns:
            Posts whose title or selftext contains the keyword.
        """
        keyword_lower = keyword.lower()
        matching: list[RedditPost] = []

        for post in self.iter_subreddit_posts(subreddit, max_posts=max_posts):
            if (
                keyword_lower in post.title.lower()
                or keyword_lower in post.selftext.lower()
            ):
                matching.append(post)

        logger.info(
            "Search '%s' in /r/%s: %d/%d posts matched.",
            keyword,
            subreddit,
            len(matching),
            max_posts,
        )
        return matching
