"""
Data models / dataclasses for the Reddit KMD Analyzer.

All author identifiers are stored as HMAC-SHA256 hashes (GDPR compliance).
No plaintext usernames are ever persisted.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class HateCategory(str, Enum):
    """Classification categories returned by the LLM hate detector."""

    PERSON_ATTACK = "PERSON_ATTACK"
    GROUP_HOSTILITY = "GROUP_HOSTILITY"
    POLITICAL_TOXICITY = "POLITICAL_TOXICITY"
    THREATS = "THREATS"
    DISINFORMATION = "DISINFORMATION"
    CLEAN = "CLEAN"


class DataSource(str, Enum):
    """Where was this item collected from."""

    JSON_ENDPOINT = "json_endpoint"
    PUSHSHIFT = "pushshift"
    MORECHILDREN = "morechildren"


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


# ---------------------------------------------------------------------------
# Core data models
# ---------------------------------------------------------------------------


@dataclass
class RedditPost:
    """Represents a single Reddit submission (post)."""

    id: str
    subreddit: str
    title: str
    selftext: str
    author_hash: str
    created_utc: int
    score: int
    num_comments: int
    permalink: str
    url: str
    is_self: bool
    fetched_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))
    source: DataSource = DataSource.JSON_ENDPOINT
    # Runtime fields (not stored in DB directly)
    comments: list["RedditComment"] = field(default_factory=list)

    @property
    def created_dt(self) -> datetime:
        return datetime.utcfromtimestamp(self.created_utc)

    @property
    def full_text(self) -> str:
        """Combined title + body for analysis."""
        parts = [self.title]
        if self.selftext and self.selftext not in ("[deleted]", "[removed]", ""):
            parts.append(self.selftext)
        return "\n".join(parts)


@dataclass
class RedditComment:
    """Represents a single Reddit comment."""

    id: str
    post_id: str
    parent_id: str  # t1_xxx (comment) or t3_xxx (post)
    body: str
    author_hash: str
    created_utc: int
    score: int
    depth: int
    is_submitter: bool
    permalink: str
    fetched_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))
    source: DataSource = DataSource.JSON_ENDPOINT
    # Nested replies (runtime only, flattened for storage)
    replies: list["RedditComment"] = field(default_factory=list)

    @property
    def created_dt(self) -> datetime:
        return datetime.utcfromtimestamp(self.created_utc)

    @property
    def is_deleted(self) -> bool:
        return self.body in ("[deleted]", "[removed]", "")

    @property
    def parent_type(self) -> str:
        """Returns 'post' or 'comment'."""
        return "post" if self.parent_id.startswith("t3_") else "comment"


@dataclass
class AuthorRecord:
    """Anonymised author record (GDPR-compliant)."""

    author_hash: str
    first_seen: int
    comment_count: int = 0
    post_count: int = 0


# ---------------------------------------------------------------------------
# Analysis result models
# ---------------------------------------------------------------------------


@dataclass
class HateAnalysisResult:
    """Output from the LLM hate detector for a single text item."""

    comment_id: str
    hate_score: float  # 0.0 – 1.0
    category: HateCategory
    confidence: float  # 0.0 – 1.0
    explanation: str  # Short LLM justification
    entities_mentioned: list[str] = field(default_factory=list)
    analyzed_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))

    @property
    def is_hateful(self) -> bool:
        return self.hate_score >= 0.6 and self.category != HateCategory.CLEAN


@dataclass
class SentimentResult:
    """Sentiment analysis result for a comment."""

    comment_id: str
    label: SentimentLabel
    score: float  # -1.0 (very negative) … +1.0 (very positive)
    agrees_with_parent: Optional[bool] = None  # None if parent is a post
    analyzed_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))


@dataclass
class TopicScore:
    """Aggregated risk score for a keyword / topic."""

    keyword: str
    post_count: int
    comment_count: int
    toxicity_rate: float  # % of hateful comments
    engagement_velocity: float  # Comments per day
    echo_chamber_score: float  # Ratio of agreeing comments (0–1)
    target_intensity: float  # Specific entity mention frequency (0–1)
    risk_score: float  # Composite 0–100
    top_categories: dict[str, int] = field(default_factory=dict)
    top_entities: list[str] = field(default_factory=list)
    computed_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))

    @property
    def risk_level(self) -> str:
        if self.risk_score >= 70:
            return "HIGH"
        elif self.risk_score >= 40:
            return "MEDIUM"
        return "LOW"


@dataclass
class AnalysisCacheEntry:
    """Cached analysis result stored in SQLite to avoid re-running LLM."""

    comment_id: str
    hate_score: float
    category: str
    sentiment: str
    sentiment_score: float
    entities: str  # JSON-serialised list
    analyzed_at: int


# ---------------------------------------------------------------------------
# Scraper state models
# ---------------------------------------------------------------------------


@dataclass
class ScraperCheckpoint:
    """Persisted state so long scraping runs can be resumed."""

    subreddit: str
    last_after_token: Optional[str]  # Pagination token from Reddit .json
    last_timestamp: int  # Unix timestamp of last item seen
    posts_collected: int
    comments_collected: int
    created_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))
    updated_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))


@dataclass
class PushshiftCheckpoint:
    """State for a Pushshift backfill run."""

    subreddit: str
    since_timestamp: int
    until_timestamp: int
    items_collected: int
    last_seen_id: Optional[str] = None
    created_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))
    updated_at: int = field(default_factory=lambda: int(datetime.utcnow().timestamp()))


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def hash_author(username: str, salt: str) -> str:
    """
    One-way HMAC-SHA256 hash of a Reddit username.

    Args:
        username: The raw Reddit username string.
        salt:     Secret salt from config (gdpr.hash_salt).

    Returns:
        A 64-character hex digest. Consistent for the same input.
    """
    if not username or username in ("[deleted]", "AutoModerator"):
        return "ANONYMOUS"
    key = salt.encode("utf-8")
    msg = username.lower().encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def parse_reddit_post(
    raw: dict[str, Any], salt: str, source: DataSource = DataSource.JSON_ENDPOINT
) -> RedditPost:
    """
    Convert a raw Reddit API post dict to a RedditPost dataclass.

    Args:
        raw:    The 'data' sub-dict from a Reddit .json listing item.
        salt:   GDPR hash salt.
        source: Where this data came from.

    Returns:
        Populated RedditPost instance.
    """
    return RedditPost(
        id=raw["id"],
        subreddit=raw.get("subreddit", ""),
        title=raw.get("title", ""),
        selftext=raw.get("selftext", ""),
        author_hash=hash_author(raw.get("author", "[deleted]"), salt),
        created_utc=int(raw.get("created_utc", 0)),
        score=raw.get("score", 0),
        num_comments=raw.get("num_comments", 0),
        permalink=raw.get("permalink", ""),
        url=raw.get("url", ""),
        is_self=raw.get("is_self", False),
        source=source,
    )


def parse_reddit_comment(
    raw: dict[str, Any],
    post_id: str,
    salt: str,
    depth: int = 0,
    source: DataSource = DataSource.JSON_ENDPOINT,
) -> RedditComment:
    """
    Convert a raw Reddit API comment dict to a RedditComment dataclass.

    Args:
        raw:     The 'data' sub-dict from a Reddit comment listing item.
        post_id: Parent post ID (without t3_ prefix).
        salt:    GDPR hash salt.
        depth:   Nesting depth (0 = top-level).
        source:  Where this data came from.

    Returns:
        Populated RedditComment instance.
    """
    return RedditComment(
        id=raw["id"],
        post_id=post_id,
        parent_id=raw.get("parent_id", f"t3_{post_id}"),
        body=raw.get("body", ""),
        author_hash=hash_author(raw.get("author", "[deleted]"), salt),
        created_utc=int(raw.get("created_utc", 0)),
        score=raw.get("score", 0),
        depth=depth,
        is_submitter=raw.get("is_submitter", False),
        permalink=raw.get("permalink", ""),
        source=source,
    )
