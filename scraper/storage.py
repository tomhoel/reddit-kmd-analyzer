"""
SQLite storage layer for the Reddit KMD Analyzer.

Design decisions:
- Write-ahead logging (WAL) for concurrent reads during long scrapes.
- INSERT OR IGNORE for idempotent upserts (safe to re-run).
- Immediate flush after each batch (crash resilience).
- No plaintext usernames; only HMAC hashes (GDPR).
- JSON-serialised list fields (entities) stored as TEXT.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator, Iterator, Optional

from models.schemas import (
    AnalysisCacheEntry,
    AuthorRecord,
    HateAnalysisResult,
    RedditComment,
    RedditPost,
    ScraperCheckpoint,
    SentimentResult,
    TopicScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS posts (
    id              TEXT PRIMARY KEY,
    subreddit       TEXT NOT NULL,
    title           TEXT NOT NULL,
    selftext        TEXT,
    author_hash     TEXT NOT NULL,
    created_utc     INTEGER NOT NULL,
    score           INTEGER,
    num_comments    INTEGER,
    permalink       TEXT,
    url             TEXT,
    is_self         INTEGER DEFAULT 0,
    fetched_at      INTEGER NOT NULL,
    source          TEXT NOT NULL DEFAULT 'json_endpoint'
);

CREATE TABLE IF NOT EXISTS comments (
    id              TEXT PRIMARY KEY,
    post_id         TEXT NOT NULL,
    parent_id       TEXT NOT NULL,
    body            TEXT NOT NULL,
    author_hash     TEXT NOT NULL,
    created_utc     INTEGER NOT NULL,
    score           INTEGER,
    depth           INTEGER DEFAULT 0,
    is_submitter    INTEGER DEFAULT 0,
    permalink       TEXT,
    fetched_at      INTEGER NOT NULL,
    source          TEXT NOT NULL DEFAULT 'json_endpoint',
    FOREIGN KEY (post_id) REFERENCES posts(id)
);

CREATE TABLE IF NOT EXISTS authors (
    author_hash     TEXT PRIMARY KEY,
    first_seen      INTEGER NOT NULL,
    comment_count   INTEGER DEFAULT 0,
    post_count      INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS analysis_cache (
    comment_id      TEXT PRIMARY KEY,
    hate_score      REAL NOT NULL,
    category        TEXT NOT NULL,
    sentiment       TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    entities        TEXT NOT NULL DEFAULT '[]',
    analyzed_at     INTEGER NOT NULL,
    FOREIGN KEY (comment_id) REFERENCES comments(id)
);

CREATE TABLE IF NOT EXISTS topic_scores (
    keyword         TEXT NOT NULL,
    subreddit       TEXT,
    risk_score      REAL NOT NULL,
    toxicity_rate   REAL NOT NULL,
    engagement_vel  REAL NOT NULL,
    echo_chamber    REAL NOT NULL,
    target_intensity REAL NOT NULL,
    post_count      INTEGER NOT NULL,
    comment_count   INTEGER NOT NULL,
    top_categories  TEXT NOT NULL DEFAULT '{}',
    top_entities    TEXT NOT NULL DEFAULT '[]',
    computed_at     INTEGER NOT NULL,
    PRIMARY KEY (keyword, computed_at)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    subreddit       TEXT PRIMARY KEY,
    last_after      TEXT,
    last_timestamp  INTEGER,
    posts_collected INTEGER DEFAULT 0,
    comments_collected INTEGER DEFAULT 0,
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_comments_post_id    ON comments(post_id);
CREATE INDEX IF NOT EXISTS idx_comments_created    ON comments(created_utc);
CREATE INDEX IF NOT EXISTS idx_posts_subreddit     ON posts(subreddit);
CREATE INDEX IF NOT EXISTS idx_posts_created       ON posts(created_utc);
CREATE INDEX IF NOT EXISTS idx_analysis_hate_score ON analysis_cache(hate_score);
"""


class Storage:
    """
    Thread-safe SQLite storage for Reddit posts, comments, and analysis results.

    Usage::

        store = Storage("data/reddit_kmd.db")
        store.save_post(post)
        store.save_comments(comments)
        for comment in store.iter_comments(subreddit="norge"):
            ...
    """

    def __init__(self, db_path: str) -> None:
        """
        Args:
            db_path: Path to SQLite database file.  Created if it doesn't exist.
        """
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._db_path = db_path
        self._init_db()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager yielding a database connection."""
        conn = sqlite3.connect(self._db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initialise schema on first use."""
        with self._conn() as conn:
            conn.executescript(_DDL)
        logger.info("Database initialised at %s.", self._db_path)

    # ------------------------------------------------------------------
    # Post operations
    # ------------------------------------------------------------------

    def save_post(
        self, post: RedditPost, conn: Optional[sqlite3.Connection] = None
    ) -> bool:
        """
        Persist a single post.  Silently skips duplicates.

        Returns:
            True if inserted, False if already existed.
        """
        if conn is None:
            with self._conn() as new_conn:
                return self.save_post(post, conn=new_conn)

        cur = conn.execute(
            """
            INSERT OR IGNORE INTO posts
            (id, subreddit, title, selftext, author_hash, created_utc,
             score, num_comments, permalink, url, is_self, fetched_at, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                post.id,
                post.subreddit,
                post.title,
                post.selftext,
                post.author_hash,
                post.created_utc,
                post.score,
                post.num_comments,
                post.permalink,
                post.url,
                int(post.is_self),
                post.fetched_at,
                post.source.value,
            ),
        )
        inserted = cur.rowcount > 0

        self._upsert_author(
            post.author_hash, post.created_utc, post_count_delta=1, conn=conn
        )
        return inserted

    def save_posts(self, posts: list[RedditPost]) -> int:
        """Batch-save posts. Returns number of new rows inserted."""
        count = 0
        with self._conn() as conn:
            for post in posts:
                if self.save_post(post, conn=conn):
                    count += 1
        return count

    def get_post(self, post_id: str) -> Optional[dict]:
        """Return a post dict or None."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM posts WHERE id = ?", (post_id,)
            ).fetchone()
        return dict(row) if row else None

    def iter_posts(
        self,
        subreddit: Optional[str] = None,
        since: Optional[int] = None,
        until: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> Iterator[dict]:
        """
        Iterate over stored posts with optional filters.

        Args:
            subreddit: Filter by subreddit.
            since:     Filter posts created after this timestamp.
            until:     Filter posts created before this timestamp.
            limit:     Maximum rows to return.

        Yields:
            Dict rows from the posts table.
        """
        clauses: list[str] = []
        params: list = []

        if subreddit:
            clauses.append("LOWER(subreddit) = LOWER(?)")
            params.append(subreddit)
        if since is not None:
            clauses.append("created_utc >= ?")
            params.append(since)
        if until is not None:
            clauses.append("created_utc <= ?")
            params.append(until)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit else ""
        sql = f"SELECT * FROM posts {where} ORDER BY created_utc ASC {lim}"

        with self._conn() as conn:
            for row in conn.execute(sql, params):
                yield dict(row)

    # ------------------------------------------------------------------
    # Comment operations
    # ------------------------------------------------------------------

    def save_comment(
        self, comment: RedditComment, conn: Optional[sqlite3.Connection] = None
    ) -> bool:
        """Persist a single comment. Returns True if new."""
        if conn is None:
            with self._conn() as new_conn:
                return self.save_comment(comment, conn=new_conn)

        cur = conn.execute(
            """
            INSERT OR IGNORE INTO comments
            (id, post_id, parent_id, body, author_hash, created_utc,
             score, depth, is_submitter, permalink, fetched_at, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                comment.id,
                comment.post_id,
                comment.parent_id,
                comment.body,
                comment.author_hash,
                comment.created_utc,
                comment.score,
                comment.depth,
                int(comment.is_submitter),
                comment.permalink,
                comment.fetched_at,
                comment.source.value,
            ),
        )
        inserted = cur.rowcount > 0

        self._upsert_author(
            comment.author_hash,
            comment.created_utc,
            comment_count_delta=1,
            conn=conn,
        )
        return inserted

    def save_comments(self, comments: list[RedditComment]) -> int:
        """Batch-save comments. Returns number of new rows."""
        count = 0
        with self._conn() as conn:
            for c in comments:
                if self.save_comment(c, conn=conn):
                    count += 1
        return count

    def iter_comments(
        self,
        subreddit: Optional[str] = None,
        post_id: Optional[str] = None,
        since: Optional[int] = None,
        until: Optional[int] = None,
        unanalysed_only: bool = False,
        min_length: int = 10,
        limit: Optional[int] = None,
    ) -> Iterator[dict]:
        """
        Iterate over stored comments with optional filters.

        Args:
            subreddit:      Join posts table and filter by subreddit.
            post_id:        Filter to a specific post.
            since:          Minimum created_utc.
            until:          Maximum created_utc.
            unanalysed_only: Skip comments already in analysis_cache.
            min_length:     Minimum body character length.
            limit:          Row cap.

        Yields:
            Dict rows from the comments table.
        """
        clauses = [f"length(c.body) >= {int(min_length)}"]
        params: list = []

        if subreddit:
            clauses.append("LOWER(p.subreddit) = LOWER(?)")
            params.append(subreddit)
        if post_id:
            clauses.append("c.post_id = ?")
            params.append(post_id)
        if since is not None:
            clauses.append("c.created_utc >= ?")
            params.append(since)
        if until is not None:
            clauses.append("c.created_utc <= ?")
            params.append(until)
        if unanalysed_only:
            clauses.append("ac.comment_id IS NULL")

        where = "WHERE " + " AND ".join(clauses)
        lim = f"LIMIT {int(limit)}" if limit else ""

        join = (
            "LEFT JOIN posts p ON c.post_id = p.id"
            if subreddit
            else "LEFT JOIN posts p ON c.post_id = p.id"
        )
        unanalysed_join = (
            "LEFT JOIN analysis_cache ac ON c.id = ac.comment_id"
            if unanalysed_only
            else ""
        )

        sql = f"""
            SELECT c.*, p.subreddit
            FROM comments c
            {join}
            {unanalysed_join}
            {where}
            ORDER BY c.created_utc ASC
            {lim}
        """

        with self._conn() as conn:
            for row in conn.execute(sql, params):
                yield dict(row)

    def count_comments(self, subreddit: Optional[str] = None) -> int:
        """Return total stored comment count, optionally filtered by subreddit."""
        if subreddit:
            sql = """
                SELECT COUNT(*) FROM comments c
                JOIN posts p ON c.post_id = p.id
                WHERE LOWER(p.subreddit) = LOWER(?)
            """
            params: tuple = (subreddit,)
        else:
            sql = "SELECT COUNT(*) FROM comments"
            params = ()

        with self._conn() as conn:
            return conn.execute(sql, params).fetchone()[0]

    def get_comments_for_post(self, post_id: str) -> list[dict]:
        """Return all stored comments for a post."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM comments WHERE post_id = ? ORDER BY created_utc ASC",
                (post_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Analysis cache
    # ------------------------------------------------------------------

    def save_analysis(
        self, result: HateAnalysisResult, sentiment: SentimentResult
    ) -> None:
        """Persist LLM analysis results for a comment."""
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analysis_cache
                (comment_id, hate_score, category, sentiment, sentiment_score,
                 entities, analyzed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.comment_id,
                    result.hate_score,
                    result.category.value,
                    sentiment.label.value,
                    sentiment.score,
                    json.dumps(result.entities_mentioned, ensure_ascii=False),
                    result.analyzed_at,
                ),
            )

    def get_analysis(self, comment_id: str) -> Optional[dict]:
        """Return cached analysis for a comment or None."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_cache WHERE comment_id = ?",
                (comment_id,),
            ).fetchone()
        if row:
            d = dict(row)
            d["entities"] = json.loads(d["entities"])
            return d
        return None

    def iter_analysis(
        self,
        min_hate_score: float = 0.0,
        subreddit: Optional[str] = None,
    ) -> Iterator[dict]:
        """Iterate over analysis cache rows."""
        clauses = ["ac.hate_score >= ?"]
        params: list = [min_hate_score]

        if subreddit:
            clauses.append("LOWER(p.subreddit) = LOWER(?)")
            params.append(subreddit)

        where = "WHERE " + " AND ".join(clauses)
        join = "LEFT JOIN comments c ON ac.comment_id = c.id LEFT JOIN posts p ON c.post_id = p.id"

        sql = f"SELECT ac.*, p.subreddit FROM analysis_cache ac {join} {where} ORDER BY ac.hate_score DESC"

        with self._conn() as conn:
            for row in conn.execute(sql, params):
                d = dict(row)
                d["entities"] = json.loads(d.get("entities", "[]"))
                yield d

    # ------------------------------------------------------------------
    # Topic scores
    # ------------------------------------------------------------------

    def save_topic_score(
        self, score: TopicScore, subreddit: Optional[str] = None
    ) -> None:
        """Persist a computed topic risk score."""
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO topic_scores
                (keyword, subreddit, risk_score, toxicity_rate, engagement_vel,
                 echo_chamber, target_intensity, post_count, comment_count,
                 top_categories, top_entities, computed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score.keyword,
                    subreddit,
                    score.risk_score,
                    score.toxicity_rate,
                    score.engagement_velocity,
                    score.echo_chamber_score,
                    score.target_intensity,
                    score.post_count,
                    score.comment_count,
                    json.dumps(score.top_categories, ensure_ascii=False),
                    json.dumps(score.top_entities, ensure_ascii=False),
                    score.computed_at,
                ),
            )

    def get_latest_topic_scores(self, keyword: str) -> list[dict]:
        """Return the most recent topic score entries for a keyword."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM topic_scores
                WHERE keyword = ?
                ORDER BY computed_at DESC LIMIT 10
                """,
                (keyword,),
            ).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["top_categories"] = json.loads(d.get("top_categories", "{}"))
            d["top_entities"] = json.loads(d.get("top_entities", "[]"))
            results.append(d)
        return results

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def save_checkpoint(self, cp: ScraperCheckpoint) -> None:
        """Upsert a scraper checkpoint."""
        now = int(datetime.now(tz=timezone.utc).timestamp())
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints
                (subreddit, last_after, last_timestamp, posts_collected,
                 comments_collected, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(subreddit) DO UPDATE SET
                    last_after          = excluded.last_after,
                    last_timestamp      = excluded.last_timestamp,
                    posts_collected     = excluded.posts_collected,
                    comments_collected  = excluded.comments_collected,
                    updated_at          = excluded.updated_at
                """,
                (
                    cp.subreddit,
                    cp.last_after_token,
                    cp.last_timestamp,
                    cp.posts_collected,
                    cp.comments_collected,
                    cp.created_at,
                    now,
                ),
            )

    def load_checkpoint(self, subreddit: str) -> Optional[ScraperCheckpoint]:
        """Load a previously saved checkpoint for a subreddit."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE subreddit = ?", (subreddit,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        return ScraperCheckpoint(
            subreddit=d["subreddit"],
            last_after_token=d["last_after"],
            last_timestamp=d["last_timestamp"] or 0,
            posts_collected=d["posts_collected"],
            comments_collected=d["comments_collected"],
            created_at=d["created_at"],
            updated_at=d["updated_at"],
        )

    # ------------------------------------------------------------------
    # Statistics & housekeeping
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """Return database statistics."""
        with self._conn() as conn:
            post_count = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            comment_count = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
            analysed_count = conn.execute(
                "SELECT COUNT(*) FROM analysis_cache"
            ).fetchone()[0]
            hateful_count = conn.execute(
                "SELECT COUNT(*) FROM analysis_cache WHERE hate_score >= 0.6"
            ).fetchone()[0]
            subreddits = conn.execute("SELECT DISTINCT subreddit FROM posts").fetchall()

        return {
            "posts": post_count,
            "comments": comment_count,
            "analysed": analysed_count,
            "hateful": hateful_count,
            "hateful_pct": round(hateful_count / max(analysed_count, 1) * 100, 2),
            "subreddits": [r[0] for r in subreddits],
        }

    def purge_old_data(self, retention_days: int = 730) -> int:
        """
        Delete posts and comments older than retention_days (GDPR compliance).

        Returns:
            Total rows deleted.
        """
        cutoff = int(datetime.now(tz=timezone.utc).timestamp()) - retention_days * 86400
        with self._conn() as conn:
            deleted_comments = conn.execute(
                "DELETE FROM comments WHERE created_utc < ?", (cutoff,)
            ).rowcount
            deleted_posts = conn.execute(
                "DELETE FROM posts WHERE created_utc < ?", (cutoff,)
            ).rowcount

        total = deleted_posts + deleted_comments
        if total:
            logger.info(
                "GDPR purge: deleted %d posts + %d comments older than %d days.",
                deleted_posts,
                deleted_comments,
                retention_days,
            )
        return total

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _upsert_author(
        self,
        author_hash: str,
        first_seen: int,
        post_count_delta: int = 0,
        comment_count_delta: int = 0,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        """Upsert author stats atomically."""
        if author_hash == "ANONYMOUS":
            return

        if conn is None:
            with self._conn() as new_conn:
                self._upsert_author(
                    author_hash,
                    first_seen,
                    post_count_delta,
                    comment_count_delta,
                    conn=new_conn,
                )
            return

        conn.execute(
            """
            INSERT INTO authors (author_hash, first_seen, comment_count, post_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(author_hash) DO UPDATE SET
                comment_count = comment_count + ?,
                post_count    = post_count + ?
            """,
            (
                author_hash,
                first_seen,
                comment_count_delta,
                post_count_delta,
                comment_count_delta,
                post_count_delta,
            ),
        )
