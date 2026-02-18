#!/usr/bin/env python3
"""
Reddit KMD Analyzer — CLI entry point.

Monitors hate speech in Norwegian Reddit discussions about municipal elections
(kommunevalg) without requiring Reddit API credentials.

Commands:
  harvest   – Fetch recent posts/comments via .json endpoints
  backfill  – Fetch historical data via Pushshift
  search    – Analyse existing data for a specific keyword
  monitor   – Continuous monitoring loop (runs harvest + search periodically)
  stats     – Show database statistics

Usage examples:
  python main.py harvest --subreddits norge,norway --days 7
  python main.py backfill --subreddits norge --years 2
  python main.py search "Erna Solberg" --output erna_analysis.json
  python main.py monitor --topic kommunevalg --interval 3600
  python main.py stats
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

# ---------------------------------------------------------------------------
# Bootstrap: make sure the project root is on sys.path
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Internal imports (after path setup)
# ---------------------------------------------------------------------------

from analyzer.hate_detector import HateDetector
from analyzer.llm_client import make_llm_client
from analyzer.scorer import TopicAnalyzer
from analyzer.sentiment import SentimentAnalyser
from models.schemas import ScraperCheckpoint
from scraper.comment_fetcher import CommentFetcher
from scraper.json_scraper import RedditJsonScraper
from scraper.pushshift_client import PushshiftClient
from scraper.storage import Storage
from search.topic_search import TopicSearch
from utils.rate_limiter import make_scraper


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def _setup_logging(level: str, log_file: Optional[str] = None) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
    )


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _load_config(path: str = "config.yaml") -> dict:
    config_path = _PROJECT_ROOT / path
    if not config_path.exists():
        # Fall back to a sensible set of defaults
        return {
            "scraping": {"delay_seconds": 2.5, "max_retries": 3, "timeout_seconds": 30},
            "ollama": {"model": "llama3", "timeout": 60, "batch_size": 5},
            "gdpr": {"hash_salt": "CHANGE_THIS", "retention_days": 730},
            "storage": {"db_path": "data/reddit_kmd.db"},
            "logging": {"level": "INFO"},
        }
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Dependency factory
# ---------------------------------------------------------------------------


def _build_components(cfg: dict, openai_api_key: Optional[str] = None) -> dict:
    """Instantiate all major components from configuration."""
    scraping_cfg = cfg.get("scraping", {})
    gdpr_cfg = cfg.get("gdpr", {})
    storage_cfg = cfg.get("storage", {})
    analysis_cfg = cfg.get("analysis", {})

    # Determine active LLM provider and its batch size
    provider = cfg.get("llm", {}).get("provider", "ollama").lower()
    if provider == "gemini":
        llm_batch_size = cfg.get("gemini", {}).get("batch_size", 20)
    elif provider == "openai":
        llm_batch_size = cfg.get("openai", {}).get("batch_size", 20)
    else:
        llm_batch_size = cfg.get("ollama", {}).get("batch_size", 5)

    salt = gdpr_cfg.get("hash_salt", "CHANGE_THIS")
    db_path = storage_cfg.get("db_path", "data/reddit_kmd.db")

    gentle_scraper = make_scraper(scraping_cfg)
    storage = Storage(db_path)
    json_scraper = RedditJsonScraper(gentle_scraper, salt=salt)
    comment_fetcher = CommentFetcher(gentle_scraper, salt=salt)
    pushshift = PushshiftClient(gentle_scraper, salt=salt)
    # Inject API key before building the LLM client so it's available in env
    if openai_api_key:
        os.environ["OPENAI_API_KEY"] = openai_api_key
    # Pass the full config so make_llm_client can read provider + openai/ollama sections
    llm = make_llm_client(cfg)
    hate_detector = HateDetector(
        llm,
        hate_threshold=analysis_cfg.get("hate_threshold", 0.6),
        min_comment_length=analysis_cfg.get("min_comment_length", 10),
    )
    sentiment_analyser = SentimentAnalyser(llm)
    scorer = TopicAnalyzer()
    topic_search = TopicSearch(
        storage,
        hate_detector,
        sentiment_analyser,
        scorer,
        batch_size=llm_batch_size,
    )

    return {
        "gentle_scraper": gentle_scraper,
        "storage": storage,
        "json_scraper": json_scraper,
        "comment_fetcher": comment_fetcher,
        "pushshift": pushshift,
        "llm": llm,
        "hate_detector": hate_detector,
        "sentiment_analyser": sentiment_analyser,
        "scorer": scorer,
        "topic_search": topic_search,
        "salt": salt,
        "cfg": cfg,
    }


# ---------------------------------------------------------------------------
# Command: harvest
# ---------------------------------------------------------------------------


def cmd_harvest(args: argparse.Namespace, components: dict) -> None:
    """
    Fetch recent posts and comments from subreddit .json endpoints.
    """
    storage: Storage = components["storage"]
    json_scraper: RedditJsonScraper = components["json_scraper"]
    comment_fetcher: CommentFetcher = components["comment_fetcher"]
    cfg = components["cfg"]

    subreddits = [s.strip() for s in args.subreddits.split(",")]
    days = int(args.days)
    cutoff_ts = int((datetime.now(tz=timezone.utc).timestamp()) - days * 86400)
    expand_comments = not args.no_expand

    logging.info(
        "HARVEST: subreddits=%s days=%d expand_comments=%s",
        subreddits,
        days,
        expand_comments,
    )

    total_posts = 0
    total_comments = 0

    for subreddit in subreddits:
        logging.info("--- Harvesting /r/%s ---", subreddit)

        # Load or create checkpoint
        cp = storage.load_checkpoint(subreddit) or ScraperCheckpoint(
            subreddit=subreddit,
            last_after_token=None,
            last_timestamp=cutoff_ts,
            posts_collected=0,
            comments_collected=0,
        )

        after_token = cp.last_after_token if not args.fresh else None
        post_count = 0
        comment_count = 0

        for post in json_scraper.iter_subreddit_posts(
            subreddit,
            max_posts=cfg.get("scraping", {}).get("max_posts_per_batch", 500),
            sort="new",
            until_timestamp=cutoff_ts,
        ):
            new_post = storage.save_post(post)
            if new_post:
                post_count += 1

            # Fetch comments for this post
            try:
                _, comments, more_stubs = json_scraper.fetch_post_comments(
                    post.id, subreddit
                )
            except Exception as exc:
                logging.warning(
                    "Failed to fetch comments for post %s: %s", post.id, exc
                )
                comments, more_stubs = [], []

            new_comment_count = storage.save_comments(comments)
            comment_count += new_comment_count

            # Expand "more" stubs if requested
            if expand_comments and more_stubs:
                extra = comment_fetcher.expand_more_stubs(
                    post.id, more_stubs, max_expansion=100
                )
                comment_count += storage.save_comments(extra)

            logging.info(
                "/r/%s post %s: +%d comments (+%d from more)",
                subreddit,
                post.id,
                len(comments),
                len(more_stubs),
            )

        # Update checkpoint
        cp.posts_collected += post_count
        cp.comments_collected += comment_count
        cp.last_timestamp = int(datetime.now(tz=timezone.utc).timestamp())
        storage.save_checkpoint(cp)

        total_posts += post_count
        total_comments += comment_count
        logging.info(
            "/r/%s harvest complete: %d new posts, %d new comments.",
            subreddit,
            post_count,
            comment_count,
        )

    print(
        f"\nHarvest complete: {total_posts} new posts, {total_comments} new comments."
    )
    print(
        f"Database: {components['cfg'].get('storage', {}).get('db_path', 'data/reddit_kmd.db')}"
    )


# ---------------------------------------------------------------------------
# Command: backfill
# ---------------------------------------------------------------------------


def cmd_backfill(args: argparse.Namespace, components: dict) -> None:
    """
    Fetch bulk historical data from Pushshift (2+ year range).
    """
    storage: Storage = components["storage"]
    pushshift: PushshiftClient = components["pushshift"]

    subreddits = [s.strip() for s in args.subreddits.split(",")]
    years = float(args.years)
    keyword = getattr(args, "keyword", None)

    now_ts = int(datetime.now(tz=timezone.utc).timestamp())
    since_ts = int(now_ts - years * 365 * 86400)

    logging.info(
        "BACKFILL: subreddits=%s years=%.1f since=%s keyword=%s",
        subreddits,
        years,
        datetime.utcfromtimestamp(since_ts).isoformat(),
        keyword,
    )

    for subreddit in subreddits:
        logging.info("--- Backfilling /r/%s via Pushshift ---", subreddit)
        post_count = 0
        comment_count = 0

        # Step 1: fetch all matching posts
        saved_posts = []
        for post in pushshift.iter_posts(subreddit, since_ts, now_ts, keyword=keyword):
            if storage.save_post(post):
                post_count += 1
            saved_posts.append(post)

        # Step 2: fetch ALL comments from those posts (not just keyword-matching ones)
        # This captures the full discussion thread, not just comments that repeat the name
        if saved_posts:
            logging.info(
                "Fetching all comments from %d matching posts in /r/%s ...",
                len(saved_posts),
                subreddit,
            )
            for post in saved_posts:
                for comment in pushshift.iter_comments(
                    subreddit=subreddit,
                    since=since_ts,
                    until=now_ts,
                    keyword=None,  # no keyword filter — get all comments in the thread
                    post_id=post.id,
                ):
                    if storage.save_comment(comment):
                        comment_count += 1

        # Step 3: also fetch any comments from other posts that mention the keyword
        for comment in pushshift.iter_comments(
            subreddit, since_ts, now_ts, keyword=keyword
        ):
            if storage.save_comment(comment):
                comment_count += 1

        logging.info(
            "/r/%s backfill: %d new posts, %d new comments.",
            subreddit,
            post_count,
            comment_count,
        )
        print(f"/r/{subreddit}: {post_count} posts, {comment_count} comments added.")

    print("Backfill complete.")


# ---------------------------------------------------------------------------
# Command: search
# ---------------------------------------------------------------------------


def cmd_search(args: argparse.Namespace, components: dict) -> None:
    """
    Filter existing data for a keyword and run LLM analysis.
    """
    topic_search: TopicSearch = components["topic_search"]
    llm = components["llm"]

    keyword = args.keyword
    subreddit = getattr(args, "subreddit", None)
    output = getattr(args, "output", None)
    days = getattr(args, "days", None)

    since_ts = None
    if days:
        since_ts = int(datetime.now(tz=timezone.utc).timestamp() - int(days) * 86400)

    # Check LLM availability
    if not llm.is_available():
        print("WARNING: LLM is not available. Check your API key and network connection.")
        sys.exit(1)

    print(f"Searching for: '{keyword}'")
    if subreddit:
        print(f"Subreddit filter: {subreddit}")

    score = topic_search.run(
        keyword=keyword,
        subreddit=subreddit,
        since=since_ts,
        max_comments=getattr(args, "max_comments", 1000),
        export_path=output,
    )

    # Pretty-print result
    print("\n" + "=" * 60)
    print(f"TOPIC ANALYSIS: '{keyword}'")
    print("=" * 60)
    print(f"  Risk Score:        {score.risk_score}/100  [{score.risk_level}]")
    print(f"  Posts analysed:    {score.post_count}")
    print(f"  Comments analysed: {score.comment_count}")
    print(f"  Toxicity rate:     {score.toxicity_rate * 100:.1f}%")
    print(f"  Echo chamber:      {score.echo_chamber_score:.2f} (0=diverse, 1=echo)")
    print(f"  Engagement:        {score.engagement_velocity:.1f} comments/day")
    if score.top_entities:
        print(f"  Top entities:      {', '.join(score.top_entities[:5])}")
    if score.top_categories:
        cats = ", ".join(f"{k}: {v}" for k, v in score.top_categories.items())
        print(f"  Categories:        {cats}")
    if output:
        print(f"\n  Full report saved to: {output}")
    print("=" * 60)

    # Alert if high risk
    scorer: TopicAnalyzer = components["scorer"]
    alert = scorer.generate_alert(score)
    if alert:
        alert_dir = (
            components["cfg"].get("monitoring", {}).get("alert_output", "data/alerts")
        )
        os.makedirs(alert_dir, exist_ok=True)
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        alert_path = os.path.join(alert_dir, f"alert_{ts}_{keyword[:20]}.json")
        with open(alert_path, "w", encoding="utf-8") as f:
            json.dump(alert, f, ensure_ascii=False, indent=2)
        print(f"\n!!! HIGH RISK ALERT saved to: {alert_path}")


# ---------------------------------------------------------------------------
# Command: monitor
# ---------------------------------------------------------------------------


def cmd_monitor(args: argparse.Namespace, components: dict) -> None:
    """
    Continuous monitoring loop: harvest + search every N seconds.
    """
    topic = args.topic
    interval = int(args.interval)
    subreddits_str = getattr(
        args,
        "subreddits",
        ",".join(
            components["cfg"].get("scraping", {}).get("default_subreddits", ["norge"])
        ),
    )

    logging.info(
        "MONITOR: topic='%s' interval=%ds subreddits=%s",
        topic,
        interval,
        subreddits_str,
    )
    print(f"Monitoring '{topic}' every {interval}s. Press Ctrl+C to stop.")

    iteration = 0
    while True:
        iteration += 1
        print(f"\n[{datetime.now(tz=timezone.utc).isoformat()}] Iteration {iteration}")

        # Harvest
        args.subreddits = subreddits_str
        args.days = 1
        args.no_expand = False
        args.fresh = False
        try:
            cmd_harvest(args, components)
        except Exception as exc:
            logging.error("Harvest failed: %s", exc)

        # Search + score
        args.keyword = topic
        args.subreddit = None
        args.output = None
        args.days = 1
        args.max_comments = 500
        try:
            cmd_search(args, components)
        except Exception as exc:
            logging.error("Search failed: %s", exc)

        print(f"Sleeping {interval}s until next run...")
        time.sleep(interval)


# ---------------------------------------------------------------------------
# Command: stats
# ---------------------------------------------------------------------------


def cmd_stats(args: argparse.Namespace, components: dict) -> None:
    """Show database statistics."""
    storage: Storage = components["storage"]
    stats = storage.stats()

    print("\n" + "=" * 50)
    print("DATABASE STATISTICS")
    print("=" * 50)
    print(f"  Posts:       {stats['posts']:,}")
    print(f"  Comments:    {stats['comments']:,}")
    print(f"  Analysed:    {stats['analysed']:,}")
    print(f"  Hateful:     {stats['hateful']:,} ({stats['hateful_pct']:.1f}%)")
    if stats["subreddits"]:
        print(f"  Subreddits:  {', '.join(stats['subreddits'])}")
    print("=" * 50)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reddit_kmd_analyzer",
        description="Reddit hate speech monitor for Norwegian municipal elections.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="OpenAI API key (overrides OPENAI_API_KEY env var).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override log level from config.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- harvest ---
    p_harvest = subparsers.add_parser("harvest", help="Fetch recent posts/comments.")
    p_harvest.add_argument(
        "--subreddits",
        default="norge,norway",
        help="Comma-separated subreddit list (default: norge,norway).",
    )
    p_harvest.add_argument(
        "--days", default=7, type=int, help="Days of history to fetch."
    )
    p_harvest.add_argument(
        "--no-expand",
        action="store_true",
        help="Skip 'more comments' expansion (faster but incomplete).",
    )
    p_harvest.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved checkpoint and start from scratch.",
    )

    # --- backfill ---
    p_backfill = subparsers.add_parser(
        "backfill", help="Historical bulk fetch via Pushshift."
    )
    p_backfill.add_argument(
        "--subreddits",
        default="norge",
        help="Comma-separated subreddit list.",
    )
    p_backfill.add_argument(
        "--years", default=2, type=float, help="Years of history (default: 2)."
    )
    p_backfill.add_argument(
        "--keyword", default=None, help="Optional keyword filter for Pushshift."
    )

    # --- search ---
    p_search = subparsers.add_parser("search", help="Analyse data for a keyword.")
    p_search.add_argument("keyword", help="Keyword or person name to search for.")
    p_search.add_argument(
        "--subreddit", default=None, help="Optional subreddit filter."
    )
    p_search.add_argument(
        "--days", default=None, type=int, help="Only analyse last N days."
    )
    p_search.add_argument(
        "--output", default=None, help="Write full JSON report to this file."
    )
    p_search.add_argument(
        "--max-comments",
        default=200,
        type=int,
        help="Max comments to send to LLM (default: 200).",
    )

    # --- monitor ---
    p_monitor = subparsers.add_parser("monitor", help="Continuous monitoring loop.")
    p_monitor.add_argument("--topic", required=True, help="Keyword to monitor.")
    p_monitor.add_argument(
        "--interval",
        default=3600,
        type=int,
        help="Seconds between runs (default: 3600 = 1 hour).",
    )
    p_monitor.add_argument(
        "--subreddits",
        default=None,
        help="Comma-separated subreddits (defaults to config list).",
    )

    # --- stats ---
    subparsers.add_parser("stats", help="Show database statistics.")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    cfg = _load_config(args.config)
    log_cfg = cfg.get("logging", {})
    log_level = args.log_level or log_cfg.get("level", "INFO")
    _setup_logging(log_level, log_cfg.get("log_file"))

    # Create required directories
    for d in ["data", "data/exports", "data/alerts", "data/checkpoints", "logs"]:
        os.makedirs(d, exist_ok=True)

    components = _build_components(cfg, openai_api_key=getattr(args, "api_key", None))

    command_map = {
        "harvest": cmd_harvest,
        "backfill": cmd_backfill,
        "search": cmd_search,
        "monitor": cmd_monitor,
        "stats": cmd_stats,
    }

    handler = command_map.get(args.command)
    if handler:
        try:
            handler(args, components)
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            sys.exit(0)
        except Exception as exc:
            logging.error("Command '%s' failed: %s", args.command, exc, exc_info=True)
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
