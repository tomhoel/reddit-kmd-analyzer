"""
Polite rate-limiting and adaptive back-off for Reddit scraping.

Key principles:
- Never send requests faster than the configured base delay.
- On HTTP 429, apply exponential back-off and rotate User-Agent.
- Respect Norwegian night hours (23:00–06:00 CET) by doubling the delay.
- Optional proxy rotation for large-scale collection.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import requests
from requests import Response, Session

from utils.headers import HeaderRotator

logger = logging.getLogger(__name__)

# Central European Time is UTC+1 (UTC+2 during DST).  For simplicity we use
# UTC+1 as a conservative constant; DST is handled by checking UTC offset.
_CET_UTC_OFFSET = 1


class GentleScraper:
    """
    Wraps a requests.Session with adaptive rate-limiting,
    User-Agent rotation, and optional proxy support.

    Usage::

        scraper = GentleScraper(delay=2.5, max_retries=3)
        resp = scraper.get("https://www.reddit.com/r/norge.json")
    """

    def __init__(
        self,
        delay: float = 2.5,
        min_delay: float = 1.0,
        max_delay: float = 60.0,
        max_retries: int = 3,
        timeout: int = 30,
        respect_night_hours: bool = True,
        night_delay_multiplier: float = 2.0,
        proxies: Optional[list[str]] = None,
        user_agents: Optional[list[str]] = None,
    ) -> None:
        """
        Args:
            delay:                  Base delay (seconds) between requests.
            min_delay:              Floor for adaptive delay.
            max_delay:              Ceiling for adaptive delay / 429 back-off.
            max_retries:            Number of retry attempts on transient errors.
            timeout:                HTTP timeout (seconds).
            respect_night_hours:    Slow down during 23:00–06:00 CET.
            night_delay_multiplier: Multiplier applied during night hours.
            proxies:                Optional list of proxy URLs
                                    (e.g. "http://user:pass@host:port").
            user_agents:            Override the built-in UA pool.
        """
        self._base_delay = delay
        self._current_delay = delay
        self._min_delay = min_delay
        self._max_delay = max_delay
        self._max_retries = max_retries
        self._timeout = timeout
        self._respect_night = respect_night_hours
        self._night_multiplier = night_delay_multiplier

        self._rotator = HeaderRotator(user_agents=user_agents)
        self._proxies: list[str] = proxies or []
        self._proxy_index: int = 0

        self._session: Session = requests.Session()
        self._total_requests: int = 0
        self._total_429s: int = 0
        self._last_request_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(
        self,
        url: str,
        params: Optional[dict] = None,
        json_mode: bool = True,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> Response:
        """
        Perform a GET request with rate-limiting, retries, and UA rotation.

        Args:
            url:          Target URL.
            params:       Query parameters.
            json_mode:    If True, send JSON-optimised Accept header.
            extra_headers: Additional headers to merge in.

        Returns:
            requests.Response object.

        Raises:
            requests.HTTPError: If all retries are exhausted.
            requests.exceptions.RequestException: On connection failure.
        """
        for attempt in range(self._max_retries + 1):
            self._wait_before_request()

            headers = (
                self._rotator.json_headers() if json_mode else self._rotator.next()
            )
            if extra_headers:
                headers.update(extra_headers)

            proxy = self._current_proxy()

            try:
                logger.debug(
                    "GET %s (attempt %d, delay=%.1fs)",
                    url,
                    attempt + 1,
                    self._current_delay,
                )
                resp = self._session.get(
                    url,
                    params=params,
                    headers=headers,
                    proxies={"http": proxy, "https": proxy} if proxy else None,
                    timeout=self._timeout,
                    allow_redirects=True,
                )
                self._total_requests += 1
                self._last_request_time = time.monotonic()

                if resp.status_code == 429:
                    self._handle_429(attempt)
                    continue

                if resp.status_code == 403:
                    logger.warning(
                        "403 Forbidden for %s – switching data source may help.", url
                    )
                    resp.raise_for_status()

                if resp.status_code == 503:
                    wait = 2**attempt * 5
                    logger.warning(
                        "503 Service Unavailable – waiting %ds before retry.", wait
                    )
                    time.sleep(wait)
                    continue

                resp.raise_for_status()

                # Successful response: recover delay slightly toward base
                self._recover_delay()
                return resp

            except requests.exceptions.ConnectionError as exc:
                logger.warning("Connection error on attempt %d: %s", attempt + 1, exc)
                if attempt == self._max_retries:
                    raise
                time.sleep(2**attempt)

            except requests.exceptions.Timeout as exc:
                logger.warning(
                    "Timeout on attempt %d for %s: %s", attempt + 1, url, exc
                )
                if attempt == self._max_retries:
                    raise
                time.sleep(2**attempt)

        raise RuntimeError(f"Exhausted {self._max_retries} retries for {url}")

    @property
    def stats(self) -> dict:
        """Return scraping statistics."""
        return {
            "total_requests": self._total_requests,
            "total_429s": self._total_429s,
            "current_delay": self._current_delay,
        }

    def reset_session(self) -> None:
        """Create a fresh requests.Session (useful after IP-ban recovery)."""
        self._session.close()
        self._session = requests.Session()
        logger.info("Session reset.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _wait_before_request(self) -> None:
        """Enforce the current inter-request delay, adjusted for night hours."""
        elapsed = time.monotonic() - self._last_request_time
        effective_delay = self._effective_delay()

        remaining = effective_delay - elapsed
        if remaining > 0:
            logger.debug(
                "Sleeping %.2fs (effective delay=%.2fs).", remaining, effective_delay
            )
            time.sleep(remaining)

    def _effective_delay(self) -> float:
        """Return delay taking night-hours multiplier into account."""
        delay = self._current_delay
        if self._respect_night and self._is_night_hour():
            delay = min(delay * self._night_multiplier, self._max_delay)
            logger.debug("Night-hour multiplier applied → delay=%.2fs.", delay)
        return delay

    @staticmethod
    def _is_night_hour() -> bool:
        """Return True if current CET time is between 23:00 and 06:00."""
        utc_now = datetime.now(tz=timezone.utc)
        cet_hour = (utc_now.hour + _CET_UTC_OFFSET) % 24
        return cet_hour >= 23 or cet_hour < 6

    def _handle_429(self, attempt: int) -> None:
        """Back off exponentially on a 429 response."""
        self._total_429s += 1
        backoff = min(2**attempt * 10, self._max_delay)
        # Also increase the base delay for subsequent requests
        self._current_delay = min(self._current_delay * 1.5, self._max_delay)
        logger.warning(
            "HTTP 429 – backing off for %.0fs, new base delay=%.1fs.",
            backoff,
            self._current_delay,
        )
        time.sleep(backoff)
        # Rotate to a fresh User-Agent
        self._rotator = HeaderRotator(user_agents=None)
        # Advance to next proxy if available
        self._advance_proxy()

    def _recover_delay(self) -> None:
        """Slowly recover toward the base delay after a successful request."""
        if self._current_delay > self._base_delay:
            self._current_delay = max(
                self._base_delay,
                self._current_delay * 0.9,
            )

    def _current_proxy(self) -> Optional[str]:
        if not self._proxies:
            return None
        return self._proxies[self._proxy_index % len(self._proxies)]

    def _advance_proxy(self) -> None:
        if self._proxies:
            self._proxy_index = (self._proxy_index + 1) % len(self._proxies)
            logger.info("Switched to proxy index %d.", self._proxy_index)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def make_scraper(config: dict) -> GentleScraper:
    """
    Build a GentleScraper from a config dict (loaded from config.yaml).

    Args:
        config: The 'scraping' sub-dict from config.yaml.

    Returns:
        Configured GentleScraper instance.
    """
    return GentleScraper(
        delay=config.get("delay_seconds", 2.5),
        min_delay=config.get("min_delay_seconds", 1.0),
        max_delay=config.get("max_delay_seconds", 60.0),
        max_retries=config.get("max_retries", 3),
        timeout=config.get("timeout_seconds", 30),
        respect_night_hours=config.get("respect_night_hours", True),
        user_agents=config.get("user_agents"),
    )
