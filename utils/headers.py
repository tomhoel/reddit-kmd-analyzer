"""
User-Agent rotation and HTTP header management.

Reddit actively blocks bots with missing or suspicious headers.
This module provides realistic browser-like headers that cycle
deterministically or randomly to avoid fingerprinting.
"""

from __future__ import annotations

import random
import time
from typing import Optional


# ---------------------------------------------------------------------------
# Default User-Agent pool
# ---------------------------------------------------------------------------

_DEFAULT_USER_AGENTS: list[str] = [
    # Chrome / Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 11.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Chrome / macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
    # Safari / macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    # Firefox / Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:119.0) Gecko/20100101 Firefox/119.0",
    # Firefox / Linux
    "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:119.0) Gecko/20100101 Firefox/119.0",
    # Edge / Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0",
    # Mobile Chrome (Android)
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.6099.43 Mobile Safari/537.36",
    "Mozilla/5.0 (Linux; Android 13; SM-S918B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Mobile Safari/537.36",
    # Mobile Safari (iOS)
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Mobile/15E148 Safari/604.1",
]

# Realistic Accept-Language values – weighted toward Norwegian/Nordic
_ACCEPT_LANGUAGES: list[str] = [
    "nb-NO,nb;q=0.9,no;q=0.8,nn;q=0.7,en-US;q=0.6,en;q=0.5",
    "nn-NO,nn;q=0.9,nb;q=0.8,no;q=0.7,en;q=0.5",
    "no,nb;q=0.9,nn;q=0.8,en-US;q=0.5,en;q=0.3",
    "en-US,en;q=0.9,nb;q=0.7",
    "nb-NO,nb;q=0.9,en;q=0.5",
]


class HeaderRotator:
    """
    Cycles through a pool of realistic browser User-Agents and
    assembles a full set of HTTP headers per request.

    Usage::

        rotator = HeaderRotator(user_agents=my_list)
        headers = rotator.next()   # call before each request
    """

    def __init__(
        self,
        user_agents: Optional[list[str]] = None,
        randomise: bool = True,
    ) -> None:
        """
        Args:
            user_agents: Override the built-in UA list.
            randomise:   If True, pick UAs at random; otherwise rotate
                         round-robin (more predictable for testing).
        """
        self._agents: list[str] = user_agents or _DEFAULT_USER_AGENTS
        self._randomise = randomise
        self._index: int = 0
        self._call_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next(self) -> dict[str, str]:
        """
        Return a complete set of HTTP headers for the next request.

        Returns:
            Dict of header name → value suitable for requests.Session.
        """
        ua = self._pick_ua()
        lang = random.choice(_ACCEPT_LANGUAGES)
        self._call_count += 1

        headers = {
            "User-Agent": ua,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": lang,
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Cache-Control": "max-age=0",
        }

        # Add realistic Sec-Ch-Ua only for Chrome/Edge user agents
        if "Chrome" in ua and "Safari" in ua and "AppleWebKit" in ua:
            headers.update(self._chrome_headers(ua))

        return headers

    def json_headers(self) -> dict[str, str]:
        """
        Return headers appropriate for fetching a .json endpoint
        (slightly different Accept header).
        """
        base = self.next()
        base["Accept"] = "application/json, text/javascript, */*; q=0.01"
        base["X-Requested-With"] = "XMLHttpRequest"
        # Remove navigation-specific hints for API-like requests
        base.pop("Sec-Fetch-Dest", None)
        base.pop("Sec-Fetch-Mode", None)
        base.pop("Sec-Fetch-Site", None)
        base.pop("Upgrade-Insecure-Requests", None)
        return base

    @property
    def current_ua(self) -> str:
        """Return the currently selected User-Agent string."""
        return self._agents[self._index % len(self._agents)]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _pick_ua(self) -> str:
        if self._randomise:
            return random.choice(self._agents)
        ua = self._agents[self._index % len(self._agents)]
        self._index += 1
        return ua

    @staticmethod
    def _chrome_headers(ua: str) -> dict[str, str]:
        """Generate realistic Sec-Ch-Ua headers for Chromium-based browsers."""
        # Attempt to extract the major Chrome version from the UA string
        version = "120"
        for part in ua.split():
            if part.startswith("Chrome/"):
                version = part.split("/")[1].split(".")[0]
                break

        brand_version = f'"{version}"'

        if "Edg/" in ua:
            sec_ch_ua = f'"Microsoft Edge";v={brand_version}, "Chromium";v={brand_version}, "Not_A Brand";v="24"'
            sec_ch_ua_platform = '"Windows"'
        elif "Android" in ua or "Linux; Android" in ua:
            sec_ch_ua = f'"Google Chrome";v={brand_version}, "Chromium";v={brand_version}, "Not_A Brand";v="24"'
            sec_ch_ua_platform = '"Android"'
        elif "Macintosh" in ua or "Mac OS" in ua:
            sec_ch_ua = f'"Google Chrome";v={brand_version}, "Chromium";v={brand_version}, "Not_A Brand";v="24"'
            sec_ch_ua_platform = '"macOS"'
        else:
            sec_ch_ua = f'"Google Chrome";v={brand_version}, "Chromium";v={brand_version}, "Not_A Brand";v="24"'
            sec_ch_ua_platform = '"Windows"'

        mobile = "?1" if ("Mobile" in ua or "Android" in ua) else "?0"

        return {
            "Sec-Ch-Ua": sec_ch_ua,
            "Sec-Ch-Ua-Mobile": mobile,
            "Sec-Ch-Ua-Platform": sec_ch_ua_platform,
        }


# ---------------------------------------------------------------------------
# Module-level singleton for convenience
# ---------------------------------------------------------------------------

_default_rotator = HeaderRotator()


def get_headers() -> dict[str, str]:
    """Convenience wrapper: return headers from the module-level rotator."""
    return _default_rotator.next()


def get_json_headers() -> dict[str, str]:
    """Convenience wrapper: return JSON-optimised headers."""
    return _default_rotator.json_headers()
