"""
Utility functions for EGU journal scraping.

Provides rate-limited HTTP sessions, HTML caching, URL construction,
and progress logging helpers.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from loguru import logger

import config


# ---------------------------------------------------------------------------
# Rate-limited HTTP session
# ---------------------------------------------------------------------------

class RateLimitedSession:
    """requests.Session wrapper with per-host rate limiting and retries."""

    def __init__(
        self,
        delay: float = config.CRAWL_DELAY_SECONDS,
        max_retries: int = config.MAX_RETRIES,
        user_agent: str = config.USER_AGENT,
    ):
        self.delay = delay
        self._last_request_time: float = 0.0

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _wait(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)

    def get(self, url: str, **kwargs) -> requests.Response:
        """GET with rate limiting. Raises on HTTP errors after retries."""
        self._wait()
        logger.debug("GET {}", url)
        resp = self.session.get(url, timeout=30, **kwargs)
        self._last_request_time = time.time()
        resp.raise_for_status()
        return resp


# ---------------------------------------------------------------------------
# HTML caching
# ---------------------------------------------------------------------------

def _cache_key(url: str) -> str:
    """Deterministic filename for a URL."""
    return hashlib.sha256(url.encode()).hexdigest()


def cache_path_for(url: str, cache_dir: Optional[Path] = None) -> Path:
    """Return the local cache file path for a URL."""
    d = cache_dir or config.RAW_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_cache_key(url)}.html"


def load_cached_html(url: str, cache_dir: Optional[Path] = None) -> Optional[str]:
    """Return cached HTML string or None."""
    p = cache_path_for(url, cache_dir)
    if p.exists():
        logger.debug("Cache hit: {}", url)
        return p.read_text(encoding="utf-8")
    return None


def save_html_cache(url: str, html: str, cache_dir: Optional[Path] = None) -> Path:
    """Write HTML to the cache and return the file path."""
    p = cache_path_for(url, cache_dir)
    p.write_text(html, encoding="utf-8")
    logger.debug("Cached {} -> {}", url, p.name)
    return p


def fetch_html(
    session: RateLimitedSession,
    url: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> str:
    """Fetch HTML for *url*, using the on-disk cache when possible."""
    if use_cache:
        cached = load_cached_html(url, cache_dir)
        if cached is not None:
            return cached

    resp = session.get(url)
    html = resp.text
    save_html_cache(url, html, cache_dir)
    return html


# ---------------------------------------------------------------------------
# URL construction helpers
# ---------------------------------------------------------------------------

def volumes_url(journal_key: str) -> str:
    """URL for the volumes listing page of a journal."""
    base = config.JOURNALS[journal_key]["base_url"]
    return f"{base}/articles/volumes.html"


def issue_url(journal_key: str, volume: int, issue: int) -> str:
    base = config.JOURNALS[journal_key]["base_url"]
    return f"{base}/articles/{volume}/issue{issue}.html"


def article_url(journal_key: str, volume: int, first_page: int, year: int) -> str:
    base = config.JOURNALS[journal_key]["base_url"]
    return f"{base}/articles/{volume}/{first_page}/{year}/"


def discussion_url(journal_key: str, volume: int, first_page: int, year: int, paper_id: str) -> str:
    """Construct the Copernicus discussion page URL."""
    base = config.JOURNALS[journal_key]["base_url"]
    return f"{base}/articles/{volume}/{first_page}/{year}/{paper_id}-discussion.html"


def egusphere_preprint_url(year: int, egusphere_id: str) -> str:
    """Construct the EGUsphere preprint discussion URL."""
    return f"https://egusphere.copernicus.org/preprints/{year}/{egusphere_id}/"


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def log_progress(current: int, total: int, label: str = ""):
    """Emit a loguru info line with progress percentage."""
    pct = (current / total * 100) if total else 0
    logger.info("[{:.0f}%] {}: {}/{}", pct, label, current, total)
