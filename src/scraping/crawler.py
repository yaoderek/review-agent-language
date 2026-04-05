"""
Crawler for EGU / Copernicus journal discussion pages.

Discovers volumes, issues, and articles for a given journal and year range,
then returns structured article metadata including discussion-page URLs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from bs4 import BeautifulSoup
from loguru import logger
from tqdm import tqdm

import config
from src.scraping.utils import (
    RateLimitedSession,
    discussion_url,
    egusphere_preprint_url,
    fetch_html,
    issue_url,
    volumes_url,
)


# ---------------------------------------------------------------------------
# Data returned by the crawler (lightweight; not yet a full Paper)
# ---------------------------------------------------------------------------

@dataclass
class ArticleMeta:
    """Metadata for a single discovered article."""
    paper_id: str              # e.g. "se-15-1-2024"
    journal: str               # journal key, e.g. "se"
    volume: int
    first_page: int
    year: int
    article_url: str
    discussion_url: str
    egusphere_url: str = ""    # preprint discussion, if applicable


# ---------------------------------------------------------------------------
# Crawler
# ---------------------------------------------------------------------------

class EGUCrawler:
    """Crawl an EGU / Copernicus journal to discover articles and discussion URLs."""

    def __init__(
        self,
        journal_key: str = "se",
        year_range: Optional[range] = None,
        max_papers: Optional[int] = None,
        use_cache: bool = True,
    ):
        if journal_key not in config.JOURNALS:
            raise ValueError(f"Unknown journal key: {journal_key!r}")

        self.journal_key = journal_key
        self.journal_cfg = config.JOURNALS[journal_key]
        self.year_range = year_range or range(
            min(config.TARGET_YEARS), max(config.TARGET_YEARS) + 1
        )
        self.max_papers = max_papers
        self.use_cache = use_cache
        self.session = RateLimitedSession()

        self._seen_ids: Set[str] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def crawl(self) -> List[ArticleMeta]:
        """Run the full crawl pipeline and return article metadata."""
        logger.info(
            "Starting crawl for {} ({}), years {}-{}",
            self.journal_cfg["name"],
            self.journal_key,
            self.year_range.start,
            self.year_range.stop - 1,
        )

        volumes = self._discover_volumes()
        logger.info("Discovered {} volumes in target year range", len(volumes))

        articles: List[ArticleMeta] = []
        for vol_num, vol_year in tqdm(volumes, desc="Volumes"):
            if self.max_papers and len(articles) >= self.max_papers:
                break
            vol_articles = self._crawl_volume(vol_num, vol_year)
            articles.extend(vol_articles)

        if self.max_papers:
            articles = articles[: self.max_papers]

        logger.info("Crawl complete: {} articles found", len(articles))
        return articles

    # ------------------------------------------------------------------
    # Volume discovery
    # ------------------------------------------------------------------

    def _discover_volumes(self) -> List[tuple]:
        """Return list of (volume_number, year) tuples within the target range.

        Parses the volumes.html page which lists volumes with their years.
        """
        url = volumes_url(self.journal_key)
        html = fetch_html(self.session, url, use_cache=self.use_cache)
        soup = BeautifulSoup(html, "html.parser")

        volumes: List[tuple] = []

        # Copernicus volumes pages list volumes as links.
        # Pattern: links containing "Volume {N}" text, with the year nearby.
        # The page typically lists volumes in a table or list.
        # We look for links to /articles/{vol}/ pages.
        for link in soup.find_all("a", href=True):
            href = link.get("href", "")
            text = link.get_text(strip=True)

            # Match links like /articles/15/ or articles/15/index.html
            m = re.search(r"/articles/(\d+)/?", href)
            if not m:
                continue

            vol_num = int(m.group(1))

            # Try to extract year from surrounding text or the link text itself
            year = self._extract_year_near(link, text)
            if year and year in self.year_range:
                if (vol_num, year) not in volumes:
                    volumes.append((vol_num, year))
            elif not year:
                # If we can't determine the year, include it and filter later
                if (vol_num, 0) not in [(v, y) for v, y in volumes]:
                    volumes.append((vol_num, 0))

        # Build a vol→year map from brute-force offsets so we can resolve
        # volumes whose year was not found on the page.
        bf = {vol: yr for vol, yr in self._brute_force_volumes()}

        resolved: List[tuple] = []
        for vol_num, year in volumes:
            if year and year in self.year_range:
                resolved.append((vol_num, year))
            elif year == 0:
                # Try to resolve from the offset heuristic
                guessed = bf.get(vol_num, 0)
                if guessed and guessed in self.year_range:
                    resolved.append((vol_num, guessed))
                # else skip — volume is outside our target range

        if not resolved:
            logger.warning("No volumes found on {}; falling back to brute-force", url)
            resolved = self._brute_force_volumes()

        return resolved

    def _extract_year_near(self, element, text: str) -> Optional[int]:
        """Try to find a 4-digit year in the element or its parent text."""
        # Check the link text itself
        m = re.search(r"(20\d{2})", text)
        if m:
            return int(m.group(1))

        # Check parent element text
        parent = element.parent
        if parent:
            parent_text = parent.get_text(strip=True)
            m = re.search(r"(20\d{2})", parent_text)
            if m:
                return int(m.group(1))

        # Check sibling elements
        for sibling in (element.next_sibling, element.previous_sibling):
            if sibling and hasattr(sibling, "get_text"):
                m = re.search(r"(20\d{2})", sibling.get_text(strip=True))
                if m:
                    return int(m.group(1))
            elif isinstance(sibling, str):
                m = re.search(r"(20\d{2})", sibling)
                if m:
                    return int(m.group(1))

        return None

    def _brute_force_volumes(self) -> List[tuple]:
        """Generate plausible (volume, year) tuples when discovery fails.

        EGU journals typically map volume = year - offset. For Solid Earth the
        first volume was 2010, so vol 9 = 2018, vol 15 = 2024.
        """
        offsets: Dict[str, int] = {
            "se": 2009,   # vol 1 = 2010
            "tc": 2006,   # vol 1 = 2007
            "gmd": 2007,  # vol 1 = 2008
            "os": 2004,   # vol 1 = 2005
            "acp": 2000,  # vol 1 = 2001
        }
        offset = offsets.get(self.journal_key, 2009)
        result = []
        for year in self.year_range:
            vol = year - offset
            if vol > 0:
                result.append((vol, year))
        return result

    # ------------------------------------------------------------------
    # Issue / article discovery
    # ------------------------------------------------------------------

    def _crawl_volume(self, volume: int, year: int) -> List[ArticleMeta]:
        """Discover all articles in a volume by scanning its issue pages."""
        articles: List[ArticleMeta] = []

        # Try issue pages 1..20 (most EGU volumes have 1-4 issues, rarely more)
        consecutive_failures = 0
        for issue_num in range(1, 21):
            if self.max_papers and len(articles) >= self.max_papers:
                break

            url = issue_url(self.journal_key, volume, issue_num)
            try:
                html = fetch_html(self.session, url, use_cache=self.use_cache)
            except Exception:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    break
                continue

            # Check that the page actually has content (not a 404-like soft error)
            if self._is_empty_issue(html):
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    break
                continue

            consecutive_failures = 0
            issue_articles = self._parse_issue_page(html, volume, year)
            articles.extend(issue_articles)
            logger.debug(
                "Vol {} issue {}: {} articles", volume, issue_num, len(issue_articles)
            )

        # Also try the volume index page directly (some volumes don't use issues)
        if not articles:
            vol_url = f"{self.journal_cfg['base_url']}/articles/{volume}/"
            try:
                html = fetch_html(self.session, vol_url, use_cache=self.use_cache)
                articles = self._parse_issue_page(html, volume, year)
            except Exception:
                pass

        logger.info("Volume {} ({}): {} articles", volume, year or "?", len(articles))
        return articles

    def _is_empty_issue(self, html: str) -> bool:
        """Check if an issue page is effectively empty / a soft 404."""
        soup = BeautifulSoup(html, "html.parser")
        # Look for article links; if there are none, it's empty
        article_links = soup.find_all("a", href=re.compile(r"/articles/\d+/\d+/\d{4}/"))
        if not article_links:
            # Also check for "no articles" or error text
            text = soup.get_text(strip=True).lower()
            if "not found" in text or "error" in text or len(text) < 200:
                return True
            # If there's content but no article links, still consider it empty
            # for our purposes
            return True
        return False

    def _parse_issue_page(
        self, html: str, volume: int, fallback_year: int
    ) -> List[ArticleMeta]:
        """Extract article metadata from an issue listing page."""
        soup = BeautifulSoup(html, "html.parser")
        articles: List[ArticleMeta] = []

        # Article links match: /articles/{vol}/{page}/{year}/
        pattern = re.compile(
            rf"/articles/(\d+)/(\d+)/(\d{{4}})/"
        )

        seen_in_page: Set[str] = set()

        for link in soup.find_all("a", href=pattern):
            href = link.get("href", "")
            m = pattern.search(href)
            if not m:
                continue

            vol = int(m.group(1))
            first_page = int(m.group(2))
            year = int(m.group(3))

            # Construct the paper_id (journal-vol-page-year)
            paper_id = f"{self.journal_key}-{vol}-{first_page}-{year}"

            if paper_id in self._seen_ids or paper_id in seen_in_page:
                continue
            seen_in_page.add(paper_id)
            self._seen_ids.add(paper_id)

            # Filter by year range
            if year not in self.year_range:
                continue

            # Build URLs
            base = self.journal_cfg["base_url"]
            art_url = f"{base}/articles/{vol}/{first_page}/{year}/"
            disc_url = discussion_url(
                self.journal_key, vol, first_page, year, paper_id
            )

            # Construct potential EGUsphere URL (for papers from ~2022+)
            egu_url = ""
            if year >= 2022:
                egu_id = f"egusphere-{year}-{first_page}"
                egu_url = egusphere_preprint_url(year, egu_id)

            meta = ArticleMeta(
                paper_id=paper_id,
                journal=self.journal_key,
                volume=vol,
                first_page=first_page,
                year=year,
                article_url=art_url,
                discussion_url=disc_url,
                egusphere_url=egu_url,
            )
            articles.append(meta)

        return articles

    # ------------------------------------------------------------------
    # Discussion page fetching (used by run_scraper, not during index crawl)
    # ------------------------------------------------------------------

    def fetch_discussion_html(self, meta: ArticleMeta) -> Optional[str]:
        """Fetch the discussion page HTML for an article.

        Tries the journal discussion URL first, then the EGUsphere URL.
        Returns the HTML string or None if neither is available.
        """
        # Try journal discussion page
        try:
            html = fetch_html(self.session, meta.discussion_url, use_cache=self.use_cache)
            if html and not self._is_discussion_empty(html):
                return html
        except Exception as e:
            logger.debug("Discussion page not found for {}: {}", meta.paper_id, e)

        # Try EGUsphere preprint discussion
        if meta.egusphere_url:
            try:
                html = fetch_html(self.session, meta.egusphere_url, use_cache=self.use_cache)
                if html and not self._is_discussion_empty(html):
                    return html
            except Exception as e:
                logger.debug("EGUsphere page not found for {}: {}", meta.paper_id, e)

        return None

    def fetch_article_html(self, meta: ArticleMeta) -> Optional[str]:
        """Fetch the article landing page HTML."""
        try:
            return fetch_html(self.session, meta.article_url, use_cache=self.use_cache)
        except Exception as e:
            logger.debug("Article page not found for {}: {}", meta.paper_id, e)
            return None

    def _is_discussion_empty(self, html: str) -> bool:
        """Check whether a discussion page has actual review content."""
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(strip=True).lower()
        if "not found" in text or "404" in text:
            return True
        # Check for at least one referee comment marker
        if "referee" not in text and "rc1" not in text and "review" not in text:
            return True
        return False
