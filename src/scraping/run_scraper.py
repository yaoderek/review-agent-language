#!/usr/bin/env python3
"""
Run the EGU journal scraper end-to-end.

Usage:
    python -m src.scraping.run_scraper                   # defaults
    python -m src.scraping.run_scraper --journal se --years 2020 2022 --max 50
    python -m src.scraping.run_scraper --dry-run          # index only, no discussions
"""
from __future__ import annotations

import argparse
import sys
from typing import List

from loguru import logger
from tqdm import tqdm

import config
from src.database import (
    get_connection,
    init_db,
    insert_paper,
    insert_review,
    insert_review_pair,
)
from src.models import Paper, Review
from src.scraping.crawler import ArticleMeta, EGUCrawler
from src.scraping.parser import parse_article_page, parse_discussion_page


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Scrape EGU journal discussion pages and store reviews in DuckDB.",
    )
    p.add_argument(
        "--journal", "-j",
        default="se",
        choices=list(config.JOURNALS.keys()),
        help="Journal key (default: se)",
    )
    p.add_argument(
        "--years", "-y",
        nargs=2,
        type=int,
        default=[min(config.TARGET_YEARS), max(config.TARGET_YEARS)],
        metavar=("START", "END"),
        help="Year range inclusive (default: 2018 2024)",
    )
    p.add_argument(
        "--max", "-m",
        type=int,
        default=None,
        dest="max_papers",
        help="Maximum number of papers to process",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only crawl the index; do not fetch discussion pages",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached HTML files and re-download",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    # ── Logging ──────────────────────────────────────────────────────
    logger.remove()
    level = "DEBUG" if args.verbose else "INFO"
    logger.add(sys.stderr, level=level, format=(
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    ))

    journal_key = args.journal
    year_start, year_end = args.years
    year_range = range(year_start, year_end + 1)
    use_cache = not args.no_cache

    logger.info(
        "=== Scraper starting: journal={}, years={}-{}, max={}, dry_run={} ===",
        journal_key, year_start, year_end, args.max_papers, args.dry_run,
    )

    # ── Phase 1: crawl the index ─────────────────────────────────────
    crawler = EGUCrawler(
        journal_key=journal_key,
        year_range=year_range,
        max_papers=args.max_papers,
        use_cache=use_cache,
    )
    article_metas: List[ArticleMeta] = crawler.crawl()
    logger.info("Index crawl complete: {} articles discovered", len(article_metas))

    if args.dry_run:
        _print_dry_run_summary(article_metas)
        return

    # ── Phase 2: fetch & parse discussions ───────────────────────────
    conn = get_connection()
    init_db(conn)

    journal_cfg = config.JOURNALS[journal_key]
    papers_stored = 0
    reviews_stored = 0
    pairs_stored = 0
    skipped_no_discussion = 0
    skipped_too_few_reviews = 0

    for meta in tqdm(article_metas, desc="Processing articles"):
        try:
            result = _process_article(crawler, meta, journal_key, journal_cfg, conn)
            if result is None:
                skipped_no_discussion += 1
                continue
            p_count, r_count, pair_ok = result
            papers_stored += p_count
            reviews_stored += r_count
            if pair_ok:
                pairs_stored += 1
            else:
                skipped_too_few_reviews += 1
        except Exception as e:
            logger.error("Failed to process {}: {}", meta.paper_id, e)
            continue

    conn.close()

    # ── Summary ──────────────────────────────────────────────────────
    _print_summary(
        len(article_metas),
        papers_stored,
        reviews_stored,
        pairs_stored,
        skipped_no_discussion,
        skipped_too_few_reviews,
    )


def _process_article(
    crawler: EGUCrawler,
    meta: ArticleMeta,
    journal_key: str,
    journal_cfg: dict,
    conn,
) -> tuple | None:
    """Fetch, parse, filter, and store a single article. Returns (papers, reviews, pair_ok) or None."""

    # Fetch discussion page
    disc_html = crawler.fetch_discussion_html(meta)
    if not disc_html:
        logger.debug("No discussion page for {}", meta.paper_id)
        return None

    # Parse reviews
    reviews = parse_discussion_page(disc_html, meta.paper_id)

    # Fetch article page for title/abstract
    art_html = crawler.fetch_article_html(meta)
    if art_html:
        paper = parse_article_page(art_html, meta.paper_id, journal=journal_key)
    else:
        paper = Paper(paper_id=meta.paper_id, title="", abstract="", journal=journal_key)

    # Enrich paper metadata
    paper.volume = meta.volume
    paper.year = meta.year
    paper.url = meta.article_url
    paper.discussion_url = meta.discussion_url
    paper.preprint_url = meta.egusphere_url
    paper.subfield = journal_cfg.get("subfield", "")

    # Filter RC reviews
    rc_reviews = [r for r in reviews if r.reviewer_type == "RC" and r.round == 1]
    paper.n_rc_reviews = len(rc_reviews)

    # Store the paper regardless of review count
    insert_paper(conn, paper)

    # Store all reviews (RC, AC, EC, etc.)
    for review in reviews:
        insert_review(conn, review)

    # Create review pair if criteria are met
    qualifying_rc = [
        r for r in rc_reviews if r.word_count >= config.MIN_REVIEW_WORDS
    ]
    pair_ok = len(qualifying_rc) >= config.MIN_REVIEWERS_PER_PAPER

    if pair_ok:
        rc_ids = [r.review_id for r in qualifying_rc]
        insert_review_pair(conn, meta.paper_id, rc_ids)

    return (1, len(reviews), pair_ok)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _print_dry_run_summary(articles: List[ArticleMeta]) -> None:
    """Print summary for a dry run (index-only crawl)."""
    by_year: dict[int, int] = {}
    for a in articles:
        by_year[a.year] = by_year.get(a.year, 0) + 1

    print("\n" + "=" * 60)
    print("DRY RUN SUMMARY")
    print("=" * 60)
    print(f"Total articles discovered: {len(articles)}")
    print("\nArticles by year:")
    for year in sorted(by_year):
        print(f"  {year}: {by_year[year]}")
    print("=" * 60)


def _print_summary(
    total_discovered: int,
    papers_stored: int,
    reviews_stored: int,
    pairs_stored: int,
    skipped_no_disc: int,
    skipped_few_reviews: int,
) -> None:
    """Print final summary statistics."""
    print("\n" + "=" * 60)
    print("SCRAPER SUMMARY")
    print("=" * 60)
    print(f"Articles discovered:          {total_discovered}")
    print(f"Papers stored (with disc.):   {papers_stored}")
    print(f"Reviews stored (all types):   {reviews_stored}")
    print(f"Review pairs created:         {pairs_stored}")
    print(f"  (>={config.MIN_REVIEWERS_PER_PAPER} RC reviews, "
          f">={config.MIN_REVIEW_WORDS} words each)")
    print(f"Skipped (no discussion):      {skipped_no_disc}")
    print(f"Skipped (too few reviews):    {skipped_few_reviews}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
