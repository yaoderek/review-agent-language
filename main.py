"""
Geoscience Review Diversity — Main Orchestration Pipeline

Usage:
    python main.py --phase all                   # Run all phases
    python main.py --phase 1                     # Data collection only
    python main.py --phase 1 --journal se --max-papers 100
    python main.py --phase 2                     # Axis derivation
    python main.py --phase 3                     # Scoring
    python main.py --phase 4                     # Human diversity analysis
    python main.py --phase 5                     # LLM baseline
    python main.py --phase viz                   # Regenerate all figures
    python main.py --phase stats                 # Print dataset stats
    python main.py --dry-run --phase 1           # Dry run: no API calls
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from loguru import logger

import config
from src.database import get_connection, init_db, get_dataset_stats


# ── Logging setup ─────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False):
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(sys.stderr, level=level, colorize=True,
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")
    # Also log to file
    log_path = config.PROJECT_ROOT / "pipeline.log"
    logger.add(str(log_path), level="DEBUG", rotation="10 MB", retention="7 days")
    return logger


# ── Phase runners ─────────────────────────────────────────────────────────

def run_phase1(args, conn):
    """Phase 1: Data collection from EGU journals."""
    from src.scraping.crawler import EGUCrawler
    from src.scraping.parser import parse_discussion_page, parse_article_page, extract_rc_reviews_round1
    from src.database import insert_paper, insert_review, insert_review_pair
    from src.models import Paper
    from tqdm import tqdm

    journals = args.journals if hasattr(args, "journals") and args.journals else config.MVP_JOURNALS
    max_papers = args.max_papers if hasattr(args, "max_papers") else None

    for journal_key in journals:
        logger.info("=== Phase 1: Collecting {} ===", config.JOURNALS[journal_key]["name"])

        crawler = EGUCrawler(
            journal_key=journal_key,
            year_range=range(min(config.TARGET_YEARS), max(config.TARGET_YEARS) + 1),
            max_papers=max_papers,
            use_cache=not args.no_cache,
        )

        articles = crawler.crawl()
        logger.info("Found {} articles to process", len(articles))

        if args.dry_run:
            logger.info("Dry run: skipping discussion page fetching")
            continue

        papers_added = 0
        reviews_added = 0

        for meta in tqdm(articles, desc=f"Processing {journal_key} articles"):
            try:
                # Fetch discussion page
                disc_html = crawler.fetch_discussion_html(meta)
                if not disc_html:
                    continue

                # Parse reviews
                reviews = parse_discussion_page(disc_html, meta.paper_id, journal_key)
                rc_reviews = extract_rc_reviews_round1(reviews)

                # Filter: need ≥2 RC reviews with enough words
                qualified = [r for r in rc_reviews
                             if r.word_count >= config.MIN_REVIEW_WORDS]
                if len(qualified) < config.MIN_REVIEWERS_PER_PAPER:
                    continue

                # Fetch article page for title/abstract
                art_html = crawler.fetch_article_html(meta)
                paper_meta = None
                if art_html:
                    paper_meta = parse_article_page(art_html, meta.paper_id, journal_key)

                if paper_meta is None:
                    paper_meta = Paper(
                        paper_id=meta.paper_id,
                        title="",
                        abstract="",
                        journal=journal_key,
                        volume=meta.volume,
                        year=meta.year,
                        url=meta.article_url,
                        discussion_url=meta.discussion_url,
                        n_rc_reviews=len(qualified),
                    )
                else:
                    paper_meta.volume = meta.volume
                    paper_meta.year = meta.year
                    paper_meta.url = meta.article_url
                    paper_meta.discussion_url = meta.discussion_url
                    paper_meta.n_rc_reviews = len(qualified)

                # Store
                insert_paper(conn, paper_meta)
                for review in qualified:
                    insert_review(conn, review)
                rc_ids = [r.review_id for r in qualified]
                insert_review_pair(conn, meta.paper_id, rc_ids)

                papers_added += 1
                reviews_added += len(qualified)

            except Exception as exc:
                logger.warning("Failed to process {}: {}", meta.paper_id, exc)
                continue

        logger.info(
            "Phase 1 complete for {}: {} papers, {} reviews added",
            journal_key, papers_added, reviews_added,
        )

    stats = get_dataset_stats(conn)
    logger.info("Dataset totals: {} papers, {} RC reviews", stats["n_papers"], stats["n_rc_reviews"])


def run_phase2(args, conn):
    """Phase 2: Empirical axis derivation."""
    logger.info("=== Phase 2: Axis Derivation ===")

    # Step 1: Extract dimension differences
    logger.info("Step 2.1: Extracting dimension differences via LLM-as-Judge")
    if not args.dry_run:
        from src.phase2_axes.difference_extractor import main as extract_main
        extract_main()
    else:
        logger.info("Dry run: skipping LLM extraction")

    # Step 2: Cluster dimensions
    logger.info("Step 2.2: Clustering dimensions into axes")
    if not args.dry_run:
        from src.phase2_axes.clustering import main as cluster_main
        cluster_main()
    else:
        logger.info("Dry run: skipping clustering")

    # Report current axes
    axes_df = conn.execute("SELECT axis_id, name FROM axes ORDER BY axis_id").fetchdf()
    if not axes_df.empty:
        logger.info("Current axes in DB:")
        for _, row in axes_df.iterrows():
            logger.info("  {} — {}", row["axis_id"], row["name"])
    else:
        logger.warning("No axes found in DB after Phase 2")


def run_phase3(args, conn):
    """Phase 3: Score all reviews on all axes."""
    logger.info("=== Phase 3: Review Scoring ===")
    from src.phase3_embedding.axis_scorer import score_all_reviews
    from src.phase3_embedding.vectorizer import vectorize_all as vectorize_all_reviews

    if args.dry_run:
        score_all_reviews(conn, dry_run=True)
    else:
        score_all_reviews(conn, min_words=config.MIN_REVIEW_WORDS)
        logger.info("Computing ensemble metrics...")
        vectorize_all_reviews(conn)

    # Quick stats
    n_scored = conn.execute("SELECT COUNT(*) FROM review_axis_scores").fetchone()[0]
    logger.info("Total (review, axis) pairs scored: {}", n_scored)


def run_phase4(args, conn):
    """Phase 4: Characterize human diversity."""
    logger.info("=== Phase 4: Human Diversity Analysis ===")
    from src.phase4_human.diversity_metrics import compute_human_diversity
    from src.phase4_human.generic_embeddings import run_generic_embedding_analysis
    from src.phase4_human.analysis import run_full_analysis

    if not args.dry_run:
        compute_human_diversity(conn)
        run_generic_embedding_analysis(conn)
        run_full_analysis(conn)
    else:
        logger.info("Dry run: skipping Phase 4 computation")


def run_phase5(args, conn):
    """Phase 5: LLM baseline reviewer."""
    logger.info("=== Phase 5: LLM Baseline ===")
    from src.phase5_llm.run_baseline import run_llm_baseline
    from src.phase5_llm.compare import generate_summary

    if not args.dry_run:
        run_llm_baseline(conn)
        summary = generate_summary(conn)
        out_path = config.SCORES_DIR / "comparison_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
        logger.info("Summary: {}", summary.get("key_sentence", "(no data)"))
    else:
        logger.info("Dry run: skipping Phase 5")


def run_visualizations(conn):
    """Generate all figures for all completed phases."""
    logger.info("=== Generating Visualizations ===")

    try:
        from src.visualization.phase1_plots import plot_collection_dashboard
        plot_collection_dashboard(conn, save=True)
        logger.info("Phase 1 figures saved")
    except Exception as exc:
        logger.warning("Phase 1 viz failed: {}", exc)

    try:
        from src.visualization.phase2_plots import plot_cluster_sizes, plot_axis_similarity_heatmap
        plot_cluster_sizes(conn, save=True)
        plot_axis_similarity_heatmap(conn, save=True)
        logger.info("Phase 2 figures saved")
    except Exception as exc:
        logger.warning("Phase 2 viz failed: {}", exc)

    try:
        from src.visualization.phase3_plots import plot_scoring_dashboard
        plot_scoring_dashboard(conn, save=True)
        logger.info("Phase 3 figures saved")
    except Exception as exc:
        logger.warning("Phase 3 viz failed: {}", exc)

    try:
        from src.visualization.phase4_plots import plot_human_diversity_dashboard
        plot_human_diversity_dashboard(conn, save=True)
        logger.info("Phase 4 figures saved")
    except Exception as exc:
        logger.warning("Phase 4 viz failed: {}", exc)

    try:
        from src.visualization.phase5_plots import plot_summary_dashboard
        from src.phase5_llm.compare import (
            compute_ensemble_metrics, compute_coverage_gap, _load_axis_ids
        )
        import pandas as pd
        import numpy as np

        axis_ids = _load_axis_ids(conn)
        human_df = compute_ensemble_metrics(conn, "human", axis_ids)
        llm_df = compute_ensemble_metrics(conn, "llm", axis_ids)

        if not human_df.empty and not llm_df.empty:
            summary_rows = []
            for a in axis_ids:
                col = f"cov_{a}"
                h_mean = human_df[col].mean() if col in human_df else 0
                l_mean = llm_df[col].mean() if col in llm_df else 0
                summary_rows.append({
                    "axis_id": a, "mean_human": h_mean,
                    "mean_llm": l_mean, "gap": h_mean - l_mean,
                })
            summary_df = pd.DataFrame(summary_rows)
            plot_summary_dashboard(
                summary_df, human_df["diversity"], llm_df["diversity"],
                save=True
            )
            logger.info("Phase 5 figures saved")
    except Exception as exc:
        logger.warning("Phase 5 viz failed: {}", exc)


def print_stats(conn):
    """Print current dataset statistics."""
    stats = get_dataset_stats(conn)
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"  Papers:         {stats['n_papers']}")
    print(f"  Total reviews:  {stats['n_reviews']}")
    print(f"  RC reviews:     {stats['n_rc_reviews']}")
    print(f"  Review pairs:   {stats['n_pairs']}")
    print(f"  Journals:       {', '.join(stats['journals']) if stats['journals'] else 'none'}")
    yr = stats.get("year_range")
    if yr and yr[0]:
        print(f"  Year range:     {yr[0]}–{yr[1]}")
    avg = stats.get("avg_review_length")
    if avg:
        print(f"  Avg review len: {avg:.0f} words")

    axes = conn.execute("SELECT COUNT(*) FROM axes").fetchone()[0]
    scored = conn.execute("SELECT COUNT(*) FROM review_axis_scores").fetchone()[0]
    llm_reviews = conn.execute("SELECT COUNT(*) FROM llm_reviews").fetchone()[0]
    print(f"  Axes defined:   {axes}")
    print(f"  Axis scores:    {scored}")
    print(f"  LLM reviews:    {llm_reviews}")
    print("=" * 60 + "\n")


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Geoscience Review Diversity Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--phase", default="all",
        choices=["all", "1", "2", "3", "4", "5", "viz", "stats"],
        help="Which phase to run (default: all)",
    )
    parser.add_argument(
        "--journals", nargs="+", default=None,
        choices=list(config.JOURNALS.keys()),
        help="Journals to crawl (Phase 1 only, default: se)",
    )
    parser.add_argument(
        "--max-papers", type=int, default=None,
        help="Max papers to collect per journal (Phase 1)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run without making API calls or writing to DB",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Disable HTML cache (re-fetch all pages)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG logging",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.verbose)

    logger.info("Geoscience Review Diversity Pipeline starting")
    logger.info("Phase: {} | Dry run: {}", args.phase, args.dry_run)

    # Ensure all output dirs exist
    for d in [config.RAW_DIR, config.PROCESSED_DIR, config.DIMENSIONS_DIR,
              config.EMBEDDINGS_DIR, config.SCORES_DIR, config.FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Database
    conn = get_connection()
    init_db(conn)

    phase = args.phase
    t0 = time.time()

    try:
        if phase in ("all", "1"):
            run_phase1(args, conn)
        if phase in ("all", "2"):
            run_phase2(args, conn)
        if phase in ("all", "3"):
            run_phase3(args, conn)
        if phase in ("all", "4"):
            run_phase4(args, conn)
        if phase in ("all", "5"):
            run_phase5(args, conn)
        if phase in ("all", "viz"):
            run_visualizations(conn)
        if phase == "stats":
            print_stats(conn)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as exc:
        logger.exception("Pipeline failed: {}", exc)
        raise
    finally:
        elapsed = time.time() - t0
        logger.info("Done in {:.1f}s", elapsed)
        print_stats(conn)
        conn.close()


if __name__ == "__main__":
    main()
