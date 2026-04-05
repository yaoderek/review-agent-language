"""
Phase 4: Statistical analysis and reporting for human review diversity.

Loads metrics from diversity_metrics and generic_embeddings, runs
statistical tests, and generates a summary report.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import (
    kruskal,
    mannwhitneyu,
    spearmanr,
    wilcoxon,
)

import config
from src.database import get_connection, get_axis_scores, get_papers_with_reviews


# ── Loaders ──────────────────────────────────────────────────────────────

def load_json(path: Path) -> dict:
    """Load a JSON file, returning empty dict if missing."""
    if not path.exists():
        logger.warning(f"File not found: {path}")
        return {}
    with open(path) as f:
        return json.load(f)


def load_all_metrics(
    scores_dir: Optional[Path] = None,
    embeddings_dir: Optional[Path] = None,
) -> dict:
    """Load all pre-computed metrics from disk."""
    sd = scores_dir or config.SCORES_DIR
    ed = embeddings_dir or config.EMBEDDINGS_DIR

    return {
        "aggregate": load_json(sd / "human_diversity_aggregate.json"),
        "by_era": load_json(sd / "human_diversity_by_era.json"),
        "by_subfield": load_json(sd / "human_diversity_by_subfield.json"),
        "personality": load_json(sd / "reviewer_personality.json"),
        "per_paper": load_json(sd / "human_diversity_per_paper.json"),
        "embedding_comparison": load_json(ed / "generic_vs_axis_comparison.json"),
    }


# ── Statistical Tests ────────────────────────────────────────────────────

def test_axis_diversity_differences(conn) -> dict:
    """
    Wilcoxon signed-rank test: are some axes systematically more diverse
    (higher variance across reviewers within a paper) than others?

    For each paper, compute per-axis variance across reviewers.
    Then compare each pair of axes via Wilcoxon.
    """
    axes_df = conn.execute("SELECT axis_id FROM axes ORDER BY axis_id").fetchdf()
    axis_ids = axes_df["axis_id"].tolist()
    if not axis_ids:
        return {"error": "No axes found"}

    all_scores = get_axis_scores(conn)
    if all_scores.empty:
        return {"error": "No scores found"}

    # Join with reviews to get paper_id
    reviews_df = conn.execute(
        "SELECT review_id, paper_id FROM reviews WHERE reviewer_type = 'RC' AND round = 1"
    ).fetchdf()
    review_paper_map = dict(zip(
        reviews_df["review_id"].astype(str),
        reviews_df["paper_id"].astype(str),
    ))

    # Build paper -> axis -> list of scores
    paper_axis_scores: Dict[str, Dict[str, List[float]]] = {}
    for _, row in all_scores.iterrows():
        rid = str(row["review_id"])
        pid = review_paper_map.get(rid)
        if pid is None:
            continue
        aid = str(row["axis_id"])
        if pid not in paper_axis_scores:
            paper_axis_scores[pid] = {}
        if aid not in paper_axis_scores[pid]:
            paper_axis_scores[pid][aid] = []
        paper_axis_scores[pid][aid].append(float(row["score"]))

    # Compute per-paper, per-axis variance
    axis_variances: Dict[str, List[float]] = {a: [] for a in axis_ids}
    for pid, axis_data in paper_axis_scores.items():
        for aid in axis_ids:
            scores = axis_data.get(aid, [])
            if len(scores) >= 2:
                axis_variances[aid].append(float(np.var(scores)))

    # Mean variance per axis (which axes are most diverse?)
    axis_mean_var = {
        aid: float(np.mean(variances)) if variances else 0.0
        for aid, variances in axis_variances.items()
    }

    # Rank axes by mean variance
    ranked = sorted(axis_mean_var.items(), key=lambda x: x[1], reverse=True)

    # Wilcoxon tests between top and bottom axes
    wilcoxon_results = []
    if len(ranked) >= 2:
        # Test all consecutive pairs in ranking
        for i in range(len(ranked) - 1):
            a1, _ = ranked[i]
            a2, _ = ranked[i + 1]
            v1 = axis_variances[a1]
            v2 = axis_variances[a2]
            # Align lengths
            min_len = min(len(v1), len(v2))
            if min_len >= 5:
                try:
                    stat, pval = wilcoxon(v1[:min_len], v2[:min_len])
                    wilcoxon_results.append({
                        "axis_1": a1,
                        "axis_2": a2,
                        "statistic": float(stat),
                        "p_value": float(pval),
                        "significant_005": pval < 0.05,
                    })
                except ValueError:
                    pass  # All zeros or identical

    return {
        "axis_mean_variance_ranked": [
            {"axis_id": aid, "mean_variance": v} for aid, v in ranked
        ],
        "wilcoxon_consecutive_pairs": wilcoxon_results,
    }


def test_subfield_diversity(conn) -> dict:
    """
    Kruskal-Wallis test: does diversity vary by subfield?
    """
    per_paper_path = config.SCORES_DIR / "human_diversity_per_paper.json"
    per_paper = load_json(per_paper_path)
    if not per_paper:
        return {"error": "No per-paper metrics found"}

    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)
    subfield_map = dict(zip(papers_df["paper_id"].astype(str), papers_df["subfield"]))

    # Group diversity scores by subfield
    subfield_diversity: Dict[str, List[float]] = {}
    for item in per_paper:
        pid = item["paper_id"]
        sf = subfield_map.get(pid, "unknown")
        if sf not in subfield_diversity:
            subfield_diversity[sf] = []
        subfield_diversity[sf].append(item["diversity"])

    # Need at least 2 groups with >= 5 observations
    valid_groups = {k: v for k, v in subfield_diversity.items() if len(v) >= 5}

    result = {
        "subfield_counts": {k: len(v) for k, v in subfield_diversity.items()},
        "subfield_means": {
            k: float(np.mean(v)) for k, v in subfield_diversity.items()
        },
    }

    if len(valid_groups) >= 2:
        groups = list(valid_groups.values())
        stat, pval = kruskal(*groups)
        result["kruskal_wallis"] = {
            "statistic": float(stat),
            "p_value": float(pval),
            "significant_005": pval < 0.05,
            "groups_tested": list(valid_groups.keys()),
        }
    else:
        result["kruskal_wallis"] = {
            "note": f"Insufficient groups for test (found {len(valid_groups)} valid groups)",
        }

    return result


def test_diversity_correlations(conn) -> dict:
    """
    Spearman correlations:
      - Diversity vs. paper year
      - Diversity vs. mean review length
    """
    per_paper_path = config.SCORES_DIR / "human_diversity_per_paper.json"
    per_paper = load_json(per_paper_path)
    if not per_paper:
        return {"error": "No per-paper metrics found"}

    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)
    year_map = dict(zip(papers_df["paper_id"].astype(str), papers_df["year"]))

    # Get mean review length per paper
    reviews_df = conn.execute("""
        SELECT paper_id, AVG(word_count) as mean_wc
        FROM reviews
        WHERE reviewer_type = 'RC' AND round = 1
        GROUP BY paper_id
    """).fetchdf()
    wc_map = dict(zip(reviews_df["paper_id"].astype(str), reviews_df["mean_wc"]))

    diversities = []
    years = []
    lengths = []

    for item in per_paper:
        pid = item["paper_id"]
        div = item["diversity"]
        yr = year_map.get(pid)
        wc = wc_map.get(pid)

        if yr is not None:
            diversities.append(div)
            years.append(yr)
            lengths.append(wc if wc is not None else 0)

    result = {}

    if len(diversities) >= 5:
        # Diversity vs year
        r_year, p_year = spearmanr(diversities, years)
        result["diversity_vs_year"] = {
            "spearman_r": float(r_year),
            "p_value": float(p_year),
            "significant_005": p_year < 0.05,
            "n": len(diversities),
        }

        # Diversity vs review length
        valid_lengths = [(d, l) for d, l in zip(diversities, lengths) if l > 0]
        if len(valid_lengths) >= 5:
            ds, ls = zip(*valid_lengths)
            r_len, p_len = spearmanr(ds, ls)
            result["diversity_vs_review_length"] = {
                "spearman_r": float(r_len),
                "p_value": float(p_len),
                "significant_005": p_len < 0.05,
                "n": len(valid_lengths),
            }
    else:
        result["note"] = f"Insufficient data for correlation tests (n={len(diversities)})"

    return result


def test_era_difference(per_paper: list, papers_df: pd.DataFrame) -> dict:
    """Mann-Whitney U test comparing pre-LLM vs post-LLM diversity."""
    year_map = dict(zip(papers_df["paper_id"].astype(str), papers_df["year"]))

    pre = [item["diversity"] for item in per_paper
           if year_map.get(item["paper_id"], 0) <= 2022]
    post = [item["diversity"] for item in per_paper
            if year_map.get(item["paper_id"], 0) >= 2023]

    result = {
        "pre_llm_n": len(pre),
        "post_llm_n": len(post),
        "pre_llm_mean": float(np.mean(pre)) if pre else None,
        "post_llm_mean": float(np.mean(post)) if post else None,
    }

    if len(pre) >= 5 and len(post) >= 5:
        stat, pval = mannwhitneyu(pre, post, alternative="two-sided")
        result["mann_whitney_u"] = {
            "statistic": float(stat),
            "p_value": float(pval),
            "significant_005": pval < 0.05,
        }
    else:
        result["mann_whitney_u"] = {"note": "Insufficient samples in one or both groups"}

    return result


# ── Summary Report ───────────────────────────────────────────────────────

def generate_summary_report(
    all_metrics: dict,
    axis_diversity: dict,
    subfield_test: dict,
    correlations: dict,
    era_test: dict,
) -> dict:
    """
    Generate a structured summary answering the four key questions:
    1. Which axes show highest human diversity?
    2. Which axes are systematically underweighted?
    3. Does diversity vary by subfield?
    4. Pre-LLM vs post-LLM era comparison
    """
    report = {
        "title": "Human Review Diversity Analysis - Summary Report",
        "questions": {},
    }

    # Q1: Highest diversity axes
    ranked_axes = axis_diversity.get("axis_mean_variance_ranked", [])
    if ranked_axes:
        top_3 = ranked_axes[:3]
        bottom_3 = ranked_axes[-3:]
        report["questions"]["q1_highest_diversity_axes"] = {
            "description": "Which axes show the highest inter-reviewer diversity?",
            "top_3_most_diverse": top_3,
            "bottom_3_least_diverse": bottom_3,
            "interpretation": (
                "High variance axes are those where reviewers most disagree on "
                "emphasis. Low variance axes represent shared reviewing norms."
            ),
        }

    # Q2: Underweighted axes
    agg = all_metrics.get("aggregate", {})
    coverage = agg.get("mean_coverage_per_axis", {})
    if coverage:
        sorted_cov = sorted(coverage.items(), key=lambda x: x[1])
        underweighted = sorted_cov[:3]
        well_covered = sorted_cov[-3:]
        report["questions"]["q2_underweighted_axes"] = {
            "description": "Which axes are systematically underweighted by human reviewers?",
            "most_underweighted": [
                {"axis_id": a, "mean_coverage": c} for a, c in underweighted
            ],
            "best_covered": [
                {"axis_id": a, "mean_coverage": c} for a, c in well_covered
            ],
        }

    # Q3: Subfield variation
    kw = subfield_test.get("kruskal_wallis", {})
    report["questions"]["q3_subfield_variation"] = {
        "description": "Does review diversity vary significantly by subfield?",
        "test": "Kruskal-Wallis H-test",
        "result": kw,
        "subfield_means": subfield_test.get("subfield_means", {}),
    }

    # Q4: Era comparison
    report["questions"]["q4_era_comparison"] = {
        "description": "Has review diversity changed between pre-LLM (2018-2022) and post-LLM (2023-2024) eras?",
        "test": "Mann-Whitney U test",
        "result": era_test,
        "era_summary": all_metrics.get("by_era", {}),
    }

    # Additional: correlations
    report["additional"] = {
        "correlations": correlations,
        "embedding_comparison": all_metrics.get("embedding_comparison", {}),
        "reviewer_personality": {
            "n_named_reviewers": all_metrics.get("personality", {}).get("n_named_reviewers", 0),
        },
    }

    return report


def print_report(report: dict) -> None:
    """Print a human-readable summary of the report."""
    logger.info("=" * 70)
    logger.info(report.get("title", "Analysis Report"))
    logger.info("=" * 70)

    questions = report.get("questions", {})

    for key, q in questions.items():
        logger.info("")
        logger.info(f"--- {q.get('description', key)} ---")

        if key == "q1_highest_diversity_axes":
            top = q.get("top_3_most_diverse", [])
            bottom = q.get("bottom_3_least_diverse", [])
            logger.info("Most diverse axes (highest inter-reviewer variance):")
            for item in top:
                logger.info(f"  {item['axis_id']}: variance = {item['mean_variance']:.4f}")
            logger.info("Least diverse axes:")
            for item in bottom:
                logger.info(f"  {item['axis_id']}: variance = {item['mean_variance']:.4f}")

        elif key == "q2_underweighted_axes":
            under = q.get("most_underweighted", [])
            logger.info("Most underweighted (lowest mean ensemble coverage):")
            for item in under:
                logger.info(f"  {item['axis_id']}: coverage = {item['mean_coverage']:.2f}")

        elif key == "q3_subfield_variation":
            result = q.get("result", {})
            if "statistic" in result:
                logger.info(
                    f"Kruskal-Wallis H = {result['statistic']:.3f}, "
                    f"p = {result['p_value']:.4f} "
                    f"{'(significant)' if result.get('significant_005') else '(not significant)'}"
                )
            else:
                logger.info(f"Test not run: {result.get('note', 'unknown reason')}")
            means = q.get("subfield_means", {})
            for sf, m in sorted(means.items(), key=lambda x: x[1], reverse=True):
                logger.info(f"  {sf}: mean diversity = {m:.4f}")

        elif key == "q4_era_comparison":
            result = q.get("result", {})
            pre_mean = result.get("pre_llm_mean")
            post_mean = result.get("post_llm_mean")
            if pre_mean is not None and post_mean is not None:
                logger.info(
                    f"Pre-LLM mean diversity: {pre_mean:.4f} (n={result['pre_llm_n']})"
                )
                logger.info(
                    f"Post-LLM mean diversity: {post_mean:.4f} (n={result['post_llm_n']})"
                )
            mwu = result.get("mann_whitney_u", {})
            if "statistic" in mwu:
                logger.info(
                    f"Mann-Whitney U = {mwu['statistic']:.1f}, "
                    f"p = {mwu['p_value']:.4f} "
                    f"{'(significant)' if mwu.get('significant_005') else '(not significant)'}"
                )

    # Additional
    additional = report.get("additional", {})
    corr = additional.get("correlations", {})
    logger.info("")
    logger.info("--- Additional Correlations ---")
    for name, vals in corr.items():
        if isinstance(vals, dict) and "spearman_r" in vals:
            logger.info(
                f"  {name}: r = {vals['spearman_r']:.4f}, "
                f"p = {vals['p_value']:.4f}"
            )

    emb = additional.get("embedding_comparison", {})
    dist_comp = emb.get("distance_comparison", {})
    if dist_comp:
        ec = dist_comp.get("correlation", {})
        if ec and ec.get("spearman_r") is not None:
            logger.info("")
            logger.info("--- Generic Embedding vs. Axis-Space Distances ---")
            logger.info(
                f"  Spearman r = {ec['spearman_r']:.4f}, p = {ec['p_value']:.4f}"
            )

    logger.info("")
    logger.info("=" * 70)


def save_report(report: dict, output_dir: Optional[Path] = None) -> Path:
    """Save the summary report as JSON."""
    out = output_dir or config.SCORES_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / "human_diversity_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {path}")
    return path


# ── Main Pipeline ────────────────────────────────────────────────────────

def main() -> dict:
    """Run the full statistical analysis pipeline."""
    conn = get_connection()

    # Load pre-computed metrics
    logger.info("Loading pre-computed metrics...")
    all_metrics = load_all_metrics()

    if not all_metrics.get("per_paper"):
        logger.warning(
            "No per-paper metrics found. Run diversity_metrics.py first."
        )
        logger.info("Attempting to compute metrics on the fly...")
        from src.phase4_human.diversity_metrics import main as compute_metrics
        compute_metrics()
        all_metrics = load_all_metrics()

    if not all_metrics.get("per_paper"):
        logger.error("Still no metrics after computation. Aborting.")
        conn.close()
        return {}

    # Statistical tests
    logger.info("Running statistical tests...")

    logger.info("Test 1: Axis diversity differences (Wilcoxon)...")
    axis_diversity = test_axis_diversity_differences(conn)

    logger.info("Test 2: Subfield diversity differences (Kruskal-Wallis)...")
    subfield_test = test_subfield_diversity(conn)

    logger.info("Test 3: Diversity correlations (Spearman)...")
    correlations = test_diversity_correlations(conn)

    logger.info("Test 4: Era comparison (Mann-Whitney U)...")
    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)
    era_test = test_era_difference(all_metrics["per_paper"], papers_df)

    # Generate report
    logger.info("Generating summary report...")
    report = generate_summary_report(
        all_metrics, axis_diversity, subfield_test, correlations, era_test
    )

    # Save and print
    save_report(report)
    print_report(report)

    conn.close()
    logger.info("Analysis pipeline complete.")
    return report


if __name__ == "__main__":
    main()
