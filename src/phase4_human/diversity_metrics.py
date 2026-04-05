"""
Phase 4: Compute ground-truth human diversity metrics across the dataset.

For each paper, loads review vectors (from review_axis_scores table) and computes:
  - human_coverage: ensemble coverage vector (max per axis across reviewers)
  - human_diversity: mean pairwise cosine distance between reviewer vectors
  - coverage_breadth: number of axes with ensemble score >= 2

Aggregates across all papers, splits by year era and subfield, and checks
for reviewer personality signals.
"""
from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.spatial.distance import cosine as cosine_distance
from scipy.stats import pearsonr, spearmanr

import config
from src.database import get_connection, get_axis_scores, get_papers_with_reviews
from src.models import EnsembleMetrics, ReviewVector


# ── Helpers ──────────────────────────────────────────────────────────────

def _build_review_vectors(
    scores_df: pd.DataFrame, axis_ids: List[str]
) -> Dict[str, np.ndarray]:
    """Build {review_id: score_array} from the scores dataframe."""
    vectors: Dict[str, np.ndarray] = {}
    for review_id, grp in scores_df.groupby("review_id"):
        score_map = dict(zip(grp["axis_id"], grp["score"]))
        vec = np.array([score_map.get(a, 0.0) for a in axis_ids], dtype=float)
        vectors[str(review_id)] = vec
    return vectors


def _mean_pairwise_cosine_distance(vectors: List[np.ndarray]) -> float:
    """Mean pairwise cosine distance. Returns 0.0 if fewer than 2 vectors."""
    if len(vectors) < 2:
        return 0.0
    distances = []
    for v1, v2 in combinations(vectors, 2):
        norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            distances.append(1.0)
        else:
            distances.append(cosine_distance(v1, v2))
    return float(np.mean(distances))


def _coverage_vector(vectors: List[np.ndarray]) -> np.ndarray:
    """Ensemble coverage: element-wise max across reviewer vectors."""
    if not vectors:
        return np.array([])
    return np.max(np.stack(vectors), axis=0)


def _coverage_breadth(coverage: np.ndarray, threshold: float = 2.0) -> int:
    """Number of axes with ensemble score >= threshold."""
    return int(np.sum(coverage >= threshold))


# ── Per-Paper Metrics ────────────────────────────────────────────────────

def compute_paper_metrics(
    paper_id: str,
    review_vectors: Dict[str, np.ndarray],
    review_ids: List[str],
) -> Optional[EnsembleMetrics]:
    """Compute diversity metrics for a single paper's human reviews."""
    vecs = [review_vectors[rid] for rid in review_ids if rid in review_vectors]
    if len(vecs) < 2:
        logger.debug(f"Skipping {paper_id}: fewer than 2 scored reviews")
        return None

    coverage = _coverage_vector(vecs)
    diversity = _mean_pairwise_cosine_distance(vecs)
    breadth = _coverage_breadth(coverage)

    return EnsembleMetrics(
        paper_id=paper_id,
        reviewer_type="human",
        coverage=coverage.tolist(),
        diversity=diversity,
        coverage_breadth=breadth,
        n_reviewers=len(vecs),
    )


# ── Dataset-wide Computation ────────────────────────────────────────────

def compute_all_paper_metrics(conn) -> Tuple[List[EnsembleMetrics], List[str]]:
    """Compute metrics for every eligible paper. Returns (metrics, axis_ids)."""
    # Get ordered axis ids
    axes_df = conn.execute("SELECT axis_id FROM axes ORDER BY axis_id").fetchdf()
    axis_ids = axes_df["axis_id"].tolist()
    if not axis_ids:
        logger.error("No axes found in database. Run Phase 2 first.")
        return [], axis_ids

    logger.info(f"Found {len(axis_ids)} axes: {axis_ids}")

    # Load all scores
    all_scores = get_axis_scores(conn)
    if all_scores.empty:
        logger.error("No review_axis_scores found. Run Phase 3 first.")
        return [], axis_ids

    review_vectors = _build_review_vectors(all_scores, axis_ids)
    logger.info(f"Built vectors for {len(review_vectors)} reviews")

    # Get papers with enough reviewers
    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)
    logger.info(f"Found {len(papers_df)} papers with >= {config.MIN_REVIEWERS_PER_PAPER} reviewers")

    # Map paper_id -> list of RC review_ids that have scores
    paper_reviews: Dict[str, List[str]] = defaultdict(list)
    reviews_df = conn.execute(
        "SELECT review_id, paper_id FROM reviews WHERE reviewer_type = 'RC' AND round = 1"
    ).fetchdf()
    for _, row in reviews_df.iterrows():
        rid = str(row["review_id"])
        if rid in review_vectors:
            paper_reviews[str(row["paper_id"])].append(rid)

    metrics: List[EnsembleMetrics] = []
    for _, paper_row in papers_df.iterrows():
        pid = str(paper_row["paper_id"])
        rids = paper_reviews.get(pid, [])
        m = compute_paper_metrics(pid, review_vectors, rids)
        if m is not None:
            metrics.append(m)

    logger.info(f"Computed metrics for {len(metrics)} papers")
    return metrics, axis_ids


# ── Aggregation ──────────────────────────────────────────────────────────

def aggregate_metrics(
    metrics: List[EnsembleMetrics],
    axis_ids: List[str],
    papers_df: pd.DataFrame,
) -> dict:
    """Compute dataset-wide aggregation of diversity metrics."""
    if not metrics:
        return {"error": "No metrics to aggregate"}

    diversities = [m.diversity for m in metrics]
    breadths = [m.coverage_breadth for m in metrics]
    n_reviewers = [m.n_reviewers for m in metrics]

    # Coverage matrix: papers x axes
    coverage_matrix = np.array([m.coverage for m in metrics])

    result = {
        "n_papers": len(metrics),
        "diversity": {
            "mean": float(np.mean(diversities)),
            "std": float(np.std(diversities)),
            "median": float(np.median(diversities)),
            "min": float(np.min(diversities)),
            "max": float(np.max(diversities)),
        },
        "coverage_breadth": {
            "mean": float(np.mean(breadths)),
            "std": float(np.std(breadths)),
            "distribution": {str(b): int(c) for b, c in
                             zip(*np.unique(breadths, return_counts=True))},
        },
        "mean_coverage_per_axis": {
            axis_ids[i]: float(coverage_matrix[:, i].mean())
            for i in range(len(axis_ids))
        },
        "n_reviewers_vs_breadth": {},
    }

    # Correlation: n_reviewers vs coverage_breadth
    if len(set(n_reviewers)) > 1:
        corr, pval = spearmanr(n_reviewers, breadths)
        result["n_reviewers_vs_breadth"] = {
            "spearman_r": float(corr),
            "p_value": float(pval),
        }

    return result


def split_by_era(
    metrics: List[EnsembleMetrics],
    papers_df: pd.DataFrame,
) -> dict:
    """Split metrics into pre-LLM (2018-2022) and post-LLM (2023-2024)."""
    year_map = dict(zip(papers_df["paper_id"].astype(str), papers_df["year"]))

    pre_llm = [m for m in metrics if year_map.get(m.paper_id, 0) <= 2022]
    post_llm = [m for m in metrics if year_map.get(m.paper_id, 0) >= 2023]

    def _summarize(group: List[EnsembleMetrics]) -> dict:
        if not group:
            return {"n": 0}
        divs = [m.diversity for m in group]
        brs = [m.coverage_breadth for m in group]
        return {
            "n": len(group),
            "diversity_mean": float(np.mean(divs)),
            "diversity_std": float(np.std(divs)),
            "breadth_mean": float(np.mean(brs)),
            "breadth_std": float(np.std(brs)),
        }

    return {
        "pre_llm_2018_2022": _summarize(pre_llm),
        "post_llm_2023_2024": _summarize(post_llm),
    }


def split_by_subfield(
    metrics: List[EnsembleMetrics],
    papers_df: pd.DataFrame,
) -> dict:
    """Split metrics by journal/subfield."""
    subfield_map = dict(zip(papers_df["paper_id"].astype(str), papers_df["subfield"]))
    journal_map = dict(zip(papers_df["paper_id"].astype(str), papers_df["journal"]))

    by_subfield: Dict[str, List[EnsembleMetrics]] = defaultdict(list)
    by_journal: Dict[str, List[EnsembleMetrics]] = defaultdict(list)

    for m in metrics:
        sf = subfield_map.get(m.paper_id, "unknown")
        jn = journal_map.get(m.paper_id, "unknown")
        by_subfield[sf].append(m)
        by_journal[jn].append(m)

    def _summarize(group: List[EnsembleMetrics]) -> dict:
        if not group:
            return {"n": 0}
        divs = [m.diversity for m in group]
        brs = [m.coverage_breadth for m in group]
        return {
            "n": len(group),
            "diversity_mean": float(np.mean(divs)),
            "diversity_std": float(np.std(divs)),
            "breadth_mean": float(np.mean(brs)),
            "breadth_std": float(np.std(brs)),
        }

    return {
        "by_subfield": {k: _summarize(v) for k, v in by_subfield.items()},
        "by_journal": {k: _summarize(v) for k, v in by_journal.items()},
    }


def check_reviewer_personality(conn, axis_ids: List[str]) -> dict:
    """
    Check if named (non-anonymous) reviewers show consistent axis profiles
    across multiple papers they reviewed.

    Returns per-reviewer stats: mean profile, std across papers, and
    intra-reviewer consistency (mean pairwise cosine similarity).
    """
    reviews_df = conn.execute("""
        SELECT review_id, paper_id, reviewer_name, is_anonymous
        FROM reviews
        WHERE reviewer_type = 'RC' AND round = 1 AND is_anonymous = FALSE
          AND reviewer_name != ''
    """).fetchdf()

    if reviews_df.empty:
        logger.info("No named reviewers found for personality analysis")
        return {"n_named_reviewers": 0, "reviewers": {}}

    all_scores = get_axis_scores(conn)
    review_vectors = _build_review_vectors(all_scores, axis_ids)

    # Group review vectors by reviewer name
    reviewer_profiles: Dict[str, List[np.ndarray]] = defaultdict(list)
    for _, row in reviews_df.iterrows():
        rid = str(row["review_id"])
        name = str(row["reviewer_name"])
        if rid in review_vectors:
            reviewer_profiles[name].append(review_vectors[rid])

    # Only keep reviewers with >= 2 reviews
    multi_review = {k: v for k, v in reviewer_profiles.items() if len(v) >= 2}

    results: Dict[str, dict] = {}
    for name, vecs in multi_review.items():
        stacked = np.stack(vecs)
        mean_profile = stacked.mean(axis=0)
        std_profile = stacked.std(axis=0)

        # Intra-reviewer consistency: mean pairwise cosine similarity
        sims = []
        for v1, v2 in combinations(vecs, 2):
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 0 and n2 > 0:
                sims.append(1.0 - cosine_distance(v1, v2))
            else:
                sims.append(0.0)

        results[name] = {
            "n_reviews": len(vecs),
            "mean_profile": {axis_ids[i]: float(mean_profile[i])
                             for i in range(len(axis_ids))},
            "std_profile": {axis_ids[i]: float(std_profile[i])
                            for i in range(len(axis_ids))},
            "intra_consistency_cosine_sim": float(np.mean(sims)) if sims else 0.0,
        }

    return {
        "n_named_reviewers": len(multi_review),
        "reviewers": results,
    }


# ── Save ─────────────────────────────────────────────────────────────────

def save_metrics(
    aggregate: dict,
    era_split: dict,
    subfield_split: dict,
    personality: dict,
    per_paper: List[dict],
    output_dir: Optional[Path] = None,
) -> None:
    """Save all computed metrics to JSON files."""
    out = output_dir or config.SCORES_DIR
    out.mkdir(parents=True, exist_ok=True)

    files = {
        "human_diversity_aggregate.json": aggregate,
        "human_diversity_by_era.json": era_split,
        "human_diversity_by_subfield.json": subfield_split,
        "reviewer_personality.json": personality,
        "human_diversity_per_paper.json": per_paper,
    }

    for fname, data in files.items():
        path = out / fname
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved {path}")


# ── Main ─────────────────────────────────────────────────────────────────

def main() -> dict:
    """Run the full diversity metrics pipeline."""
    conn = get_connection()

    logger.info("Computing per-paper diversity metrics...")
    metrics, axis_ids = compute_all_paper_metrics(conn)

    if not metrics:
        logger.warning("No metrics computed. Check that Phases 1-3 have been run.")
        conn.close()
        return {}

    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)

    logger.info("Aggregating metrics...")
    aggregate = aggregate_metrics(metrics, axis_ids, papers_df)

    logger.info("Splitting by era...")
    era_split = split_by_era(metrics, papers_df)

    logger.info("Splitting by subfield/journal...")
    subfield_split = split_by_subfield(metrics, papers_df)

    logger.info("Checking reviewer personality signals...")
    personality = check_reviewer_personality(conn, axis_ids)

    # Per-paper records for downstream use
    per_paper = [
        {
            "paper_id": m.paper_id,
            "diversity": m.diversity,
            "coverage_breadth": m.coverage_breadth,
            "coverage": m.coverage,
            "n_reviewers": m.n_reviewers,
        }
        for m in metrics
    ]

    save_metrics(aggregate, era_split, subfield_split, personality, per_paper)

    conn.close()
    logger.info("Diversity metrics pipeline complete.")
    return {
        "aggregate": aggregate,
        "era_split": era_split,
        "subfield_split": subfield_split,
        "personality": personality,
    }


if __name__ == "__main__":
    main()
