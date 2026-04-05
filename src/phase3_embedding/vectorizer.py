"""
Phase 3 – Vectorizer

Converts scored reviews into vectors in the axis space, computes
ensemble metrics (coverage, diversity, coverage_breadth) per paper,
and persists results to DB and numpy files.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm

import config
from src.database import get_connection, init_db
from src.models import EnsembleMetrics, ReviewVector


# ── Vector construction ───────────────────────────────────────────────


def _load_axis_ids(conn) -> List[str]:
    """Return ordered list of axis IDs from the database."""
    df = conn.execute("SELECT axis_id FROM axes ORDER BY axis_id").fetchdf()
    return df["axis_id"].tolist()


def build_review_vector(
    conn,
    review_id: str,
    axis_ids: List[str],
) -> Optional[ReviewVector]:
    """Build a ReviewVector for a single review.

    Returns None if the review has no scores in the DB.
    """
    df = conn.execute(
        "SELECT axis_id, score FROM review_axis_scores WHERE review_id = ? ORDER BY axis_id",
        [review_id],
    ).fetchdf()

    if df.empty:
        return None

    score_map: Dict[str, float] = dict(zip(df["axis_id"], df["score"]))

    # Build ordered score list matching axis_ids
    scores = [float(score_map.get(aid, 0.0)) for aid in axis_ids]

    # Look up review metadata
    meta = conn.execute(
        "SELECT paper_id, reviewer_type FROM reviews WHERE review_id = ?",
        [review_id],
    ).fetchone()

    if meta is None:
        # Try llm_reviews table
        meta = conn.execute(
            "SELECT paper_id, model_name FROM llm_reviews WHERE review_id = ?",
            [review_id],
        ).fetchone()
        if meta is None:
            logger.warning(f"Review {review_id} not found in reviews or llm_reviews")
            return None
        paper_id, model_name = meta
        return ReviewVector(
            review_id=review_id,
            paper_id=paper_id,
            reviewer_type="llm",
            model_name=model_name,
            scores=scores,
        )

    paper_id, reviewer_type = meta
    return ReviewVector(
        review_id=review_id,
        paper_id=paper_id,
        reviewer_type="human" if reviewer_type == "RC" else reviewer_type,
        scores=scores,
    )


# ── Ensemble metrics ─────────────────────────────────────────────────


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance between two vectors (1 - cosine similarity).

    Returns 1.0 if either vector is zero.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (norm_a * norm_b))


def compute_ensemble_metrics(
    vectors: List[ReviewVector],
    paper_id: str,
    reviewer_type: str,
) -> EnsembleMetrics:
    """Compute coverage, diversity, and breadth for a set of review vectors.

    Args:
        vectors: List of ReviewVector objects for the same paper and reviewer_type.
        paper_id: The paper these reviews belong to.
        reviewer_type: "human" or "llm".

    Returns:
        EnsembleMetrics dataclass.
    """
    if not vectors:
        return EnsembleMetrics(
            paper_id=paper_id,
            reviewer_type=reviewer_type,
            coverage=[],
            diversity=0.0,
            coverage_breadth=0,
            n_reviewers=0,
        )

    arrays = [v.as_array() for v in vectors]
    stacked = np.stack(arrays)  # shape: (n_reviewers, n_axes)

    # Coverage: max score per axis across reviewers
    coverage = stacked.max(axis=0).tolist()

    # Coverage breadth: number of axes with max score >= 2
    coverage_breadth = int(np.sum(stacked.max(axis=0) >= 2))

    # Diversity: mean pairwise cosine distance
    n = len(arrays)
    if n < 2:
        diversity = 0.0
    else:
        distances = []
        for i in range(n):
            for j in range(i + 1, n):
                distances.append(cosine_distance(arrays[i], arrays[j]))
        diversity = float(np.mean(distances))

    return EnsembleMetrics(
        paper_id=paper_id,
        reviewer_type=reviewer_type,
        coverage=coverage,
        diversity=diversity,
        coverage_breadth=coverage_breadth,
        n_reviewers=n,
    )


# ── DB persistence ───────────────────────────────────────────────────


def store_ensemble_metrics(conn, metrics: EnsembleMetrics):
    """Store ensemble metrics in the database."""
    conn.execute("""
        INSERT OR REPLACE INTO ensemble_metrics
        (paper_id, reviewer_type, coverage, diversity, coverage_breadth, n_reviewers)
        VALUES (?, ?, ?, ?, ?, ?)
    """, [
        metrics.paper_id,
        metrics.reviewer_type,
        json.dumps(metrics.coverage),
        metrics.diversity,
        metrics.coverage_breadth,
        metrics.n_reviewers,
    ])


# ── Batch processing ─────────────────────────────────────────────────


def vectorize_all(
    conn=None,
    *,
    save_embeddings: bool = True,
    reviewer_type: str = "human",
):
    """Build vectors and ensemble metrics for all scored reviews.

    Args:
        conn: DuckDB connection. Created if None.
        save_embeddings: If True, save numpy arrays to disk.
        reviewer_type: "human" or "llm".
    """
    if conn is None:
        conn = get_connection()
        init_db(conn)

    axis_ids = _load_axis_ids(conn)
    if not axis_ids:
        logger.error("No axes found in database. Run Phase 2 first.")
        return

    logger.info(f"Loaded {len(axis_ids)} axes: {axis_ids}")

    # Determine which table to query for reviews
    if reviewer_type == "human":
        review_df = conn.execute("""
            SELECT DISTINCT r.review_id, r.paper_id
            FROM reviews r
            JOIN review_axis_scores s ON r.review_id = s.review_id
            WHERE r.reviewer_type = 'RC' AND r.round = 1
            ORDER BY r.paper_id, r.review_id
        """).fetchdf()
    else:
        review_df = conn.execute("""
            SELECT DISTINCT lr.review_id, lr.paper_id
            FROM llm_reviews lr
            JOIN review_axis_scores s ON lr.review_id = s.review_id
            ORDER BY lr.paper_id, lr.review_id
        """).fetchdf()

    if review_df.empty:
        logger.error(f"No scored {reviewer_type} reviews found.")
        return

    logger.info(f"Building vectors for {len(review_df)} {reviewer_type} reviews")

    # Build all vectors
    vectors: List[ReviewVector] = []
    for _, row in tqdm(
        review_df.iterrows(),
        total=len(review_df),
        desc="Building vectors",
        unit="review",
    ):
        vec = build_review_vector(conn, row["review_id"], axis_ids)
        if vec is not None:
            vectors.append(vec)

    logger.info(f"Built {len(vectors)} review vectors")

    # Group by paper_id for ensemble metrics
    paper_vectors: Dict[str, List[ReviewVector]] = {}
    for v in vectors:
        paper_vectors.setdefault(v.paper_id, []).append(v)

    # Compute and store ensemble metrics
    all_metrics: List[EnsembleMetrics] = []
    for paper_id, pvecs in tqdm(
        paper_vectors.items(),
        desc="Computing ensemble metrics",
        unit="paper",
    ):
        metrics = compute_ensemble_metrics(pvecs, paper_id, reviewer_type)
        store_ensemble_metrics(conn, metrics)
        all_metrics.append(metrics)

    logger.info(
        f"Stored ensemble metrics for {len(all_metrics)} papers "
        f"(avg diversity: {np.mean([m.diversity for m in all_metrics]):.3f}, "
        f"avg breadth: {np.mean([m.coverage_breadth for m in all_metrics]):.1f})"
    )

    # Save numpy embeddings to disk
    if save_embeddings and vectors:
        _save_embeddings(vectors, axis_ids, reviewer_type)


def _save_embeddings(
    vectors: List[ReviewVector],
    axis_ids: List[str],
    reviewer_type: str,
):
    """Save vectors as numpy arrays and metadata JSON."""
    out_dir: Path = config.EMBEDDINGS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build matrix: rows = reviews, cols = axes
    review_ids = [v.review_id for v in vectors]
    paper_ids = [v.paper_id for v in vectors]
    matrix = np.array([v.scores for v in vectors])  # (n_reviews, n_axes)

    prefix = f"{reviewer_type}_reviews"
    np.save(out_dir / f"{prefix}_matrix.npy", matrix)

    metadata = {
        "axis_ids": axis_ids,
        "review_ids": review_ids,
        "paper_ids": paper_ids,
        "reviewer_type": reviewer_type,
        "shape": list(matrix.shape),
    }
    with open(out_dir / f"{prefix}_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        f"Saved {prefix}_matrix.npy {matrix.shape} and metadata to {out_dir}"
    )


# ── CLI entry point ───────────────────────────────────────────────────


def main():
    """Vectorize all scored reviews and compute ensemble metrics."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert axis scores to review vectors and ensemble metrics"
    )
    parser.add_argument(
        "--reviewer-type",
        choices=["human", "llm"],
        default="human",
        help="Which review type to vectorize (default: human)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving numpy embeddings to disk",
    )
    args = parser.parse_args()

    conn = get_connection()
    init_db(conn)

    vectorize_all(
        conn,
        save_embeddings=not args.no_save,
        reviewer_type=args.reviewer_type,
    )


if __name__ == "__main__":
    main()
