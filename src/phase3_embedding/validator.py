"""
Phase 3 – Validator

Validates scoring quality via:
1. Inter-rater reliability: scores a sample with two prompt variants,
   computes Cohen's Kappa per axis.
2. Internal consistency: checks that within-paper variance < between-paper
   variance per axis (for papers with 3+ reviewers).
3. Exports a structured validation report to JSON.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import anthropic
import numpy as np
from loguru import logger
from tqdm import tqdm

import config
from src.database import get_connection, init_db
from src.models import AxisDefinition


# ── Alternate prompt for inter-rater reliability ──────────────────────

SYSTEM_PROMPT_ALT = (
    "You are an expert geoscience reviewer evaluating how strongly a "
    "peer review addresses a particular epistemic axis. Score conservatively."
)

USER_PROMPT_ALT = """\
Epistemic Axis: {axis_name}
Axis Description: {axis_definition}

Example of strong engagement (score 3): {positive_exemplar}
Example of no engagement (score 0): {negative_exemplar}

Abstract of the paper being reviewed:
{abstract}

Full review text:
{review_text}

On a scale of 0 to 3, how much does this review engage with the axis above?
0 = not raised at all
1 = mentioned briefly or tangentially
2 = substantive concern or discussion
3 = central focus of the review

Respond ONLY with JSON: {{"score": <int 0-3>, "reasoning": "<brief justification>", "evidence": "<quote if score>0, else null>"}}"""

# Rate limiting
REQUESTS_PER_MINUTE = 50
_MIN_INTERVAL = 60.0 / REQUESTS_PER_MINUTE
_last_request_time = 0.0


def _rate_limit():
    global _last_request_time
    now = time.monotonic()
    wait = _MIN_INTERVAL - (now - _last_request_time)
    if wait > 0:
        time.sleep(wait)
    _last_request_time = time.monotonic()


# ── Helpers ───────────────────────────────────────────────────────────


def _load_axes(conn) -> List[AxisDefinition]:
    df = conn.execute("SELECT * FROM axes ORDER BY axis_id").fetchdf()
    axes = []
    for _, row in df.iterrows():
        axes.append(AxisDefinition(
            axis_id=row["axis_id"],
            name=row["name"],
            definition=row["definition"],
            high_score_description=row["high_score_description"],
            low_score_description=row["low_score_description"],
            positive_exemplar=row.get("positive_exemplar", ""),
            negative_exemplar=row.get("negative_exemplar", ""),
            cluster_id=int(row.get("cluster_id", -1)),
        ))
    return axes


def _parse_response(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    result = json.loads(text)
    score = int(result["score"])
    if score < 0 or score > 3:
        raise ValueError(f"Score {score} out of range 0-3")
    return {
        "score": score,
        "reasoning": str(result.get("reasoning", "")),
        "evidence": result.get("evidence"),
    }


def _score_with_alt_prompt(
    client: anthropic.Anthropic,
    axis: AxisDefinition,
    abstract: str,
    review_text: str,
    max_retries: int = 3,
) -> Optional[int]:
    """Score using the alternate prompt variant. Returns score or None on failure."""
    user_prompt = USER_PROMPT_ALT.format(
        axis_name=axis.name,
        axis_definition=axis.definition,
        positive_exemplar=axis.positive_exemplar or "(none provided)",
        negative_exemplar=axis.negative_exemplar or "(none provided)",
        abstract=abstract or "(abstract not available)",
        review_text=review_text,
    )

    for attempt in range(max_retries):
        _rate_limit()
        try:
            response = client.messages.create(
                model=config.SCORER_MODEL,
                max_tokens=300,
                system=SYSTEM_PROMPT_ALT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = response.content[0].text
            parsed = _parse_response(raw)
            return parsed["score"]
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning(f"Alt-prompt parse error attempt {attempt + 1}: {exc}")
        except anthropic.RateLimitError:
            time.sleep(2 ** (attempt + 1))
        except anthropic.APIError as exc:
            logger.error(f"API error: {exc}")
            if attempt == max_retries - 1:
                return None
            time.sleep(2)

    return None


# ── Cohen's Kappa ─────────────────────────────────────────────────────


def cohens_kappa(ratings1: List[int], ratings2: List[int], k: int = 4) -> float:
    """Compute Cohen's Kappa for two lists of ordinal ratings.

    Args:
        ratings1: Scores from rater 1 (values 0..k-1).
        ratings2: Scores from rater 2 (values 0..k-1).
        k: Number of categories (default 4 for scores 0-3).

    Returns:
        Kappa statistic. Returns 0.0 if undefined.
    """
    n = len(ratings1)
    if n == 0:
        return 0.0

    # Build confusion matrix
    matrix = np.zeros((k, k), dtype=float)
    for r1, r2 in zip(ratings1, ratings2):
        matrix[r1][r2] += 1

    # Observed agreement
    p_o = np.trace(matrix) / n

    # Expected agreement
    row_sums = matrix.sum(axis=1) / n
    col_sums = matrix.sum(axis=0) / n
    p_e = float(np.dot(row_sums, col_sums))

    if p_e >= 1.0:
        return 1.0 if p_o >= 1.0 else 0.0

    return float((p_o - p_e) / (1.0 - p_e))


# ── Inter-rater reliability ──────────────────────────────────────────


def inter_rater_reliability(
    conn,
    sample_size: int = 50,
    seed: int = 42,
) -> Dict[str, float]:
    """Score a sample of reviews with an alternate prompt and compute kappa.

    Args:
        conn: DuckDB connection.
        sample_size: Number of reviews to re-score.
        seed: Random seed for reproducibility.

    Returns:
        Dict mapping axis_id -> Cohen's Kappa.
    """
    axes = _load_axes(conn)
    if not axes:
        logger.error("No axes found.")
        return {}

    # Get reviews that already have scores
    scored_df = conn.execute("""
        SELECT DISTINCT s.review_id, r.text AS review_text, p.abstract
        FROM review_axis_scores s
        JOIN reviews r ON s.review_id = r.review_id
        JOIN papers p ON r.paper_id = p.paper_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
    """).fetchdf()

    if scored_df.empty:
        logger.error("No scored reviews found for inter-rater check.")
        return {}

    # Sample reviews
    random.seed(seed)
    review_ids = scored_df["review_id"].unique().tolist()
    sample_ids = random.sample(review_ids, min(sample_size, len(review_ids)))
    sample_df = scored_df[scored_df["review_id"].isin(sample_ids)]

    logger.info(
        f"Inter-rater reliability: re-scoring {len(sample_ids)} reviews "
        f"on {len(axes)} axes with alternate prompt"
    )

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # Collect original and alternate scores per axis
    original_scores: Dict[str, List[int]] = {a.axis_id: [] for a in axes}
    alt_scores: Dict[str, List[int]] = {a.axis_id: [] for a in axes}

    for _, row in tqdm(
        sample_df.iterrows(),
        total=len(sample_df),
        desc="Re-scoring sample",
        unit="review",
    ):
        review_id = row["review_id"]
        review_text = row["review_text"]
        abstract = row["abstract"]

        # Get original scores for this review
        orig_df = conn.execute(
            "SELECT axis_id, score FROM review_axis_scores WHERE review_id = ?",
            [review_id],
        ).fetchdf()
        orig_map = dict(zip(orig_df["axis_id"], orig_df["score"].astype(int)))

        for axis in axes:
            orig_score = orig_map.get(axis.axis_id)
            if orig_score is None:
                continue

            alt_score = _score_with_alt_prompt(
                client, axis, abstract, review_text
            )
            if alt_score is not None:
                original_scores[axis.axis_id].append(orig_score)
                alt_scores[axis.axis_id].append(alt_score)

    # Compute kappa per axis
    kappas: Dict[str, float] = {}
    for axis in axes:
        if original_scores[axis.axis_id]:
            k = cohens_kappa(
                original_scores[axis.axis_id],
                alt_scores[axis.axis_id],
            )
            kappas[axis.axis_id] = round(k, 4)
            logger.info(
                f"  {axis.axis_id} ({axis.name}): kappa = {k:.4f} "
                f"(n={len(original_scores[axis.axis_id])})"
            )
        else:
            kappas[axis.axis_id] = float("nan")

    return kappas


# ── Internal consistency ──────────────────────────────────────────────


def internal_consistency(conn) -> Dict[str, dict]:
    """Check within-paper vs between-paper variance per axis.

    For papers with 3+ reviewers, the within-paper variance on each axis
    should be lower than the between-paper variance, indicating the axis
    captures genuine paper-level properties rather than noise.

    Returns:
        Dict mapping axis_id -> {within_var, between_var, ratio, passes}.
    """
    axes_df = conn.execute("SELECT axis_id FROM axes ORDER BY axis_id").fetchdf()
    axis_ids = axes_df["axis_id"].tolist()

    if not axis_ids:
        logger.error("No axes found.")
        return {}

    # Find papers with 3+ scored reviewers
    papers_df = conn.execute("""
        SELECT r.paper_id, COUNT(DISTINCT r.review_id) as n_reviewers
        FROM reviews r
        JOIN review_axis_scores s ON r.review_id = s.review_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        GROUP BY r.paper_id
        HAVING n_reviewers >= 3
    """).fetchdf()

    if papers_df.empty:
        logger.warning("No papers with 3+ scored reviewers for consistency check.")
        return {}

    paper_ids = papers_df["paper_id"].tolist()
    logger.info(
        f"Internal consistency check: {len(paper_ids)} papers with 3+ reviewers"
    )

    # Load all relevant scores
    all_scores_df = conn.execute("""
        SELECT s.review_id, r.paper_id, s.axis_id, s.score
        FROM review_axis_scores s
        JOIN reviews r ON s.review_id = r.review_id
        WHERE r.paper_id IN (SELECT UNNEST(?::VARCHAR[]))
          AND r.reviewer_type = 'RC' AND r.round = 1
    """, [paper_ids]).fetchdf()

    results: Dict[str, dict] = {}

    for axis_id in axis_ids:
        axis_scores = all_scores_df[all_scores_df["axis_id"] == axis_id]
        if axis_scores.empty:
            results[axis_id] = {
                "within_var": float("nan"),
                "between_var": float("nan"),
                "ratio": float("nan"),
                "passes": False,
            }
            continue

        # Compute within-paper variance (average variance of scores within each paper)
        within_vars = []
        paper_means = []
        for pid in paper_ids:
            paper_scores = axis_scores[
                axis_scores["paper_id"] == pid
            ]["score"].values
            if len(paper_scores) >= 2:
                within_vars.append(float(np.var(paper_scores, ddof=0)))
                paper_means.append(float(np.mean(paper_scores)))

        if not within_vars:
            results[axis_id] = {
                "within_var": float("nan"),
                "between_var": float("nan"),
                "ratio": float("nan"),
                "passes": False,
            }
            continue

        within_var = float(np.mean(within_vars))
        between_var = float(np.var(paper_means, ddof=0))

        ratio = within_var / between_var if between_var > 0 else float("inf")
        passes = within_var < between_var

        results[axis_id] = {
            "within_var": round(within_var, 4),
            "between_var": round(between_var, 4),
            "ratio": round(ratio, 4),
            "passes": passes,
        }

        status = "PASS" if passes else "FAIL"
        logger.info(
            f"  {axis_id}: within={within_var:.4f} between={between_var:.4f} "
            f"ratio={ratio:.4f} [{status}]"
        )

    return results


# ── Report generation ─────────────────────────────────────────────────


def generate_validation_report(
    conn=None,
    *,
    sample_size: int = 50,
    output_path: Optional[Path] = None,
    skip_irr: bool = False,
) -> dict:
    """Run all validations and produce a JSON report.

    Args:
        conn: DuckDB connection.
        sample_size: Number of reviews for inter-rater check.
        output_path: Where to save the JSON report.
        skip_irr: If True, skip the inter-rater reliability check
                  (useful when no API key is available).

    Returns:
        The validation report dict.
    """
    if conn is None:
        conn = get_connection()
        init_db(conn)

    report: dict = {
        "phase": "phase3_validation",
        "description": "Validation of axis scoring quality",
    }

    # 1. Inter-rater reliability
    if skip_irr:
        logger.info("Skipping inter-rater reliability (--skip-irr flag)")
        report["inter_rater_reliability"] = {"skipped": True}
    else:
        logger.info("=== Inter-rater Reliability ===")
        kappas = inter_rater_reliability(conn, sample_size=sample_size)
        valid_kappas = [v for v in kappas.values() if not np.isnan(v)]
        report["inter_rater_reliability"] = {
            "per_axis_kappa": kappas,
            "mean_kappa": round(float(np.mean(valid_kappas)), 4) if valid_kappas else None,
            "n_axes": len(kappas),
            "sample_size": sample_size,
        }

    # 2. Internal consistency
    logger.info("=== Internal Consistency ===")
    consistency = internal_consistency(conn)
    n_passing = sum(1 for v in consistency.values() if v.get("passes", False))
    report["internal_consistency"] = {
        "per_axis": consistency,
        "n_axes_passing": n_passing,
        "n_axes_total": len(consistency),
        "pass_rate": round(n_passing / len(consistency), 4) if consistency else 0.0,
    }

    # 3. Score distribution summary
    logger.info("=== Score Distribution ===")
    dist_df = conn.execute("""
        SELECT axis_id,
               COUNT(*) as n,
               AVG(score) as mean_score,
               STDDEV(score) as std_score,
               SUM(CASE WHEN score = 0 THEN 1 ELSE 0 END) as n_zero,
               SUM(CASE WHEN score = 3 THEN 1 ELSE 0 END) as n_three
        FROM review_axis_scores
        GROUP BY axis_id
        ORDER BY axis_id
    """).fetchdf()

    score_dist = {}
    for _, row in dist_df.iterrows():
        axis_id = row["axis_id"]
        score_dist[axis_id] = {
            "n": int(row["n"]),
            "mean": round(float(row["mean_score"]), 3),
            "std": round(float(row["std_score"]), 3) if row["std_score"] is not None else 0.0,
            "pct_zero": round(int(row["n_zero"]) / int(row["n"]) * 100, 1),
            "pct_three": round(int(row["n_three"]) / int(row["n"]) * 100, 1),
        }
    report["score_distribution"] = score_dist

    # Save report
    if output_path is None:
        output_path = config.SCORES_DIR / "validation_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Validation report saved to {output_path}")
    return report


# ── CLI entry point ───────────────────────────────────────────────────


def main():
    """Run scoring validation and generate a report."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate Phase 3 axis scoring quality"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Number of reviews for inter-rater reliability (default: 50)",
    )
    parser.add_argument(
        "--skip-irr",
        action="store_true",
        help="Skip inter-rater reliability check (no API calls)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path for validation report JSON",
    )
    args = parser.parse_args()

    conn = get_connection()
    init_db(conn)

    output_path = Path(args.output) if args.output else None

    report = generate_validation_report(
        conn,
        sample_size=args.sample_size,
        output_path=output_path,
        skip_irr=args.skip_irr,
    )

    # Print summary
    if "inter_rater_reliability" in report and not report["inter_rater_reliability"].get("skipped"):
        irr = report["inter_rater_reliability"]
        logger.info(f"Mean Kappa: {irr.get('mean_kappa', 'N/A')}")

    ic = report["internal_consistency"]
    logger.info(
        f"Internal consistency: {ic['n_axes_passing']}/{ic['n_axes_total']} "
        f"axes pass ({ic['pass_rate'] * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
