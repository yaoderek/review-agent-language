"""
Phase 3 – Axis Scorer

Scores every review on every axis using Claude as LLM-as-Judge.
Each (review, axis) pair receives a score from 0-3 indicating how much
the review engages with that epistemic dimension.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import List, Tuple

from loguru import logger
from tqdm import tqdm

import config
from src.database import get_connection, init_db
from src.models import AxisDefinition, AxisScore, Review


# ── Prompt templates ──────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are analyzing a geoscience peer review to determine how much it "
    "engages with a specific scientific dimension. Be precise and conservative."
)

USER_PROMPT_TEMPLATE = """\
AXIS: {axis_name}
DEFINITION: {axis_definition}
POSITIVE EXAMPLE (score=3): {positive_exemplar}
NEGATIVE EXAMPLE (score=0): {negative_exemplar}

PAPER ABSTRACT: {abstract}
REVIEW TEXT: {review_text}

Score this review on the axis above from 0-3.
Return JSON: {{"score": <0-3>, "reasoning": "<1-2 sentences>", "evidence": "<quoted passage if score>0, else null>"}}"""

# ── Rate-limiter ──────────────────────────────────────────────────────

REQUESTS_PER_MINUTE = 50
_MIN_INTERVAL = 60.0 / REQUESTS_PER_MINUTE
_last_request_time = 0.0


def _rate_limit():
    """Simple token-bucket style rate limiter."""
    global _last_request_time
    now = time.monotonic()
    wait = _MIN_INTERVAL - (now - _last_request_time)
    if wait > 0:
        time.sleep(wait)
    _last_request_time = time.monotonic()


# ── Scoring logic ─────────────────────────────────────────────────────


def _build_user_prompt(
    axis: AxisDefinition,
    abstract: str,
    review_text: str,
) -> str:
    return USER_PROMPT_TEMPLATE.format(
        axis_name=axis.name,
        axis_definition=axis.definition,
        positive_exemplar=axis.positive_exemplar or "(none provided)",
        negative_exemplar=axis.negative_exemplar or "(none provided)",
        abstract=abstract or "(abstract not available)",
        review_text=review_text,
    )


def _parse_response(raw: str) -> dict:
    """Parse the JSON response from Claude, handling markdown fences."""
    text = raw.strip()
    if text.startswith("```"):
        # Strip ```json ... ``` wrappers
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


def score_single(
    client,  # unused; OpenAI via llm_client
    axis: AxisDefinition,
    abstract: str,
    review_text: str,
    *,
    max_retries: int = 3,
) -> dict:
    """Score a single (review, axis) pair via GPT-4o."""
    from src.llm_client import chat, parse_json_response

    user_prompt = _build_user_prompt(axis, abstract, review_text)
    _rate_limit()

    try:
        raw = chat(user_prompt, system=SYSTEM_PROMPT,
                   model=config.SCORER_MODEL, max_tokens=300,
                   temperature=0.0, max_retries=max_retries)
        return _parse_response(raw)
    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        logger.error(f"Score parse failure: {exc}")
        return {"score": 0, "reasoning": f"Parse failure: {exc}", "evidence": None}
    except Exception as exc:
        logger.error(f"API error: {exc}")
        return {"score": 0, "reasoning": f"API error: {exc}", "evidence": None}


# ── DB helpers ────────────────────────────────────────────────────────


def _load_axes(conn) -> List[AxisDefinition]:
    """Load all axis definitions from the database."""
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


def _load_reviews(conn, min_words: int = 0) -> List[Tuple[Review, str]]:
    """Load all RC round-1 reviews with their paper abstracts.

    Returns list of (Review, abstract) tuples.
    """
    df = conn.execute("""
        SELECT r.review_id, r.paper_id, r.reviewer_number, r.reviewer_type,
               r.text, r.word_count, r.date, r.round, r.is_anonymous, r.reviewer_name,
               p.abstract
        FROM reviews r
        JOIN papers p ON r.paper_id = p.paper_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        ORDER BY r.paper_id, r.reviewer_number
    """).fetchdf()

    results = []
    for _, row in df.iterrows():
        review = Review(
            review_id=row["review_id"],
            paper_id=row["paper_id"],
            reviewer_number=int(row["reviewer_number"]),
            reviewer_type=row["reviewer_type"],
            text=row["text"],
            word_count=int(row["word_count"]),
            date=row.get("date", ""),
            round=int(row["round"]),
            is_anonymous=bool(row.get("is_anonymous", True)),
            reviewer_name=row.get("reviewer_name", ""),
        )
        if min_words > 0 and review.word_count < min_words:
            continue
        results.append((review, row["abstract"]))
    return results


def _get_existing_scores(conn) -> set:
    """Return set of (review_id, axis_id) pairs already scored."""
    df = conn.execute(
        "SELECT review_id, axis_id FROM review_axis_scores"
    ).fetchdf()
    return set(zip(df["review_id"], df["axis_id"]))


def _store_score(conn, review_id: str, axis_id: str, result: dict):
    """Insert a score into the database."""
    conn.execute("""
        INSERT OR REPLACE INTO review_axis_scores
        (review_id, axis_id, score, reasoning, evidence, model_used)
        VALUES (?, ?, ?, ?, ?, ?)
    """, [
        review_id,
        axis_id,
        result["score"],
        result["reasoning"],
        result.get("evidence") or "",
        config.SCORER_MODEL,
    ])


# ── Async batch scoring ───────────────────────────────────────────────

CONCURRENCY = 1  # concurrent GPT-4o requests
COMMIT_EVERY = 50  # write to DB every N completions


async def _score_pair_async(review, abstract, axis, semaphore) -> dict:
    """Score one (review, axis) pair asynchronously."""
    from src.llm_client import achat, parse_json_response
    user_prompt = _build_user_prompt(axis, abstract, review.text)
    async with semaphore:
        try:
            raw = await achat(user_prompt, system=SYSTEM_PROMPT,
                              model=config.SCORER_MODEL, max_tokens=300,
                              temperature=0.0)
            return {**_parse_response(raw), "review_id": review.review_id,
                    "axis_id": axis.axis_id, "ok": True}
        except Exception as exc:
            logger.warning(f"Score failed {review.review_id} × {axis.axis_id}: {exc}")
            return {"score": 0, "reasoning": f"Error: {exc}", "evidence": None,
                    "review_id": review.review_id, "axis_id": axis.axis_id, "ok": False}


async def _score_all_async(conn, work):
    """Score all (review, abstract, axis) triples concurrently."""
    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks = [_score_pair_async(review, abstract, axis, semaphore)
             for review, abstract, axis in work]

    scored = errors = 0
    pbar = tqdm(total=len(tasks), desc="Scoring (review × axis)", unit="pair")
    pending = [asyncio.ensure_future(t) for t in tasks]

    for fut in asyncio.as_completed(pending):
        result = await fut
        _store_score(conn, result["review_id"], result["axis_id"], result)
        if result["ok"]:
            scored += 1
        else:
            errors += 1
        pbar.update(1)
        pbar.set_postfix(scored=scored, errors=errors)
        # Periodic checkpoint
        if (scored + errors) % COMMIT_EVERY == 0:
            logger.debug(f"Checkpoint: {scored} scored, {errors} errors")

    pbar.close()
    logger.info(f"Scoring complete: {scored} scored, {errors} errors")


# ── Batch scoring ─────────────────────────────────────────────────────


def score_all_reviews(
    conn=None,
    *,
    min_words: int = 0,
    dry_run: bool = False,
):
    """Score every (review, axis) pair that hasn't been scored yet.

    Args:
        conn: DuckDB connection. Created if None.
        min_words: Skip reviews shorter than this.
        dry_run: If True, just count work without calling the API.
    """
    if conn is None:
        conn = get_connection()
        init_db(conn)

    axes = _load_axes(conn)
    if not axes:
        logger.error("No axes found in database. Run Phase 2 first.")
        return

    reviews = _load_reviews(conn, min_words=min_words)
    if not reviews:
        logger.error("No reviews found in database. Run Phase 1 first.")
        return

    existing = _get_existing_scores(conn)
    logger.info(
        f"Loaded {len(reviews)} reviews, {len(axes)} axes, "
        f"{len(existing)} existing scores"
    )

    # Build work queue: only pairs not yet scored
    work: List[Tuple[Review, str, AxisDefinition]] = []
    for review, abstract in reviews:
        for axis in axes:
            if (review.review_id, axis.axis_id) not in existing:
                work.append((review, abstract, axis))

    logger.info(f"{len(work)} scoring tasks to process")
    if dry_run:
        logger.info("Dry run — exiting without scoring")
        return

    if not work:
        logger.info("All reviews already scored. Nothing to do.")
        return

    asyncio.run(_score_all_async(conn, work))


# ── CLI entry point ───────────────────────────────────────────────────


def main():
    """Score all reviews on all axes."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Score reviews on epistemic axes using Claude"
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=config.MIN_REVIEW_WORDS,
        help="Minimum review word count (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count work without calling the API",
    )
    args = parser.parse_args()

    conn = get_connection()
    init_db(conn)

    score_all_reviews(conn, min_words=args.min_words, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
