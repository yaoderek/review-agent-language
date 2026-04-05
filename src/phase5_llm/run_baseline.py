"""
Phase 5 -- Run LLM reviewer baselines.

Generates synthetic peer reviews for each paper in the dataset using one or
more LLM models (Claude Sonnet, optionally GPT-4o).  Reviews are stored in
the ``llm_reviews`` table, scored on the axis rubric (reusing the Phase 3
scorer), and ensemble metrics are computed (matching Phase 4 for humans).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anthropic
import numpy as np
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src.database import get_connection, init_db, get_papers_with_reviews
from src.models import AxisScore, EnsembleMetrics, ReviewVector
from src.phase5_llm.reviewer_prompts import build_review_prompt, PromptVariant

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BATCH_SIZE = 3  # concurrent API calls
MAX_RETRIES = 3
LLM_REVIEW_CACHE_DIR = config.OUTPUTS_DIR / "llm_review_cache"


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_key(paper_id: str, model: str, run_index: int) -> str:
    safe_pid = paper_id.replace("/", "_")
    safe_model = model.replace("/", "_")
    return f"{safe_pid}__{safe_model}__run{run_index}"


def _cache_path(paper_id: str, model: str, run_index: int) -> Path:
    return LLM_REVIEW_CACHE_DIR / f"{_cache_key(paper_id, model, run_index)}.json"


def _is_cached(paper_id: str, model: str, run_index: int) -> bool:
    return _cache_path(paper_id, model, run_index).exists()


def _save_cache(paper_id: str, model: str, run_index: int, data: Dict[str, Any]) -> None:
    LLM_REVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(paper_id, model, run_index).write_text(json.dumps(data, indent=2))


def _load_cache(paper_id: str, model: str, run_index: int) -> Optional[Dict[str, Any]]:
    p = _cache_path(paper_id, model, run_index)
    if p.exists():
        return json.loads(p.read_text())
    return None


# ---------------------------------------------------------------------------
# Review generation -- Anthropic
# ---------------------------------------------------------------------------

async def _generate_review_anthropic(
    client: anthropic.AsyncAnthropic,
    paper_id: str,
    title: str,
    abstract: str,
    full_text: Optional[str],
    model: str,
    temperature: float,
    run_index: int,
    variant: PromptVariant = "broad",
) -> Dict[str, Any]:
    """Generate a single review using an Anthropic model."""
    messages = build_review_prompt(title, abstract, full_text, variant=variant)
    system_msg = messages[0]["content"]
    user_msg = messages[1]["content"]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=4096,
                temperature=temperature,
                system=system_msg,
                messages=[{"role": "user", "content": user_msg}],
            )
            review_text = response.content[0].text
            return {
                "paper_id": paper_id,
                "model_name": model,
                "temperature": temperature,
                "run_index": run_index,
                "text": review_text,
                "word_count": len(review_text.split()),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "variant": variant,
            }
        except anthropic.RateLimitError:
            wait = 2 ** attempt
            logger.warning("Rate limited (Anthropic), backing off {}s", wait)
            await asyncio.sleep(wait)
        except anthropic.APIError as exc:
            logger.error("Anthropic API error for {} run {}: {}", paper_id, run_index, exc)
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(2 ** attempt)

    raise RuntimeError(f"Failed to generate review for {paper_id} run {run_index}")


# ---------------------------------------------------------------------------
# Review generation -- OpenAI (optional)
# ---------------------------------------------------------------------------

async def _generate_review_openai(
    paper_id: str,
    title: str,
    abstract: str,
    full_text: Optional[str],
    model: str,
    temperature: float,
    run_index: int,
    variant: PromptVariant = "broad",
) -> Dict[str, Any]:
    """Generate a single review using an OpenAI model."""
    try:
        import openai
    except ImportError:
        raise RuntimeError("openai package not installed")

    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")

    messages = build_review_prompt(title, abstract, full_text, variant=variant)
    client = openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                max_tokens=4096,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": messages[0]["content"]},
                    {"role": "user", "content": messages[1]["content"]},
                ],
            )
            review_text = response.choices[0].message.content
            return {
                "paper_id": paper_id,
                "model_name": model,
                "temperature": temperature,
                "run_index": run_index,
                "text": review_text,
                "word_count": len(review_text.split()),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "variant": variant,
            }
        except Exception as exc:
            logger.error("OpenAI API error for {} run {}: {}", paper_id, run_index, exc)
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(2 ** attempt)

    raise RuntimeError(f"Failed to generate review for {paper_id} run {run_index}")


# ---------------------------------------------------------------------------
# Dispatch to appropriate backend
# ---------------------------------------------------------------------------

async def generate_review(
    anthropic_client: Optional[anthropic.AsyncAnthropic],
    paper_id: str,
    title: str,
    abstract: str,
    full_text: Optional[str],
    model: str,
    temperature: float,
    run_index: int,
    variant: PromptVariant = "broad",
) -> Dict[str, Any]:
    """Generate a review, dispatching to the right API based on model name."""
    # Check cache first
    if _is_cached(paper_id, model, run_index):
        logger.debug("Cache hit: {} {} run {}", paper_id, model, run_index)
        return _load_cache(paper_id, model, run_index)

    if "claude" in model or "sonnet" in model or "opus" in model or "haiku" in model:
        if anthropic_client is None:
            raise RuntimeError("Anthropic client required for Claude models")
        result = await _generate_review_anthropic(
            anthropic_client, paper_id, title, abstract, full_text,
            model, temperature, run_index, variant,
        )
    elif "gpt" in model or "o1" in model or "o3" in model:
        result = await _generate_review_openai(
            paper_id, title, abstract, full_text,
            model, temperature, run_index, variant,
        )
    else:
        raise ValueError(f"Unknown model family: {model}")

    _save_cache(paper_id, model, run_index, result)
    return result


# ---------------------------------------------------------------------------
# Store LLM review in database
# ---------------------------------------------------------------------------

def store_llm_review(conn, review_data: Dict[str, Any]) -> str:
    """Insert an LLM-generated review into the llm_reviews table.

    Returns the generated review_id.
    """
    review_id = (
        f"llm-{review_data['paper_id']}-{review_data['model_name']}"
        f"-run{review_data['run_index']}"
    )
    conn.execute("""
        INSERT OR REPLACE INTO llm_reviews
        (review_id, paper_id, model_name, temperature, run_index, text, word_count)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, [
        review_id,
        review_data["paper_id"],
        review_data["model_name"],
        review_data["temperature"],
        review_data["run_index"],
        review_data["text"],
        review_data["word_count"],
    ])
    return review_id


# ---------------------------------------------------------------------------
# Axis scoring (reuse Phase 3 scorer logic)
# ---------------------------------------------------------------------------

def _parse_json_response(raw: str) -> Any:
    """Parse a JSON response, stripping markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


AXIS_SCORING_SYSTEM_PROMPT = """\
You are an expert at evaluating geoscience peer reviews against a rubric of \
epistemic axes.  For each axis you assign a score from 0 to 3:

  0 = absent -- the review does not address this axis at all.
  1 = brief  -- the review mentions this axis only in passing.
  2 = substantive -- the review devotes meaningful discussion to this axis.
  3 = central -- this axis is a major focus of the review.

You will receive a review text and a list of axes with definitions."""

AXIS_SCORING_USER_TEMPLATE = """\
## Axes
{axes_block}

## Review
{review_text}

Score each axis.  Return ONLY a JSON object mapping axis_id to \
{{"score": int, "reasoning": str, "evidence": str}}.  \
No markdown fences, no commentary."""


async def score_review_on_axes(
    client,  # unused; OpenAI via llm_client
    review_text: str,
    axes: List[Dict[str, str]],
    model: str = config.SCORER_MODEL,
) -> Dict[str, Dict[str, Any]]:
    """Score a review on all axes using GPT-4o."""
    from src.llm_client import achat, parse_json_response

    axes_block = "\n".join(
        f"- **{ax['axis_id']}** ({ax['name']}): {ax['definition']}  "
        f"Score 3 = {ax.get('high_score_description', 'central focus')}.  "
        f"Score 0 = {ax.get('low_score_description', 'absent')}."
        for ax in axes
    )
    user_msg = AXIS_SCORING_USER_TEMPLATE.format(
        axes_block=axes_block, review_text=review_text,
    )

    raw = await achat(user_msg, system=AXIS_SCORING_SYSTEM_PROMPT,
                      model=model, max_tokens=2048, temperature=0.0)
    return parse_json_response(raw)


def store_axis_scores(conn, review_id: str, scores: Dict[str, Dict[str, Any]],
                      model: str = config.SCORER_MODEL) -> None:
    """Insert axis scores into review_axis_scores table."""
    for axis_id, score_data in scores.items():
        conn.execute("""
            INSERT OR REPLACE INTO review_axis_scores
            (review_id, axis_id, score, reasoning, evidence, model_used)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            review_id,
            axis_id,
            score_data.get("score", 0),
            score_data.get("reasoning", ""),
            score_data.get("evidence", ""),
            model,
        ])


# ---------------------------------------------------------------------------
# Ensemble metrics computation
# ---------------------------------------------------------------------------

def compute_ensemble_metrics(
    review_vectors: List[ReviewVector],
    paper_id: str,
    reviewer_type: str = "llm",
) -> EnsembleMetrics:
    """Compute coverage and diversity metrics for a set of review vectors.

    This mirrors the Phase 4 human ensemble metric computation.
    """
    if not review_vectors:
        return EnsembleMetrics(
            paper_id=paper_id, reviewer_type=reviewer_type,
            coverage=[], diversity=0.0, coverage_breadth=0, n_reviewers=0,
        )

    score_matrix = np.array([rv.as_array() for rv in review_vectors])  # (n_reviewers, n_axes)
    n_reviewers, n_axes = score_matrix.shape

    # Coverage: max score per axis across all reviewers
    coverage = score_matrix.max(axis=0).tolist()

    # Coverage breadth: number of axes with max score >= 2 (substantive)
    coverage_breadth = int(np.sum(np.array(coverage) >= 2))

    # Diversity: mean pairwise cosine distance
    diversity = 0.0
    if n_reviewers >= 2:
        from scipy.spatial.distance import cosine
        distances = []
        for i in range(n_reviewers):
            for j in range(i + 1, n_reviewers):
                a, b = score_matrix[i], score_matrix[j]
                norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
                if norm_a > 0 and norm_b > 0:
                    distances.append(cosine(a, b))
                else:
                    distances.append(1.0)
        diversity = float(np.mean(distances)) if distances else 0.0

    return EnsembleMetrics(
        paper_id=paper_id,
        reviewer_type=reviewer_type,
        coverage=coverage,
        diversity=diversity,
        coverage_breadth=coverage_breadth,
        n_reviewers=n_reviewers,
    )


def store_ensemble_metrics(conn, metrics: EnsembleMetrics) -> None:
    """Insert ensemble metrics into the database."""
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


# ---------------------------------------------------------------------------
# Load axes from DB
# ---------------------------------------------------------------------------

def load_axes(conn) -> List[Dict[str, str]]:
    """Load all axis definitions from the database."""
    df = conn.execute("SELECT * FROM axes ORDER BY axis_id").fetchdf()
    axes = []
    for _, row in df.iterrows():
        axes.append({
            "axis_id": row["axis_id"],
            "name": row["name"],
            "definition": row["definition"],
            "high_score_description": row.get("high_score_description", ""),
            "low_score_description": row.get("low_score_description", ""),
        })
    return axes


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def run_baseline(
    models: Optional[List[str]] = None,
    n_runs: int = 3,
    temperature: float = 1.0,
    max_papers: Optional[int] = None,
    paper_ids: Optional[List[str]] = None,
    variant: PromptVariant = "broad",
    skip_scoring: bool = False,
) -> None:
    """Run the full LLM reviewer baseline pipeline.

    1. For each paper, generate n_runs reviews per model.
    2. Score each review on the axis rubric.
    3. Compute ensemble metrics per paper.
    """
    if models is None:
        models = list(config.REVIEWER_MODELS)

    conn = get_connection()
    init_db(conn)

    # Load papers
    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)
    if papers_df.empty:
        logger.warning("No papers found in database")
        return

    if paper_ids:
        papers_df = papers_df[papers_df["paper_id"].isin(paper_ids)]
    if max_papers:
        papers_df = papers_df.head(max_papers)

    logger.info(
        "Running LLM baseline: {} papers, {} models, {} runs each",
        len(papers_df), len(models), n_runs,
    )

    # Load axes for scoring
    axes = load_axes(conn)
    if not axes:
        logger.warning("No axes found in database -- scoring will be skipped")
        skip_scoring = True

    # OpenAI client is managed internally by llm_client module
    anthropic_client = None  # kept for compat; not used

    # ── Step 1: Generate reviews ──────────────────────────────────────
    all_review_ids: Dict[str, List[str]] = {}  # paper_id -> list of review_ids

    for _, paper_row in tqdm(papers_df.iterrows(), total=len(papers_df), desc="Generating LLM reviews"):
        pid = paper_row["paper_id"]
        title = paper_row["title"]
        abstract = paper_row["abstract"]
        full_text = paper_row.get("full_text", "") or None
        if full_text and len(full_text.strip()) < 100:
            full_text = None  # Too short to be useful

        review_ids_for_paper = []

        for model in models:
            # Generate n_runs reviews for this model
            tasks = []
            for run_idx in range(n_runs):
                tasks.append(generate_review(
                    anthropic_client, pid, title, abstract, full_text,
                    model, temperature, run_idx, variant,
                ))

            # Process in batches
            for batch_start in range(0, len(tasks), BATCH_SIZE):
                batch = tasks[batch_start:batch_start + BATCH_SIZE]
                results = await asyncio.gather(*batch, return_exceptions=True)

                for result in results:
                    if isinstance(result, Exception):
                        logger.error("Review generation failed for {}: {}", pid, result)
                        continue
                    review_id = store_llm_review(conn, result)
                    review_ids_for_paper.append(review_id)
                    logger.debug(
                        "Generated review {} ({} words)",
                        review_id, result["word_count"],
                    )

        all_review_ids[pid] = review_ids_for_paper

    logger.info(
        "Generated {} total LLM reviews",
        sum(len(v) for v in all_review_ids.values()),
    )

    # ── Step 2: Score reviews on axes ─────────────────────────────────
    if not skip_scoring and axes:
        logger.info("Scoring LLM reviews on {} axes", len(axes))

        for pid, review_ids in tqdm(all_review_ids.items(), desc="Scoring LLM reviews"):
            for review_id in review_ids:
                # Check if already scored
                existing = conn.execute(
                    "SELECT COUNT(*) FROM review_axis_scores WHERE review_id = ?",
                    [review_id],
                ).fetchone()[0]
                if existing > 0:
                    logger.debug("Already scored: {}", review_id)
                    continue

                # Load review text
                row = conn.execute(
                    "SELECT text FROM llm_reviews WHERE review_id = ?",
                    [review_id],
                ).fetchone()
                if not row:
                    continue
                review_text = row[0]

                try:
                    scores = await score_review_on_axes(
                        None, review_text, axes,
                    )
                    store_axis_scores(conn, review_id, scores)
                except Exception as exc:
                    logger.error("Failed to score {}: {}", review_id, exc)

        # ── Step 3: Compute ensemble metrics ──────────────────────────
        logger.info("Computing LLM ensemble metrics")

        for pid, review_ids in tqdm(all_review_ids.items(), desc="Ensemble metrics"):
            vectors = []
            for review_id in review_ids:
                scores_df = conn.execute(
                    "SELECT axis_id, score FROM review_axis_scores "
                    "WHERE review_id = ? ORDER BY axis_id",
                    [review_id],
                ).fetchdf()
                if scores_df.empty:
                    continue
                vectors.append(ReviewVector(
                    review_id=review_id,
                    paper_id=pid,
                    reviewer_type="llm",
                    model_name="ensemble",
                    scores=scores_df["score"].tolist(),
                ))

            if vectors:
                metrics = compute_ensemble_metrics(vectors, pid, reviewer_type="llm")
                store_ensemble_metrics(conn, metrics)
                logger.debug(
                    "Paper {}: coverage_breadth={}, diversity={:.3f}",
                    pid, metrics.coverage_breadth, metrics.diversity,
                )

    conn.close()
    logger.info("LLM baseline pipeline complete")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LLM reviewer baselines on the geoscience paper dataset.",
    )
    parser.add_argument(
        "--model", type=str, nargs="+",
        default=None,
        help="Model(s) to use.  Defaults to config.REVIEWER_MODELS.",
    )
    parser.add_argument(
        "--n-runs", type=int, default=3,
        help="Number of review runs per model per paper (default: 3).",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Sampling temperature (default: 1.0).",
    )
    parser.add_argument(
        "--max-papers", type=int, default=None,
        help="Maximum number of papers to process.",
    )
    parser.add_argument(
        "--paper-ids", type=str, nargs="+", default=None,
        help="Specific paper IDs to process.",
    )
    parser.add_argument(
        "--variant", type=str, default="broad",
        choices=["broad", "methodological", "theoretical"],
        help="Prompt variant (default: broad).",
    )
    parser.add_argument(
        "--skip-scoring", action="store_true",
        help="Skip axis scoring (only generate reviews).",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        help="Log level (default: INFO).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())

    asyncio.run(run_baseline(
        models=args.model,
        n_runs=args.n_runs,
        temperature=args.temperature,
        max_papers=args.max_papers,
        paper_ids=args.paper_ids,
        variant=args.variant,
        skip_scoring=args.skip_scoring,
    ))


if __name__ == "__main__":
    main()
