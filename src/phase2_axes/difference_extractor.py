"""
Phase 2 – Step 1: Extract epistemic dimension differences between review pairs.

Uses Claude as LLM-as-Judge to identify scientific dimensions that one reviewer
raises but the other does not (and dimensions both raise differently).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from tqdm import tqdm

# Allow running as script or as module
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src.database import get_connection, init_db, get_papers_with_reviews, get_reviews_for_paper
from src.models import DimensionDifference, ReviewPair

# ── Constants ─────────────────────────────────────────────────────────────
BATCH_SIZE = 2  # concurrent API calls (reduced to respect rate limits)
MAX_RETRIES = 5
CACHE_DIR = config.DIMENSIONS_DIR

EXTRACTION_PROMPT = """\
You are an expert geoscience peer-review analyst.  You will receive the first-round
review texts from two referees (RC1 and RC2) for the same submitted manuscript.

Your task: identify the major **substantive scientific dimensions** that
differentiate these two reviews.  A "dimension" is a broad category of scientific
concern (e.g., "adequacy of uncertainty quantification", "novelty relative to prior
work", "reproducibility of the method").

Return a JSON object with exactly three arrays (max 5 items each):

1. **dimensions_rc1_only** – scientific dimensions that RC1 raises substantively
   but RC2 does *not* address at all.
2. **dimensions_rc2_only** – scientific dimensions that RC2 raises substantively
   but RC1 does *not* address at all.
3. **dimensions_both_different** – dimensions both reviewers address, but with
   meaningfully *different emphasis or evaluation* (e.g., one praises the
   novelty while the other questions it).

For each dimension provide:
- **label**: a short (2-6 word) name for the dimension.
- **description**: one sentence explaining what the dimension covers.
- **evidence_quote**: a short verbatim quote (≤30 words) from the relevant review
  that best illustrates this dimension.
- **reviewer**: "RC1" or "RC2" (for rc1_only / rc2_only) or "both" (for
  both_different).

Focus only on *major substantive scientific* concerns.  Ignore stylistic or
formatting comments.  If fewer than 5 items fit a category, return fewer.

Return ONLY valid JSON.  No markdown fences, no commentary.

---

### RC1 Review
{rc1_text}

---

### RC2 Review
{rc2_text}
"""


# ── Helpers ───────────────────────────────────────────────────────────────

def _cache_path(paper_id: str) -> Path:
    """Return the path for the cached extraction JSON."""
    safe = paper_id.replace("/", "_")
    return CACHE_DIR / f"{safe}.json"


def _is_cached(paper_id: str) -> bool:
    return _cache_path(paper_id).exists()


def _load_cache(paper_id: str) -> Optional[Dict[str, Any]]:
    p = _cache_path(paper_id)
    if p.exists():
        return json.loads(p.read_text())
    return None


def _save_cache(paper_id: str, data: Dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(paper_id).write_text(json.dumps(data, indent=2))


def _parse_response(raw: str) -> Dict[str, Any]:
    """Parse Claude's JSON response, stripping markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        # Remove opening fence (possibly ```json)
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


# ── Core extraction ──────────────────────────────────────────────────────

async def extract_dimensions_for_pair(
    client,  # unused, kept for API compat
    paper_id: str,
    rc1_text: str,
    rc2_text: str,
    model: str = config.EXTRACTION_MODEL,
) -> Dict[str, Any]:
    """Use GPT-4o to extract dimension differences for a single review pair."""
    from src.llm_client import achat, parse_json_response

    prompt = EXTRACTION_PROMPT.format(rc1_text=rc1_text, rc2_text=rc2_text)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw_text = await achat(prompt, model=model, max_tokens=2048, temperature=0.0)
            parsed = parse_json_response(raw_text)

            for key in ("dimensions_rc1_only", "dimensions_rc2_only", "dimensions_both_different"):
                if key not in parsed:
                    parsed[key] = []

            parsed["paper_id"] = paper_id
            parsed["model_used"] = model
            parsed["extracted_at"] = datetime.now(timezone.utc).isoformat()
            return parsed

        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            logger.warning("Paper {}: parse error on attempt {}/{}: {}", paper_id, attempt, MAX_RETRIES, exc)
            if attempt == MAX_RETRIES:
                raise
        except Exception as exc:
            logger.error("API error for {}: {}", paper_id, exc)
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(2 ** attempt)

    raise RuntimeError(f"Failed to extract dimensions for {paper_id}")


def _flatten_dimensions(
    extraction: Dict[str, Any],
) -> List[DimensionDifference]:
    """Convert a raw extraction dict into a list of DimensionDifference objects."""
    paper_id = extraction.get("paper_id", "")
    dims: List[DimensionDifference] = []
    for category in ("dimensions_rc1_only", "dimensions_rc2_only", "dimensions_both_different"):
        for item in extraction.get(category, []):
            dims.append(DimensionDifference(
                label=item.get("label", ""),
                description=item.get("description", ""),
                evidence_quote=item.get("evidence_quote", ""),
                reviewer=item.get("reviewer", ""),
                paper_id=paper_id,
            ))
    return dims


def store_extraction(conn, extraction: Dict[str, Any]) -> None:
    """Insert dimension extractions into the database."""
    paper_id = extraction.get("paper_id", "")
    model_used = extraction.get("model_used", "")

    for category in ("dimensions_rc1_only", "dimensions_rc2_only", "dimensions_both_different"):
        for item in extraction.get(category, []):
            eid = str(uuid.uuid4())[:12]
            conn.execute("""
                INSERT OR REPLACE INTO dimension_extractions
                (extraction_id, paper_id, label, description, evidence_quote,
                 reviewer, category, model_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                eid,
                paper_id,
                item.get("label", ""),
                item.get("description", ""),
                item.get("evidence_quote", ""),
                item.get("reviewer", ""),
                category,
                model_used,
            ])


# ── Batch processing ─────────────────────────────────────────────────────

async def process_batch(
    client: anthropic.AsyncAnthropic,
    pairs: List[Tuple[str, str, str]],
) -> List[Dict[str, Any]]:
    """Process a batch of (paper_id, rc1_text, rc2_text) tuples concurrently."""
    tasks = [
        extract_dimensions_for_pair(client, pid, rc1, rc2)
        for pid, rc1, rc2 in pairs
    ]
    return await asyncio.gather(*tasks, return_exceptions=True)


async def run_extraction(skip_cached: bool = True) -> None:
    """Main async pipeline: load review pairs, extract dimensions, cache & store."""
    conn = get_connection()
    init_db(conn)

    papers_df = get_papers_with_reviews(conn, min_reviewers=config.MIN_REVIEWERS_PER_PAPER)
    if papers_df.empty:
        logger.warning("No papers with sufficient reviews found in DB")
        return

    paper_ids = papers_df["paper_id"].tolist()
    logger.info("Found {} papers with 2+ reviews", len(paper_ids))

    # Build list of work items
    work: List[Tuple[str, str, str]] = []
    for pid in paper_ids:
        if skip_cached and _is_cached(pid):
            logger.debug("Skipping cached paper {}", pid)
            continue
        reviews_df = get_reviews_for_paper(conn, pid)
        if len(reviews_df) < 2:
            continue
        rc1_text = reviews_df.iloc[0]["text"]
        rc2_text = reviews_df.iloc[1]["text"]
        if not rc1_text or not rc2_text:
            continue
        work.append((pid, rc1_text, rc2_text))

    if not work:
        logger.info("All papers already cached or no work to do")
        return

    logger.info("Processing {} papers in batches of {}", len(work), BATCH_SIZE)

    client = None  # client param unused; llm_client handles OpenAI internally
    results: List[Dict[str, Any]] = []

    for i in tqdm(range(0, len(work), BATCH_SIZE), desc="Extracting dimensions"):
        batch = work[i : i + BATCH_SIZE]
        batch_results = await process_batch(client, batch)

        for item, (pid, _, _) in zip(batch_results, batch):
            if isinstance(item, Exception):
                logger.error("Failed to extract dimensions for {}: {}", pid, item)
                continue
            # Cache to disk
            _save_cache(pid, item)
            # Store in DB
            try:
                store_extraction(conn, item)
            except Exception as exc:
                logger.error("DB insert error for {}: {}", pid, exc)
            results.append(item)

    conn.close()
    logger.info(
        "Extraction complete: {} papers processed, {} successful",
        len(work),
        len(results),
    )


# ── Utilities ─────────────────────────────────────────────────────────────

def load_all_cached_extractions() -> List[Dict[str, Any]]:
    """Load all cached extraction JSONs from disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    extractions = []
    for f in sorted(CACHE_DIR.glob("*.json")):
        try:
            extractions.append(json.loads(f.read_text()))
        except json.JSONDecodeError:
            logger.warning("Corrupt cache file: {}", f)
    return extractions


def load_all_dimensions() -> List[DimensionDifference]:
    """Load all dimensions as flat list of DimensionDifference objects."""
    dims: List[DimensionDifference] = []
    for extraction in load_all_cached_extractions():
        dims.extend(_flatten_dimensions(extraction))
    return dims


def main():
    """Entry point for CLI usage."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.info("Starting dimension extraction pipeline")
    asyncio.run(run_extraction(skip_cached=True))


if __name__ == "__main__":
    main()
