"""
Tests for the DuckDB database layer.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.database import (
    get_connection, init_db, insert_paper, insert_review,
    insert_review_pair, get_papers_with_reviews, get_reviews_for_paper,
    get_dataset_stats,
)
from src.models import Paper, Review


@pytest.fixture
def conn():
    """In-memory DuckDB connection for testing."""
    import duckdb
    c = duckdb.connect(":memory:")
    init_db(c)
    yield c
    c.close()


def _make_paper(paper_id: str = "se-1-1-2020") -> Paper:
    return Paper(
        paper_id=paper_id,
        title="Test Paper",
        abstract="A test abstract about geophysics.",
        journal="se",
        volume=1,
        year=2020,
        url=f"https://se.copernicus.org/articles/1/1/2020/",
        n_rc_reviews=2,
    )


def _make_review(review_id: str, paper_id: str,
                  reviewer_number: int = 1) -> Review:
    return Review(
        review_id=review_id,
        paper_id=paper_id,
        reviewer_number=reviewer_number,
        reviewer_type="RC",
        text="This is a detailed review. " * 30,  # >200 words
        date="01 Jan 2020",
        round=1,
        is_anonymous=True,
    )


# ── init_db ───────────────────────────────────────────────────────────────

def test_init_db_creates_tables(conn):
    tables = conn.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'main'"
    ).fetchdf()["table_name"].tolist()
    for expected in ["papers", "reviews", "review_pairs", "axes", "review_axis_scores"]:
        assert expected in tables, f"Missing table: {expected}"


def test_init_db_idempotent(conn):
    # Should not raise on second call
    init_db(conn)
    init_db(conn)


# ── insert_paper ──────────────────────────────────────────────────────────

def test_insert_paper(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    n = conn.execute("SELECT COUNT(*) FROM papers WHERE paper_id = 'se-1-1-2020'").fetchone()[0]
    assert n == 1


def test_insert_paper_upsert(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    # Update and insert again — should not duplicate
    paper.title = "Updated Title"
    insert_paper(conn, paper)
    n = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    assert n == 1
    title = conn.execute("SELECT title FROM papers").fetchone()[0]
    assert title == "Updated Title"


# ── insert_review ─────────────────────────────────────────────────────────

def test_insert_review(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    review = _make_review("se-1-1-2020-RC1", "se-1-1-2020", 1)
    insert_review(conn, review)
    n = conn.execute(
        "SELECT COUNT(*) FROM reviews WHERE review_id = 'se-1-1-2020-RC1'"
    ).fetchone()[0]
    assert n == 1


def test_insert_review_word_count(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    review = _make_review("se-1-1-2020-RC1", "se-1-1-2020")
    insert_review(conn, review)
    wc = conn.execute("SELECT word_count FROM reviews").fetchone()[0]
    assert wc > 0


# ── insert_review_pair ────────────────────────────────────────────────────

def test_insert_review_pair(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    insert_review_pair(conn, "se-1-1-2020", ["se-1-1-2020-RC1", "se-1-1-2020-RC2"])
    row = conn.execute("SELECT * FROM review_pairs").fetchdf()
    assert len(row) == 1
    assert row.iloc[0]["n_reviewers"] == 2


# ── get_papers_with_reviews ───────────────────────────────────────────────

def test_get_papers_with_reviews(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    for i in (1, 2):
        insert_review(conn, _make_review(f"se-1-1-2020-RC{i}", "se-1-1-2020", i))

    result = get_papers_with_reviews(conn, min_reviewers=2)
    assert len(result) == 1
    assert result.iloc[0]["paper_id"] == "se-1-1-2020"


def test_get_papers_with_reviews_filters_insufficient(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    insert_review(conn, _make_review("se-1-1-2020-RC1", "se-1-1-2020", 1))
    # Only 1 review, require 2
    result = get_papers_with_reviews(conn, min_reviewers=2)
    assert len(result) == 0


# ── get_reviews_for_paper ─────────────────────────────────────────────────

def test_get_reviews_for_paper(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    for i in (1, 2):
        insert_review(conn, _make_review(f"se-1-1-2020-RC{i}", "se-1-1-2020", i))

    reviews = get_reviews_for_paper(conn, "se-1-1-2020")
    assert len(reviews) == 2


def test_get_reviews_for_paper_empty(conn):
    reviews = get_reviews_for_paper(conn, "nonexistent-paper")
    assert len(reviews) == 0


# ── get_dataset_stats ─────────────────────────────────────────────────────

def test_get_dataset_stats_empty(conn):
    stats = get_dataset_stats(conn)
    assert stats["n_papers"] == 0
    assert stats["n_reviews"] == 0


def test_get_dataset_stats_populated(conn):
    paper = _make_paper()
    insert_paper(conn, paper)
    for i in (1, 2):
        insert_review(conn, _make_review(f"se-1-1-2020-RC{i}", "se-1-1-2020", i))
    insert_review_pair(conn, "se-1-1-2020", ["se-1-1-2020-RC1", "se-1-1-2020-RC2"])

    stats = get_dataset_stats(conn)
    assert stats["n_papers"] == 1
    assert stats["n_rc_reviews"] == 2
    assert stats["n_pairs"] == 1
