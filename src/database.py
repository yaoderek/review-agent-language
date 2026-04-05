"""
DuckDB database layer for storing papers, reviews, scores, and metrics.
"""
import duckdb
from pathlib import Path
from typing import List, Optional
from loguru import logger

import config
from src.models import Paper, Review, AxisScore


def get_connection(db_path: Optional[Path] = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Get a DuckDB connection, creating the database if needed."""
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(path), read_only=read_only)
    return conn


def init_db(conn: Optional[duckdb.DuckDBPyConnection] = None) -> duckdb.DuckDBPyConnection:
    """Initialize all tables. Idempotent."""
    if conn is None:
        conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS papers (
            paper_id VARCHAR PRIMARY KEY,
            title VARCHAR,
            abstract TEXT,
            full_text TEXT,
            journal VARCHAR,
            volume INT,
            year INT,
            url VARCHAR,
            preprint_url VARCHAR,
            discussion_url VARCHAR,
            subfield VARCHAR,
            submission_date VARCHAR,
            acceptance_date VARCHAR,
            n_rc_reviews INT DEFAULT 0,
            collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            review_id VARCHAR PRIMARY KEY,
            paper_id VARCHAR,
            reviewer_number INT,
            reviewer_type VARCHAR,
            text TEXT,
            word_count INT,
            date VARCHAR,
            round INT DEFAULT 1,
            is_anonymous BOOLEAN DEFAULT TRUE,
            reviewer_name VARCHAR DEFAULT ''
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS review_pairs (
            paper_id VARCHAR PRIMARY KEY,
            rc1_id VARCHAR,
            rc2_id VARCHAR,
            rc3_id VARCHAR,
            n_reviewers INT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS dimension_extractions (
            extraction_id VARCHAR PRIMARY KEY,
            paper_id VARCHAR,
            label VARCHAR,
            description TEXT,
            evidence_quote TEXT,
            reviewer VARCHAR,
            category VARCHAR,
            model_used VARCHAR,
            extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS axes (
            axis_id VARCHAR PRIMARY KEY,
            name VARCHAR,
            definition TEXT,
            high_score_description TEXT,
            low_score_description TEXT,
            positive_exemplar TEXT,
            negative_exemplar TEXT,
            cluster_id INT DEFAULT -1
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS review_axis_scores (
            review_id VARCHAR,
            axis_id VARCHAR,
            score FLOAT,
            reasoning TEXT,
            evidence TEXT,
            model_used VARCHAR,
            scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (review_id, axis_id)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS llm_reviews (
            review_id VARCHAR PRIMARY KEY,
            paper_id VARCHAR,
            model_name VARCHAR,
            temperature FLOAT DEFAULT 0.0,
            run_index INT DEFAULT 0,
            text TEXT,
            word_count INT,
            generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS ensemble_metrics (
            paper_id VARCHAR,
            reviewer_type VARCHAR,
            coverage TEXT,
            diversity FLOAT,
            coverage_breadth INT,
            n_reviewers INT,
            PRIMARY KEY (paper_id, reviewer_type)
        )
    """)

    logger.info("Database initialized successfully")
    return conn


def insert_paper(conn: duckdb.DuckDBPyConnection, paper: Paper):
    """Insert or replace a paper."""
    conn.execute("""
        INSERT OR REPLACE INTO papers
        (paper_id, title, abstract, full_text, journal, volume, year, url,
         preprint_url, discussion_url, subfield, submission_date, acceptance_date, n_rc_reviews)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [
        paper.paper_id, paper.title, paper.abstract, paper.full_text,
        paper.journal, paper.volume, paper.year, paper.url,
        paper.preprint_url, paper.discussion_url, paper.subfield,
        paper.submission_date, paper.acceptance_date, paper.n_rc_reviews,
    ])


def insert_review(conn: duckdb.DuckDBPyConnection, review: Review):
    """Insert or replace a review."""
    conn.execute("""
        INSERT OR REPLACE INTO reviews
        (review_id, paper_id, reviewer_number, reviewer_type, text, word_count,
         date, round, is_anonymous, reviewer_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [
        review.review_id, review.paper_id, review.reviewer_number,
        review.reviewer_type, review.text, review.word_count,
        review.date, review.round, review.is_anonymous, review.reviewer_name,
    ])


def insert_review_pair(conn: duckdb.DuckDBPyConnection, paper_id: str,
                        rc_ids: List[str]):
    """Insert a review pair record."""
    rc1 = rc_ids[0] if len(rc_ids) > 0 else None
    rc2 = rc_ids[1] if len(rc_ids) > 1 else None
    rc3 = rc_ids[2] if len(rc_ids) > 2 else None
    conn.execute("""
        INSERT OR REPLACE INTO review_pairs (paper_id, rc1_id, rc2_id, rc3_id, n_reviewers)
        VALUES (?, ?, ?, ?, ?)
    """, [paper_id, rc1, rc2, rc3, len(rc_ids)])


def get_papers_with_reviews(conn: duckdb.DuckDBPyConnection,
                             min_reviewers: int = 2) -> list:
    """Get all papers with at least min_reviewers RC reviews."""
    result = conn.execute("""
        SELECT p.paper_id, ANY_VALUE(p.title) AS title,
               ANY_VALUE(p.abstract) AS abstract,
               ANY_VALUE(p.journal) AS journal,
               ANY_VALUE(p.year) AS year,
               ANY_VALUE(p.url) AS url,
               ANY_VALUE(p.subfield) AS subfield,
               COUNT(r.review_id) AS n_reviews
        FROM papers p
        JOIN reviews r ON p.paper_id = r.paper_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        GROUP BY p.paper_id
        HAVING n_reviews >= ?
        ORDER BY ANY_VALUE(p.year), p.paper_id
    """, [min_reviewers]).fetchdf()
    return result


def get_reviews_for_paper(conn: duckdb.DuckDBPyConnection,
                           paper_id: str, reviewer_type: str = "RC",
                           round_num: int = 1) -> list:
    """Get all reviews of a given type for a paper."""
    result = conn.execute("""
        SELECT * FROM reviews
        WHERE paper_id = ? AND reviewer_type = ? AND round = ?
        ORDER BY reviewer_number
    """, [paper_id, reviewer_type, round_num]).fetchdf()
    return result


def get_axis_scores(conn: duckdb.DuckDBPyConnection,
                     review_id: Optional[str] = None) -> list:
    """Get axis scores, optionally filtered by review_id."""
    if review_id:
        return conn.execute(
            "SELECT * FROM review_axis_scores WHERE review_id = ? ORDER BY axis_id",
            [review_id]
        ).fetchdf()
    return conn.execute(
        "SELECT * FROM review_axis_scores ORDER BY review_id, axis_id"
    ).fetchdf()


def get_dataset_stats(conn: duckdb.DuckDBPyConnection) -> dict:
    """Get summary statistics of the collected dataset."""
    stats = {}
    stats["n_papers"] = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    stats["n_reviews"] = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    stats["n_rc_reviews"] = conn.execute(
        "SELECT COUNT(*) FROM reviews WHERE reviewer_type = 'RC'"
    ).fetchone()[0]
    stats["n_pairs"] = conn.execute("SELECT COUNT(*) FROM review_pairs").fetchone()[0]
    stats["journals"] = conn.execute(
        "SELECT DISTINCT journal FROM papers"
    ).fetchdf()["journal"].tolist()
    stats["year_range"] = conn.execute(
        "SELECT MIN(year), MAX(year) FROM papers"
    ).fetchone()
    stats["avg_review_length"] = conn.execute(
        "SELECT AVG(word_count) FROM reviews WHERE reviewer_type = 'RC'"
    ).fetchone()[0]
    return stats
