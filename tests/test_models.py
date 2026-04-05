"""
Tests for core data models.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import Paper, Review, ReviewPair, ReviewVector, EnsembleMetrics


def test_review_word_count_auto():
    r = Review(
        review_id="test-RC1",
        paper_id="test",
        reviewer_number=1,
        reviewer_type="RC",
        text="one two three four five",
    )
    assert r.word_count == 5


def test_review_word_count_not_overridden_if_set():
    r = Review(
        review_id="test-RC1",
        paper_id="test",
        reviewer_number=1,
        reviewer_type="RC",
        text="one two three",
        word_count=100,
    )
    # word_count is set explicitly: should stay 100
    assert r.word_count == 100


def test_review_vector_as_array():
    import numpy as np
    rv = ReviewVector(
        review_id="test-RC1",
        paper_id="test",
        reviewer_type="human",
        scores=[1.0, 2.0, 3.0, 0.5],
    )
    arr = rv.as_array()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (4,)
    assert arr[2] == 3.0


def test_review_pair_n_reviewers_auto():
    paper = Paper(paper_id="p1", title="T", abstract="A")
    reviews = [
        Review("p1-RC1", "p1", 1, "RC", "text one " * 50),
        Review("p1-RC2", "p1", 2, "RC", "text two " * 50),
    ]
    pair = ReviewPair(paper_id="p1", paper=paper, reviews=reviews)
    assert pair.n_reviewers == 2


def test_paper_defaults():
    paper = Paper(paper_id="p1", title="T", abstract="A")
    assert paper.full_text == ""
    assert paper.year == 0
    assert paper.subfield == ""
