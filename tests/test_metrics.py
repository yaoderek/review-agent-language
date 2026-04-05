"""
Tests for diversity metrics and ensemble calculations.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_ensemble_coverage_max():
    """Coverage should be the max score per axis across reviewers."""
    from src.phase5_llm.compare import _ensemble_coverage
    vectors = np.array([
        [0.0, 2.0, 1.0, 3.0],
        [1.0, 1.0, 2.0, 0.0],
        [2.0, 0.0, 1.0, 1.0],
    ])
    cov = _ensemble_coverage(vectors)
    expected = np.array([2.0, 2.0, 2.0, 3.0])
    np.testing.assert_array_equal(cov, expected)


def test_ensemble_diversity_identical():
    """Identical vectors should have 0 diversity."""
    from src.phase5_llm.compare import _ensemble_diversity
    vectors = np.array([
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    div = _ensemble_diversity(vectors)
    assert div == pytest.approx(0.0, abs=1e-6)


def test_ensemble_diversity_orthogonal():
    """Orthogonal vectors have cosine distance = 1."""
    from src.phase5_llm.compare import _ensemble_diversity
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    div = _ensemble_diversity(vectors)
    assert div == pytest.approx(1.0, abs=1e-6)


def test_ensemble_diversity_single_reviewer():
    """Single reviewer → diversity = 0."""
    from src.phase5_llm.compare import _ensemble_diversity
    vectors = np.array([[1.0, 2.0, 3.0]])
    assert _ensemble_diversity(vectors) == 0.0


def test_coverage_breadth_threshold():
    """Breadth = count of axes with coverage >= 2."""
    from src.phase5_llm.compare import _coverage_breadth
    coverage = np.array([0.0, 1.5, 2.0, 2.5, 3.0, 1.0])
    breadth = _coverage_breadth(coverage, threshold=2.0)
    assert breadth == 3  # axes at index 2, 3, 4


def test_coverage_breadth_all_below():
    from src.phase5_llm.compare import _coverage_breadth
    coverage = np.array([0.0, 1.0, 1.9])
    assert _coverage_breadth(coverage) == 0


def test_coverage_breadth_all_above():
    from src.phase5_llm.compare import _coverage_breadth
    coverage = np.array([2.0, 2.5, 3.0])
    assert _coverage_breadth(coverage) == 3
