"""
Core data models for the Geoscience Review Diversity project.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Paper:
    paper_id: str               # e.g. "se-17-573-2026"
    title: str
    abstract: str
    full_text: str = ""
    journal: str = ""           # "se", "tc", "gmd", etc.
    volume: int = 0
    year: int = 0
    url: str = ""
    preprint_url: str = ""
    discussion_url: str = ""
    subfield: str = ""
    submission_date: str = ""
    acceptance_date: str = ""
    n_rc_reviews: int = 0


@dataclass
class Review:
    review_id: str              # e.g. "se-17-573-2026-RC1"
    paper_id: str
    reviewer_number: int        # 1, 2, 3
    reviewer_type: str          # "RC", "AC", "EC", "CC", "CEC"
    text: str
    date: str = ""
    round: int = 1
    is_anonymous: bool = True
    reviewer_name: str = ""
    word_count: int = 0

    def __post_init__(self):
        if self.word_count == 0 and self.text:
            self.word_count = len(self.text.split())


@dataclass
class ReviewPair:
    paper_id: str
    paper: Paper
    reviews: List[Review] = field(default_factory=list)
    n_reviewers: int = 0

    def __post_init__(self):
        if self.n_reviewers == 0:
            self.n_reviewers = len(self.reviews)


@dataclass
class DimensionDifference:
    """A single epistemic dimension identified from a review pair comparison."""
    label: str
    description: str
    evidence_quote: str
    reviewer: str               # "RC1", "RC2", or "both_but_different_emphasis"
    paper_id: str = ""


@dataclass
class AxisDefinition:
    """A validated epistemic axis derived from clustering dimensions."""
    axis_id: str                # e.g. "axis_01"
    name: str                   # e.g. "Physical plausibility of assumptions"
    definition: str             # 2-sentence description
    high_score_description: str # what score=3 looks like
    low_score_description: str  # what score=0 looks like
    positive_exemplar: str = "" # real review quote
    negative_exemplar: str = ""
    cluster_id: int = -1


@dataclass
class AxisScore:
    """Score of a single review on a single axis."""
    review_id: str
    axis_id: str
    score: float                # 0-3
    reasoning: str = ""
    evidence: str = ""


@dataclass
class ReviewVector:
    """A review embedded in the axis space."""
    review_id: str
    paper_id: str
    reviewer_type: str          # "human" or "llm"
    model_name: str = ""        # for LLM reviews
    scores: List[float] = field(default_factory=list)  # ordered by axis_id

    def as_array(self):
        import numpy as np
        return np.array(self.scores)


@dataclass
class EnsembleMetrics:
    """Metrics for a set of reviews on a single paper."""
    paper_id: str
    reviewer_type: str          # "human" or "llm"
    coverage: List[float] = field(default_factory=list)  # max per axis
    diversity: float = 0.0      # mean pairwise cosine distance
    coverage_breadth: int = 0   # axes with score >= 2
    n_reviewers: int = 0
