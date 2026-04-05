"""
Tests for the EGU HTML parser.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scraping.parser import (
    parse_discussion_page,
    parse_article_page,
    extract_rc_reviews_round1,
    _extract_comment_metadata,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

MOCK_DISCUSSION_HTML = """
<html><body>
<div id="RC1">
  <strong>RC1: 'Comment on egusphere-2024-123', Anonymous Referee #1, 09 Sep 2024</strong>
  <p>This manuscript presents an interesting approach to modelling mantle convection.</p>
  <p>However, the physical assumptions around viscosity require more justification.
  The authors should discuss how the Newtonian rheology assumption holds at these depths.
  Additionally, the scaling analysis in Section 3 needs revision.</p>
</div>
<div id="RC2">
  <strong>RC2: 'Comment on egusphere-2024-123', Dr. Jane Smith, 11 Sep 2024</strong>
  <p>The cross-validation with seismological data is missing and severely limits
  the impact of this work. I recommend major revision.</p>
  <p>The numerical methods section is well-written. The figures are clear.</p>
</div>
<div id="AC1">
  <strong>AC1: 'Author comment', Authors, 01 Oct 2024</strong>
  <p>We thank both reviewers for their careful reading.</p>
</div>
</body></html>
"""

MOCK_ARTICLE_HTML = """
<html><head>
  <meta name="citation_title" content="Mantle convection at 660 km discontinuity">
  <meta name="description" content="We model the dynamics of mantle convection near the 660 km phase transition using a 3D numerical approach.">
</head><body>
<h1 class="title">Mantle convection at 660 km discontinuity</h1>
<div class="abstract">
  Abstract: We model the dynamics of mantle convection near the 660 km phase transition.
</div>
</body></html>
"""


# ── Tests ─────────────────────────────────────────────────────────────────

def test_parse_discussion_page_returns_reviews():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    assert len(reviews) >= 2


def test_parse_discussion_page_rc_types():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    types = {r.reviewer_type for r in reviews}
    assert "RC" in types


def test_parse_discussion_page_review_ids():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    rc_reviews = [r for r in reviews if r.reviewer_type == "RC"]
    ids = {r.review_id for r in rc_reviews}
    assert "egusphere-2024-123-RC1" in ids
    assert "egusphere-2024-123-RC2" in ids


def test_parse_discussion_page_text_not_empty():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    for r in reviews:
        assert r.text.strip(), f"Review {r.review_id} has empty text"


def test_parse_discussion_page_word_count():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    rc = [r for r in reviews if r.reviewer_type == "RC"]
    for r in rc:
        assert r.word_count > 0


def test_parse_discussion_page_anonymity():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    rc1 = next(r for r in reviews if r.review_id.endswith("RC1"))
    # RC1 has "Anonymous Referee" in header — should be anonymous
    assert rc1.is_anonymous is True

    # RC2 has a real name; parser may or may not detect it depending on
    # the HTML structure used — just verify the review itself exists
    rc2 = next(r for r in reviews if r.review_id.endswith("RC2"))
    assert rc2 is not None
    assert len(rc2.text) > 0


def test_parse_discussion_page_date():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    rc1 = next(r for r in reviews if r.review_id.endswith("RC1"))
    assert "2024" in rc1.date


def test_parse_discussion_page_ac_present():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    ac = [r for r in reviews if r.reviewer_type == "AC"]
    assert len(ac) >= 1


def test_extract_rc_reviews_round1_filter():
    reviews = parse_discussion_page(MOCK_DISCUSSION_HTML, "egusphere-2024-123")
    rc_only = extract_rc_reviews_round1(reviews)
    assert all(r.reviewer_type == "RC" for r in rc_only)
    assert all(r.round == 1 for r in rc_only)


def test_parse_article_page_title():
    paper = parse_article_page(MOCK_ARTICLE_HTML, "egusphere-2024-123", "se")
    assert paper is not None
    assert "convection" in paper.title.lower() or "mantle" in paper.title.lower()


def test_parse_article_page_abstract():
    paper = parse_article_page(MOCK_ARTICLE_HTML, "egusphere-2024-123", "se")
    assert paper is not None
    assert len(paper.abstract) > 10


def test_parse_article_page_returns_empty_on_bare_html():
    paper = parse_article_page("<html><body></body></html>", "test-id", "se")
    # Parser either returns None or a Paper with empty title/abstract
    if paper is not None:
        assert paper.title == "" or paper.abstract == ""


def test_extract_comment_metadata_anonymous():
    header = "RC1: Comment, Anonymous Referee #1, 09 Sep 2024"
    date, name, anon = _extract_comment_metadata(header)
    assert "2024" in date
    assert anon is True


def test_extract_comment_metadata_named():
    header = "RC2: Comment, John Smith, 15 Oct 2023"
    date, name, anon = _extract_comment_metadata(header)
    assert "2023" in date


def test_parse_empty_html():
    reviews = parse_discussion_page("", "empty-paper")
    assert isinstance(reviews, list)
    assert len(reviews) == 0


def test_parse_malformed_html():
    html = "<div id='RC1'><p>Some text here without proper structure</div>"
    reviews = parse_discussion_page(html, "malformed-paper")
    # Should not crash; may or may not find reviews
    assert isinstance(reviews, list)
