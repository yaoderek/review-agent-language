"""
HTML parser for EGU / Copernicus discussion pages and article pages.

Extracts reviews (RC, AC, EC, CC, CEC comments) from discussion pages
and paper metadata (title, abstract) from article landing pages.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from bs4 import BeautifulSoup, Tag
from loguru import logger

from src.models import Paper, Review


# ---------------------------------------------------------------------------
# Comment type labels used by Copernicus
# ---------------------------------------------------------------------------

COMMENT_TYPES = {
    "RC": "referee",
    "AC": "author",
    "EC": "editor",
    "CC": "community",
    "CEC": "chief_editor",
    "SC": "short",  # short comment
}

# Regex to match comment IDs like RC1, RC2, AC1, EC1, CC1, CEC1, SC1
COMMENT_ID_RE = re.compile(r"^(RC|AC|EC|CC|CEC|SC)(\d+)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Discussion page parsing
# ---------------------------------------------------------------------------

def parse_discussion_page(html: str, paper_id: str, journal: str = "") -> List[Review]:
    """Parse an EGU discussion page and return a list of Review objects.

    Handles both the older Copernicus format and the newer EGUsphere format.
    """
    soup = BeautifulSoup(html, "html.parser")
    reviews: List[Review] = []

    # Strategy 1: Look for divs/sections with IDs matching comment patterns
    reviews = _parse_by_comment_ids(soup, paper_id)
    if reviews:
        return reviews

    # Strategy 2: Look for comment blocks by class name patterns
    reviews = _parse_by_class_patterns(soup, paper_id)
    if reviews:
        return reviews

    # Strategy 3: Look for heading-based comment blocks (EGUsphere style)
    reviews = _parse_by_headings(soup, paper_id)
    if reviews:
        return reviews

    # Strategy 4: Try a broader text-based extraction
    reviews = _parse_by_text_patterns(soup, paper_id)

    return reviews


def _parse_by_comment_ids(soup: BeautifulSoup, paper_id: str) -> List[Review]:
    """Find elements whose ID matches RC1, RC2, AC1, etc."""
    reviews: List[Review] = []

    for element in soup.find_all(id=COMMENT_ID_RE):
        comment_id = element.get("id", "")
        m = COMMENT_ID_RE.match(comment_id)
        if not m:
            continue

        comment_type = m.group(1).upper()
        comment_num = int(m.group(2))

        # Extract metadata from the header area
        date, reviewer_name, is_anonymous = _extract_comment_meta(element)

        # Extract the comment text
        text = _extract_comment_text(element)
        if not text:
            continue

        review_id = f"{paper_id}-{comment_type}{comment_num}"
        review = Review(
            review_id=review_id,
            paper_id=paper_id,
            reviewer_number=comment_num,
            reviewer_type=comment_type,
            text=text,
            date=date,
            round=_infer_round(comment_num, comment_type, reviews),
            is_anonymous=is_anonymous,
            reviewer_name=reviewer_name,
        )
        reviews.append(review)

    return reviews


def _parse_by_class_patterns(soup: BeautifulSoup, paper_id: str) -> List[Review]:
    """Find comment blocks by CSS class patterns used on Copernicus sites."""
    reviews: List[Review] = []

    # Common class patterns on Copernicus discussion pages
    comment_containers = soup.find_all(
        class_=re.compile(r"(comment|discussion-comment|referee-comment|review-comment)", re.I)
    )

    for container in comment_containers:
        parsed = _parse_comment_container(container, paper_id, reviews)
        if parsed:
            reviews.append(parsed)

    return reviews


def _parse_by_headings(soup: BeautifulSoup, paper_id: str) -> List[Review]:
    """Parse EGUsphere-style pages where comments are separated by headings."""
    reviews: List[Review] = []

    # Look for headings that contain RC1, RC2, etc.
    heading_pattern = re.compile(
        r"(RC|AC|EC|CC|CEC)\s*(\d+)", re.IGNORECASE
    )

    for heading in soup.find_all(re.compile(r"^h[1-6]$")):
        heading_text = heading.get_text(strip=True)
        m = heading_pattern.search(heading_text)
        if not m:
            continue

        comment_type = m.group(1).upper()
        comment_num = int(m.group(2))

        # Collect all text until the next heading of the same level
        text_parts: List[str] = []
        sibling = heading.next_sibling
        while sibling:
            if isinstance(sibling, Tag) and sibling.name and re.match(r"^h[1-6]$", sibling.name):
                break
            if isinstance(sibling, Tag):
                text_parts.append(sibling.get_text(separator="\n", strip=True))
            elif isinstance(sibling, str) and sibling.strip():
                text_parts.append(sibling.strip())
            sibling = sibling.next_sibling

        text = "\n".join(text_parts).strip()
        if not text:
            continue

        # Try to extract metadata from the heading or first line
        date, reviewer_name, is_anonymous = _extract_meta_from_text(heading_text, text)

        review_id = f"{paper_id}-{comment_type}{comment_num}"
        review = Review(
            review_id=review_id,
            paper_id=paper_id,
            reviewer_number=comment_num,
            reviewer_type=comment_type,
            text=text,
            date=date,
            round=_infer_round(comment_num, comment_type, reviews),
            is_anonymous=is_anonymous,
            reviewer_name=reviewer_name,
        )
        reviews.append(review)

    return reviews


def _parse_by_text_patterns(soup: BeautifulSoup, paper_id: str) -> List[Review]:
    """Last-resort parser: scan the full text for comment markers."""
    reviews: List[Review] = []
    full_text = soup.get_text(separator="\n")

    # Split on patterns like "RC1:", "RC 1:", "Referee Comment 1", etc.
    split_pattern = re.compile(
        r"(?:^|\n)\s*(?:(?:Referee|Anonymous Referee)\s*(?:Comment|Report)?\s*#?\s*(\d+)"
        r"|(?:(RC|AC|EC|CC|CEC)\s*(\d+)))\s*[:\-]?\s*",
        re.IGNORECASE | re.MULTILINE,
    )

    matches = list(split_pattern.finditer(full_text))
    if not matches:
        return reviews

    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        text = full_text[start:end].strip()

        if not text:
            continue

        # Determine comment type and number
        if match.group(1):
            # "Referee Comment #N" style
            comment_type = "RC"
            comment_num = int(match.group(1))
        else:
            comment_type = match.group(2).upper()
            comment_num = int(match.group(3))

        date, reviewer_name, is_anonymous = _extract_meta_from_text("", text)

        review_id = f"{paper_id}-{comment_type}{comment_num}"
        review = Review(
            review_id=review_id,
            paper_id=paper_id,
            reviewer_number=comment_num,
            reviewer_type=comment_type,
            text=text,
            date=date,
            round=_infer_round(comment_num, comment_type, reviews),
            is_anonymous=is_anonymous,
            reviewer_name=reviewer_name,
        )
        reviews.append(review)

    return reviews


# ---------------------------------------------------------------------------
# Helper: extract metadata from a comment element
# ---------------------------------------------------------------------------

def _extract_comment_meta(element: Tag) -> Tuple[str, str, bool]:
    """Extract date, reviewer name, and anonymity from a comment header."""
    date = ""
    reviewer_name = ""
    is_anonymous = True

    # Look for date patterns
    text = element.get_text(separator=" ", strip=True)
    date_match = re.search(
        r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})",
        text,
        re.IGNORECASE,
    )
    if date_match:
        date = date_match.group(1)

    # ISO date pattern
    if not date:
        iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", text)
        if iso_match:
            date = iso_match.group(1)

    # Look for reviewer name
    name_match = re.search(
        r"(?:by|from|referee|reviewer)[:\s]+([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+)+)",
        text,
        re.IGNORECASE,
    )
    if name_match:
        reviewer_name = name_match.group(1).strip()
        is_anonymous = False

    if "anonymous" in text.lower():
        is_anonymous = True
        reviewer_name = ""

    return date, reviewer_name, is_anonymous


def _extract_comment_text(element: Tag) -> str:
    """Extract the body text of a comment, skipping the header."""
    # Try to find a dedicated body/content sub-element
    body = element.find(class_=re.compile(r"(body|content|text|comment-text)", re.I))
    if body:
        return body.get_text(separator="\n", strip=True)

    # Try finding <p> elements within the container
    paragraphs = element.find_all("p")
    if paragraphs:
        return "\n\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))

    # Fall back to full text, stripping the first line (likely the header)
    full = element.get_text(separator="\n", strip=True)
    lines = full.split("\n")
    if len(lines) > 1:
        return "\n".join(lines[1:]).strip()
    return full


def _parse_comment_container(
    container: Tag, paper_id: str, existing: List[Review]
) -> Optional[Review]:
    """Parse a single comment container element."""
    text_content = container.get_text(separator=" ", strip=True)

    # Try to identify the comment type from the container
    m = re.search(r"(RC|AC|EC|CC|CEC)\s*(\d+)", text_content, re.IGNORECASE)
    if not m:
        return None

    comment_type = m.group(1).upper()
    comment_num = int(m.group(2))

    date, reviewer_name, is_anonymous = _extract_comment_meta(container)
    text = _extract_comment_text(container)
    if not text:
        return None

    review_id = f"{paper_id}-{comment_type}{comment_num}"
    return Review(
        review_id=review_id,
        paper_id=paper_id,
        reviewer_number=comment_num,
        reviewer_type=comment_type,
        text=text,
        date=date,
        round=_infer_round(comment_num, comment_type, existing),
        is_anonymous=is_anonymous,
        reviewer_name=reviewer_name,
    )


def _extract_meta_from_text(heading: str, text: str) -> Tuple[str, str, bool]:
    """Extract metadata from heading text and body text."""
    combined = f"{heading} {text[:500]}"
    date = ""
    reviewer_name = ""
    is_anonymous = True

    date_match = re.search(
        r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})",
        combined,
        re.IGNORECASE,
    )
    if date_match:
        date = date_match.group(1)

    if not date:
        iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", combined)
        if iso_match:
            date = iso_match.group(1)

    if "anonymous" not in combined.lower():
        name_match = re.search(
            r"(?:by|from)[:\s]+([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+)+)",
            combined,
        )
        if name_match:
            reviewer_name = name_match.group(1).strip()
            is_anonymous = False

    return date, reviewer_name, is_anonymous


def _infer_round(
    comment_num: int, comment_type: str, existing: List[Review]
) -> int:
    """Infer the review round.

    If we've already seen this (type, num) combination, this is a later round.
    """
    same = [
        r for r in existing
        if r.reviewer_type == comment_type and r.reviewer_number == comment_num
    ]
    return len(same) + 1


# ---------------------------------------------------------------------------
# Article page parsing
# ---------------------------------------------------------------------------

def parse_article_page(html: str, paper_id: str, journal: str = "") -> Paper:
    """Parse an EGU article landing page for title and abstract."""
    soup = BeautifulSoup(html, "html.parser")

    title = _extract_title(soup)
    abstract = _extract_abstract(soup)

    return Paper(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        journal=journal,
    )


def _extract_title(soup: BeautifulSoup) -> str:
    """Extract the paper title from the article page."""
    # Try <meta> tag first (most reliable)
    meta_title = soup.find("meta", attrs={"name": "citation_title"})
    if meta_title and meta_title.get("content"):
        return meta_title["content"].strip()

    # Try the page <title>
    title_tag = soup.find("title")
    if title_tag:
        text = title_tag.get_text(strip=True)
        # Remove journal name suffix if present
        for suffix in [" - Solid Earth", " - The Cryosphere", " - Ocean Science",
                       " - Geoscientific Model Development",
                       " - Atmospheric Chemistry and Physics"]:
            if text.endswith(suffix):
                text = text[: -len(suffix)]
        return text.strip()

    # Try <h1> with article-title class
    h1 = soup.find(class_=re.compile(r"article.?title", re.I))
    if h1:
        return h1.get_text(strip=True)

    # Generic <h1>
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)

    return ""


def _extract_abstract(soup: BeautifulSoup) -> str:
    """Extract the abstract text from the article page."""
    # Try <meta> tag
    meta_abs = soup.find("meta", attrs={"name": "citation_abstract"})
    if meta_abs and meta_abs.get("content"):
        return meta_abs["content"].strip()

    # Try dedicated abstract section
    abstract_section = soup.find(class_=re.compile(r"abstract", re.I))
    if abstract_section:
        # Skip the "Abstract" heading itself
        paragraphs = abstract_section.find_all("p")
        if paragraphs:
            return "\n\n".join(p.get_text(strip=True) for p in paragraphs)
        return abstract_section.get_text(strip=True)

    # Try finding by heading
    for heading in soup.find_all(re.compile(r"^h[1-6]$")):
        if "abstract" in heading.get_text(strip=True).lower():
            text_parts: List[str] = []
            sibling = heading.next_sibling
            while sibling:
                if isinstance(sibling, Tag) and sibling.name and re.match(r"^h[1-6]$", sibling.name):
                    break
                if isinstance(sibling, Tag):
                    text_parts.append(sibling.get_text(strip=True))
                sibling = sibling.next_sibling
            if text_parts:
                return "\n\n".join(text_parts)

    return ""


# ── Public helpers ─────────────────────────────────────────────────────────

def extract_rc_reviews_round1(reviews: List[Review]) -> List[Review]:
    """Filter to only RC (referee) reviews from round 1."""
    return [r for r in reviews if r.reviewer_type == "RC" and r.round == 1]


def _extract_comment_metadata(header_text: str) -> Tuple[str, str, bool]:
    """
    Public helper to extract (date, reviewer_name, is_anonymous) from a
    raw header string — usable without a BeautifulSoup Tag.
    """
    date = ""
    reviewer_name = ""
    is_anonymous = True

    date_match = re.search(
        r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})",
        header_text, re.IGNORECASE,
    )
    if date_match:
        date = date_match.group(1)
    if not date:
        iso = re.search(r"(\d{4}-\d{2}-\d{2})", header_text)
        if iso:
            date = iso.group(1)

    if re.search(r"anonymous", header_text, re.IGNORECASE):
        is_anonymous = True
        reviewer_name = ""
    else:
        name_match = re.search(
            r"(?:Dr\.\s*)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",
            header_text,
        )
        if name_match:
            skip = {"Anonymous", "Referee", "Comment", "Author", "Jan", "Feb",
                    "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                    "Nov", "Dec"}
            candidate = name_match.group(1)
            if candidate.split()[0] not in skip:
                reviewer_name = candidate
                is_anonymous = False

    return date, reviewer_name, is_anonymous
