"""
Global configuration for the Geoscience Review Diversity project.
"""
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = DATA_DIR / "outputs"
DIMENSIONS_DIR = OUTPUTS_DIR / "dimensions"
EMBEDDINGS_DIR = OUTPUTS_DIR / "embeddings"
SCORES_DIR = OUTPUTS_DIR / "scores"
FIGURES_DIR = OUTPUTS_DIR / "figures"

DB_PATH = PROCESSED_DIR / "reviews.duckdb"

# ── API Keys ───────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── Scraping ───────────────────────────────────────────────────────────
CRAWL_DELAY_SECONDS = 1.0
USER_AGENT = (
    "GeoscienceReviewDiversity/1.0 "
    "(research project; epistemic diversity in peer review; "
    "contact: yaoderek)"
)
MAX_RETRIES = 3

# Target years: 2021-2024 (MVP range)
TARGET_YEARS = list(range(2021, 2025))

# ── EGU Journals ───────────────────────────────────────────────────────
JOURNALS = {
    "se": {
        "name": "Solid Earth",
        "domain": "se.copernicus.org",
        "base_url": "https://se.copernicus.org",
        "subfield": "solid_earth",
    },
    "tc": {
        "name": "The Cryosphere",
        "domain": "tc.copernicus.org",
        "base_url": "https://tc.copernicus.org",
        "subfield": "cryosphere",
    },
    "gmd": {
        "name": "Geoscientific Model Development",
        "domain": "gmd.copernicus.org",
        "base_url": "https://gmd.copernicus.org",
        "subfield": "modeling",
    },
    "os": {
        "name": "Ocean Science",
        "domain": "os.copernicus.org",
        "base_url": "https://os.copernicus.org",
        "subfield": "ocean",
    },
    "acp": {
        "name": "Atmospheric Chemistry and Physics",
        "domain": "acp.copernicus.org",
        "base_url": "https://acp.copernicus.org",
        "subfield": "atmosphere",
    },
}

# MVP: start with Solid Earth only
MVP_JOURNALS = ["se"]

# ── LLM Config ─────────────────────────────────────────────────────────
# Using OpenAI GPT-4o as the judge/reviewer model
LLM_PROVIDER = "openai"
SCORER_MODEL = "gpt-4o"
EXTRACTION_MODEL = "gpt-4o"
REVIEWER_MODELS = ["gpt-4o"]

# ── Phase 2: Axis Derivation ──────────────────────────────────────────
MIN_CLUSTER_SIZE = 10
TARGET_N_AXES = (8, 12)  # target range

# ── Phase 3: Scoring ──────────────────────────────────────────────────
SCORE_RANGE = (0, 3)  # 0=absent, 1=brief, 2=substantive, 3=central

# ── Phase 4: Analysis ─────────────────────────────────────────────────
MIN_REVIEW_WORDS = 200
MIN_REVIEWERS_PER_PAPER = 2
