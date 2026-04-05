"""
Phase 5 – LLM vs Human Comparison

Compares LLM-generated reviewer ensembles against human reviewer ensembles
in the structured axis space. Also replicates Abdulhai et al. (2026) generic
embedding metrics for geoscience.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
from scipy.spatial.distance import cosine, jensenshannon
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src.database import get_connection, init_db


# ── Helpers ───────────────────────────────────────────────────────────────

def _load_axis_ids(conn) -> List[str]:
    return [r[0] for r in conn.execute(
        "SELECT axis_id FROM axes ORDER BY axis_id"
    ).fetchall()]


def _load_score_matrix(conn, source: str = "human") -> pd.DataFrame:
    """
    Load axis scores as a matrix (review_id x axis_id).
    source: "human" (RC reviews) or "llm" (llm_reviews table).
    """
    if source == "human":
        query = """
            SELECT s.review_id, s.axis_id, s.score, r.paper_id
            FROM review_axis_scores s
            JOIN reviews r ON s.review_id = r.review_id
            WHERE r.reviewer_type = 'RC' AND r.round = 1
        """
    else:
        query = """
            SELECT s.review_id, s.axis_id, s.score, r.paper_id
            FROM review_axis_scores s
            JOIN llm_reviews r ON s.review_id = r.review_id
        """

    df = conn.execute(query).fetchdf()
    if df.empty:
        return pd.DataFrame()

    # Pivot to matrix
    matrix = df.pivot_table(
        index="review_id", columns="axis_id", values="score", fill_value=0.0
    )
    # Attach paper_id
    paper_map = df[["review_id", "paper_id"]].drop_duplicates().set_index("review_id")
    matrix = matrix.join(paper_map)
    return matrix


def _ensemble_coverage(vectors: np.ndarray) -> np.ndarray:
    """Max score per axis across all reviewers (axis=0)."""
    return np.max(vectors, axis=0)


def _ensemble_diversity(vectors: np.ndarray) -> float:
    """Mean pairwise cosine distance between reviewer vectors."""
    n = len(vectors)
    if n < 2:
        return 0.0
    distances = []
    for i in range(n):
        for j in range(i + 1, n):
            d = cosine(vectors[i], vectors[j])
            distances.append(d if not np.isnan(d) else 0.0)
    return float(np.mean(distances)) if distances else 0.0


def _coverage_breadth(coverage: np.ndarray, threshold: float = 2.0) -> int:
    """Number of axes with ensemble score >= threshold."""
    return int(np.sum(coverage >= threshold))


# ── Per-paper ensemble metrics ────────────────────────────────────────────

def compute_ensemble_metrics(
    conn, source: str = "human", axis_ids: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Compute coverage, diversity, breadth for every paper for the given source.
    Returns a DataFrame with columns:
        paper_id, coverage_<axis_id>..., diversity, breadth, n_reviewers
    """
    if axis_ids is None:
        axis_ids = _load_axis_ids(conn)

    matrix = _load_score_matrix(conn, source)
    if matrix.empty:
        logger.warning(f"No {source} scores found in DB")
        return pd.DataFrame()

    records = []
    for paper_id, group in matrix.groupby("paper_id"):
        score_cols = [a for a in axis_ids if a in group.columns]
        if not score_cols:
            continue
        vectors = group[score_cols].values  # shape (n_reviewers, n_axes)

        coverage = _ensemble_coverage(vectors)
        diversity = _ensemble_diversity(vectors)
        breadth = _coverage_breadth(coverage)

        rec = {"paper_id": paper_id, "diversity": diversity,
               "breadth": breadth, "n_reviewers": len(vectors)}
        for i, ax in enumerate(score_cols):
            rec[f"cov_{ax}"] = coverage[i]
        records.append(rec)

    return pd.DataFrame(records)


# ── Coverage gap analysis ─────────────────────────────────────────────────

def compute_coverage_gap(
    human_df: pd.DataFrame, llm_df: pd.DataFrame, axis_ids: List[str]
) -> pd.DataFrame:
    """
    Per-axis coverage gap: human_coverage - llm_coverage.
    Returns a DataFrame indexed by paper_id with gap columns.
    """
    cov_cols = [f"cov_{a}" for a in axis_ids]
    common_papers = set(human_df["paper_id"]) & set(llm_df["paper_id"])
    if not common_papers:
        logger.warning("No common papers between human and LLM sets")
        return pd.DataFrame()

    h = human_df[human_df["paper_id"].isin(common_papers)].set_index("paper_id")
    l = llm_df[llm_df["paper_id"].isin(common_papers)].set_index("paper_id")

    valid_cov = [c for c in cov_cols if c in h.columns and c in l.columns]
    gap = h[valid_cov] - l[valid_cov]
    gap.columns = [c.replace("cov_", "gap_") for c in gap.columns]
    return gap.reset_index()


# ── Abdulhai et al. metric replication ───────────────────────────────────

def compute_jsd_pairs(
    conn, source: str = "human", vocab_size: int = 5000
) -> Dict[str, float]:
    """
    Compute Jensen-Shannon Divergence between review pairs for a paper.
    Uses unigram distributions over the top vocab_size words.
    """
    from collections import Counter
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    if source == "human":
        query = """
            SELECT paper_id, review_id, text FROM reviews
            WHERE reviewer_type = 'RC' AND round = 1
        """
    else:
        query = "SELECT paper_id, review_id, text FROM llm_reviews"

    df = conn.execute(query).fetchdf()
    if df.empty:
        return {}

    # Build vocabulary from all reviews
    all_words = []
    for text in df["text"]:
        all_words.extend(text.lower().split())
    vocab = [w for w, _ in Counter(all_words).most_common(vocab_size)]
    vocab_set = set(vocab)
    vocab_list = sorted(vocab)

    def to_dist(text: str) -> np.ndarray:
        words = text.lower().split()
        counts = Counter(w for w in words if w in vocab_set)
        total = sum(counts.values()) or 1
        return np.array([counts.get(w, 0) / total for w in vocab_list])

    jsd_scores = {}
    for paper_id, group in df.groupby("paper_id"):
        if len(group) < 2:
            continue
        reviews = group["text"].tolist()
        dists = [to_dist(r) for r in reviews]
        jsds = []
        for i in range(len(dists)):
            for j in range(i + 1, len(dists)):
                jsds.append(float(jensenshannon(dists[i], dists[j])))
        jsd_scores[paper_id] = float(np.mean(jsds)) if jsds else 0.0

    return jsd_scores


def compute_pca_embeddings(
    conn, source: str = "human", model_name: str = "all-MiniLM-L6-v2"
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Embed review texts using a sentence-transformer and run PCA.
    Returns (coords_2d, review_ids, paper_ids).
    """
    from sentence_transformers import SentenceTransformer

    if source == "human":
        query = """
            SELECT review_id, paper_id, text FROM reviews
            WHERE reviewer_type = 'RC' AND round = 1
        """
    else:
        query = "SELECT review_id, paper_id, text FROM llm_reviews"

    df = conn.execute(query).fetchdf()
    if df.empty:
        return np.array([]), [], []

    model = SentenceTransformer(model_name)
    embeddings = model.encode(df["text"].tolist(), show_progress_bar=True)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)

    return coords, df["review_id"].tolist(), df["paper_id"].tolist()


# ── Statistical comparison ────────────────────────────────────────────────

def stat_tests(
    human_df: pd.DataFrame, llm_df: pd.DataFrame, axis_ids: List[str]
) -> pd.DataFrame:
    """
    Per-axis: paired Wilcoxon test + Cohen's d for coverage gap.
    Returns DataFrame with columns: axis_id, mean_human, mean_llm, gap, p_value, cohen_d
    """
    cov_cols = [f"cov_{a}" for a in axis_ids]
    common = set(human_df["paper_id"]) & set(llm_df["paper_id"])
    if not common:
        return pd.DataFrame()

    h = human_df[human_df["paper_id"].isin(common)].set_index("paper_id")
    l = llm_df[llm_df["paper_id"].isin(common)].set_index("paper_id")

    records = []
    for col in cov_cols:
        if col not in h.columns or col not in l.columns:
            continue
        axis_id = col.replace("cov_", "")
        hv = h[col].values
        lv = l[col].values
        _, p = stats.wilcoxon(hv, lv, zero_method="wilcox", alternative="two-sided")
        diff = hv - lv
        d = diff.mean() / (diff.std() + 1e-9)
        records.append({
            "axis_id": axis_id,
            "mean_human": float(hv.mean()),
            "mean_llm": float(lv.mean()),
            "gap": float(diff.mean()),
            "p_value": float(p),
            "cohen_d": float(d),
        })

    return pd.DataFrame(records).sort_values("gap", ascending=False)


def diversity_comparison(
    human_df: pd.DataFrame, llm_df: pd.DataFrame
) -> dict:
    """
    Compare overall diversity: human vs LLM.
    Returns dict with stats.
    """
    h_div = human_df["diversity"].dropna().values
    l_div = llm_df["diversity"].dropna().values
    _, p = stats.mannwhitneyu(h_div, l_div, alternative="two-sided")
    d = (h_div.mean() - l_div.mean()) / (
        np.sqrt((h_div.std() ** 2 + l_div.std() ** 2) / 2) + 1e-9
    )
    return {
        "human_mean_diversity": float(h_div.mean()),
        "human_std_diversity": float(h_div.std()),
        "llm_mean_diversity": float(l_div.mean()),
        "llm_std_diversity": float(l_div.std()),
        "mann_whitney_p": float(p),
        "cohen_d": float(d),
        "n_human_papers": len(h_div),
        "n_llm_papers": len(l_div),
    }


# ── Summary report ────────────────────────────────────────────────────────

def generate_summary(conn) -> dict:
    """
    Generate the key comparison summary used for the pitch to Jaques lab.
    """
    axis_ids = _load_axis_ids(conn)
    if not axis_ids:
        return {"error": "No axes found. Run Phase 2 first."}

    human_df = compute_ensemble_metrics(conn, "human", axis_ids)
    llm_df = compute_ensemble_metrics(conn, "llm", axis_ids)

    if human_df.empty:
        return {"error": "No human scores found. Run Phase 1 & 3 first."}

    summary = {}

    # Coverage breadth
    summary["human_avg_breadth"] = float(human_df["breadth"].mean())
    if not llm_df.empty:
        summary["llm_avg_breadth"] = float(llm_df["breadth"].mean())
        summary["breadth_gap"] = (
            summary["human_avg_breadth"] - summary["llm_avg_breadth"]
        )

    # Diversity
    summary["human_avg_diversity"] = float(human_df["diversity"].mean())
    if not llm_df.empty:
        summary["llm_avg_diversity"] = float(llm_df["diversity"].mean())
        div_comp = diversity_comparison(human_df, llm_df)
        summary["diversity_comparison"] = div_comp

    # Per-axis stats
    if not llm_df.empty:
        tests = stat_tests(human_df, llm_df, axis_ids)
        if not tests.empty:
            # Top axes where LLM falls short
            gaps = tests[tests["gap"] > 0].sort_values("gap", ascending=False)
            summary["axes_llm_undercovers"] = gaps[["axis_id", "gap", "p_value"]].head(5).to_dict("records")
            # Top axes where LLM overcovers
            over = tests[tests["gap"] < 0].sort_values("gap")
            summary["axes_llm_overcovers"] = over[["axis_id", "gap", "p_value"]].head(3).to_dict("records")
            summary["per_axis_tests"] = tests.to_dict("records")

    # Key sentence
    h_b = summary.get("human_avg_breadth", "?")
    l_b = summary.get("llm_avg_breadth", "?")
    worst = (summary.get("axes_llm_undercovers") or [{}])[:3]
    worst_names = [a.get("axis_id", "") for a in worst]
    summary["key_sentence"] = (
        f"Human reviewer ensembles cover {h_b:.1f} axes on average. "
        f"A standard LLM reviewer covers {l_b:.1f}. "
        f"The coverage gap is largest on: {', '.join(worst_names)}."
    ) if isinstance(h_b, float) and isinstance(l_b, float) else "(Insufficient data)"

    return summary


def main():
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.info("Running LLM vs Human comparison")

    conn = get_connection()
    init_db(conn)

    summary = generate_summary(conn)
    out_path = config.SCORES_DIR / "comparison_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    logger.info("Summary saved to {}", out_path)

    if "key_sentence" in summary:
        print("\n" + "=" * 70)
        print(summary["key_sentence"])
        print("=" * 70 + "\n")

    conn.close()


if __name__ == "__main__":
    main()
