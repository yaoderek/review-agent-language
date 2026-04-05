"""
Phase 4: Generic embedding analysis replicating Abdulhai et al. (2026).

Embeds all review texts using sentence-transformers, runs dimensionality
reduction (PCA, t-SNE), computes Jensen-Shannon Divergence between review
pairs, and compares generic embedding distances to axis-space distances.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.spatial.distance import cosine as cosine_distance
from scipy.stats import entropy, spearmanr

import config
from src.database import get_connection, get_axis_scores


# ── Constants ────────────────────────────────────────────────────────────

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ── Embedding ────────────────────────────────────────────────────────────

def embed_reviews(texts: List[str], model_name: str = EMBEDDING_MODEL_NAME) -> np.ndarray:
    """Embed review texts using sentence-transformers. Returns (n, dim) array."""
    from sentence_transformers import SentenceTransformer

    logger.info(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    logger.info(f"Embedding {len(texts)} reviews...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    return np.array(embeddings, dtype=np.float32)


# ── Dimensionality Reduction ─────────────────────────────────────────────

def run_pca(embeddings: np.ndarray, n_components: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Run PCA on embeddings. Returns (projections, explained_variance_ratio)."""
    from sklearn.decomposition import PCA

    logger.info(f"Running PCA with {n_components} components...")
    pca = PCA(n_components=n_components, random_state=42)
    projections = pca.fit_transform(embeddings)
    return projections, pca.explained_variance_ratio_


def run_tsne(embeddings: np.ndarray, n_components: int = 2, perplexity: float = 30.0) -> np.ndarray:
    """Run t-SNE on embeddings. Returns (n, n_components) projections."""
    from sklearn.manifold import TSNE

    effective_perplexity = min(perplexity, max(5.0, len(embeddings) - 1))
    logger.info(f"Running t-SNE with perplexity={effective_perplexity}...")
    tsne = TSNE(
        n_components=n_components,
        perplexity=effective_perplexity,
        random_state=42,
        n_iter=1000,
    )
    return tsne.fit_transform(embeddings)


# ── Jensen-Shannon Divergence ────────────────────────────────────────────

def _unigram_distribution(text: str, vocab: Optional[List[str]] = None) -> np.ndarray:
    """Compute unigram probability distribution for a text."""
    tokens = text.lower().split()
    counts = Counter(tokens)

    if vocab is None:
        vocab = sorted(counts.keys())

    dist = np.array([counts.get(w, 0) for w in vocab], dtype=float)
    total = dist.sum()
    if total > 0:
        dist /= total
    else:
        dist = np.ones(len(vocab)) / len(vocab)
    return dist


def _jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute JSD between two probability distributions."""
    # Add small epsilon to avoid log(0)
    eps = 1e-12
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * entropy(p, m, base=2) + 0.5 * entropy(q, m, base=2))


def compute_pairwise_jsd(
    texts: List[str], review_ids: List[str], paper_ids: List[str]
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute JSD between all review pairs using unigram distributions.

    Returns:
        within_paper_jsd: {paper_id: mean JSD among its reviews}
        between_paper_jsd: {"mean": float, "std": float}
    """
    # Build shared vocabulary from all texts
    all_tokens: set = set()
    for text in texts:
        all_tokens.update(text.lower().split())
    vocab = sorted(all_tokens)
    logger.info(f"Vocabulary size: {len(vocab)}")

    # Compute distributions
    distributions = [_unigram_distribution(t, vocab) for t in texts]

    # Group by paper
    paper_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, pid in enumerate(paper_ids):
        paper_to_indices[pid].append(i)

    # Within-paper JSD
    within_paper_jsd: Dict[str, float] = {}
    for pid, indices in paper_to_indices.items():
        if len(indices) < 2:
            continue
        jsds = []
        for i, j in combinations(indices, 2):
            jsds.append(_jensen_shannon_divergence(distributions[i], distributions[j]))
        within_paper_jsd[pid] = float(np.mean(jsds))

    # Between-paper JSD (sample pairs from different papers)
    between_jsds: List[float] = []
    paper_list = list(paper_to_indices.keys())
    rng = np.random.RandomState(42)

    # Sample up to 1000 between-paper pairs for efficiency
    max_between_pairs = 1000
    sampled = 0
    if len(paper_list) >= 2:
        for _ in range(max_between_pairs * 3):  # oversample to reach target
            if sampled >= max_between_pairs:
                break
            p1, p2 = rng.choice(paper_list, size=2, replace=False)
            i = rng.choice(paper_to_indices[p1])
            j = rng.choice(paper_to_indices[p2])
            between_jsds.append(
                _jensen_shannon_divergence(distributions[i], distributions[j])
            )
            sampled += 1

    between_paper_jsd = {
        "mean": float(np.mean(between_jsds)) if between_jsds else 0.0,
        "std": float(np.std(between_jsds)) if between_jsds else 0.0,
        "n_pairs": len(between_jsds),
    }

    return within_paper_jsd, between_paper_jsd


# ── Axis-Space vs. Generic Embedding Comparison ─────────────────────────

def compare_distances(
    embeddings: np.ndarray,
    review_ids: List[str],
    paper_ids: List[str],
    axis_vectors: Dict[str, np.ndarray],
) -> dict:
    """
    Compare pairwise distances in generic embedding space vs. axis space.

    For within-paper review pairs, compute cosine distance in both spaces
    and test correlation.
    """
    # Group by paper
    paper_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, pid in enumerate(paper_ids):
        paper_to_indices[pid].append(i)

    generic_dists: List[float] = []
    axis_dists: List[float] = []

    for pid, indices in paper_to_indices.items():
        if len(indices) < 2:
            continue
        for i, j in combinations(indices, 2):
            rid_i, rid_j = review_ids[i], review_ids[j]
            if rid_i not in axis_vectors or rid_j not in axis_vectors:
                continue

            # Generic embedding distance
            e_i, e_j = embeddings[i], embeddings[j]
            n1, n2 = np.linalg.norm(e_i), np.linalg.norm(e_j)
            if n1 > 0 and n2 > 0:
                g_dist = cosine_distance(e_i, e_j)
            else:
                g_dist = 1.0

            # Axis-space distance
            a_i, a_j = axis_vectors[rid_i], axis_vectors[rid_j]
            na1, na2 = np.linalg.norm(a_i), np.linalg.norm(a_j)
            if na1 > 0 and na2 > 0:
                a_dist = cosine_distance(a_i, a_j)
            else:
                a_dist = 1.0

            generic_dists.append(float(g_dist))
            axis_dists.append(float(a_dist))

    result = {
        "n_pairs": len(generic_dists),
        "generic_distance": {
            "mean": float(np.mean(generic_dists)) if generic_dists else 0.0,
            "std": float(np.std(generic_dists)) if generic_dists else 0.0,
        },
        "axis_distance": {
            "mean": float(np.mean(axis_dists)) if axis_dists else 0.0,
            "std": float(np.std(axis_dists)) if axis_dists else 0.0,
        },
    }

    if len(generic_dists) >= 3:
        corr, pval = spearmanr(generic_dists, axis_dists)
        result["correlation"] = {
            "spearman_r": float(corr),
            "p_value": float(pval),
        }
    else:
        result["correlation"] = {"spearman_r": None, "p_value": None}

    return result


# ── Save ─────────────────────────────────────────────────────────────────

def save_embeddings(
    embeddings: np.ndarray,
    pca_projections: np.ndarray,
    tsne_projections: np.ndarray,
    review_ids: List[str],
    paper_ids: List[str],
    output_dir: Optional[Path] = None,
) -> None:
    """Save embeddings and projections as numpy arrays."""
    out = output_dir or config.EMBEDDINGS_DIR
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "review_embeddings.npy", embeddings)
    np.save(out / "pca_projections.npy", pca_projections)
    np.save(out / "tsne_projections.npy", tsne_projections)

    metadata = {"review_ids": review_ids, "paper_ids": paper_ids}
    with open(out / "embedding_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved embeddings and projections to {out}")


def save_comparison_data(
    within_jsd: Dict[str, float],
    between_jsd: dict,
    distance_comparison: dict,
    output_dir: Optional[Path] = None,
) -> None:
    """Save JSD and distance comparison results."""
    out = output_dir or config.EMBEDDINGS_DIR
    out.mkdir(parents=True, exist_ok=True)

    data = {
        "within_paper_jsd": within_jsd,
        "between_paper_jsd": between_jsd,
        "distance_comparison": distance_comparison,
    }
    path = out / "generic_vs_axis_comparison.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved comparison data to {path}")


# ── Main ─────────────────────────────────────────────────────────────────

def main() -> dict:
    """Run the full generic embedding analysis pipeline."""
    conn = get_connection()

    # Load reviews with sufficient length
    reviews_df = conn.execute(f"""
        SELECT r.review_id, r.paper_id, r.text, r.word_count
        FROM reviews r
        WHERE r.reviewer_type = 'RC' AND r.round = 1
          AND r.word_count >= {config.MIN_REVIEW_WORDS}
        ORDER BY r.paper_id, r.reviewer_number
    """).fetchdf()

    if reviews_df.empty:
        logger.warning("No reviews found. Check that Phase 1 has been run.")
        conn.close()
        return {}

    logger.info(f"Found {len(reviews_df)} reviews for embedding")

    texts = reviews_df["text"].tolist()
    review_ids = reviews_df["review_id"].astype(str).tolist()
    paper_ids = reviews_df["paper_id"].astype(str).tolist()

    # Step 1: Embed
    embeddings = embed_reviews(texts)
    logger.info(f"Embedding shape: {embeddings.shape}")

    # Step 2: Dimensionality reduction
    pca_proj, pca_var = run_pca(embeddings)
    logger.info(f"PCA explained variance: {pca_var}")

    tsne_proj = run_tsne(embeddings)

    # Step 3: Save embeddings
    save_embeddings(embeddings, pca_proj, tsne_proj, review_ids, paper_ids)

    # Step 4: JSD analysis
    logger.info("Computing Jensen-Shannon Divergence...")
    within_jsd, between_jsd = compute_pairwise_jsd(texts, review_ids, paper_ids)
    logger.info(
        f"Within-paper JSD: mean={np.mean(list(within_jsd.values())):.4f} "
        f"(n={len(within_jsd)} papers)"
    )
    logger.info(f"Between-paper JSD: mean={between_jsd['mean']:.4f}")

    # Step 5: Compare generic vs axis distances
    logger.info("Comparing generic embedding distances to axis-space distances...")
    axes_df = conn.execute("SELECT axis_id FROM axes ORDER BY axis_id").fetchdf()
    axis_ids = axes_df["axis_id"].tolist()

    axis_vectors: Dict[str, np.ndarray] = {}
    if axis_ids:
        all_scores = get_axis_scores(conn)
        if not all_scores.empty:
            for rid, grp in all_scores.groupby("review_id"):
                score_map = dict(zip(grp["axis_id"], grp["score"]))
                vec = np.array([score_map.get(a, 0.0) for a in axis_ids], dtype=float)
                axis_vectors[str(rid)] = vec

    distance_comparison = compare_distances(embeddings, review_ids, paper_ids, axis_vectors)

    # Step 6: Save comparison data
    save_comparison_data(within_jsd, between_jsd, distance_comparison)

    conn.close()
    logger.info("Generic embedding analysis complete.")

    return {
        "n_reviews_embedded": len(texts),
        "embedding_dim": int(embeddings.shape[1]),
        "pca_explained_variance": pca_var.tolist(),
        "within_paper_jsd_mean": float(np.mean(list(within_jsd.values()))) if within_jsd else 0.0,
        "between_paper_jsd_mean": between_jsd["mean"],
        "distance_comparison": distance_comparison,
    }


if __name__ == "__main__":
    main()
