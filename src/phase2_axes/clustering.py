"""
Phase 2 – Step 2: Cluster extracted dimensions into canonical epistemic axes.

Embeds dimension labels+descriptions with sentence-transformers, runs both
BERTopic and hierarchical (agglomerative) clustering, picks the best k by
silhouette score, then uses Claude to synthesise clean axis definitions.
"""
from __future__ import annotations

import asyncio
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm

# Allow running as script or as module
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src.database import get_connection, init_db
from src.models import AxisDefinition, DimensionDifference
from src.phase2_axes.difference_extractor import (
    load_all_cached_extractions,
    load_all_dimensions,
)

EMBEDDINGS_DIR = config.EMBEDDINGS_DIR
EMBEDDING_MODEL_PREFERRED = "allenai/specter2"
EMBEDDING_MODEL_FALLBACK = "sentence-transformers/all-MiniLM-L6-v2"

AXIS_SYNTHESIS_PROMPT = """\
You are a geoscience peer-review methodology expert.

Below are the {n} most representative dimension labels and descriptions from a
cluster of reviewer comments.  These all belong to a single epistemic axis.

{exemplars_block}

Synthesise ONE canonical axis from these examples.  Return valid JSON only:

{{
  "name": "Short axis name (2-6 words)",
  "definition": "Two-sentence definition of what this axis captures.",
  "high_score_description": "What a score of 3 (central focus) looks like in a review.",
  "low_score_description": "What a score of 0 (absent) looks like in a review."
}}
"""


# ── Embedding ─────────────────────────────────────────────────────────────

def _load_embedding_model():
    """Load a sentence-transformer model, falling back if the preferred is unavailable."""
    from sentence_transformers import SentenceTransformer

    for model_name in (EMBEDDING_MODEL_PREFERRED, EMBEDDING_MODEL_FALLBACK):
        try:
            logger.info("Loading embedding model: {}", model_name)
            model = SentenceTransformer(model_name)
            logger.info("Loaded {}", model_name)
            return model, model_name
        except Exception as exc:
            logger.warning("Could not load {}: {}", model_name, exc)

    raise RuntimeError("No sentence-transformer model available")


def embed_dimensions(
    dimensions: List[DimensionDifference],
    model=None,
) -> np.ndarray:
    """Embed dimension label+description strings.  Returns (N, D) array."""
    if model is None:
        model, _ = _load_embedding_model()

    texts = [f"{d.label}: {d.description}" for d in dimensions]
    logger.info("Embedding {} dimension texts", len(texts))
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    return np.array(embeddings)


def save_embeddings(
    embeddings: np.ndarray,
    dimensions: List[DimensionDifference],
    labels: Optional[np.ndarray] = None,
    model_name: str = "",
) -> None:
    """Persist embeddings and metadata to disk."""
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_DIR / "dimension_embeddings.npy", embeddings)

    meta = [
        {"label": d.label, "description": d.description, "paper_id": d.paper_id,
         "reviewer": d.reviewer}
        for d in dimensions
    ]
    (EMBEDDINGS_DIR / "dimension_meta.json").write_text(json.dumps(meta, indent=2))

    if labels is not None:
        np.save(EMBEDDINGS_DIR / "cluster_labels.npy", labels)

    info = {"model_name": model_name, "n_dimensions": len(dimensions),
            "embedding_dim": int(embeddings.shape[1])}
    (EMBEDDINGS_DIR / "embedding_info.json").write_text(json.dumps(info, indent=2))
    logger.info("Saved embeddings to {}", EMBEDDINGS_DIR)


# ── Clustering ────────────────────────────────────────────────────────────

def run_hierarchical_clustering(
    embeddings: np.ndarray,
    k_range: Tuple[int, int] = (8, 15),
) -> Tuple[np.ndarray, int, float]:
    """Run AgglomerativeClustering for k in k_range, return best labels.
    Reduces to 10-d via UMAP first so Euclidean/Ward linkage works well."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from umap import UMAP

    # Reduce to 10-d before clustering (standard BERTopic approach)
    logger.info("Reducing to 10d via UMAP before clustering...")
    reducer = UMAP(n_components=10, n_neighbors=15, min_dist=0.0,
                   metric="cosine", random_state=42)
    emb_reduced = reducer.fit_transform(embeddings)

    best_k, best_score, best_labels = k_range[0], -1.0, None

    for k in range(k_range[0], k_range[1] + 1):
        clust = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        labels = clust.fit_predict(emb_reduced)
        score = silhouette_score(emb_reduced, labels, metric="euclidean")
        logger.info("k={}: silhouette={:.4f}", k, score)
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels

    logger.info("Best hierarchical k={} (silhouette={:.4f})", best_k, best_score)
    return best_labels, best_k, best_score


def run_bertopic_clustering(
    embeddings: np.ndarray,
    dimensions: List[DimensionDifference],
) -> Tuple[Optional[np.ndarray], Any]:
    """Run BERTopic clustering.  Returns (labels, topic_model) or (None, None)."""
    try:
        from bertopic import BERTopic
        from sklearn.cluster import AgglomerativeClustering
        from umap import UMAP

        umap_model = UMAP(
            n_neighbors=15, n_components=5, min_dist=0.0,
            metric="cosine", random_state=42,
        )
        cluster_model = AgglomerativeClustering(
            n_clusters=None, distance_threshold=0.5,
            metric="cosine", linkage="average",
        )
        topic_model = BERTopic(
            umap_model=umap_model,
            hdbscan_model=cluster_model,
            min_topic_size=config.MIN_CLUSTER_SIZE,
            verbose=True,
        )
        docs = [f"{d.label}: {d.description}" for d in dimensions]
        topics, probs = topic_model.fit_transform(docs, embeddings)
        labels = np.array(topics)
        logger.info("BERTopic found {} topics", len(set(topics)) - (1 if -1 in topics else 0))
        return labels, topic_model

    except ImportError:
        logger.warning("BERTopic or UMAP not installed, skipping BERTopic clustering")
        return None, None
    except Exception as exc:
        logger.warning("BERTopic clustering failed: {}", exc)
        return None, None


def get_cluster_representatives(
    embeddings: np.ndarray,
    labels: np.ndarray,
    dimensions: List[DimensionDifference],
    n_per_cluster: int = 10,
) -> Dict[int, List[DimensionDifference]]:
    """For each cluster, return the n dimensions closest to the centroid."""
    from sklearn.metrics.pairwise import cosine_distances

    reps: Dict[int, List[DimensionDifference]] = {}
    unique_labels = sorted(set(labels))

    for cid in unique_labels:
        if cid == -1:
            continue  # skip noise cluster from BERTopic
        mask = labels == cid
        cluster_embs = embeddings[mask]
        cluster_dims = [d for d, m in zip(dimensions, mask) if m]

        centroid = cluster_embs.mean(axis=0, keepdims=True)
        dists = cosine_distances(centroid, cluster_embs)[0]
        top_idx = np.argsort(dists)[:n_per_cluster]

        reps[cid] = [cluster_dims[i] for i in top_idx]

    return reps


# ── Axis synthesis via Claude ─────────────────────────────────────────────

async def synthesise_axis(
    client,  # unused; OpenAI via llm_client
    cluster_id: int,
    exemplars: List[DimensionDifference],
    model: str = config.EXTRACTION_MODEL,
) -> AxisDefinition:
    """Use GPT-4o to synthesise a clean axis definition from cluster exemplars."""
    from src.llm_client import achat, parse_json_response

    exemplar_lines = [f"{i}. **{ex.label}** – {ex.description}"
                      for i, ex in enumerate(exemplars, 1)]
    exemplars_block = "\n".join(exemplar_lines)
    prompt = AXIS_SYNTHESIS_PROMPT.format(n=len(exemplars), exemplars_block=exemplars_block)

    raw = await achat(prompt, model=model, max_tokens=1024, temperature=0.0)
    parsed = parse_json_response(raw)
    axis_id = f"axis_{cluster_id:02d}"
    pos_exemplar = exemplars[0].evidence_quote if exemplars else ""

    return AxisDefinition(
        axis_id=axis_id,
        name=parsed["name"],
        definition=parsed["definition"],
        high_score_description=parsed["high_score_description"],
        low_score_description=parsed["low_score_description"],
        positive_exemplar=pos_exemplar,
        cluster_id=cluster_id,
    )


async def synthesise_all_axes(
    representatives: Dict[int, List[DimensionDifference]],
) -> List[AxisDefinition]:
    """Synthesise axis definitions for all clusters via GPT-4o."""
    axes: List[AxisDefinition] = []
    tasks = [
        synthesise_axis(None, cid, exemplars)
        for cid, exemplars in sorted(representatives.items())
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for (cid, _), result in zip(sorted(representatives.items()), results):
        if isinstance(result, Exception):
            logger.error("Failed to synthesise axis for cluster {}: {}", cid, result)
            continue
        axes.append(result)

    return axes


def store_axes(axes: List[AxisDefinition], conn=None) -> None:
    """Store axes in the database."""
    if conn is None:
        conn = get_connection()
        init_db(conn)

    for ax in axes:
        conn.execute("""
            INSERT OR REPLACE INTO axes
            (axis_id, name, definition, high_score_description,
             low_score_description, positive_exemplar, negative_exemplar, cluster_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ax.axis_id, ax.name, ax.definition,
            ax.high_score_description, ax.low_score_description,
            ax.positive_exemplar, ax.negative_exemplar,
            int(ax.cluster_id),
        ])
    logger.info("Stored {} axes in database", len(axes))


def save_axes_json(axes: List[AxisDefinition]) -> Path:
    """Save axes list to JSON for inspection / validation."""
    out_path = config.OUTPUTS_DIR / "candidate_axes.json"
    data = []
    for ax in axes:
        data.append({
            "axis_id": ax.axis_id,
            "name": ax.name,
            "definition": ax.definition,
            "high_score_description": ax.high_score_description,
            "low_score_description": ax.low_score_description,
            "positive_exemplar": ax.positive_exemplar,
            "negative_exemplar": ax.negative_exemplar,
            "cluster_id": int(ax.cluster_id),
        })
    import numpy as np

    class _NpEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            return super().default(o)

    out_path.write_text(json.dumps(data, indent=2, cls=_NpEncoder))
    logger.info("Saved {} candidate axes to {}", len(data), out_path)
    return out_path


# ── Main pipeline ─────────────────────────────────────────────────────────

async def run_clustering_pipeline() -> List[AxisDefinition]:
    """Full clustering pipeline: embed -> cluster -> synthesise -> store."""
    # 1. Load dimensions
    dimensions = load_all_dimensions()
    if not dimensions:
        logger.error("No dimensions found. Run difference_extractor first.")
        return []
    logger.info("Loaded {} dimensions from cache", len(dimensions))

    # 2. Embed
    model, model_name = _load_embedding_model()
    embeddings = embed_dimensions(dimensions, model=model)

    # 3. Hierarchical clustering (primary)
    hier_labels, best_k, best_sil = run_hierarchical_clustering(
        embeddings, k_range=(8, 15),
    )

    # 4. BERTopic clustering (secondary/comparison)
    bt_labels, bt_model = run_bertopic_clustering(embeddings, dimensions)

    # Use hierarchical as primary
    final_labels = hier_labels
    logger.info("Using hierarchical clustering with k={}", best_k)

    # 5. Save embeddings & labels
    save_embeddings(embeddings, dimensions, labels=final_labels, model_name=model_name)

    # Also save BERTopic labels if available
    if bt_labels is not None:
        np.save(EMBEDDINGS_DIR / "bertopic_labels.npy", bt_labels)

    # 6. Get cluster representatives
    representatives = get_cluster_representatives(
        embeddings, final_labels, dimensions, n_per_cluster=10,
    )
    logger.info("Extracted representatives for {} clusters", len(representatives))

    # 7. Synthesise axis definitions via Claude
    axes = await synthesise_all_axes(representatives)
    logger.info("Synthesised {} axes", len(axes))

    # 8. Store & save
    conn = get_connection()
    init_db(conn)
    store_axes(axes, conn)
    conn.close()

    save_axes_json(axes)

    return axes


def main():
    """Entry point for CLI usage."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.info("Starting clustering pipeline")
    axes = asyncio.run(run_clustering_pipeline())
    if axes:
        logger.info("Derived {} candidate axes:", len(axes))
        for ax in axes:
            logger.info("  {} – {}", ax.axis_id, ax.name)
    else:
        logger.warning("No axes derived. Check that dimensions have been extracted first.")


if __name__ == "__main__":
    main()
