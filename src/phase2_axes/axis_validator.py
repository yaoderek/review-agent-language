"""
Phase 2 – Step 3: Tools for human validation of derived epistemic axes.

Provides:
- Formatted console report of candidate axes
- CSV/JSON export for review
- Import of validated axes (with merges, splits, renames)
- Inter-cluster distance analysis
- Confusion-style similarity heatmap
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

# Allow running as script or as module
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src.database import get_connection, init_db
from src.models import AxisDefinition

OUTPUTS_DIR = config.OUTPUTS_DIR
EMBEDDINGS_DIR = config.EMBEDDINGS_DIR
FIGURES_DIR = config.FIGURES_DIR


# ── Loading axes ──────────────────────────────────────────────────────────

def load_axes_from_db(conn=None) -> List[AxisDefinition]:
    """Load all axes from the database."""
    if conn is None:
        conn = get_connection()
        init_db(conn)

    rows = conn.execute("SELECT * FROM axes ORDER BY axis_id").fetchall()
    columns = [desc[0] for desc in conn.description]
    axes = []
    for row in rows:
        d = dict(zip(columns, row))
        axes.append(AxisDefinition(
            axis_id=d["axis_id"],
            name=d["name"],
            definition=d.get("definition", ""),
            high_score_description=d.get("high_score_description", ""),
            low_score_description=d.get("low_score_description", ""),
            positive_exemplar=d.get("positive_exemplar", ""),
            negative_exemplar=d.get("negative_exemplar", ""),
            cluster_id=d.get("cluster_id", -1),
        ))
    return axes


def load_axes_from_json(path: Optional[Path] = None) -> List[AxisDefinition]:
    """Load axes from the candidate_axes.json file."""
    if path is None:
        path = OUTPUTS_DIR / "candidate_axes.json"
    if not path.exists():
        logger.warning("Axes JSON not found at {}", path)
        return []
    data = json.loads(path.read_text())
    return [
        AxisDefinition(
            axis_id=d["axis_id"],
            name=d["name"],
            definition=d.get("definition", ""),
            high_score_description=d.get("high_score_description", ""),
            low_score_description=d.get("low_score_description", ""),
            positive_exemplar=d.get("positive_exemplar", ""),
            negative_exemplar=d.get("negative_exemplar", ""),
            cluster_id=d.get("cluster_id", -1),
        )
        for d in data
    ]


# ── Console report ────────────────────────────────────────────────────────

def print_axis_report(axes: List[AxisDefinition]) -> None:
    """Print a formatted report of all candidate axes to stdout."""
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  CANDIDATE EPISTEMIC AXES  ({len(axes)} total)")
    print(sep)

    for ax in axes:
        print(f"\n--- {ax.axis_id}: {ax.name} ---")
        print(f"  Cluster ID : {ax.cluster_id}")
        print(f"  Definition : {ax.definition}")
        print(f"  Score = 3  : {ax.high_score_description}")
        print(f"  Score = 0  : {ax.low_score_description}")
        if ax.positive_exemplar:
            print(f"  Exemplar   : \"{ax.positive_exemplar}\"")
        print()

    print(sep)
    print(f"  Total axes: {len(axes)}")
    print(f"  Target range: {config.TARGET_N_AXES}")
    n = len(axes)
    lo, hi = config.TARGET_N_AXES
    if n < lo:
        print(f"  ** Below target minimum ({lo}). Consider splitting axes or lowering k.")
    elif n > hi:
        print(f"  ** Above target maximum ({hi}). Consider merging similar axes.")
    else:
        print(f"  Within target range.")
    print(sep + "\n")


# ── Export ────────────────────────────────────────────────────────────────

def export_axes_csv(axes: List[AxisDefinition], path: Optional[Path] = None) -> Path:
    """Export axes to CSV for human review."""
    if path is None:
        path = OUTPUTS_DIR / "candidate_axes_for_review.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "axis_id", "name", "definition",
            "high_score_description", "low_score_description",
            "positive_exemplar", "cluster_id",
            "action", "new_name", "merge_with", "notes",
        ])
        for ax in axes:
            writer.writerow([
                ax.axis_id, ax.name, ax.definition,
                ax.high_score_description, ax.low_score_description,
                ax.positive_exemplar, ax.cluster_id,
                "", "", "", "",  # blank columns for human to fill in
            ])

    logger.info("Exported {} axes to {}", len(axes), path)
    return path


def export_axes_json(axes: List[AxisDefinition], path: Optional[Path] = None) -> Path:
    """Export axes to JSON for human review."""
    if path is None:
        path = OUTPUTS_DIR / "candidate_axes_for_review.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    data = []
    for ax in axes:
        data.append({
            "axis_id": ax.axis_id,
            "name": ax.name,
            "definition": ax.definition,
            "high_score_description": ax.high_score_description,
            "low_score_description": ax.low_score_description,
            "positive_exemplar": ax.positive_exemplar,
            "cluster_id": ax.cluster_id,
            "action": "",        # keep / merge / split / rename / delete
            "new_name": "",
            "merge_with": "",
            "notes": "",
        })
    path.write_text(json.dumps(data, indent=2))
    logger.info("Exported {} axes to {}", len(axes), path)
    return path


# ── Import validated axes ─────────────────────────────────────────────────

def import_validated_axes(
    path: Path,
    conn=None,
) -> List[AxisDefinition]:
    """
    Import validated axes from a reviewed CSV or JSON.

    Supported actions per row:
      - "keep"   : axis is accepted as-is
      - "rename" : axis is accepted with a new name (from 'new_name' column)
      - "merge"  : merge this axis into another (specified in 'merge_with')
      - "split"  : kept but flagged; splits must be done manually
      - "delete" : axis is removed
      - ""       : treated as "keep"

    Returns the final list of validated AxisDefinition objects.
    """
    if conn is None:
        conn = get_connection()
        init_db(conn)

    # Load review file
    if path.suffix == ".json":
        data = json.loads(path.read_text())
    elif path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            data = list(reader)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    # Process actions
    final_axes: List[AxisDefinition] = []
    merge_map: Dict[str, str] = {}  # axis_id -> merge_target_id

    for row in data:
        action = (row.get("action") or "").strip().lower()
        axis_id = row["axis_id"]

        if action == "delete":
            logger.info("Deleting axis {}: {}", axis_id, row.get("name", ""))
            conn.execute("DELETE FROM axes WHERE axis_id = ?", [axis_id])
            continue

        if action == "merge":
            target = (row.get("merge_with") or "").strip()
            if not target:
                logger.warning("Merge action for {} but no merge_with specified, keeping", axis_id)
            else:
                merge_map[axis_id] = target
                logger.info("Merging axis {} into {}", axis_id, target)
                conn.execute("DELETE FROM axes WHERE axis_id = ?", [axis_id])
                continue

        if action == "split":
            logger.warning(
                "Split action for {} noted but must be done manually. Keeping as-is.", axis_id
            )

        # Build the axis (possibly renamed)
        name = row.get("new_name", "").strip() or row["name"]
        ax = AxisDefinition(
            axis_id=axis_id,
            name=name,
            definition=row.get("definition", ""),
            high_score_description=row.get("high_score_description", ""),
            low_score_description=row.get("low_score_description", ""),
            positive_exemplar=row.get("positive_exemplar", ""),
            cluster_id=int(row.get("cluster_id", -1)),
        )
        final_axes.append(ax)

        # Update in DB
        conn.execute("""
            INSERT OR REPLACE INTO axes
            (axis_id, name, definition, high_score_description,
             low_score_description, positive_exemplar, negative_exemplar, cluster_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ax.axis_id, ax.name, ax.definition,
            ax.high_score_description, ax.low_score_description,
            ax.positive_exemplar, ax.negative_exemplar, ax.cluster_id,
        ])

    # Update any axis_scores that reference merged axes
    for source_id, target_id in merge_map.items():
        conn.execute("""
            UPDATE review_axis_scores SET axis_id = ? WHERE axis_id = ?
        """, [target_id, source_id])
        logger.info("Remapped scores from {} to {}", source_id, target_id)

    logger.info("Validation complete: {} final axes", len(final_axes))
    return final_axes


# ── Inter-cluster distance analysis ──────────────────────────────────────

def compute_axis_similarity_matrix(
    axes: List[AxisDefinition],
    embeddings: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute pairwise cosine similarity between axis centroids.

    If embeddings/labels are not provided, loads them from disk.
    Returns (similarity_matrix, axis_names).
    """
    from sklearn.metrics.pairwise import cosine_similarity

    if embeddings is None:
        emb_path = EMBEDDINGS_DIR / "dimension_embeddings.npy"
        if not emb_path.exists():
            raise FileNotFoundError(f"Embeddings not found at {emb_path}. Run clustering first.")
        embeddings = np.load(emb_path)

    if labels is None:
        lab_path = EMBEDDINGS_DIR / "cluster_labels.npy"
        if not lab_path.exists():
            raise FileNotFoundError(f"Cluster labels not found at {lab_path}. Run clustering first.")
        labels = np.load(lab_path)

    # Compute centroid for each axis/cluster
    centroids = []
    axis_names = []
    for ax in axes:
        mask = labels == ax.cluster_id
        if not mask.any():
            logger.warning("No embeddings for cluster {} ({})", ax.cluster_id, ax.name)
            continue
        centroid = embeddings[mask].mean(axis=0)
        centroids.append(centroid)
        axis_names.append(f"{ax.axis_id}: {ax.name}")

    if not centroids:
        raise ValueError("No valid centroids computed")

    centroid_matrix = np.stack(centroids)
    sim_matrix = cosine_similarity(centroid_matrix)
    return sim_matrix, axis_names


def report_close_axes(
    sim_matrix: np.ndarray,
    axis_names: List[str],
    threshold: float = 0.75,
) -> List[Tuple[str, str, float]]:
    """Find pairs of axes with similarity above threshold."""
    close_pairs = []
    n = len(axis_names)
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] > threshold:
                close_pairs.append((axis_names[i], axis_names[j], float(sim_matrix[i, j])))

    if close_pairs:
        print(f"\nWARNING: {len(close_pairs)} axis pair(s) above similarity threshold {threshold}:")
        for a, b, s in sorted(close_pairs, key=lambda x: -x[2]):
            print(f"  {s:.3f}  {a}  <->  {b}")
    else:
        print(f"\nAll axis pairs below similarity threshold {threshold}. Good separation.")

    return close_pairs


# ── Heatmap ───────────────────────────────────────────────────────────────

def generate_similarity_heatmap(
    sim_matrix: np.ndarray,
    axis_names: List[str],
    output_path: Optional[Path] = None,
) -> Path:
    """Generate and save a confusion-style heatmap of axis similarity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if output_path is None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        output_path = FIGURES_DIR / "axis_similarity_heatmap.png"

    n = len(axis_names)
    short_names = [name.split(": ", 1)[-1][:25] for name in axis_names]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(7, n * 0.7)))
    im = ax.imshow(sim_matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = sim_matrix[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    ax.set_title("Epistemic Axis Similarity (Cosine)", fontsize=12, pad=12)
    fig.colorbar(im, ax=ax, label="Cosine Similarity", shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    logger.info("Saved similarity heatmap to {}", output_path)
    return output_path


# ── Main CLI ──────────────────────────────────────────────────────────────

def main():
    """CLI entry point: print report, export for review, check distances."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    # Try loading from DB first, fall back to JSON
    axes = load_axes_from_db()
    if not axes:
        axes = load_axes_from_json()
    if not axes:
        logger.error("No axes found. Run clustering.py first.")
        sys.exit(1)

    # 1. Print formatted report
    print_axis_report(axes)

    # 2. Export for review
    csv_path = export_axes_csv(axes)
    json_path = export_axes_json(axes)
    print(f"Exported for review:")
    print(f"  CSV:  {csv_path}")
    print(f"  JSON: {json_path}")

    # 3. Compute similarity and generate heatmap
    try:
        sim_matrix, axis_names = compute_axis_similarity_matrix(axes)
        report_close_axes(sim_matrix, axis_names, threshold=0.75)
        heatmap_path = generate_similarity_heatmap(sim_matrix, axis_names)
        print(f"\nSimilarity heatmap: {heatmap_path}")
    except FileNotFoundError as exc:
        logger.warning("Cannot compute axis similarity: {}", exc)
        print("\nSkipping similarity analysis (embeddings not found).")


if __name__ == "__main__":
    main()
