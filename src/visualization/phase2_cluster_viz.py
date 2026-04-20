"""
Visualize the 8 derived axes as cluster islands in UMAP/t-SNE space.
Colors each dimension point by its cluster/axis assignment.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.manifold import TSNE
import umap

DIMS_DIR   = Path(__file__).parent.parent.parent / "data" / "outputs" / "dimensions"
EMBED_DIR  = Path(__file__).parent.parent.parent / "data" / "outputs" / "embeddings"
OUTPUT_DIR = Path(__file__).parent.parent.parent / "data" / "outputs" / "figures"

EXCLUDE_CLUSTER_IDS = {14}  # axis_14 "Virtual Geoscience Education Critiques": mean score 0.02, noise

# 15 visually distinct colors (Wong + Tableau extensions)
CLUSTER_COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442", "#999999",
    "#117733", "#882255", "#44AA99", "#DDCC77",
    "#AA4499", "#332288", "#888888",
]

def load_all_dimensions():
    records = []
    for path in sorted(DIMS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        paper_id = data.get("paper_id", path.stem)
        year = paper_id.split("-")[-1] if len(paper_id.split("-")) >= 4 else "?"
        for key, rv in [("dimensions_rc1_only","RC1"),("dimensions_rc2_only","RC2"),("dimensions_both_different","both")]:
            for dim in data.get(key, []):
                records.append({
                    "text":     dim["label"] + ". " + dim.get("description", ""),
                    "label":    dim["label"],
                    "reviewer": rv,
                    "paper_id": paper_id,
                    "year":     year,
                })
    return records


def load_cluster_labels():
    """Load saved cluster labels from embeddings dir, or recompute."""
    label_path = EMBED_DIR / "cluster_labels.npy"
    if label_path.exists():
        return np.load(str(label_path))
    return None


def get_axis_names():
    try:
        import sys; sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        import duckdb, config
        conn = duckdb.connect(str(config.DB_PATH), read_only=True)
        rows = conn.execute("SELECT axis_id, name FROM axes ORDER BY axis_id").fetchall()
        conn.close()
        # Build both cluster-index → name and axis_id → name
        result = {}
        for i, (axis_id, name) in enumerate(rows):
            result[axis_id] = name
            result[i] = name  # also index-keyed
        return result
    except Exception:
        return {i: f"Cluster {i}" for i in range(15)}


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dimensions...", flush=True)
    records = load_all_dimensions()
    texts = [r["text"] for r in records]
    reviewers = [r["reviewer"] for r in records]
    print(f"  {len(records)} dimensions", flush=True)

    # Build LSA embeddings
    print("Building TF-IDF + LSA (100d)...", flush=True)
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.95, sublinear_tf=True, stop_words="english"),
        TruncatedSVD(n_components=100, random_state=42),
        Normalizer(copy=False),
    )
    lsa = pipe.fit_transform(texts)

    # Load sentence-transformer embeddings if saved, else use LSA for clustering
    emb_path = EMBED_DIR / "dimension_embeddings.npy"
    if emb_path.exists():
        print("Loading saved sentence-transformer embeddings...", flush=True)
        st_emb = np.load(str(emb_path))
    else:
        st_emb = lsa

    # Load cluster labels
    labels = load_cluster_labels()
    if labels is None:
        print("No saved labels — recomputing with AgglomerativeClustering on ST embeddings...", flush=True)
        from sklearn.cluster import AgglomerativeClustering
        labels = AgglomerativeClustering(n_clusters=8, metric="cosine", linkage="average").fit_predict(st_emb)
        np.save(str(EMBED_DIR / "cluster_labels.npy"), labels)

    # Drop excluded clusters
    keep_mask = np.array([labels[i] not in EXCLUDE_CLUSTER_IDS for i in range(len(labels))])
    records   = [r for r, k in zip(records, keep_mask) if k]
    texts     = [t for t, k in zip(texts, keep_mask) if k]
    reviewers = [r for r, k in zip(reviewers, keep_mask) if k]
    st_emb    = st_emb[keep_mask]
    lsa       = lsa[keep_mask]
    labels    = labels[keep_mask]

    axis_names = get_axis_names()
    valid_cluster_ids = sorted(c for c in set(labels[labels >= 0]) if c not in EXCLUDE_CLUSTER_IDS)
    n_clusters = len(valid_cluster_ids)
    print(f"  {n_clusters} clusters (after excluding {EXCLUDE_CLUSTER_IDS})", flush=True)

    # UMAP 2D on sentence-transformer embeddings
    print("Running UMAP 2D on ST embeddings...", flush=True)
    um2 = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                    metric="cosine", random_state=42).fit_transform(st_emb)

    # t-SNE 2D on ST embeddings
    print("Running t-SNE 2D on ST embeddings...", flush=True)
    ts2 = TSNE(n_components=2, perplexity=30, learning_rate="auto",
               init="pca", random_state=42, max_iter=1000).fit_transform(st_emb)

    # ── Figure 1: UMAP colored by cluster ─────────────────────────────────────
    fig, axes_ax = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(f"UMAP + t-SNE — {len(records)} Dimensions colored by Axis Cluster (k={n_clusters})", fontsize=13, fontweight="bold")

    for ax, coords, title in zip(axes_ax, [um2, ts2], ["UMAP", "t-SNE"]):
        for c in valid_cluster_ids:
            mask = labels == c
            axis_name = axis_names.get(c, axis_names.get(f"axis_{c:02d}", f"Cluster {c}"))
            short = axis_name[:28] + "…" if len(axis_name) > 28 else axis_name
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                       s=16, alpha=0.65, linewidths=0,
                       label=f"[{c}] {short} (n={mask.sum()})")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"{title} 1"); ax.set_ylabel(f"{title} 2")
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=6.5, framealpha=0.85, loc="upper left")

    plt.tight_layout()
    out1 = OUTPUT_DIR / "phase2_clusters_umap_tsne.png"
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out1}", flush=True)

    # ── Figure 2: UMAP 3D interactive ──────────────────────────────────────────
    try:
        import plotly.graph_objects as go
        um3 = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1,
                        metric="cosine", random_state=42).fit_transform(st_emb)
        fig3d = go.Figure()
        for c in valid_cluster_ids:
            mask = labels == c
            axis_name = axis_names.get(c, axis_names.get(f"axis_{c:02d}", f"Cluster {c}"))
            hover = [f"{records[i]['label']}<br>{records[i]['paper_id']}<br>{axis_name}"
                     for i in range(len(records)) if mask[i]]
            fig3d.add_trace(go.Scatter3d(
                x=um3[mask, 0], y=um3[mask, 1], z=um3[mask, 2],
                mode="markers",
                marker=dict(size=3.5, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], opacity=0.7),
                name=f"[{c}] {axis_name[:30]}",
                text=hover, hovertemplate="%{text}<extra></extra>",
            ))
        fig3d.update_layout(
            title=f"UMAP 3D — {len(records)} Dimensions by Axis (k={n_clusters})",
            height=750, width=1100,
            legend=dict(font=dict(size=10)),
        )
        out3d = OUTPUT_DIR / "phase2_clusters_umap3d_interactive.html"
        fig3d.write_html(str(out3d))
        print(f"  Saved: {out3d}", flush=True)
    except Exception as e:
        print(f"  3D interactive skipped: {e}", flush=True)

    # ── Figure 3: Cluster size bar chart ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    cluster_ids = valid_cluster_ids
    sizes = [int((labels == c).sum()) for c in cluster_ids]
    names = [axis_names.get(c, axis_names.get(f"axis_{c:02d}", f"Cluster {c}")) for c in cluster_ids]
    short_names = [n[:30] + "…" if len(n) > 30 else n for n in names]
    bars = ax.barh(short_names, sizes, color=[CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in cluster_ids], alpha=0.85)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlabel("Number of Dimensions")
    ax.set_title("Axis Cluster Sizes — Phase 2 Derivation", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2, axis="x")
    plt.tight_layout()
    out2 = OUTPUT_DIR / "phase2_cluster_sizes_final.png"
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out2}", flush=True)

    # ── Figure 4: Reviewer breakdown per cluster ───────────────────────────────
    rv_labels = np.array(reviewers)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(n_clusters)
    width = 0.28
    rv_colors = {"RC1": "#0072B2", "RC2": "#D55E00", "both": "#009E73"}
    for i, (rv, color) in enumerate(rv_colors.items()):
        counts = [(rv_labels[labels == c] == rv).sum() for c in valid_cluster_ids]
        ax.bar(x + (i - 1) * width, counts, width, label=rv, color=color, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f"[{c}] {names[c][:20]}…" if len(names[c]) > 20 else f"[{c}] {names[c]}"
                        for c in cluster_ids], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Dimension Count")
    ax.set_title("Reviewer Breakdown per Axis Cluster", fontsize=12, fontweight="bold")
    ax.legend(title="Reviewer")
    ax.grid(True, alpha=0.2, axis="y")
    plt.tight_layout()
    out3 = OUTPUT_DIR / "phase2_cluster_reviewer_breakdown.png"
    fig.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out3}", flush=True)

    print("\nAll done.", flush=True)


if __name__ == "__main__":
    run()
