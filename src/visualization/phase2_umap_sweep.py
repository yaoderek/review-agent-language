"""
Generate a grid of 2D UMAP projections across n_neighbors values.
Visualizes the same cluster assignments under different neighborhood assumptions
so you can judge which projection best separates the 15 axes visually.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import normalize
import json

BASE = Path(__file__).resolve().parents[2]
EMB_DIR = BASE / "data/outputs/embeddings"
OUT_DIR = BASE / "data/outputs/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442", "#999999",
    "#117733", "#882255", "#44AA99", "#DDCC77",
    "#AA4499", "#332288", "#888888",
]

def load_data():
    emb = np.load(EMB_DIR / "dimension_embeddings.npy")
    labels = np.load(EMB_DIR / "cluster_labels.npy")
    meta = json.loads((EMB_DIR / "dimension_meta.json").read_text())
    return normalize(emb), labels, meta

def get_axis_names():
    try:
        import sys; sys.path.insert(0, str(BASE))
        import duckdb, config
        conn = duckdb.connect(str(config.DB_PATH), read_only=True)
        rows = conn.execute("SELECT cluster_id, name FROM axes ORDER BY cluster_id").fetchall()
        conn.close()
        return {r[0]: r[1] for r in rows}
    except Exception:
        return {}

def run_umap_2d(emb, n_neighbors, min_dist=0.1, random_state=42):
    from umap import UMAP
    return UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=random_state,
    ).fit_transform(emb)

def plot_projection(ax, coords, labels, axis_names, n_neighbors, title_suffix=""):
    n_clusters = len(set(labels))
    for c in sorted(set(labels)):
        if c not in {14}:  # exclude junk axis
            mask = labels == c
            name = axis_names.get(c, f"c{c}")
            short = name[:22] + "…" if len(name) > 22 else name
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                s=12, alpha=0.65, linewidths=0,
                label=f"[{c}] {short}"
            )
    ax.set_title(f"n_neighbors={n_neighbors}{title_suffix}", fontsize=10, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["top","right","left","bottom"]].set_visible(False)

def compute_silhouette_2d(coords, labels):
    """Silhouette on the 2D projection itself (for visual comparison)."""
    from sklearn.metrics import silhouette_score
    try:
        return silhouette_score(coords, labels, metric="euclidean", sample_size=min(500, len(coords)))
    except Exception:
        return float("nan")


if __name__ == "__main__":
    print("Loading embeddings...")
    emb, labels, meta = load_data()
    axis_names = get_axis_names()
    print(f"  {emb.shape[0]} entries, {emb.shape[1]}d, {len(set(labels))} clusters")

    # ── Figure 1: n_neighbors sweep (2×5 grid) ───────────────────────────
    N_NEIGHBORS_SWEEP = [3, 5, 10, 15, 25, 50, 100, 200]
    MIN_DIST = 0.1

    print(f"\nFigure 1: n_neighbors sweep ({len(N_NEIGHBORS_SWEEP)} values, min_dist={MIN_DIST})")
    ncols = 4
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(22, 11))
    fig.suptitle(
        f"2D UMAP — n_neighbors sweep (min_dist={MIN_DIST})\n"
        "897 dimension-differences colored by Ward cluster assignment",
        fontsize=13, fontweight="bold"
    )
    axes_flat = axes.flatten()

    for i, nn in enumerate(N_NEIGHBORS_SWEEP):
        print(f"  Running UMAP n_neighbors={nn}...")
        coords = run_umap_2d(emb, n_neighbors=nn, min_dist=MIN_DIST)
        sil = compute_silhouette_2d(coords, labels)
        plot_projection(axes_flat[i], coords, labels, axis_names, nn,
                        title_suffix=f"  sil={sil:.3f}")
        if i == 0:
            axes_flat[i].legend(
                fontsize=5.5, framealpha=0.9,
                loc="lower left", markerscale=1.5,
                ncol=1, handlelength=1
            )

    plt.tight_layout()
    out1 = OUT_DIR / "phase2_umap_neighbors_sweep.png"
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out1}")

    # ── Figure 2: min_dist sweep at fixed n_neighbors=15 ─────────────────
    MIN_DIST_SWEEP = [0.0, 0.05, 0.1, 0.25, 0.5, 0.8]
    NN_FIXED = 15

    print(f"\nFigure 2: min_dist sweep at n_neighbors={NN_FIXED}")
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 11))
    fig2.suptitle(
        f"2D UMAP — min_dist sweep (n_neighbors={NN_FIXED})\n"
        "Controls how tightly points pack within clusters",
        fontsize=13, fontweight="bold"
    )
    axes2_flat = axes2.flatten()

    for i, md in enumerate(MIN_DIST_SWEEP):
        print(f"  Running UMAP min_dist={md}...")
        coords = run_umap_2d(emb, n_neighbors=NN_FIXED, min_dist=md)
        sil = compute_silhouette_2d(coords, labels)
        plot_projection(axes2_flat[i], coords, labels, axis_names,
                        n_neighbors=NN_FIXED,
                        title_suffix=f"  min_dist={md}  sil={sil:.3f}")
        if i == 0:
            axes2_flat[i].legend(fontsize=5.5, framealpha=0.9,
                                  loc="lower left", markerscale=1.5, ncol=1)

    plt.tight_layout()
    out2 = OUT_DIR / "phase2_umap_mindist_sweep.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out2}")

    # ── Figure 3: Clustering UMAP — does n_neighbors in the 10d step
    #              change the final cluster quality? ─────────────────────
    print(f"\nFigure 3: Effect of n_neighbors on 10d clustering UMAP + silhouette")
    from umap import UMAP as UMAPcls
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    NN_CLUSTER_SWEEP = [5, 10, 15, 25, 50]
    K_FIXED = 15
    results = []

    for nn in NN_CLUSTER_SWEEP:
        print(f"  10d UMAP n_neighbors={nn}, then k={K_FIXED} Ward...")
        reducer = UMAPcls(n_components=10, n_neighbors=nn, min_dist=0.0,
                          metric="cosine", random_state=42)
        emb10 = reducer.fit_transform(emb)
        clust = AgglomerativeClustering(n_clusters=K_FIXED, metric="euclidean", linkage="ward")
        lbl = clust.fit_predict(emb10)
        sil = silhouette_score(emb10, lbl, metric="euclidean", sample_size=500)
        print(f"    silhouette={sil:.4f}")
        results.append((nn, sil, lbl, emb10))

    # Show 2d projections colored by the new labels from each 10d clustering
    fig3, axes3 = plt.subplots(1, len(NN_CLUSTER_SWEEP), figsize=(24, 5))
    fig3.suptitle(
        f"Effect of n_neighbors in the 10d clustering UMAP on cluster quality\n"
        f"(k={K_FIXED} Ward; 2D projection for display only)",
        fontsize=12, fontweight="bold"
    )
    # Use a fixed 2d projection for visual consistency
    coords_viz = run_umap_2d(emb, n_neighbors=15, min_dist=0.1)
    for i, (nn, sil, lbl, _) in enumerate(results):
        ax = axes3[i]
        n_c = len(set(lbl))
        for c in sorted(set(lbl)):
            mask = lbl == c
            ax.scatter(coords_viz[mask, 0], coords_viz[mask, 1],
                       c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                       s=10, alpha=0.65, linewidths=0)
        ax.set_title(f"n_neighbors={nn}\nsil(10d)={sil:.4f}", fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top","right","left","bottom"]].set_visible(False)

    plt.tight_layout()
    out3 = OUT_DIR / "phase2_umap_clustering_nn_sweep.png"
    fig3.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out3}")

    print("\nAll done.")
