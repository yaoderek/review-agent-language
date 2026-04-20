"""
Compare: Ward on UMAP-10d (current) vs k-means on UMAP-3d (experiment).
Sweeps k=8-15 for both, reports silhouette, and renders 3D scatter plots
of the k-means result so clusters are visible in the same space they were found.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from umap import UMAP
import json

BASE = Path(__file__).resolve().parents[2]
EMB_DIR = BASE / "data/outputs/embeddings"
OUT_DIR = BASE / "data/outputs/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = [
    "#0072B2","#D55E00","#009E73","#CC79A7",
    "#E69F00","#56B4E9","#F0E442","#999999",
    "#117733","#882255","#44AA99","#DDCC77",
    "#AA4499","#332288","#888888",
]

def load():
    emb = normalize(np.load(EMB_DIR / "dimension_embeddings.npy"))
    meta = json.loads((EMB_DIR / "dimension_meta.json").read_text())
    return emb, meta

if __name__ == "__main__":
    print("Loading embeddings (897 × 384)...")
    emb, meta = load()

    # ── 1. Reduce to 3D ────────────────────────────────────────────────
    print("Running UMAP 3D (n_neighbors=15, min_dist=0.05)...")
    umap3 = UMAP(n_components=3, n_neighbors=15, min_dist=0.05,
                 metric="cosine", random_state=42).fit_transform(emb)
    print(f"  3D coords shape: {umap3.shape}")

    # ── 2. Reduce to 10D (current baseline) ────────────────────────────
    print("Running UMAP 10D (current baseline)...")
    umap10 = UMAP(n_components=10, n_neighbors=15, min_dist=0.0,
                  metric="cosine", random_state=42).fit_transform(emb)

    # ── 3. Sweep k=8..15 for both methods ──────────────────────────────
    print("\n=== SILHOUETTE SWEEP k=8-15 ===")
    print(f"{'k':>3}  {'Ward-10d':>10}  {'KMeans-3d':>10}  {'KMeans-10d':>12}  winner")
    print("-" * 55)

    results = {}
    best_ward10  = (-1, None, -1)   # (sil, labels, k)
    best_km3     = (-1, None, -1)
    best_km10    = (-1, None, -1)

    for k in range(8, 16):
        # Ward on 10D
        ward = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        lbl_ward = ward.fit_predict(umap10)
        sil_ward = silhouette_score(umap10, lbl_ward, metric="euclidean", sample_size=500)

        # k-means on 3D
        km3 = KMeans(n_clusters=k, random_state=42, n_init=20)
        lbl_km3 = km3.fit_predict(umap3)
        sil_km3 = silhouette_score(umap3, lbl_km3, metric="euclidean", sample_size=500)

        # k-means on 10D (control)
        km10 = KMeans(n_clusters=k, random_state=42, n_init=20)
        lbl_km10 = km10.fit_predict(umap10)
        sil_km10 = silhouette_score(umap10, lbl_km10, metric="euclidean", sample_size=500)

        winner = max([("Ward-10d", sil_ward), ("KMeans-3d", sil_km3), ("KMeans-10d", sil_km10)],
                     key=lambda x: x[1])[0]
        print(f"{k:>3}  {sil_ward:>10.4f}  {sil_km3:>10.4f}  {sil_km10:>12.4f}  {winner}")

        results[k] = dict(sil_ward=sil_ward, sil_km3=sil_km3, sil_km10=sil_km10,
                          lbl_ward=lbl_ward, lbl_km3=lbl_km3, lbl_km10=lbl_km10)

        if sil_ward > best_ward10[0]: best_ward10 = (sil_ward, lbl_ward, k)
        if sil_km3  > best_km3[0]:   best_km3    = (sil_km3,  lbl_km3,  k)
        if sil_km10 > best_km10[0]:  best_km10   = (sil_km10, lbl_km10, k)

    print(f"\nBest Ward-10d:   k={best_ward10[2]}  sil={best_ward10[0]:.4f}")
    print(f"Best KMeans-3d:  k={best_km3[2]}   sil={best_km3[0]:.4f}")
    print(f"Best KMeans-10d: k={best_km10[2]}  sil={best_km10[0]:.4f}")

    # ── 4. Silhouette comparison line chart ────────────────────────────
    ks = list(range(8, 16))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ks, [results[k]["sil_ward"] for k in ks],
            "o-", color="#0072B2", linewidth=2, label="Ward  (UMAP 10d)")
    ax.plot(ks, [results[k]["sil_km3"]  for k in ks],
            "s-", color="#D55E00", linewidth=2, label="k-means (UMAP 3d)")
    ax.plot(ks, [results[k]["sil_km10"] for k in ks],
            "^--", color="#009E73", linewidth=1.5, alpha=0.7, label="k-means (UMAP 10d) — control")
    ax.axvline(best_ward10[2], color="#0072B2", linestyle=":", alpha=0.5)
    ax.axvline(best_km3[2],    color="#D55E00", linestyle=":", alpha=0.5)
    ax.set_xlabel("k (number of clusters)", fontsize=11)
    ax.set_ylabel("Silhouette score", fontsize=11)
    ax.set_title("Ward-10d vs k-means-3d vs k-means-10d\nSilhouette sweep k=8–15", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    p = OUT_DIR / "phase2_kmeans3d_vs_ward10d_silhouette.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {p}")

    # ── 5. 3D scatter: best k-means-3d result ──────────────────────────
    sil_best, lbl_best, k_best = best_km3
    print(f"\nRendering 3D scatter for best k-means-3d (k={k_best}, sil={sil_best:.4f})...")

    fig = plt.figure(figsize=(16, 7))
    fig.suptitle(
        f"k-means on UMAP-3d  (k={k_best}, sil={sil_best:.4f})\n"
        "Clusters found and displayed in the SAME 3D space",
        fontsize=12, fontweight="bold"
    )

    for subplot_idx, (elev, azim, subtitle) in enumerate(
        [(25, 45, "View A"), (25, 135, "View B"), (25, 225, "View C")]
    ):
        ax3 = fig.add_subplot(1, 3, subplot_idx + 1, projection="3d")
        for c in sorted(set(lbl_best)):
            mask = lbl_best == c
            ax3.scatter(umap3[mask, 0], umap3[mask, 1], umap3[mask, 2],
                        c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                        s=14, alpha=0.7, linewidths=0, label=f"c{c}")
        ax3.view_init(elev=elev, azim=azim)
        ax3.set_xlabel("UMAP-1", fontsize=8)
        ax3.set_ylabel("UMAP-2", fontsize=8)
        ax3.set_zlabel("UMAP-3", fontsize=8)
        ax3.set_title(subtitle, fontsize=9)
        ax3.tick_params(labelsize=6)
        if subplot_idx == 0:
            ax3.legend(fontsize=6, markerscale=1.5, loc="upper left",
                       framealpha=0.8, ncol=2)

    plt.tight_layout()
    p2 = OUT_DIR / "phase2_kmeans3d_best_scatter.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p2}")

    # ── 6. Side-by-side: Ward-10d vs k-means-3d at same k ──────────────
    # Use the best k from k-means-3d for fair comparison
    k_compare = k_best
    lbl_w = results[k_compare]["lbl_ward"]
    lbl_k = results[k_compare]["lbl_km3"]
    sil_w = results[k_compare]["sil_ward"]
    sil_k = results[k_compare]["sil_km3"]

    print(f"\nRendering side-by-side comparison at k={k_compare}...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Same k={k_compare} — Ward on UMAP-10d (left)  vs  k-means on UMAP-3d (right)\n"
        "Both projected onto the 3D UMAP coords for visual comparison",
        fontsize=12, fontweight="bold"
    )

    for ax, labels, sil, title in [
        (axes[0], lbl_w, sil_w, f"Ward / UMAP-10d\nsil={sil_w:.4f}"),
        (axes[1], lbl_k, sil_k, f"k-means / UMAP-3d\nsil={sil_k:.4f}"),
    ]:
        ax.remove()
        pos = ax.get_position()

    # Redo with 3D axes
    ax_l = fig.add_subplot(121, projection="3d")
    ax_r = fig.add_subplot(122, projection="3d")

    for ax, labels, sil, title in [
        (ax_l, lbl_w, sil_w, f"Ward / UMAP-10d  sil={sil_w:.4f}"),
        (ax_r, lbl_k, sil_k, f"k-means / UMAP-3d  sil={sil_k:.4f}"),
    ]:
        for c in sorted(set(labels)):
            mask = labels == c
            ax.scatter(umap3[mask, 0], umap3[mask, 1], umap3[mask, 2],
                       c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                       s=14, alpha=0.7, linewidths=0, label=f"c{c}")
        ax.view_init(elev=25, azim=45)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("U1", fontsize=8); ax.set_ylabel("U2", fontsize=8); ax.set_zlabel("U3", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, markerscale=1.5, loc="upper left", framealpha=0.8, ncol=2)

    plt.tight_layout()
    p3 = OUT_DIR / "phase2_ward_vs_kmeans3d_comparison.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p3}")

    print("\nDone.")
