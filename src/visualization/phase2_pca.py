"""
PCA visualization of the dimension latent space (pre-clustering).
Uses TF-IDF + TruncatedSVD (LSA) — pure scikit-learn, no torch needed.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline

# Wong 2011 colorblind-safe palette
COLORS = {
    "RC1":  "#0072B2",
    "RC2":  "#D55E00",
    "both": "#009E73",
}
YEAR_COLORS = ["#CC79A7", "#F0E442", "#56B4E9", "#E69F00"]

OUTPUT_DIR = Path(__file__).parent.parent.parent / "data" / "outputs" / "figures"
DIMS_DIR   = Path(__file__).parent.parent.parent / "data" / "outputs" / "dimensions"


def load_all_dimensions():
    records = []
    for path in sorted(DIMS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        paper_id = data.get("paper_id", path.stem)
        parts = paper_id.split("-")
        year = parts[-1] if len(parts) >= 4 else "?"
        for key, rv in [("dimensions_rc1_only", "RC1"),
                        ("dimensions_rc2_only", "RC2"),
                        ("dimensions_both_different", "both")]:
            for dim in data.get(key, []):
                records.append({
                    "text":     dim["label"] + ". " + dim.get("description", ""),
                    "label":    dim["label"],
                    "reviewer": rv,
                    "paper_id": paper_id,
                    "year":     year,
                })
    return records


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dimensions from cache...")
    records = load_all_dimensions()
    n_papers = len(set(r["paper_id"] for r in records))
    print(f"  {len(records)} dimensions across {n_papers} papers")

    texts     = [r["text"]     for r in records]
    reviewers = [r["reviewer"] for r in records]
    years     = [r["year"]     for r in records]

    # ── TF-IDF + LSA (Latent Semantic Analysis) ──────────────────────────────
    print("Building TF-IDF + LSA embedding (300 components)...")
    n_components = min(300, len(texts) - 1)
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                        sublinear_tf=True, stop_words="english"),
        TruncatedSVD(n_components=n_components, random_state=42),
        Normalizer(copy=False),
    )
    lsa_coords = pipeline.fit_transform(texts)

    # ── PCA down to 2D on the LSA coordinates ─────────────────────────────────
    print("Running PCA on LSA space...")
    pca2 = PCA(n_components=2, random_state=42)
    coords2 = pca2.fit_transform(lsa_coords)

    pca20 = PCA(n_components=20, random_state=42)
    pca20.fit(lsa_coords)
    evr2  = pca2.explained_variance_ratio_ * 100
    evr20 = pca20.explained_variance_ratio_

    # ── Figure 1: 2-panel scatter (reviewer / year) ───────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Dimension Latent Space — TF-IDF/LSA + PCA (n={len(records)}, {n_papers} papers)",
        fontsize=13, fontweight="bold"
    )

    ax = axes[0]
    for rv, color in COLORS.items():
        mask = np.array(reviewers) == rv
        cnt  = mask.sum()
        ax.scatter(coords2[mask, 0], coords2[mask, 1],
                   c=color, s=14, alpha=0.55, linewidths=0,
                   label=f"{rv} (n={cnt})")
    ax.set_xlabel(f"PC1 ({evr2[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({evr2[1]:.1f}% var)")
    ax.set_title("Colored by Reviewer")
    ax.legend(title="Reviewer", framealpha=0.8, fontsize=9)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    unique_years = sorted(set(years))
    yc = {yr: YEAR_COLORS[i % len(YEAR_COLORS)] for i, yr in enumerate(unique_years)}
    for yr in unique_years:
        mask = np.array(years) == yr
        ax.scatter(coords2[mask, 0], coords2[mask, 1],
                   c=yc[yr], s=14, alpha=0.55, linewidths=0,
                   label=f"{yr} (n={mask.sum()})")
    ax.set_xlabel(f"PC1 ({evr2[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({evr2[1]:.1f}% var)")
    ax.set_title("Colored by Year")
    ax.legend(title="Year", framealpha=0.8, fontsize=9)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out1 = OUTPUT_DIR / "phase2_pca_latent_space.png"
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out1}")

    # ── Figure 2: Scree plot ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    n_show = 20
    evr_show = evr20[:n_show] * 100
    cumevr   = np.cumsum(evr20[:n_show]) * 100
    ax.bar(range(1, n_show + 1), evr_show, color="#0072B2", alpha=0.8, label="Per-component")
    ax2 = ax.twinx()
    ax2.plot(range(1, n_show + 1), cumevr, color="#D55E00", marker="o",
             markersize=4, linewidth=1.5, label="Cumulative")
    ax2.set_ylabel("Cumulative variance (%)", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")
    ax.set_xlabel("Principal Component (of LSA space)")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA Scree Plot — LSA Dimension Embeddings")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    out2 = OUTPUT_DIR / "phase2_pca_scree.png"
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out2}")

    # ── Figure 3: 3-component panel ───────────────────────────────────────────
    pca3 = PCA(n_components=3, random_state=42)
    coords3 = pca3.fit_transform(lsa_coords)
    ev3 = pca3.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("First Three PCs of Dimension Space (by Reviewer)", fontsize=13, fontweight="bold")
    pairs = [(0, 1), (0, 2), (1, 2)]
    for ax, (i, j) in zip(axes, pairs):
        for rv, color in COLORS.items():
            mask = np.array(reviewers) == rv
            ax.scatter(coords3[mask, i], coords3[mask, j],
                       c=color, s=10, alpha=0.5, linewidths=0, label=rv)
        ax.set_xlabel(f"PC{i+1} ({ev3[i]:.1f}%)")
        ax.set_ylabel(f"PC{j+1} ({ev3[j]:.1f}%)")
        ax.grid(True, alpha=0.25)
    axes[0].legend(title="Reviewer", fontsize=8)
    plt.tight_layout()
    out3 = OUTPUT_DIR / "phase2_pca_3components.png"
    fig.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out3}")

    # ── Figure 4: Reviewer density contours overlaid ──────────────────────────
    from scipy.stats import gaussian_kde
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_title("Reviewer Emphasis Regions — KDE Contours (PC1 × PC2)", fontsize=12)
    for rv, color in COLORS.items():
        mask = np.array(reviewers) == rv
        pts  = coords2[mask]
        ax.scatter(pts[:, 0], pts[:, 1], c=color, s=8, alpha=0.3, linewidths=0)
        if pts.shape[0] > 10:
            try:
                kde = gaussian_kde(pts.T, bw_method=0.35)
                xmin, xmax = coords2[:, 0].min(), coords2[:, 0].max()
                ymin, ymax = coords2[:, 1].min(), coords2[:, 1].max()
                xx, yy = np.mgrid[xmin:xmax:80j, ymin:ymax:80j]
                zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
                ax.contour(xx, yy, zz, levels=4, colors=[color], linewidths=1.2, alpha=0.8)
            except Exception:
                pass
    # Legend
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=c, lw=2, label=rv) for rv, c in COLORS.items()]
    ax.legend(handles=handles, title="Reviewer", framealpha=0.8)
    ax.set_xlabel(f"PC1 ({evr2[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({evr2[1]:.1f}% var)")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    out4 = OUTPUT_DIR / "phase2_pca_kde_contours.png"
    fig.savefig(out4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out4}")

    # ── Summary ───────────────────────────────────────────────────────────────
    counts = {rv: reviewers.count(rv) for rv in COLORS}
    print(f"\nDimension breakdown by reviewer: {counts}")
    print(f"PC1+PC2 explain {evr2.sum():.1f}% of LSA variance")
    print(f"Top 10 PCs explain {evr20[:10].sum()*100:.1f}% of LSA variance")
    print(f"\nOutput figures:\n  {out1}\n  {out2}\n  {out3}\n  {out4}")

    return str(out1), str(out2), str(out3), str(out4)


if __name__ == "__main__":
    run()
