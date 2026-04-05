"""
t-SNE and UMAP visualizations of the dimension latent space (Phase 2).
2D + 3D projections, colored by reviewer type and year.
Static PNGs + interactive Plotly 3D HTML.
"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.manifold import TSNE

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


def build_lsa(texts, n_components=100):
    n_components = min(n_components, len(texts) - 1)
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                        sublinear_tf=True, stop_words="english"),
        TruncatedSVD(n_components=n_components, random_state=42),
        Normalizer(copy=False),
    )
    return pipeline.fit_transform(texts)


def scatter2d(ax, coords, labels, color_map, title, xlabel="dim-1", ylabel="dim-2", alpha=0.55, s=14):
    unique = list(color_map.keys())
    for lbl in unique:
        mask = np.array(labels) == lbl
        cnt  = mask.sum()
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=color_map[lbl], s=s, alpha=alpha, linewidths=0,
                   label=f"{lbl} (n={cnt})")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.grid(True, alpha=0.2)


def scatter3d_mpl(ax, coords, labels, color_map, title):
    for lbl, color in color_map.items():
        mask = np.array(labels) == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                   c=color, s=8, alpha=0.45, linewidths=0, label=lbl)
    ax.set_xlabel("dim-1", fontsize=8)
    ax.set_ylabel("dim-2", fontsize=8)
    ax.set_zlabel("dim-3", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dimensions...", flush=True)
    records = load_all_dimensions()
    n_papers = len(set(r["paper_id"] for r in records))
    print(f"  {len(records)} dimensions, {n_papers} papers", flush=True)

    texts     = [r["text"]     for r in records]
    reviewers = [r["reviewer"] for r in records]
    years     = [r["year"]     for r in records]

    unique_years = sorted(set(years))
    year_color_map = {yr: YEAR_COLORS[i % len(YEAR_COLORS)] for i, yr in enumerate(unique_years)}

    # ── LSA embedding (100-d) ──────────────────────────────────────────────────
    print("Building TF-IDF + LSA (100d)...", flush=True)
    lsa = build_lsa(texts, n_components=100)

    # ══════════════════════════════════════════════════════════════════════════
    # t-SNE
    # ══════════════════════════════════════════════════════════════════════════
    print("Running t-SNE 2D (perplexity=30)...", flush=True)
    tsne2 = TSNE(n_components=2, perplexity=30, learning_rate="auto",
                 init="pca", random_state=42, max_iter=1000)
    ts2 = tsne2.fit_transform(lsa)

    print("Running t-SNE 3D (perplexity=30)...", flush=True)
    tsne3 = TSNE(n_components=3, perplexity=30, learning_rate="auto",
                 init="pca", random_state=42, max_iter=1000)
    ts3 = tsne3.fit_transform(lsa)

    # ── t-SNE 2D figure (reviewer + year) ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"t-SNE 2D — Dimension Latent Space (n={len(records)}, {n_papers} papers)",
                 fontsize=13, fontweight="bold")
    scatter2d(axes[0], ts2, reviewers, COLORS,
              "t-SNE: Colored by Reviewer", "t-SNE 1", "t-SNE 2")
    scatter2d(axes[1], ts2, years, year_color_map,
              "t-SNE: Colored by Year", "t-SNE 1", "t-SNE 2")
    plt.tight_layout()
    out_tsne2 = OUTPUT_DIR / "phase2_tsne2d.png"
    fig.savefig(out_tsne2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_tsne2}", flush=True)

    # ── t-SNE 3D matplotlib figure ─────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    fig.suptitle("t-SNE 3D — Dimension Latent Space", fontsize=13, fontweight="bold")
    scatter3d_mpl(ax1, ts3, reviewers, COLORS, "Colored by Reviewer")
    scatter3d_mpl(ax2, ts3, years, year_color_map, "Colored by Year")
    plt.tight_layout()
    out_tsne3 = OUTPUT_DIR / "phase2_tsne3d.png"
    fig.savefig(out_tsne3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_tsne3}", flush=True)

    # ── t-SNE 3D interactive HTML ──────────────────────────────────────────────
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig_html = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}]],
            subplot_titles=["Colored by Reviewer", "Colored by Year"]
        )
        for rv, color in COLORS.items():
            mask = np.array(reviewers) == rv
            labels_hover = [records[i]["label"] for i in range(len(records)) if mask[i]]
            papers_hover = [records[i]["paper_id"] for i in range(len(records)) if mask[i]]
            fig_html.add_trace(go.Scatter3d(
                x=ts3[mask, 0], y=ts3[mask, 1], z=ts3[mask, 2],
                mode="markers",
                marker=dict(size=3, color=color, opacity=0.6),
                name=rv,
                text=[f"{l}<br>{p}" for l, p in zip(labels_hover, papers_hover)],
                hovertemplate="%{text}<extra></extra>",
            ), row=1, col=1)
        for yr in unique_years:
            mask = np.array(years) == yr
            labels_hover = [records[i]["label"] for i in range(len(records)) if mask[i]]
            fig_html.add_trace(go.Scatter3d(
                x=ts3[mask, 0], y=ts3[mask, 1], z=ts3[mask, 2],
                mode="markers",
                marker=dict(size=3, color=year_color_map[yr], opacity=0.6),
                name=str(yr),
                text=labels_hover,
                hovertemplate="%{text}<extra></extra>",
            ), row=1, col=2)
        fig_html.update_layout(
            title_text=f"t-SNE 3D Interactive — {len(records)} Dimensions",
            height=700, width=1400,
        )
        out_tsne3_html = OUTPUT_DIR / "phase2_tsne3d_interactive.html"
        fig_html.write_html(str(out_tsne3_html))
        print(f"  Saved: {out_tsne3_html}", flush=True)
    except Exception as e:
        print(f"  Plotly HTML skipped: {e}", flush=True)

    # ══════════════════════════════════════════════════════════════════════════
    # UMAP
    # ══════════════════════════════════════════════════════════════════════════
    print("Running UMAP 2D...", flush=True)
    import os
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    # umap-learn triggers numba JIT; import after setting threading env vars
    import umap as umap_lib

    reducer2 = umap_lib.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                              metric="cosine", random_state=42, low_memory=True)
    um2 = reducer2.fit_transform(lsa)

    print("Running UMAP 3D...", flush=True)
    reducer3 = umap_lib.UMAP(n_components=3, n_neighbors=15, min_dist=0.1,
                              metric="cosine", random_state=42, low_memory=True)
    um3 = reducer3.fit_transform(lsa)

    # ── UMAP 2D figure ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"UMAP 2D — Dimension Latent Space (n={len(records)}, {n_papers} papers)",
                 fontsize=13, fontweight="bold")
    scatter2d(axes[0], um2, reviewers, COLORS,
              "UMAP: Colored by Reviewer", "UMAP 1", "UMAP 2")
    scatter2d(axes[1], um2, years, year_color_map,
              "UMAP: Colored by Year", "UMAP 1", "UMAP 2")
    plt.tight_layout()
    out_umap2 = OUTPUT_DIR / "phase2_umap2d.png"
    fig.savefig(out_umap2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_umap2}", flush=True)

    # ── UMAP 3D matplotlib ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    fig.suptitle("UMAP 3D — Dimension Latent Space", fontsize=13, fontweight="bold")
    scatter3d_mpl(ax1, um3, reviewers, COLORS, "Colored by Reviewer")
    scatter3d_mpl(ax2, um3, years, year_color_map, "Colored by Year")
    plt.tight_layout()
    out_umap3 = OUTPUT_DIR / "phase2_umap3d.png"
    fig.savefig(out_umap3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_umap3}", flush=True)

    # ── UMAP 3D interactive HTML ────────────────────────────────────────────────
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig_html = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}]],
            subplot_titles=["Colored by Reviewer", "Colored by Year"]
        )
        for rv, color in COLORS.items():
            mask = np.array(reviewers) == rv
            labels_hover = [records[i]["label"] for i in range(len(records)) if mask[i]]
            papers_hover = [records[i]["paper_id"] for i in range(len(records)) if mask[i]]
            fig_html.add_trace(go.Scatter3d(
                x=um3[mask, 0], y=um3[mask, 1], z=um3[mask, 2],
                mode="markers",
                marker=dict(size=3, color=color, opacity=0.6),
                name=rv,
                text=[f"{l}<br>{p}" for l, p in zip(labels_hover, papers_hover)],
                hovertemplate="%{text}<extra></extra>",
            ), row=1, col=1)
        for yr in unique_years:
            mask = np.array(years) == yr
            labels_hover = [records[i]["label"] for i in range(len(records)) if mask[i]]
            fig_html.add_trace(go.Scatter3d(
                x=um3[mask, 0], y=um3[mask, 1], z=um3[mask, 2],
                mode="markers",
                marker=dict(size=3, color=year_color_map[yr], opacity=0.6),
                name=str(yr),
                text=labels_hover,
                hovertemplate="%{text}<extra></extra>",
            ), row=1, col=2)
        fig_html.update_layout(
            title_text=f"UMAP 3D Interactive — {len(records)} Dimensions",
            height=700, width=1400,
        )
        out_umap3_html = OUTPUT_DIR / "phase2_umap3d_interactive.html"
        fig_html.write_html(str(out_umap3_html))
        print(f"  Saved: {out_umap3_html}", flush=True)
    except Exception as e:
        print(f"  Plotly HTML skipped: {e}", flush=True)

    # ══════════════════════════════════════════════════════════════════════════
    # Side-by-side comparison: PCA / t-SNE / UMAP (reviewer coloring)
    # ══════════════════════════════════════════════════════════════════════════
    from sklearn.decomposition import PCA
    pca2 = PCA(n_components=2, random_state=42)
    pc2 = pca2.fit_transform(lsa)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    fig.suptitle(
        f"Dimensionality Reduction Comparison — {len(records)} Dimensions (by Reviewer)",
        fontsize=13, fontweight="bold"
    )
    for ax, coords, method in zip(axes, [pc2, ts2, um2], ["PCA", "t-SNE", "UMAP"]):
        scatter2d(ax, coords, reviewers, COLORS, method,
                  xlabel=f"{method} 1", ylabel=f"{method} 2", alpha=0.5, s=12)
    plt.tight_layout()
    out_compare = OUTPUT_DIR / "phase2_dimred_comparison.png"
    fig.savefig(out_compare, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_compare}", flush=True)

    print("\nAll done.", flush=True)


if __name__ == "__main__":
    run()
