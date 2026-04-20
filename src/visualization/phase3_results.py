"""Phase 3 result visualizations: score distributions, per-axis heatmaps, per-paper profiles."""
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

DB_PATH = "data/processed/reviews.duckdb"
OUT_DIR = Path("data/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_AXES = {"Virtual Geoscience Education Critiques"}  # axis_14: mean=0.02, essentially noise

# Colorblind-safe Wong palette
COLORS = ["#0072B2","#E69F00","#009E73","#CC79A7","#56B4E9",
          "#D55E00","#F0E442","#000000","#999999","#44AA99",
          "#117733","#882255","#DDCC77","#332288","#AA4499"]

def load_data():
    conn = duckdb.connect(DB_PATH, read_only=True)
    scores_df = conn.execute("""
        SELECT r.review_id, r.axis_id, r.score,
               rv.paper_id, rv.reviewer_type as review_type,
               a.name as axis_name, a.cluster_id
        FROM review_axis_scores r
        JOIN reviews rv ON r.review_id = rv.review_id
        JOIN axes a ON r.axis_id = a.axis_id
    """).df()
    axes_df = conn.execute("SELECT * FROM axes ORDER BY cluster_id").df()
    papers_df = conn.execute("SELECT paper_id FROM papers").df()
    conn.close()
    # Drop junk axes globally
    scores_df = scores_df[~scores_df["axis_name"].isin(EXCLUDE_AXES)]
    axes_df = axes_df[~axes_df["name"].isin(EXCLUDE_AXES)]
    return scores_df, axes_df, papers_df


def fig1_score_distribution(scores_df):
    """Overall score distribution + per-axis mean scores."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Phase 3: GPT-4o Epistemic Scoring Results", fontsize=14, fontweight="bold")

    # Left: overall distribution
    ax = axes[0]
    counts = scores_df["score"].value_counts().sort_index()
    bars = ax.bar(counts.index, counts.values,
                  color=[COLORS[i] for i in range(4)], edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f"{val:,}\n({val/len(scores_df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Score (0=absent → 3=strongly present)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Overall Score Distribution\n(5,220 review × axis pairs)", fontsize=11)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["0\nAbsent", "1\nWeak", "2\nModerate", "3\nStrong"])
    ax.spines[["top","right"]].set_visible(False)

    # Right: per-axis mean ± std
    ax2 = axes[1]
    axis_stats = scores_df.groupby("axis_name")["score"].agg(["mean","std"]).sort_values("mean", ascending=True)
    short_names = [n[:35] + "…" if len(n) > 35 else n for n in axis_stats.index]
    y = np.arange(len(axis_stats))
    colors = [COLORS[i % len(COLORS)] for i in range(len(axis_stats))]
    ax2.barh(y, axis_stats["mean"], xerr=axis_stats["std"],
             color=colors, alpha=0.85, edgecolor="white",
             error_kw={"elinewidth": 1.2, "capsize": 3})
    ax2.set_yticks(y)
    ax2.set_yticklabels(short_names, fontsize=8)
    ax2.set_xlabel("Mean Score (0–3) ± 1 SD", fontsize=11)
    ax2.set_title("Mean Score per Epistemic Axis", fontsize=11)
    ax2.axvline(1.5, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    ax2.set_xlim(0, 3.5)
    ax2.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    path = OUT_DIR / "phase3_score_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def fig2_paper_heatmap(scores_df, axes_df):
    """Heatmap: papers × axes, colored by mean score."""
    # Pivot to paper × axis
    pivot = scores_df.groupby(["paper_id","axis_name"])["score"].mean().unstack()
    # Sort axes by cluster_id
    axis_order = axes_df.sort_values("cluster_id")["name"].tolist()
    axis_order = [a for a in axis_order if a in pivot.columns]
    pivot = pivot[axis_order]
    # Sort papers by mean score descending
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    short_axes = [n[:30] + "…" if len(n) > 30 else n for n in axis_order]

    fig, ax = plt.subplots(figsize=(16, max(8, len(pivot) * 0.12)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=3,
                   interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, label="Mean Score (0–3)")
    ax.set_xticks(range(len(short_axes)))
    ax.set_xticklabels(short_axes, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(pivot.index.tolist(), fontsize=5)
    ax.set_title("Epistemic Score Heatmap: Papers × Axes\n(mean of RC1+RC2 scores per axis)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epistemic Axis", fontsize=10)
    ax.set_ylabel("Paper", fontsize=10)
    plt.tight_layout()
    path = OUT_DIR / "phase3_paper_axis_heatmap.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def fig3_rc1_rc2_divergence(scores_df):
    """RC1 vs RC2 per axis — do reviewers agree on which axes fire?"""
    rc1 = scores_df[scores_df["review_type"] == "RC1"].groupby("axis_name")["score"].mean()
    rc2 = scores_df[scores_df["review_type"] == "RC2"].groupby("axis_name")["score"].mean()
    common = rc1.index.intersection(rc2.index)
    rc1, rc2 = rc1[common], rc2[common]
    diff = (rc1 - rc2).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Phase 3: RC1 vs RC2 Reviewer Divergence per Axis", fontsize=13, fontweight="bold")

    # Scatter: RC1 mean vs RC2 mean
    ax = axes[0]
    colors = [COLORS[i % len(COLORS)] for i in range(len(common))]
    ax.scatter(rc1.values, rc2.values, c=colors, s=80, zorder=3, edgecolors="white", linewidths=0.5)
    for i, name in enumerate(common):
        ax.annotate(name[:20], (rc1[name], rc2[name]), fontsize=6,
                    xytext=(4, 2), textcoords="offset points", alpha=0.8)
    lim = [0, 3]
    ax.plot(lim, lim, "k--", alpha=0.3, linewidth=1)
    ax.set_xlabel("RC1 Mean Score", fontsize=11)
    ax.set_ylabel("RC2 Mean Score", fontsize=11)
    ax.set_title("RC1 vs RC2 mean score per axis\n(diagonal = perfect agreement)", fontsize=10)
    ax.set_xlim(0, 3.2); ax.set_ylim(0, 3.2)
    ax.spines[["top","right"]].set_visible(False)

    # Bar: RC1 - RC2 difference
    ax2 = axes[1]
    short = [n[:30] + "…" if len(n) > 30 else n for n in diff.index]
    bar_colors = ["#D55E00" if v > 0 else "#0072B2" for v in diff.values]
    ax2.barh(range(len(diff)), diff.values, color=bar_colors, alpha=0.85, edgecolor="white")
    ax2.set_yticks(range(len(diff)))
    ax2.set_yticklabels(short, fontsize=8)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("RC1 mean − RC2 mean", fontsize=11)
    ax2.set_title("Score gap per axis\n(orange=RC1 scores higher, blue=RC2 scores higher)", fontsize=10)
    ax2.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    path = OUT_DIR / "phase3_rc1_rc2_divergence.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def fig4_axis_coverage(scores_df):
    """For each axis: what % of papers score ≥ 1 (axis is engaged at all)?"""
    total_papers = scores_df["paper_id"].nunique()
    coverage = (
        scores_df[scores_df["score"] >= 1]
        .groupby("axis_name")["paper_id"].nunique()
        / total_papers * 100
    ).sort_values(ascending=True)

    short = [n[:38] + "…" if len(n) > 38 else n for n in coverage.index]
    colors = [COLORS[i % len(COLORS)] for i in range(len(coverage))]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(coverage)), coverage.values, color=colors, alpha=0.85, edgecolor="white")
    ax.set_yticks(range(len(coverage)))
    ax.set_yticklabels(short, fontsize=8)
    ax.set_xlabel("% of papers where axis score ≥ 1", fontsize=11)
    ax.set_title("Axis Coverage Across Papers\n(how universally each epistemic dimension is engaged)", fontsize=12, fontweight="bold")
    ax.axvline(50, color="gray", linestyle="--", alpha=0.5, linewidth=0.8, label="50%")
    ax.set_xlim(0, 105)
    for i, val in enumerate(coverage.values):
        ax.text(val + 0.5, i, f"{val:.0f}%", va="center", fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    path = OUT_DIR / "phase3_axis_coverage.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def fig5_paper_diversity_profile(scores_df):
    """Distribution of per-paper diversity (std of axis scores)."""
    paper_stats = scores_df.groupby("paper_id")["score"].agg(["mean","std","max"])
    paper_stats.columns = ["mean_score","std_score","max_score"]
    paper_stats["breadth"] = (scores_df[scores_df["score"] >= 1]
                              .groupby("paper_id")["axis_id"].nunique())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Phase 3: Per-Paper Epistemic Profile Distribution", fontsize=13, fontweight="bold")

    for ax, col, title, xlabel in zip(
        axes,
        ["mean_score", "std_score", "breadth"],
        ["Mean Score", "Score Std Dev\n(within-paper diversity)", "Breadth\n(axes scoring ≥ 1)"],
        ["Mean score across all axes", "Std dev of scores", "# axes engaged"],
    ):
        ax.hist(paper_stats[col].dropna(), bins=20, color=COLORS[0], edgecolor="white", alpha=0.85)
        ax.axvline(paper_stats[col].mean(), color=COLORS[1], linestyle="--", linewidth=1.5,
                   label=f"Mean: {paper_stats[col].mean():.2f}")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("# Papers", fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
        ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    path = OUT_DIR / "phase3_paper_diversity_profile.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    print("Loading data...")
    scores_df, axes_df, papers_df = load_data()
    print(f"  {len(scores_df):,} scores, {scores_df['paper_id'].nunique()} papers, {scores_df['axis_name'].nunique()} axes")

    print("Generating figures...")
    fig1_score_distribution(scores_df)
    fig2_paper_heatmap(scores_df, axes_df)
    fig3_rc1_rc2_divergence(scores_df)
    fig4_axis_coverage(scores_df)
    fig5_paper_diversity_profile(scores_df)
    print("Done.")
