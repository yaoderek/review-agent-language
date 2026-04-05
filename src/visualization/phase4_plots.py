"""
Phase 4 – Human Diversity Visualizations.

Plots characterizing how human geoscience reviewer ensembles cover and
vary across the structured epistemic axis space.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sklearn.decomposition import PCA

from src.visualization.style import (
    apply_theme, save_figure, set_title, format_axis_labels,
    despine, PALETTE, JOURNAL_COLORS, HUMAN_COLOR,
    FIG_WIDE, FIG_TALL, FIG_SQUARE, FIG_DASHBOARD, mpl_to_plotly,
)

apply_theme()


# ── Human coverage profile ─────────────────────────────────────────────────

def plot_human_coverage_profile(
    conn,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Bar chart of mean ensemble coverage per axis with error bars.
    """
    df = conn.execute("""
        SELECT a.name AS axis_name, s.score, r.paper_id
        FROM review_axis_scores s
        JOIN axes a ON s.axis_id = a.axis_id
        JOIN reviews r ON s.review_id = r.review_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
    """).fetchdf()

    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No human scores yet", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        return fig

    # Per-paper ensemble coverage = max score per axis
    coverage_df = (
        df.groupby(["paper_id", "axis_name"])["score"]
        .max()
        .reset_index()
        .rename(columns={"score": "coverage"})
    )
    stats = coverage_df.groupby("axis_name")["coverage"].agg(
        ["mean", "std", "count"]
    ).reset_index()
    stats = stats.sort_values("mean", ascending=False)
    stats["se"] = stats["std"] / np.sqrt(stats["count"])

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    colors = [HUMAN_COLOR if m >= 2 else "#AAAAAA" for m in stats["mean"]]
    ax.barh(stats["axis_name"], stats["mean"],
            xerr=stats["se"],
            color=colors, alpha=0.85, edgecolor="white", height=0.6,
            error_kw={"ecolor": "#333333", "capsize": 3})
    ax.axvline(2.0, color="#333333", linestyle="--", linewidth=1,
               label="Substantive threshold (score=2)")
    ax.set_xlim(0, 3.2)
    ax.set_xlabel("Mean Ensemble Coverage (0–3)")
    set_title(ax, "Human Reviewer Coverage Profile",
              subtitle="Per-paper max score per axis, averaged across papers")
    ax.legend(fontsize=9)
    despine(ax)
    fig.tight_layout()

    if save:
        pf = px.bar(stats, x="mean", y="axis_name", error_x="se",
                    orientation="h",
                    labels={"mean": "Mean Coverage", "axis_name": "Axis"},
                    title="Human Reviewer Coverage Profile",
                    color="mean", color_continuous_scale="Blues")
        save_figure(fig, "p4_human_coverage_profile", output_dir, plotly_fig=pf)
    return fig


# ── Diversity distribution ─────────────────────────────────────────────────

def plot_diversity_distribution(
    diversity_scores: pd.Series,
    *,
    title: str = "Human Reviewer Pair Diversity",
    color: str = HUMAN_COLOR,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Histogram + KDE of pairwise diversity scores.
    """
    fig, ax = plt.subplots(figsize=FIG_WIDE)
    if len(diversity_scores) == 0:
        ax.text(0.5, 0.5, "No diversity data available",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    ax.hist(diversity_scores, bins=30, color=color, alpha=0.6,
            edgecolor="white", density=True, label="Histogram")
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(diversity_scores.dropna())
    xs = np.linspace(0, 1, 200)
    ax.plot(xs, kde(xs), color=color, linewidth=2.5, label="KDE")
    ax.axvline(diversity_scores.mean(), color="#333333", linestyle="--",
               linewidth=1.5, label=f"Mean = {diversity_scores.mean():.3f}")
    ax.set_xlabel("Cosine Distance (pairwise reviewer diversity)")
    ax.set_ylabel("Density")
    set_title(ax, title)
    ax.legend()
    despine(ax)
    fig.tight_layout()

    if save:
        save_figure(fig, "p4_diversity_distribution", output_dir)
    return fig


# ── Coverage breadth distribution ─────────────────────────────────────────

def plot_coverage_breadth(
    conn,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Bar chart showing distribution of coverage breadth
    (number of axes with ensemble score >= 2) across papers.
    """
    df = conn.execute("""
        SELECT r.paper_id, a.axis_id, MAX(s.score) AS max_score
        FROM review_axis_scores s
        JOIN reviews r ON s.review_id = r.review_id
        JOIN axes a ON s.axis_id = a.axis_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        GROUP BY r.paper_id, a.axis_id
    """).fetchdf()

    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        return fig

    breadth = df[df["max_score"] >= 2].groupby("paper_id")["axis_id"].count()
    breadth_counts = breadth.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=FIG_SQUARE)
    ax.bar(breadth_counts.index, breadth_counts.values,
           color=HUMAN_COLOR, alpha=0.8, edgecolor="white")
    ax.set_xlabel("Coverage Breadth (# axes with score ≥ 2)")
    ax.set_ylabel("Number of Papers")
    set_title(ax, "Distribution of Ensemble Coverage Breadth",
              subtitle="How many axes does a typical human ensemble substantively cover?")
    ax.set_xticks(sorted(breadth_counts.index))
    despine(ax)
    fig.tight_layout()

    if save:
        save_figure(fig, "p4_coverage_breadth", output_dir)
    return fig


# ── Diversity by subfield ──────────────────────────────────────────────────

def plot_diversity_by_subfield(
    diversity_by_journal: pd.DataFrame,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Box plots of diversity scores by journal/subfield.
    diversity_by_journal: DataFrame with columns ["journal", "diversity"]
    """
    fig, ax = plt.subplots(figsize=FIG_WIDE)

    if diversity_by_journal.empty:
        ax.text(0.5, 0.5, "No diversity data by journal yet",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    journals = sorted(diversity_by_journal["journal"].unique())
    palette = {j: JOURNAL_COLORS.get(j, "#999999") for j in journals}

    sns.boxplot(data=diversity_by_journal, x="journal", y="diversity",
                palette=palette, order=journals, width=0.5, ax=ax)
    sns.stripplot(data=diversity_by_journal, x="journal", y="diversity",
                  palette=palette, order=journals, size=3, alpha=0.4, ax=ax)
    ax.set_xlabel("Journal")
    ax.set_ylabel("Ensemble Diversity (cosine dist.)")
    set_title(ax, "Reviewer Diversity by Subfield")
    despine(ax)
    fig.tight_layout()

    if save:
        pf = px.box(diversity_by_journal, x="journal", y="diversity",
                    color="journal",
                    labels={"journal": "Journal", "diversity": "Diversity"},
                    title="Reviewer Diversity by Subfield")
        save_figure(fig, "p4_diversity_by_subfield", output_dir, plotly_fig=pf)
    return fig


# ── Diversity over time ────────────────────────────────────────────────────

def plot_diversity_by_year(
    diversity_by_year: pd.DataFrame,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Trend line of mean diversity per year.
    diversity_by_year: DataFrame with columns ["year", "diversity"]
    """
    fig, ax = plt.subplots(figsize=FIG_WIDE)

    if diversity_by_year.empty:
        ax.text(0.5, 0.5, "No temporal data yet",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    yearly = diversity_by_year.groupby("year")["diversity"].agg(
        ["mean", "std", "count"]
    ).reset_index()
    yearly["se"] = yearly["std"] / np.sqrt(yearly["count"])

    ax.errorbar(yearly["year"], yearly["mean"], yerr=yearly["se"],
                color=HUMAN_COLOR, marker="o", linewidth=2, markersize=6,
                capsize=4, label="Mean ± SE")
    ax.fill_between(yearly["year"],
                    yearly["mean"] - yearly["se"],
                    yearly["mean"] + yearly["se"],
                    color=HUMAN_COLOR, alpha=0.15)

    # Shade LLM era
    ax.axvspan(2022.5, yearly["year"].max() + 0.5,
               color="#F0E442", alpha=0.15, label="LLM era (2023+)")
    ax.axvline(2022.5, color="#AAAAAA", linestyle="--", linewidth=1)

    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Ensemble Diversity")
    set_title(ax, "Reviewer Diversity Over Time",
              subtitle="Yellow shading = post-LLM era")
    ax.legend()
    despine(ax)
    fig.tight_layout()

    if save:
        save_figure(fig, "p4_diversity_by_year", output_dir)
    return fig


# ── PCA in axis space ──────────────────────────────────────────────────────

def plot_pca_review_space(
    vectors: np.ndarray,
    paper_ids: List[str],
    review_ids: Optional[List[str]] = None,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    PCA scatter of all review vectors in axis space, colored by paper.
    """
    if len(vectors) == 0:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, "No vectors available",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)

    unique_papers = list(dict.fromkeys(paper_ids))
    color_map = {p: PALETTE[i % len(PALETTE)] for i, p in enumerate(unique_papers)}
    colors = [color_map[p] for p in paper_ids]

    fig, ax = plt.subplots(figsize=FIG_SQUARE)
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=0.6, s=30)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    set_title(ax, "PCA of Review Vectors (Axis Space)",
              subtitle="Each point = one review, coloured by paper")
    despine(ax)
    fig.tight_layout()

    if save:
        df_plot = pd.DataFrame({
            "PC1": coords[:, 0], "PC2": coords[:, 1],
            "paper_id": paper_ids,
        })
        pf = px.scatter(df_plot, x="PC1", y="PC2", color="paper_id",
                        title="PCA of Review Vectors (Axis Space)",
                        opacity=0.6)
        save_figure(fig, "p4_pca_review_space", output_dir, plotly_fig=pf)
    return fig


# ── Generic vs structured embeddings ──────────────────────────────────────

def plot_generic_vs_structured(
    generic_coords: np.ndarray,
    structured_coords: np.ndarray,
    paper_ids: List[str],
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Side-by-side PCA: generic embeddings (MiniLM) vs axis-space embeddings.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIG_WIDE)

    unique_papers = list(dict.fromkeys(paper_ids))
    color_map = {p: PALETTE[i % len(PALETTE)] for i, p in enumerate(unique_papers)}
    colors = [color_map[p] for p in paper_ids]

    for ax, coords, subtitle in zip(
        axes,
        [generic_coords, structured_coords],
        ["Generic Embeddings (MiniLM)", "Structured Axis Space"]
    ):
        if len(coords) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
            ax.set_title(subtitle)
            continue
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=0.5, s=20)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(subtitle, fontweight="bold")
        despine(ax)

    fig.suptitle("Review Embeddings: Generic vs Domain-Grounded",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save:
        save_figure(fig, "p4_generic_vs_structured", output_dir)
    return fig


# ── Full dashboard ─────────────────────────────────────────────────────────

def plot_human_diversity_dashboard(
    conn,
    diversity_series: Optional[pd.Series] = None,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Combined dashboard: coverage profile + diversity histogram + breadth dist.
    """
    fig = plt.figure(figsize=FIG_DASHBOARD)
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.45)

    # 1. Coverage profile
    ax1 = fig.add_subplot(gs[0, :])
    _draw_coverage_profile_on_ax(conn, ax1)

    # 2. Diversity histogram
    ax2 = fig.add_subplot(gs[1, 0])
    if diversity_series is not None and len(diversity_series) > 0:
        ax2.hist(diversity_series, bins=25, color=HUMAN_COLOR, alpha=0.7,
                 edgecolor="white", density=True)
        ax2.set_xlabel("Pairwise Cosine Distance")
        ax2.set_ylabel("Density")
        set_title(ax2, "Diversity Distribution")
        despine(ax2)
    else:
        ax2.text(0.5, 0.5, "Diversity data pending",
                 ha="center", va="center", transform=ax2.transAxes, color="gray")

    # 3. Coverage breadth
    ax3 = fig.add_subplot(gs[1, 1])
    _draw_breadth_on_ax(conn, ax3)

    fig.suptitle("Phase 4 — Human Diversity Ground Truth",
                 fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()

    if save:
        save_figure(fig, "p4_human_diversity_dashboard", output_dir)
    return fig


def _draw_coverage_profile_on_ax(conn, ax):
    df = conn.execute("""
        SELECT a.name AS axis_name, MAX(s.score) AS cov
        FROM review_axis_scores s
        JOIN axes a ON s.axis_id = a.axis_id
        JOIN reviews r ON s.review_id = r.review_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        GROUP BY r.paper_id, a.name
    """).fetchdf()
    if df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        return
    stats = df.groupby("axis_name")["cov"].mean().sort_values(ascending=False)
    ax.barh(stats.index, stats.values, color=HUMAN_COLOR, alpha=0.8, edgecolor="white")
    ax.set_xlim(0, 3.2)
    ax.set_xlabel("Mean Coverage (0–3)")
    set_title(ax, "Mean Axis Coverage Across Human Ensembles")
    despine(ax)


def _draw_breadth_on_ax(conn, ax):
    df = conn.execute("""
        SELECT r.paper_id, a.axis_id, MAX(s.score) AS max_score
        FROM review_axis_scores s
        JOIN reviews r ON s.review_id = r.review_id
        JOIN axes a ON s.axis_id = a.axis_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        GROUP BY r.paper_id, a.axis_id
    """).fetchdf()
    if df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        return
    breadth = df[df["max_score"] >= 2].groupby("paper_id")["axis_id"].count()
    counts = breadth.value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=HUMAN_COLOR, alpha=0.8, edgecolor="white")
    ax.set_xlabel("Coverage Breadth (axes ≥ 2)")
    ax.set_ylabel("Papers")
    set_title(ax, "Coverage Breadth Distribution")
    despine(ax)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.database import get_connection, init_db

    conn = get_connection()
    init_db(conn)
    print("Generating Phase 4 visualizations...")
    plot_human_coverage_profile(conn, save=True)
    plot_coverage_breadth(conn, save=True)
    plot_human_diversity_dashboard(conn, save=True)
    print("Saved to data/outputs/figures/")
    conn.close()
