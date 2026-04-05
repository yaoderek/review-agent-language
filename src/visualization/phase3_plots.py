"""
Phase 3 – Scoring Visualizations.

Plots for axis score distributions, per-paper heatmaps, inter-rater
reliability, and axis correlation structure.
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

from src.visualization.style import (
    apply_theme, save_figure, set_title, format_axis_labels,
    despine, PALETTE, FIG_WIDE, FIG_SQUARE, FIG_DASHBOARD, mpl_to_plotly,
)

apply_theme()


# ── Score distribution violin plots ──────────────────────────────────────

def plot_score_distributions(
    conn,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Violin plots of score distributions (0-3) per axis across all reviews.
    """
    df = conn.execute("""
        SELECT s.axis_id, a.name AS axis_name, s.score
        FROM review_axis_scores s
        JOIN axes a ON s.axis_id = a.axis_id
        JOIN reviews r ON s.review_id = r.review_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        ORDER BY s.axis_id
    """).fetchdf()

    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No scores available yet", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="gray")
        return fig

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    axis_order = sorted(df["axis_name"].unique())

    sns.violinplot(
        data=df, x="axis_name", y="score", order=axis_order,
        palette=PALETTE[:len(axis_order)], inner="box",
        density_norm="width", ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
    ax.set_ylim(-0.2, 3.2)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["0\n(absent)", "1\n(brief)", "2\n(substantive)", "3\n(central)"])
    set_title(ax, "Score Distribution per Epistemic Axis",
              subtitle="Human RC reviews, round 1 only")
    format_axis_labels(ax, xlabel="Axis", ylabel="Score (0–3)")
    despine(ax)
    fig.tight_layout()

    if save:
        save_figure(fig, "p3_score_distributions", output_dir,
                    plotly_fig=px.violin(
                        df, x="axis_name", y="score", box=True,
                        color="axis_name",
                        labels={"axis_name": "Axis", "score": "Score"},
                        title="Score Distribution per Epistemic Axis",
                    ))
    return fig


# ── Per-paper reviewer heatmap ────────────────────────────────────────────

def plot_reviewer_heatmap(
    conn,
    paper_id: str,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Heatmap of scores for each reviewer x axis for a single paper.
    """
    df = conn.execute("""
        SELECT r.reviewer_number, a.name AS axis_name, s.score
        FROM review_axis_scores s
        JOIN reviews r ON s.review_id = r.review_id
        JOIN axes a ON s.axis_id = a.axis_id
        WHERE r.paper_id = ? AND r.reviewer_type = 'RC' AND r.round = 1
        ORDER BY r.reviewer_number, a.axis_id
    """, [paper_id]).fetchdf()

    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, f"No scores for paper {paper_id}",
                ha="center", va="center", transform=ax.transAxes)
        return fig

    pivot = df.pivot_table(index="reviewer_number", columns="axis_name",
                           values="score", fill_value=0)

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 0.9), 4))
    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(pivot, vmin=0, vmax=3, cmap=cmap, annot=True, fmt=".0f",
                linewidths=0.5, ax=ax,
                cbar_kws={"label": "Score (0–3)", "shrink": 0.8})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels([f"RC{i}" for i in pivot.index], rotation=0)
    set_title(ax, f"Reviewer × Axis Scores: {paper_id}")
    format_axis_labels(ax, xlabel="Epistemic Axis", ylabel="Reviewer")
    fig.tight_layout()

    if save:
        fname = f"p3_heatmap_{paper_id.replace('/', '_')}"
        save_figure(fig, fname, output_dir)
    return fig


# ── Inter-rater reliability ───────────────────────────────────────────────

def plot_inter_rater_reliability(
    kappa_data: dict,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Bar chart of Cohen's Kappa per axis.
    kappa_data: {axis_id: kappa_value}
    """
    if not kappa_data:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No inter-rater data available",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    axes_sorted = sorted(kappa_data, key=lambda k: kappa_data[k], reverse=True)
    kappas = [kappa_data[a] for a in axes_sorted]
    colors = [
        "#009E73" if k >= 0.6 else ("#E69F00" if k >= 0.4 else "#D55E00")
        for k in kappas
    ]

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    bars = ax.barh(axes_sorted, kappas, color=colors, edgecolor="white", height=0.6)
    ax.axvline(x=0.6, color="#555555", linestyle="--", linewidth=1.2,
               label="Acceptable threshold (κ=0.6)")
    ax.axvline(x=0.4, color="#AAAAAA", linestyle=":", linewidth=1.0,
               label="Moderate threshold (κ=0.4)")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Cohen's Kappa")
    set_title(ax, "Inter-Rater Reliability per Axis",
              subtitle="Green ≥ 0.6 (acceptable), Orange ≥ 0.4, Red < 0.4")
    ax.legend(fontsize=9)
    despine(ax)
    fig.tight_layout()

    if save:
        pf = go.Figure(go.Bar(
            x=kappas, y=axes_sorted, orientation="h",
            marker_color=colors,
        ))
        pf.update_layout(title="Inter-Rater Reliability (Cohen's Kappa)",
                         xaxis_title="Cohen's Kappa", yaxis_title="Axis")
        save_figure(fig, "p3_inter_rater_reliability", output_dir, plotly_fig=pf)
    return fig


# ── Axis correlation matrix ────────────────────────────────────────────────

def plot_score_correlation_matrix(
    conn,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Heatmap of Spearman correlations between axis scores across all reviews.
    """
    df = conn.execute("""
        SELECT s.review_id, a.name AS axis_name, s.score
        FROM review_axis_scores s
        JOIN axes a ON s.axis_id = a.axis_id
        JOIN reviews r ON s.review_id = r.review_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
    """).fetchdf()

    if df.empty or df["axis_name"].nunique() < 2:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, "Insufficient data for correlation matrix",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    pivot = df.pivot_table(index="review_id", columns="axis_name",
                           values="score", fill_value=0)
    corr = pivot.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(max(8, len(corr) * 0.9), max(7, len(corr) * 0.9)))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Spearman ρ"})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    set_title(ax, "Axis Score Correlation Matrix",
              subtitle="Spearman ρ across all RC reviews")
    fig.tight_layout()

    if save:
        save_figure(fig, "p3_score_correlation_matrix", output_dir)
    return fig


# ── Combined scoring dashboard ─────────────────────────────────────────────

def plot_scoring_dashboard(
    conn,
    kappa_data: Optional[dict] = None,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """2-row dashboard: score distributions + correlation matrix."""
    fig = plt.figure(figsize=FIG_DASHBOARD)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Score distributions (simplified bar version for dashboard)
    df = conn.execute("""
        SELECT a.name AS axis_name, AVG(s.score) AS mean_score,
               STDDEV(s.score) AS std_score
        FROM review_axis_scores s
        JOIN axes a ON s.axis_id = a.axis_id
        JOIN reviews r ON s.review_id = r.review_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
        GROUP BY a.name ORDER BY mean_score DESC
    """).fetchdf()

    if not df.empty:
        ax1.barh(df["axis_name"], df["mean_score"],
                 xerr=df["std_score"].fillna(0),
                 color=PALETTE[0], alpha=0.85, edgecolor="white")
        ax1.set_xlim(0, 3)
        ax1.set_xlabel("Mean Score (0–3)")
        set_title(ax1, "Mean Axis Score", subtitle="Error bars = ± 1 SD")
        despine(ax1)

    # Kappa bar chart (simplified)
    if kappa_data:
        axes_s = sorted(kappa_data, key=lambda k: kappa_data[k])
        kappas = [kappa_data[a] for a in axes_s]
        colors = ["#009E73" if k >= 0.6 else "#D55E00" for k in kappas]
        ax2.barh(axes_s, kappas, color=colors, edgecolor="white")
        ax2.axvline(0.6, color="#555555", linestyle="--", linewidth=1)
        ax2.set_xlim(0, 1.05)
        ax2.set_xlabel("Cohen's Kappa")
        set_title(ax2, "Inter-Rater Reliability")
        despine(ax2)
    else:
        ax2.text(0.5, 0.5, "Run validator for kappa scores",
                 ha="center", va="center", transform=ax2.transAxes, color="gray")

    fig.suptitle("Phase 3 — Scoring Quality Dashboard", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()

    if save:
        save_figure(fig, "p3_scoring_dashboard", output_dir)
    return fig


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.database import get_connection, init_db

    conn = get_connection()
    init_db(conn)

    print("Generating Phase 3 visualizations...")
    plot_score_distributions(conn, save=True)
    plot_score_correlation_matrix(conn, save=True)
    plot_scoring_dashboard(conn, save=True)
    print("Saved to data/outputs/figures/")
    conn.close()
