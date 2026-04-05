"""
Phase 1 -- Data Collection Visualizations.

All functions accept a DuckDB connection, query data directly, and return
matplotlib Figure objects.  Pass ``save=True`` to write PNG + interactive HTML
to ``data/outputs/figures/``.
"""
from __future__ import annotations

from typing import Optional

import duckdb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.visualization.style import (
    apply_theme,
    despine,
    format_axis_labels,
    save_figure,
    set_title,
    thousands_formatter,
    get_journal_color,
    get_journal_name,
    journal_palette,
    JOURNAL_COLORS,
    FIG_SINGLE,
    FIG_WIDE,
    FIG_DASHBOARD,
    PALETTE,
)

apply_theme()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _papers_per_journal_year(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return conn.execute("""
        SELECT journal, year, COUNT(*) AS n_papers
        FROM papers
        GROUP BY journal, year
        ORDER BY journal, year
    """).fetchdf()


def _review_word_counts(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return conn.execute("""
        SELECT r.review_id, r.word_count, r.reviewer_type, p.journal
        FROM reviews r
        JOIN papers p ON r.paper_id = p.paper_id
        WHERE r.reviewer_type = 'RC' AND r.round = 1
    """).fetchdf()


def _reviews_per_paper(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return conn.execute("""
        SELECT paper_id, COUNT(*) AS n_reviews
        FROM reviews
        WHERE reviewer_type = 'RC' AND round = 1
        GROUP BY paper_id
    """).fetchdf()


def _temporal_coverage(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return conn.execute("""
        SELECT journal, year, COUNT(*) AS n_papers
        FROM papers
        GROUP BY journal, year
        ORDER BY year, journal
    """).fetchdf()


# ---------------------------------------------------------------------------
# 1. Papers per journal per year
# ---------------------------------------------------------------------------

def plot_collection_summary(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Grouped bar chart of papers per journal per year."""
    df = _papers_per_journal_year(conn)
    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    journals = sorted(df["journal"].unique())
    years = sorted(df["year"].unique())
    n_journals = len(journals)
    x = np.arange(len(years))
    width = 0.8 / max(n_journals, 1)

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    for i, j in enumerate(journals):
        subset = df[df["journal"] == j].set_index("year").reindex(years, fill_value=0)
        ax.bar(
            x + i * width - (n_journals - 1) * width / 2,
            subset["n_papers"],
            width,
            label=get_journal_name(j),
            color=get_journal_color(j),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(years)
    set_title(ax, "Papers Collected per Journal per Year")
    format_axis_labels(ax, xlabel="Year", ylabel="Number of papers")
    ax.legend(title="Journal")
    despine(ax)

    if save:
        plotly_fig = px.bar(
            df, x="year", y="n_papers", color="journal",
            barmode="group",
            color_discrete_map=JOURNAL_COLORS,
            labels={"n_papers": "Papers", "year": "Year", "journal": "Journal"},
            title="Papers Collected per Journal per Year",
        )
        save_figure(fig, "phase1_collection_summary", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 2. Review word-count distribution
# ---------------------------------------------------------------------------

def plot_review_length_distribution(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Histogram of review word counts, split by journal."""
    df = _review_word_counts(conn)
    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    journals = sorted(df["journal"].unique())
    colors = journal_palette(journals)

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    for j, c in zip(journals, colors):
        subset = df[df["journal"] == j]["word_count"]
        ax.hist(subset, bins=40, alpha=0.6, label=get_journal_name(j), color=c, edgecolor="white")

    set_title(ax, "Review Word-Count Distribution", "First-round RC reviews only")
    format_axis_labels(ax, xlabel="Word count", ylabel="Number of reviews")
    ax.legend(title="Journal")
    despine(ax)

    if save:
        plotly_fig = px.histogram(
            df, x="word_count", color="journal",
            barmode="overlay", opacity=0.6,
            color_discrete_map=JOURNAL_COLORS,
            labels={"word_count": "Word count", "journal": "Journal"},
            title="Review Word-Count Distribution",
        )
        save_figure(fig, "phase1_review_length_distribution", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 3. Reviews per paper
# ---------------------------------------------------------------------------

def plot_reviews_per_paper(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Distribution of number of RC reviews per paper."""
    df = _reviews_per_paper(conn)
    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_SINGLE)
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    counts = df["n_reviews"].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=PALETTE[0], edgecolor="white")
    set_title(ax, "Number of RC Reviews per Paper")
    format_axis_labels(ax, xlabel="Number of RC reviews", ylabel="Number of papers")
    ax.set_xticks(counts.index)
    despine(ax)

    if save:
        plotly_fig = px.bar(
            x=counts.index, y=counts.values,
            labels={"x": "Number of RC reviews", "y": "Number of papers"},
            title="Number of RC Reviews per Paper",
        )
        plotly_fig.update_traces(marker_color=PALETTE[0])
        save_figure(fig, "phase1_reviews_per_paper", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 4. Temporal coverage
# ---------------------------------------------------------------------------

def plot_temporal_coverage(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Timeline heatmap showing data coverage by journal and year."""
    df = _temporal_coverage(conn)
    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    pivot = df.pivot_table(index="journal", columns="year", values="n_papers", fill_value=0)
    pivot.index = [get_journal_name(j) for j in pivot.index]

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    sns.heatmap(
        pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
        cbar_kws={"label": "Papers"}, ax=ax,
    )
    set_title(ax, "Temporal Data Coverage", "Papers per journal per year")
    ax.set_ylabel("")
    ax.set_xlabel("Year")

    if save:
        plotly_fig = px.imshow(
            pivot, text_auto=True, color_continuous_scale="YlOrRd",
            labels=dict(x="Year", y="Journal", color="Papers"),
            title="Temporal Data Coverage",
        )
        save_figure(fig, "phase1_temporal_coverage", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 5. Combined dashboard
# ---------------------------------------------------------------------------

def plot_collection_dashboard(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """2x2 dashboard combining all Phase 1 plots."""
    apply_theme()

    fig = plt.figure(figsize=FIG_DASHBOARD)
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # Top-left: papers per journal per year
    ax1 = fig.add_subplot(gs[0, 0])
    df1 = _papers_per_journal_year(conn)
    if not df1.empty:
        journals = sorted(df1["journal"].unique())
        years = sorted(df1["year"].unique())
        x = np.arange(len(years))
        n_j = len(journals)
        w = 0.8 / max(n_j, 1)
        for i, j in enumerate(journals):
            sub = df1[df1["journal"] == j].set_index("year").reindex(years, fill_value=0)
            ax1.bar(x + i * w - (n_j - 1) * w / 2, sub["n_papers"], w,
                    label=get_journal_name(j), color=get_journal_color(j))
        ax1.set_xticks(x)
        ax1.set_xticklabels(years, fontsize=8)
        ax1.legend(fontsize=7, title_fontsize=8, title="Journal")
    set_title(ax1, "Papers per Journal per Year")
    format_axis_labels(ax1, ylabel="Papers")
    despine(ax1)

    # Top-right: review word-count histogram
    ax2 = fig.add_subplot(gs[0, 1])
    df2 = _review_word_counts(conn)
    if not df2.empty:
        for j in sorted(df2["journal"].unique()):
            sub = df2[df2["journal"] == j]["word_count"]
            ax2.hist(sub, bins=30, alpha=0.6, label=get_journal_name(j),
                     color=get_journal_color(j), edgecolor="white")
        ax2.legend(fontsize=7, title_fontsize=8, title="Journal")
    set_title(ax2, "Review Word-Count Distribution")
    format_axis_labels(ax2, xlabel="Words", ylabel="Reviews")
    despine(ax2)

    # Bottom-left: reviews per paper
    ax3 = fig.add_subplot(gs[1, 0])
    df3 = _reviews_per_paper(conn)
    if not df3.empty:
        counts = df3["n_reviews"].value_counts().sort_index()
        ax3.bar(counts.index, counts.values, color=PALETTE[0], edgecolor="white")
        ax3.set_xticks(counts.index)
    set_title(ax3, "RC Reviews per Paper")
    format_axis_labels(ax3, xlabel="Reviews", ylabel="Papers")
    despine(ax3)

    # Bottom-right: temporal heatmap
    ax4 = fig.add_subplot(gs[1, 1])
    df4 = _temporal_coverage(conn)
    if not df4.empty:
        pivot = df4.pivot_table(index="journal", columns="year", values="n_papers", fill_value=0)
        pivot.index = [get_journal_name(j) for j in pivot.index]
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
                    cbar_kws={"label": "Papers"}, ax=ax4)
        ax4.set_ylabel("")
    set_title(ax4, "Temporal Coverage")

    fig.suptitle("Phase 1: Data Collection Summary", fontsize=16, fontweight="bold", y=1.01)

    if save:
        save_figure(fig, "phase1_dashboard")

    return fig
