"""
Phase 5 – LLM vs Human Comparison Visualizations.

The key figures for the paper / Jaques Lab pitch:
  - Coverage gap per axis (main result)
  - Diversity comparison
  - Embedding cluster tightness
  - Axis emphasis % change (Abdulhai Fig 11 style)
  - JSD comparison
  - Summary dashboard
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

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
    despine, PALETTE, HUMAN_COLOR, LLM_COLOR, HIGHLIGHT_COLOR,
    FIG_WIDE, FIG_SQUARE, FIG_TALL, FIG_DASHBOARD, mpl_to_plotly,
)

apply_theme()


# ── Coverage gap (the main figure) ───────────────────────────────────────

def plot_coverage_gap(
    coverage_gap_df: pd.DataFrame,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Grouped bar chart: human vs LLM mean coverage per axis.
    coverage_gap_df: columns [axis_id, mean_human, mean_llm, gap]
    """
    fig, ax = plt.subplots(figsize=FIG_WIDE)

    if coverage_gap_df.empty:
        ax.text(0.5, 0.5, "No comparison data yet — run Phase 5 first",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    df = coverage_gap_df.sort_values("gap", ascending=False)
    x = np.arange(len(df))
    w = 0.35

    bars_h = ax.bar(x - w / 2, df["mean_human"], w, color=HUMAN_COLOR,
                    alpha=0.85, label="Human", edgecolor="white")
    bars_l = ax.bar(x + w / 2, df["mean_llm"], w, color=LLM_COLOR,
                    alpha=0.85, label="LLM (baseline)", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(df["axis_id"], rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0, 3.2)
    ax.set_ylabel("Mean Ensemble Coverage (0–3)")
    set_title(ax, "Human vs LLM Coverage per Epistemic Axis",
              subtitle="Sorted by coverage gap (human − LLM)")
    ax.legend()
    despine(ax)
    fig.tight_layout()

    if save:
        df_melt = df.melt(id_vars="axis_id", value_vars=["mean_human", "mean_llm"],
                          var_name="Source", value_name="Coverage")
        df_melt["Source"] = df_melt["Source"].map(
            {"mean_human": "Human", "mean_llm": "LLM"})
        pf = px.bar(df_melt, x="axis_id", y="Coverage", color="Source",
                    barmode="group",
                    color_discrete_map={"Human": HUMAN_COLOR, "LLM": LLM_COLOR},
                    title="Human vs LLM Coverage per Epistemic Axis")
        save_figure(fig, "p5_coverage_gap", output_dir, plotly_fig=pf)
    return fig


# ── Diversity comparison violin ────────────────────────────────────────────

def plot_diversity_comparison(
    human_diversity: pd.Series,
    llm_diversity: pd.Series,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Side-by-side violin/box plots of diversity scores.
    """
    fig, ax = plt.subplots(figsize=FIG_SQUARE)

    data = []
    for val in human_diversity:
        data.append({"Source": "Human", "Diversity": val})
    for val in llm_diversity:
        data.append({"Source": "LLM", "Diversity": val})
    df_plot = pd.DataFrame(data)

    if df_plot.empty:
        ax.text(0.5, 0.5, "No diversity data",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    palette = {"Human": HUMAN_COLOR, "LLM": LLM_COLOR}
    sns.violinplot(data=df_plot, x="Source", y="Diversity",
                   palette=palette, inner="box", density_norm="width", ax=ax)
    sns.stripplot(data=df_plot, x="Source", y="Diversity",
                  palette=palette, size=3, alpha=0.3, jitter=True, ax=ax)

    # Annotate means
    for src, color in palette.items():
        mean = df_plot[df_plot["Source"] == src]["Diversity"].mean()
        ax.axhline(mean, linestyle="--", color=color, linewidth=1.2, alpha=0.7)
        ax.text(0.98, mean, f"μ={mean:.3f}", color=color,
                transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=9)

    ax.set_ylabel("Ensemble Diversity (cosine dist.)")
    set_title(ax, "Human vs LLM Reviewer Diversity",
              subtitle="Higher = more diverse reviewer ensemble")
    despine(ax)
    fig.tight_layout()

    if save:
        pf = px.violin(df_plot, x="Source", y="Diversity", color="Source",
                       box=True, points="all",
                       color_discrete_map={"Human": HUMAN_COLOR, "LLM": LLM_COLOR},
                       title="Human vs LLM Reviewer Diversity")
        save_figure(fig, "p5_diversity_comparison", output_dir, plotly_fig=pf)
    return fig


# ── Embedding cluster tightness ────────────────────────────────────────────

def plot_embedding_clusters(
    human_coords: np.ndarray,
    llm_coords: np.ndarray,
    *,
    method: str = "PCA",
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Scatter showing human reviews (spread) vs LLM reviews (clustered).
    """
    fig, ax = plt.subplots(figsize=FIG_SQUARE)

    has_human = len(human_coords) > 0
    has_llm = len(llm_coords) > 0

    if not has_human and not has_llm:
        ax.text(0.5, 0.5, "No embedding data",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    if has_human:
        ax.scatter(human_coords[:, 0], human_coords[:, 1],
                   c=HUMAN_COLOR, alpha=0.5, s=25, label=f"Human (n={len(human_coords)})")
        # Convex hull outline
        from scipy.spatial import ConvexHull
        try:
            hull = ConvexHull(human_coords)
            for simplex in hull.simplices:
                ax.plot(human_coords[simplex, 0], human_coords[simplex, 1],
                        color=HUMAN_COLOR, alpha=0.3, linewidth=0.8)
        except Exception:
            pass

    if has_llm:
        ax.scatter(llm_coords[:, 0], llm_coords[:, 1],
                   c=LLM_COLOR, alpha=0.6, s=30, marker="D",
                   label=f"LLM (n={len(llm_coords)})")

    ax.set_xlabel(f"{method} Component 1")
    ax.set_ylabel(f"{method} Component 2")
    set_title(ax, f"Review Embedding Space ({method})",
              subtitle="Human reviews spread; LLM reviews cluster tightly")
    ax.legend()
    despine(ax)
    fig.tight_layout()

    if save:
        dfs = []
        if has_human:
            dfs.append(pd.DataFrame({
                "x": human_coords[:, 0], "y": human_coords[:, 1],
                "Source": "Human"
            }))
        if has_llm:
            dfs.append(pd.DataFrame({
                "x": llm_coords[:, 0], "y": llm_coords[:, 1],
                "Source": "LLM"
            }))
        if dfs:
            df_plot = pd.concat(dfs)
            pf = px.scatter(df_plot, x="x", y="y", color="Source",
                            color_discrete_map={"Human": HUMAN_COLOR, "LLM": LLM_COLOR},
                            title=f"Review Embedding Space ({method})")
            save_figure(fig, "p5_embedding_clusters", output_dir, plotly_fig=pf)
    return fig


# ── Axis emphasis change (Abdulhai Fig 11 style) ──────────────────────────

def plot_axis_emphasis_change(
    coverage_gap_df: pd.DataFrame,
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Horizontal bar chart: % change in axis coverage (LLM vs Human).
    Positive = LLM overweights, negative = underweights.
    Styled after Abdulhai et al. Fig 11.
    """
    fig, ax = plt.subplots(figsize=FIG_TALL)

    if coverage_gap_df.empty:
        ax.text(0.5, 0.5, "No comparison data",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    df = coverage_gap_df.copy()
    # % change relative to human baseline
    df["pct_change"] = (df["mean_llm"] - df["mean_human"]) / (df["mean_human"] + 1e-9) * 100
    df = df.sort_values("pct_change")

    colors = [LLM_COLOR if v > 0 else HUMAN_COLOR for v in df["pct_change"]]

    ax.barh(df["axis_id"], df["pct_change"], color=colors,
            alpha=0.85, edgecolor="white", height=0.6)
    ax.axvline(0, color="#333333", linewidth=1.5)

    # Annotate with values
    for i, (_, row) in enumerate(df.iterrows()):
        x_pos = row["pct_change"] + (2 if row["pct_change"] >= 0 else -2)
        ha = "left" if row["pct_change"] >= 0 else "right"
        ax.text(x_pos, i, f"{row['pct_change']:+.0f}%", va="center",
                ha=ha, fontsize=8.5)

    ax.set_xlabel("% Change in Coverage (LLM vs Human Baseline)")
    set_title(ax, "Axis Emphasis Shift: LLM vs Human",
              subtitle="Orange = LLM overweights | Blue = LLM underweights")
    despine(ax)
    fig.tight_layout()

    if save:
        pf = px.bar(df, x="pct_change", y="axis_id", orientation="h",
                    color="pct_change",
                    color_continuous_scale=["#0072B2", "#FFFFFF", "#D55E00"],
                    color_continuous_midpoint=0,
                    title="Axis Emphasis Shift: LLM vs Human (%)")
        save_figure(fig, "p5_axis_emphasis_change", output_dir, plotly_fig=pf)
    return fig


# ── JSD comparison ─────────────────────────────────────────────────────────

def plot_jsd_comparison(
    human_jsds: Dict[str, float],
    llm_jsds: Dict[str, float],
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    Box plots of JSD values: within-human pairs vs within-LLM pairs.
    """
    fig, ax = plt.subplots(figsize=FIG_SQUARE)

    data = (
        [{"Source": "Human pairs", "JSD": v} for v in human_jsds.values()] +
        [{"Source": "LLM pairs", "JSD": v} for v in llm_jsds.values()]
    )
    df = pd.DataFrame(data)

    if df.empty:
        ax.text(0.5, 0.5, "No JSD data",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        return fig

    palette = {"Human pairs": HUMAN_COLOR, "LLM pairs": LLM_COLOR}
    sns.boxplot(data=df, x="Source", y="JSD", palette=palette, width=0.5, ax=ax)
    sns.stripplot(data=df, x="Source", y="JSD", palette=palette,
                  size=4, alpha=0.4, jitter=True, ax=ax)
    ax.set_ylabel("Jensen-Shannon Divergence (unigrams)")
    set_title(ax, "Lexical Diversity: Human vs LLM Review Pairs",
              subtitle="Higher JSD = more diverse vocabulary between reviewers")
    despine(ax)
    fig.tight_layout()

    if save:
        pf = px.box(df, x="Source", y="JSD", color="Source",
                    color_discrete_map=palette,
                    points="all",
                    title="Lexical Diversity (JSD): Human vs LLM")
        save_figure(fig, "p5_jsd_comparison", output_dir, plotly_fig=pf)
    return fig


# ── Summary dashboard (the pitch figure) ─────────────────────────────────

def plot_summary_dashboard(
    coverage_gap_df: pd.DataFrame,
    human_diversity: pd.Series,
    llm_diversity: pd.Series,
    key_sentence: str = "",
    *,
    save: bool = False,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """
    3-panel dashboard: coverage gap + diversity comparison + emphasis change.
    """
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.4, hspace=0.5)

    # Panel A: Coverage gap
    ax_a = fig.add_subplot(gs[:, 0])
    if not coverage_gap_df.empty:
        df = coverage_gap_df.sort_values("gap", ascending=False)
        x = np.arange(len(df))
        w = 0.35
        ax_a.bar(x - w / 2, df["mean_human"], w, color=HUMAN_COLOR, alpha=0.85,
                 label="Human", edgecolor="white")
        ax_a.bar(x + w / 2, df["mean_llm"], w, color=LLM_COLOR, alpha=0.85,
                 label="LLM", edgecolor="white")
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(df["axis_id"], rotation=45, ha="right", fontsize=8)
        ax_a.set_ylim(0, 3.2)
        ax_a.set_ylabel("Mean Coverage (0–3)")
        ax_a.set_title("A. Coverage per Axis", fontweight="bold")
        ax_a.legend(fontsize=8)
        despine(ax_a)

    # Panel B: Diversity comparison
    ax_b = fig.add_subplot(gs[0, 1:])
    data_b = []
    for v in human_diversity:
        data_b.append({"Source": "Human", "Diversity": v})
    for v in llm_diversity:
        data_b.append({"Source": "LLM", "Diversity": v})
    df_b = pd.DataFrame(data_b)
    if not df_b.empty:
        sns.violinplot(data=df_b, x="Source", y="Diversity",
                       palette={"Human": HUMAN_COLOR, "LLM": LLM_COLOR},
                       inner="box", density_norm="width", ax=ax_b)
        ax_b.set_ylabel("Diversity (cosine dist.)")
        ax_b.set_title("B. Ensemble Diversity", fontweight="bold")
        despine(ax_b)

    # Panel C: Emphasis change
    ax_c = fig.add_subplot(gs[1, 1:])
    if not coverage_gap_df.empty:
        df_c = coverage_gap_df.copy()
        df_c["pct_change"] = (df_c["mean_llm"] - df_c["mean_human"]) / (df_c["mean_human"] + 1e-9) * 100
        df_c = df_c.sort_values("pct_change")
        colors = [LLM_COLOR if v > 0 else HUMAN_COLOR for v in df_c["pct_change"]]
        ax_c.barh(df_c["axis_id"], df_c["pct_change"], color=colors,
                  alpha=0.85, edgecolor="white")
        ax_c.axvline(0, color="#333333", linewidth=1.5)
        ax_c.set_xlabel("% Change (LLM vs Human)")
        ax_c.set_title("C. Emphasis Shift", fontweight="bold")
        despine(ax_c)

    # Key sentence
    if key_sentence:
        fig.text(0.5, 0.01, key_sentence, ha="center", va="bottom",
                 fontsize=11, style="italic", color="#333333",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                           edgecolor="#CCCCCC"))

    fig.suptitle("Epistemic Diversity: Human vs LLM Reviewer Ensembles",
                 fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()

    if save:
        save_figure(fig, "p5_summary_dashboard", output_dir)
    return fig


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.database import get_connection, init_db
    from src.phase5_llm.compare import compute_ensemble_metrics, compute_coverage_gap, _load_axis_ids

    conn = get_connection()
    init_db(conn)
    print("Generating Phase 5 visualizations...")

    axis_ids = _load_axis_ids(conn)
    human_df = compute_ensemble_metrics(conn, "human", axis_ids)
    llm_df = compute_ensemble_metrics(conn, "llm", axis_ids)

    if not human_df.empty and not llm_df.empty:
        gap_df = compute_coverage_gap(human_df, llm_df, axis_ids)
        cov_cols = [f"cov_{a}" for a in axis_ids]
        summary_df = pd.DataFrame([{
            "axis_id": a,
            "mean_human": human_df[[f"cov_{a}"]].mean().values[0] if f"cov_{a}" in human_df else 0,
            "mean_llm": llm_df[[f"cov_{a}"]].mean().values[0] if f"cov_{a}" in llm_df else 0,
            "gap": gap_df[f"gap_{a}"].mean() if not gap_df.empty and f"gap_{a}" in gap_df else 0,
        } for a in axis_ids])
        plot_coverage_gap(summary_df, save=True)
        plot_axis_emphasis_change(summary_df, save=True)
        plot_summary_dashboard(summary_df, human_df["diversity"], llm_df["diversity"], save=True)
    else:
        print("No comparison data yet. Run Phase 1-5 pipeline first.")

    print("Done.")
    conn.close()
