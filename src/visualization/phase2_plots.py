"""
Phase 2 -- Axis Derivation Visualizations.

Visualizes the clustering of extracted epistemic dimensions into axes:
UMAP/t-SNE scatter, cluster sizes, similarity heatmaps, word clouds,
and silhouette analysis.
"""
from __future__ import annotations

from typing import Optional

import duckdb
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score

from src.visualization.style import (
    apply_theme,
    despine,
    format_axis_labels,
    save_figure,
    set_title,
    PALETTE,
    FIG_SINGLE,
    FIG_WIDE,
    FIG_SQUARE,
    FIG_TALL,
)

apply_theme()


# ---------------------------------------------------------------------------
# Internal data loaders
# ---------------------------------------------------------------------------

def _load_dimension_embeddings(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load dimension extractions.  Expects an 'embedding' FLOAT[] column
    if embeddings have been stored; otherwise falls back to TF-IDF on labels."""
    cols = [c[0] for c in conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name='dimension_extractions'"
    ).fetchall()]

    df = conn.execute("SELECT * FROM dimension_extractions").fetchdf()
    if df.empty:
        return df

    if "embedding" in cols:
        emb = np.stack(df["embedding"].values)
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=200, stop_words="english")
        text = (df["label"].fillna("") + " " + df["description"].fillna("")).str.strip()
        emb = vec.fit_transform(text).toarray()

    df["_emb"] = list(emb)
    return df


def _load_axes(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return conn.execute("SELECT * FROM axes ORDER BY axis_id").fetchdf()


# ---------------------------------------------------------------------------
# 1. Dimension clusters (UMAP / t-SNE)
# ---------------------------------------------------------------------------

def plot_dimension_clusters(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
    method: str = "tsne",
) -> plt.Figure:
    """Scatter of all extracted dimensions reduced to 2-D, coloured by cluster.

    Parameters
    ----------
    method : ``"tsne"`` or ``"umap"``
    """
    df = _load_dimension_embeddings(conn)
    if df.empty or "_emb" not in df.columns:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, "No dimension data", transform=ax.transAxes, ha="center")
        return fig

    emb = np.stack(df["_emb"].values)

    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        except ImportError:
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(emb) - 1))
    else:
        perp = min(30, max(5, len(emb) // 4))
        reducer = TSNE(n_components=2, random_state=42, perplexity=perp)

    coords = reducer.fit_transform(emb)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    # Cluster labels -- use category column if present, else "unknown"
    cluster_col = "category" if "category" in df.columns else None
    if cluster_col is None:
        df["_cluster"] = "all"
        cluster_col = "_cluster"

    clusters = sorted(df[cluster_col].dropna().unique())
    n_clusters = len(clusters)
    cmap = sns.color_palette(PALETTE * ((n_clusters // len(PALETTE)) + 1), n_colors=n_clusters)

    fig, ax = plt.subplots(figsize=FIG_SQUARE)
    for i, cl in enumerate(clusters):
        mask = df[cluster_col] == cl
        ax.scatter(df.loc[mask, "x"], df.loc[mask, "y"],
                   s=20, alpha=0.7, color=cmap[i], label=str(cl))

    set_title(ax, f"Dimension Clusters ({method.upper()})")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    if n_clusters <= 15:
        ax.legend(fontsize=7, markerscale=1.5, title="Cluster", ncol=2)
    despine(ax)

    if save:
        plotly_fig = px.scatter(
            df, x="x", y="y", color=cluster_col,
            hover_data=["label"],
            title=f"Dimension Clusters ({method.upper()})",
            labels={"x": "Component 1", "y": "Component 2"},
        )
        save_figure(fig, "phase2_dimension_clusters", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 2. Cluster sizes
# ---------------------------------------------------------------------------

def plot_cluster_sizes(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Bar chart of number of dimensions per cluster / axis."""
    df = conn.execute("""
        SELECT category AS cluster, COUNT(*) AS n_dims
        FROM dimension_extractions
        GROUP BY category
        ORDER BY n_dims DESC
    """).fetchdf()

    if df.empty:
        fig, ax = plt.subplots(figsize=FIG_WIDE)
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    fig, ax = plt.subplots(figsize=FIG_WIDE)
    colors = sns.color_palette(PALETTE * 3, n_colors=len(df))
    bars = ax.barh(df["cluster"].astype(str), df["n_dims"], color=colors, edgecolor="white")
    set_title(ax, "Number of Dimensions per Cluster")
    format_axis_labels(ax, xlabel="Dimensions", ylabel="Cluster")
    ax.invert_yaxis()
    despine(ax)

    if save:
        plotly_fig = px.bar(
            df, y="cluster", x="n_dims", orientation="h",
            title="Number of Dimensions per Cluster",
            labels={"n_dims": "Dimensions", "cluster": "Cluster"},
        )
        save_figure(fig, "phase2_cluster_sizes", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 3. Axis similarity heatmap
# ---------------------------------------------------------------------------

def plot_axis_similarity_heatmap(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Heatmap of cosine similarity between axis centroids.

    If axis embeddings are not available, falls back to score-based
    correlation (average score vector per axis across reviews).
    """
    axes_df = _load_axes(conn)
    if axes_df.empty:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, "No axes defined", transform=ax.transAxes, ha="center")
        return fig

    scores_df = conn.execute("""
        SELECT axis_id, review_id, score FROM review_axis_scores
    """).fetchdf()

    if scores_df.empty:
        fig, ax = plt.subplots(figsize=FIG_SQUARE)
        ax.text(0.5, 0.5, "No scores yet", transform=ax.transAxes, ha="center")
        return fig

    pivot = scores_df.pivot_table(index="review_id", columns="axis_id", values="score", fill_value=0)
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(pivot.T)
    axis_ids = pivot.columns.tolist()

    # Try to map axis_id to name
    name_map = dict(zip(axes_df["axis_id"], axes_df["name"])) if "name" in axes_df.columns else {}
    labels = [name_map.get(a, a) for a in axis_ids]

    fig, ax = plt.subplots(figsize=FIG_SQUARE)
    sns.heatmap(
        sim, xticklabels=labels, yticklabels=labels,
        cmap="RdYlBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f",
        linewidths=0.5, ax=ax, cbar_kws={"label": "Cosine similarity"},
    )
    set_title(ax, "Axis Centroid Similarity")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    if save:
        plotly_fig = px.imshow(
            sim, x=labels, y=labels, color_continuous_scale="RdYlBu_r",
            zmin=-1, zmax=1, text_auto=".2f",
            title="Axis Centroid Similarity",
        )
        save_figure(fig, "phase2_axis_similarity_heatmap", plotly_fig=plotly_fig)

    return fig


# ---------------------------------------------------------------------------
# 4. Word clouds per cluster
# ---------------------------------------------------------------------------

def plot_dimension_wordclouds(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
    max_clusters: int = 12,
) -> plt.Figure:
    """Generate a word cloud for each cluster/axis from dimension labels."""
    try:
        from wordcloud import WordCloud
    except ImportError:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "wordcloud package not installed", transform=ax.transAxes, ha="center")
        return fig

    df = conn.execute("""
        SELECT category AS cluster, label, description
        FROM dimension_extractions
        WHERE category IS NOT NULL
    """).fetchdf()

    if df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    clusters = sorted(df["cluster"].dropna().unique())[:max_clusters]
    n = len(clusters)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for idx, cl in enumerate(clusters):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        text = " ".join(
            (df[df["cluster"] == cl]["label"].fillna("") + " " +
             df[df["cluster"] == cl]["description"].fillna("")).tolist()
        )
        wc = WordCloud(
            width=400, height=280, background_color="white",
            colormap="viridis", max_words=60,
        ).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(str(cl), fontsize=10, fontweight="bold")
        ax.axis("off")

    # Turn off unused axes
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].axis("off")

    fig.suptitle("Dimension Word Clouds by Cluster", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save:
        save_figure(fig, "phase2_dimension_wordclouds", html=False)

    return fig


# ---------------------------------------------------------------------------
# 5. Silhouette plot
# ---------------------------------------------------------------------------

def plot_cluster_silhouette(
    conn: duckdb.DuckDBPyConnection,
    save: bool = False,
) -> plt.Figure:
    """Silhouette plot for the chosen clustering of dimensions."""
    df = _load_dimension_embeddings(conn)
    if df.empty or "_emb" not in df.columns:
        fig, ax = plt.subplots(figsize=FIG_SINGLE)
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    cluster_col = "category" if "category" in df.columns else None
    if cluster_col is None or df[cluster_col].nunique() < 2:
        fig, ax = plt.subplots(figsize=FIG_SINGLE)
        ax.text(0.5, 0.5, "Need >= 2 clusters", transform=ax.transAxes, ha="center")
        return fig

    emb = np.stack(df["_emb"].values)

    # Encode cluster labels as integers
    cluster_labels_raw = df[cluster_col].fillna("unknown")
    unique_labels = sorted(cluster_labels_raw.unique())
    label_to_int = {l: i for i, l in enumerate(unique_labels)}
    cluster_int = cluster_labels_raw.map(label_to_int).values

    avg_score = silhouette_score(emb, cluster_int)
    sample_scores = silhouette_samples(emb, cluster_int)

    n_clusters = len(unique_labels)
    cmap = sns.color_palette(PALETTE * 3, n_colors=n_clusters)

    fig, ax = plt.subplots(figsize=FIG_TALL)
    y_lower = 10
    for i, label in enumerate(unique_labels):
        cluster_scores = np.sort(sample_scores[cluster_int == label_to_int[label]])
        size = len(cluster_scores)
        y_upper = y_lower + size
        ax.fill_betweenx(
            np.arange(y_lower, y_upper), 0, cluster_scores,
            facecolor=cmap[i], edgecolor=cmap[i], alpha=0.7,
        )
        ax.text(-0.05, y_lower + 0.5 * size, str(label), fontsize=8, va="center")
        y_lower = y_upper + 10

    ax.axvline(x=avg_score, color="red", linestyle="--", label=f"Mean = {avg_score:.3f}")
    set_title(ax, "Silhouette Plot for Dimension Clustering")
    format_axis_labels(ax, xlabel="Silhouette coefficient", ylabel="Cluster")
    ax.set_yticks([])
    ax.legend(loc="lower right")
    despine(ax)

    if save:
        save_figure(fig, "phase2_cluster_silhouette", html=False)

    return fig
