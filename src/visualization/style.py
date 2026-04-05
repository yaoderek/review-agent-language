"""
Shared styling utilities for the Geoscience Review Diversity visualization suite.

Provides a colorblind-friendly palette (IBM Design Library / Wong 2011),
consistent figure sizes, axis formatting helpers, and a dual-export
function (PNG for reports, interactive HTML via Plotly).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import plotly.graph_objects as go
import plotly.io as pio

import config

# ---------------------------------------------------------------------------
# Colour palette  (colorblind-friendly, Wong 2011 + IBM extensions)
# ---------------------------------------------------------------------------
PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#56B4E9",  # light blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#000000",  # black
]

PALETTE_LIGHT = [
    "#9DC3E6",  # light blue
    "#F4D18C",  # light orange
    "#7FD1B9",  # light green
    "#E6B8D4",  # light pink
    "#B3DAF1",  # lighter blue
    "#F0A97E",  # light vermillion
    "#F7F0A0",  # light yellow
    "#999999",  # grey
]

HUMAN_COLOR = "#0072B2"
LLM_COLOR = "#D55E00"
HIGHLIGHT_COLOR = "#E69F00"

# Journal colour mapping (deterministic)
JOURNAL_COLORS = {
    "se":  "#0072B2",
    "tc":  "#E69F00",
    "gmd": "#009E73",
    "os":  "#CC79A7",
    "acp": "#56B4E9",
}

JOURNAL_NAMES = {k: v["name"] for k, v in config.JOURNALS.items()}

# ---------------------------------------------------------------------------
# Figure sizes (width, height) in inches
# ---------------------------------------------------------------------------
FIG_SINGLE = (8, 5)
FIG_WIDE = (12, 5)
FIG_TALL = (8, 10)
FIG_SQUARE = (7, 7)
FIG_DASHBOARD = (14, 10)

# ---------------------------------------------------------------------------
# Seaborn / matplotlib theme setup
# ---------------------------------------------------------------------------

def apply_theme() -> None:
    """Apply the project's consistent matplotlib/seaborn theme."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.family": "sans-serif",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })


def set_title(ax: mpl.axes.Axes, title: str, subtitle: str = "") -> None:
    """Set a styled title (bold) with an optional subtitle."""
    ax.set_title(title, fontweight="bold", pad=12)
    if subtitle:
        ax.text(
            0.5, 1.02, subtitle,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=10, color="#555555",
        )


def format_axis_labels(ax: mpl.axes.Axes, xlabel: str = "", ylabel: str = "") -> None:
    """Apply consistent axis label formatting."""
    if xlabel:
        ax.set_xlabel(xlabel, fontweight="medium")
    if ylabel:
        ax.set_ylabel(ylabel, fontweight="medium")


def thousands_formatter(ax: mpl.axes.Axes, axis: str = "y") -> None:
    """Add comma separators for thousands on the specified axis."""
    fmt = ticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)


def despine(ax: mpl.axes.Axes) -> None:
    """Remove top and right spines."""
    sns.despine(ax=ax)


# ---------------------------------------------------------------------------
# Plotly theme
# ---------------------------------------------------------------------------

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Arial, sans-serif", size=13),
        title_font=dict(size=16, family="Arial, sans-serif"),
        colorway=PALETTE,
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#EEEEEE"),
        yaxis=dict(showgrid=True, gridcolor="#EEEEEE"),
        margin=dict(l=60, r=30, t=60, b=50),
    )
)

pio.templates["review_diversity"] = PLOTLY_TEMPLATE
pio.templates.default = "review_diversity"


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def default_figures_dir() -> Path:
    """Return the default figures output directory, creating it if needed."""
    d = config.FIGURES_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_figure(
    fig,
    filename: str,
    output_dir: Optional[Path] = None,
    png: bool = True,
    html: bool = True,
    plotly_fig: Optional[go.Figure] = None,
) -> dict[str, Path]:
    """
    Save a matplotlib figure as PNG and optionally an interactive Plotly
    figure as HTML.

    Parameters
    ----------
    fig : matplotlib Figure
        The matplotlib figure to save as PNG.
    filename : str
        Base filename without extension (e.g. ``"collection_summary"``).
    output_dir : Path, optional
        Directory to write into.  Defaults to ``config.FIGURES_DIR``.
    png : bool
        Whether to save the PNG.
    html : bool
        Whether to save the HTML.  Requires *plotly_fig*.
    plotly_fig : plotly.graph_objects.Figure, optional
        If provided, saved as an interactive HTML file.

    Returns
    -------
    dict with keys ``"png"`` and/or ``"html"`` mapping to saved Paths.
    """
    out = output_dir or default_figures_dir()
    out.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    if png:
        png_path = out / f"{filename}.png"
        fig.savefig(png_path, bbox_inches="tight")
        saved["png"] = png_path

    if html and plotly_fig is not None:
        html_path = out / f"{filename}.html"
        plotly_fig.write_html(str(html_path), include_plotlyjs="cdn")
        saved["html"] = html_path

    return saved


def mpl_to_plotly(fig) -> go.Figure:
    """Best-effort conversion of a matplotlib figure to a Plotly figure.

    Falls back to an empty Plotly figure if conversion fails (some complex
    matplotlib charts do not convert cleanly).
    """
    try:
        import plotly.tools as tls
        plotly_fig = tls.mpl_to_plotly(fig)
        plotly_fig.update_layout(template="review_diversity")
        return plotly_fig
    except Exception:
        return go.Figure()


def get_journal_color(journal_code: str) -> str:
    """Return the palette colour for a journal, falling back to black."""
    return JOURNAL_COLORS.get(journal_code, "#000000")


def get_journal_name(journal_code: str) -> str:
    """Return the human-readable journal name."""
    return JOURNAL_NAMES.get(journal_code, journal_code.upper())


def journal_palette(journals: Sequence[str]) -> list[str]:
    """Return an ordered list of colours matching the given journal codes."""
    return [get_journal_color(j) for j in journals]
