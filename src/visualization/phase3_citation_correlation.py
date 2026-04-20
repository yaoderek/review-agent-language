"""
Correlate per-paper epistemic scores (Phase 3) with citation counts (OpenAlex).
Generates: annotated heatmap, scatter plot, per-axis correlation bars.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from pathlib import Path
from scipy import stats
import duckdb

BASE = Path(__file__).resolve().parents[2]
OUT  = BASE / "data/outputs/figures"
OUT.mkdir(parents=True, exist_ok=True)
DB   = BASE / "data/processed/reviews.duckdb"
EXCLUDE = {"Virtual Geoscience Education Critiques"}

# ── Load data ─────────────────────────────────────────────────────────────
conn = duckdb.connect(str(DB), read_only=True)

scores = conn.execute("""
    SELECT rv.paper_id, a.name as axis, AVG(r.score) as mean_score
    FROM review_axis_scores r
    JOIN reviews rv ON r.review_id = rv.review_id
    JOIN axes a ON r.axis_id = a.axis_id
    WHERE a.name NOT IN ('Virtual Geoscience Education Critiques')
    GROUP BY rv.paper_id, a.name
""").df()

papers = conn.execute("SELECT paper_id FROM papers").df()
conn.close()

with open("/tmp/citations.json") as f:
    cite_data = json.load(f)

# Build pivot: papers × axes
pivot = scores.pivot(index="paper_id", columns="axis", values="mean_score")
pivot["mean_score_all"] = pivot.mean(axis=1)
pivot["max_score"]      = pivot.drop(columns="mean_score_all").max(axis=1)
pivot["breadth"]        = (pivot.drop(columns=["mean_score_all","max_score"]) >= 1).sum(axis=1)

# Attach citations
pivot["citations"]  = pivot.index.map(lambda p: cite_data.get(p, {}).get("citations"))
pivot["year"]       = pivot.index.map(lambda p: cite_data.get(p, {}).get("year"))
pivot["log_cite1"]  = np.log1p(pivot["citations"].fillna(0))

df = pivot.dropna(subset=["citations"]).copy()
print(f"Papers with citation data: {len(df)} / {len(pivot)}")

# ── Figure 1: annotated heatmap sorted by citation count ──────────────────
axis_cols = [c for c in pivot.columns
             if c not in ("mean_score_all","max_score","breadth","citations","year","log_cite1")]

df_sorted = df.sort_values("citations", ascending=False)
heat_data = df_sorted[axis_cols].values

fig = plt.figure(figsize=(17, max(10, len(df_sorted)*0.11)))
gs = gridspec.GridSpec(1, 3, width_ratios=[12, 0.5, 1.5], wspace=0.04)
ax_heat = fig.add_subplot(gs[0])
ax_cb   = fig.add_subplot(gs[1])
ax_cite = fig.add_subplot(gs[2])
fig.suptitle("Epistemic Score Heatmap — sorted by citation count\n(mean RC1+RC2 per axis)",
             fontsize=13, fontweight="bold", y=1.005)

im = ax_heat.imshow(heat_data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=3, interpolation="nearest")
short_axes = [c[:28]+"…" if len(c)>28 else c for c in axis_cols]
ax_heat.set_xticks(range(len(axis_cols)))
ax_heat.set_xticklabels(short_axes, rotation=38, ha="right", fontsize=7.5)
ax_heat.set_yticks(range(len(df_sorted)))
ax_heat.set_yticklabels(df_sorted.index.tolist(), fontsize=5)
ax_heat.set_xlabel("Epistemic Axis", fontsize=10)
ax_heat.set_ylabel("Paper  (top = most cited)", fontsize=10)
plt.colorbar(im, cax=ax_cb, label="Mean Score (0–3)")

# Citation bar chart on the right
cites_sorted = df_sorted["citations"].values
max_c = max(cites_sorted) if max(cites_sorted) > 0 else 1
colors = plt.cm.Blues(0.3 + 0.7 * cites_sorted / max_c)
ax_cite.barh(range(len(df_sorted)), cites_sorted, color=colors, height=0.85)
ax_cite.set_yticks([])
ax_cite.set_xlabel("Citations", fontsize=9)
ax_cite.set_title("Citations", fontsize=9)
ax_cite.invert_yaxis()
ax_cite.spines[["top","right","left"]].set_visible(False)
# Annotate a few
for i, (idx, row) in enumerate(df_sorted.iterrows()):
    if row["citations"] >= 20:
        ax_cite.text(row["citations"]+0.5, i, f"{int(row['citations'])}", va="center", fontsize=5)

plt.tight_layout()
p1 = OUT / "phase3_heatmap_citation_sorted.png"
fig.savefig(p1, dpi=140, bbox_inches="tight")
plt.close()
print(f"Saved: {p1}")

# ── Figure 2: scatter — mean score vs citations + per-metric breakdown ────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Epistemic Coverage vs Citation Impact\n(Pearson r shown per panel)",
             fontsize=13, fontweight="bold")

metrics = [
    ("mean_score_all", "Mean score across all axes",   "#0072B2"),
    ("breadth",        "Breadth (axes scoring ≥ 1)",   "#D55E00"),
    ("max_score",      "Max score (best single axis)",  "#009E73"),
]

for ax, (col, label, color) in zip(axes[0], metrics):
    x = df[col].values
    y = df["citations"].values
    r, p = stats.pearsonr(x, y)
    r_log, p_log = stats.pearsonr(x, df["log_cite1"].values)

    ax.scatter(x, y, alpha=0.65, c=color, s=40, edgecolors="white", linewidths=0.4)
    # regression line
    m, b = np.polyfit(x, y, 1)
    xr = np.linspace(x.min(), x.max(), 100)
    ax.plot(xr, m*xr+b, color=color, linewidth=1.5, alpha=0.8)
    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel("Citation count", fontsize=10)
    sig = "**" if p<0.01 else ("*" if p<0.05 else "")
    ax.set_title(f"r={r:.3f}{sig}  (log r={r_log:.3f})", fontsize=10)
    ax.spines[["top","right"]].set_visible(False)

# Per-axis correlations
ax_bar = axes[1, 0]
ax_bar2 = axes[1, 1]
axes[1, 2].axis("off")

axis_rs   = {}
axis_rs_log = {}
for col in axis_cols:
    valid = df[[col, "citations", "log_cite1"]].dropna()
    if len(valid) > 20:
        r, p = stats.pearsonr(valid[col], valid["citations"])
        rl, pl = stats.pearsonr(valid[col], valid["log_cite1"])
        axis_rs[col]     = (r, p)
        axis_rs_log[col] = (rl, pl)

# Raw citation correlation
sorted_r = sorted(axis_rs.items(), key=lambda x: x[1][0])
names_r   = [c[:30]+"…" if len(c)>30 else c for c,_ in sorted_r]
vals_r    = [v[0] for _,v in sorted_r]
pvals_r   = [v[1] for _,v in sorted_r]
bar_colors = ["#D55E00" if v < 0 else "#0072B2" for v in vals_r]
sig_markers = ["**" if p<0.01 else ("*" if p<0.05 else "") for p in pvals_r]

bars = ax_bar.barh(range(len(names_r)), vals_r, color=bar_colors, alpha=0.8, edgecolor="white")
ax_bar.set_yticks(range(len(names_r)))
ax_bar.set_yticklabels(names_r, fontsize=7.5)
ax_bar.axvline(0, color="black", linewidth=0.8)
ax_bar.set_xlabel("Pearson r (raw citations)", fontsize=10)
ax_bar.set_title("Per-axis correlation with citations", fontsize=10, fontweight="bold")
for i, (val, sig) in enumerate(zip(vals_r, sig_markers)):
    if sig:
        ax_bar.text(val + (0.005 if val>=0 else -0.005), i, sig,
                    va="center", ha="left" if val>=0 else "right", fontsize=9, color="black")
ax_bar.spines[["top","right"]].set_visible(False)

# Log citation correlation
sorted_rl = sorted(axis_rs_log.items(), key=lambda x: x[1][0])
names_rl  = [c[:30]+"…" if len(c)>30 else c for c,_ in sorted_rl]
vals_rl   = [v[0] for _,v in sorted_rl]
pvals_rl  = [v[1] for _,v in sorted_rl]
bar_colors2 = ["#D55E00" if v < 0 else "#009E73" for v in vals_rl]
sig_markers2 = ["**" if p<0.01 else ("*" if p<0.05 else "") for p in pvals_rl]

ax_bar2.barh(range(len(names_rl)), vals_rl, color=bar_colors2, alpha=0.8, edgecolor="white")
ax_bar2.set_yticks(range(len(names_rl)))
ax_bar2.set_yticklabels(names_rl, fontsize=7.5)
ax_bar2.axvline(0, color="black", linewidth=0.8)
ax_bar2.set_xlabel("Pearson r (log citations)", fontsize=10)
ax_bar2.set_title("Per-axis vs log(citations+1)", fontsize=10, fontweight="bold")
for i, (val, sig) in enumerate(zip(vals_rl, sig_markers2)):
    if sig:
        ax_bar2.text(val + (0.005 if val>=0 else -0.005), i, sig,
                     va="center", ha="left" if val>=0 else "right", fontsize=9)
ax_bar2.spines[["top","right"]].set_visible(False)

plt.tight_layout()
p2 = OUT / "phase3_citation_correlation.png"
fig.savefig(p2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {p2}")

# ── Print summary stats ───────────────────────────────────────────────────
print("\n=== CORRELATION SUMMARY ===")
x = df["mean_score_all"].values; y = df["citations"].values
r, p = stats.pearsonr(x, y)
rl, pl = stats.pearsonr(x, df["log_cite1"].values)
print(f"Mean score all axes  vs citations:     r={r:.3f}  p={p:.3f}")
print(f"Mean score all axes  vs log(citations): r={rl:.3f}  p={pl:.3f}")
x = df["breadth"].values
r, p = stats.pearsonr(x, y)
rl, pl = stats.pearsonr(x, df["log_cite1"].values)
print(f"Breadth (axes≥1)     vs citations:     r={r:.3f}  p={p:.3f}")
print(f"Breadth (axes≥1)     vs log(citations): r={rl:.3f}  p={pl:.3f}")
print(f"\nCitation distribution: {int(df.citations.min())}–{int(df.citations.max())}  "
      f"median={int(df.citations.median())}  mean={df.citations.mean():.1f}")
print(f"\nPer-axis correlations (log citations):")
for col, (r, p) in sorted(axis_rs_log.items(), key=lambda x: -x[1][0]):
    sig = "**" if p<0.01 else ("*" if p<0.05 else "  ")
    print(f"  {col[:42]:<42}  r={r:+.3f}  p={p:.3f} {sig}")
