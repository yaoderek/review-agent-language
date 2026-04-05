# Geoscience Review Diversity Benchmark

A computational benchmark measuring **epistemic diversity** in geoscience peer review — and evaluating whether LLM-generated reviews cover the same intellectual breadth as human expert reviewers.

Inspired by [Abdulhai et al. (2026)](https://arxiv.org/abs/2501.12087). Built in collaboration with the [Denolle Lab](https://github.com/denolle-lab) for a pitch to the Jaques Lab.

---

## What This Is

When two independent experts review the same geoscience paper, they don't raise the same concerns. One reviewer digs into the fault system interpretation; the other scrutinizes the inversion methodology. This *epistemic diversity* — the spread of intellectual angles brought to bear on a paper — is one of the most valuable features of peer review.

This benchmark asks: **do LLM reviewers replicate that diversity, or do they collapse into a narrow band of generic concerns?**

To answer that, we first had to map the space of concerns that human geoscience reviewers actually raise — which is what Phases 1 and 2 accomplish.

---

## Pipeline Overview

```
Phase 1  →  Scrape 159 EGU open-review papers (2022–2024), 348 human reviews
Phase 2  →  Mine 897 pairwise concern differences → cluster into 15 epistemic axes
Phase 3  →  Score every human review on all 15 axes (in progress)
Phase 4  →  Compute ensemble diversity metrics per paper
Phase 5  →  Generate LLM reviews, score them, compare to human baseline
```

All LLM calls use **GPT-4o** (OpenAI). Embeddings use **all-MiniLM-L6-v2** (sentence-transformers). Clustering uses UMAP 10d → AgglomerativeClustering (Ward linkage, silhouette-optimized k=15). Data stored in **DuckDB**.

---

## Phase 1 — Data Collection

We scraped the [EGU Solid Earth](https://se.copernicus.org) open peer review system, which publishes full reviewer comments publicly alongside the paper. This gives us a rare dataset: two independent expert reviews of the same paper, with no coordination between reviewers.

**Dataset:**
- **159 papers** with 2+ referee comments (RC), 2022–2024
- **348 total RC reviews** (avg. **1,747 words** per review)
- Journal: Solid Earth (SE) — structural geology, geophysics, seismology, geochemistry
- Year distribution: 47 (2022) · 50 (2023) · 62 (2024)

![Phase 1 Dashboard](data/outputs/figures/phase1_dashboard.png)

> **Top-left:** Papers collected per year — growing dataset, with 2024 being the largest cohort.
> **Top-right:** Review word-count distribution — strongly right-skewed, median ~1,200 words, with some reviews exceeding 8,000 words. These are substantive expert documents.
> **Bottom-left:** Most papers have exactly 2 RC reviewers, giving clean RC1/RC2 pairs for pairwise analysis.
> **Bottom-right:** Temporal heatmap confirming full 3-year coverage.

---

## Phase 2 — Deriving the Epistemic Axes

This is the core methodological contribution. The goal: build a **domain-grounded vocabulary of geoscience review concerns** from the data itself, not from a pre-defined rubric.

### Step 1: Mine pairwise differences

For each paper, GPT-4o reads both RC1 and RC2 and extracts:
- What RC1 raised that RC2 didn't
- What RC2 raised that RC1 didn't
- What both raised but framed differently

This produces **897 dimension texts** across 159 papers — short descriptions of specific concerns like *"RC1 questions whether the false positive rate of DynaPicker is too high to claim improvement over prior models"* or *"RC2 challenges the real-time monitoring claim as unsupported by the presented evidence."*

The key insight: by extracting *differences* rather than full review content, we eliminate boilerplate ("the figures need improvement", "compare to prior work") and isolate the signal — the specific intellectual angles each expert brings to a paper.

**Breakdown: 313 RC1-unique · 338 RC2-unique · 246 shared-but-different**

### Step 2: Embed and cluster into axes

Each dimension text is embedded with all-MiniLM-L6-v2 (384d), then:
1. UMAP reduces to 10d (preserving local structure, enabling Ward linkage)
2. AgglomerativeClustering sweeps k=8–15, maximizing silhouette score
3. Best k=15, silhouette=**0.397** (vs 0.067 with naive cosine-distance clustering)
4. GPT-4o synthesizes a name and definition for each cluster from its 10 most representative members

### The 15 Epistemic Axes

These are the recurring dimensions along which geoscience experts evaluate papers:

| # | Axis | n dims |
|---|------|--------|
| 0 | Geochemical Methodological Rigor | 54 |
| 1 | Thermal Dynamics in Geoscience | 54 |
| 2 | Geoscience Manuscript Structural Coherence | 95 |
| 3 | Geological Context and Integration | 138 |
| 4 | Model Accuracy and Validation | 70 |
| 5 | Model Setup and Evaluation | 50 |
| 6 | Data Interpretation and Clarity | 59 |
| 7 | Fault System Analysis and Interpretation | 37 |
| 8 | Deformation Mechanism Analysis | 78 |
| 9 | Geophysical Methodology and Analysis Rigor | 41 |
| 10 | Novelty and Contribution Assessment | 30 |
| 11 | Figure Clarity and Presentation | 30 |
| 12 | Inversion Methodology Clarity | 23 |
| 13 | Seismic Data Interpretation and Integration | 73 |
| 14 | Virtual Geoscience Education Critiques | 65 |

The axes span a spectrum from **universal concerns** (Geological Context, n=138; Manuscript Coherence, n=95) that appear across all geoscience subfields, to **highly specialized** axes (Inversion Methodology, n=23; Fault System Analysis, n=37) that reflect specific technical expertise only certain reviewers bring.

This asymmetry is important: a generic LLM reviewer might score well on universal axes but consistently miss the specialized ones.

### Latent Space Visualizations

#### PCA — Baseline structure

![PCA Latent Space](data/outputs/figures/phase2_pca_latent_space.png)

PCA on the TF-IDF/LSA embeddings explains only ~3% of variance in the first two components — typical for bag-of-words text. The left panel colors by reviewer (RC1/RC2/both): all three are interleaved, confirming that reviewer identity does not determine topic. The right panel (by year) shows no temporal drift in concern types.

![PCA KDE Contours](data/outputs/figures/phase2_pca_kde_contours.png)

KDE density contours overlaid on the PCA scatter. All three reviewer types share nearly identical density centers — the concern space is not partitioned by reviewer. This is the correct null result: we're not looking for reviewer specialization by topic, but by emphasis within shared topics.

![PCA Scree](data/outputs/figures/phase2_pca_scree.png)

Scree plot showing the first 20 principal components explain only ~11% of variance. The space is genuinely high-dimensional — 897 concerns don't compress into a few directions. This validates the use of neural embeddings for clustering rather than PCA.

#### t-SNE and UMAP — Neighborhood structure

![Dimensionality Reduction Comparison](data/outputs/figures/phase2_dimred_comparison.png)

Side-by-side comparison of PCA, t-SNE, and UMAP on the same TF-IDF/LSA embeddings (before clustering). PCA shows a tight core with a few outlier arms. t-SNE and UMAP begin to reveal neighborhood structure but without sentence-level embeddings the clusters remain diffuse — TF-IDF misses semantic similarity between paraphrased concerns.

![t-SNE 2D](data/outputs/figures/phase2_tsne2d.png)

t-SNE on the sentence-transformer embeddings (pre-cluster coloring). RC1, RC2, and shared dimensions are uniformly distributed across the space — no reviewer type occupies a distinct region. This is the key null result supporting the methodology: we cannot separate reviewers by topic, only by emphasis.

![UMAP 2D](data/outputs/figures/phase2_umap2d.png)

UMAP preserves global structure better than t-SNE. The space shows several density concentrations corresponding to recurring concern types (methodology, data quality, geological interpretation), but without cluster coloring they're not yet identifiable.

#### The axes as islands — the key result

![Cluster UMAP + t-SNE](data/outputs/figures/phase2_clusters_umap_tsne.png)

**This is the main result of Phase 2.** Each dot is a concern; each color is one of the 15 derived epistemic axes. Both UMAP (left) and t-SNE (right) show clear spatial separation between clusters — the axes are geometrically real in the embedding space, not statistical artifacts.

Key observations:
- **Geological Context and Integration** (pink, n=138) forms the largest, most central island — it's the universal geoscience concern
- **Specialized axes** (Fault System Analysis, Inversion Methodology, Deformation Mechanisms) form tighter, more peripheral islands — they represent deep subfield expertise
- **Clusters 10–13** (Novelty, Figure Clarity, Inversion, Seismic Interpretation) form a distinct outer ring, separate from the methodological core

![Cluster Sizes](data/outputs/figures/phase2_cluster_sizes_final.png)

Size distribution of the 15 axes. The long tail (axes 10–12 with n=23–30) represents niche concerns that appear rarely but are diagnostically important: a reviewer who raises Inversion Methodology concerns is demonstrating specialized expertise that a generalist LLM is unlikely to replicate.

![Reviewer Breakdown](data/outputs/figures/phase2_cluster_reviewer_breakdown.png)

RC1 and RC2 counts per axis. Crucially, **every axis has roughly equal RC1 and RC2 representation** — neither reviewer systematically specializes. This means the axes are properties of the concern space, not of individual reviewer styles. The "both" (teal) bar being consistently smaller confirms that reviewers rarely raise *identical* concerns; they approach the same axes from different angles.

#### Interactive 3D UMAP

> **[Open interactive 3D UMAP →](data/outputs/figures/phase2_clusters_umap3d_interactive.html)**

The interactive HTML lets you rotate and hover to see the exact dimension label and paper ID for every point. Rotating to view along the z-axis reveals the cluster separation most clearly — the 15 axes form a loose shell structure around a dense methodological core.

---

## What Comes Next

**Phase 3 — Scoring (in progress)**

Every one of the 348 human reviews gets scored on all 15 axes by GPT-4o (0–1 scale). This produces a 15-dimensional review vector per review. For each paper, the two human reviewers produce two vectors — we can then measure how different they are (epistemic diversity) and which axes they together cover (ensemble breadth).

**Phase 4 — Human Diversity Metrics**

For each paper's human reviewer ensemble:
- **Coverage**: max score per axis across both reviewers — how broadly do they cover the space?
- **Diversity**: mean pairwise cosine distance between review vectors — how different are their emphases?
- **Breadth**: number of axes scoring ≥ 0.5 — how many distinct concerns does the ensemble raise?

**Phase 5 — LLM Baseline**

GPT-4o generates 3 independent reviews for each paper. These get scored on the same 15 axes and mapped into the same latent space. The benchmark question: does the LLM ensemble match human coverage, diversity, and breadth? Which axes does it systematically under-cover?

---

## Repository Structure

```
.
├── config.py                          # Global config (years, models, paths)
├── main.py                            # Orchestration pipeline (--phase 1-5/all/viz/stats)
├── requirements.txt
├── src/
│   ├── models.py                      # Dataclasses: Paper, Review, AxisDefinition, etc.
│   ├── database.py                    # DuckDB schema + CRUD
│   ├── llm_client.py                  # GPT-4o async wrapper with rate-limit backoff
│   ├── scraping/
│   │   ├── crawler.py                 # EGU journal crawler (SHA-256 HTML cache)
│   │   └── parser.py                  # Discussion page HTML parser
│   ├── phase2_axes/
│   │   ├── difference_extractor.py    # GPT-4o pairwise concern extraction
│   │   └── clustering.py             # UMAP + AgglomerativeClustering + axis synthesis
│   ├── phase3_embedding/
│   │   └── axis_scorer.py            # GPT-4o review scoring on axes
│   ├── phase4_diversity/
│   │   └── metrics.py                # Coverage, diversity, breadth metrics
│   ├── phase5_llm/
│   │   └── run_baseline.py           # LLM review generation + scoring
│   └── visualization/
│       ├── phase1_plots.py
│       ├── phase2_plots.py
│       ├── phase2_pca.py             # PCA latent space viz
│       ├── phase2_tsne_umap.py       # t-SNE + UMAP pre-cluster viz
│       ├── phase2_cluster_viz.py     # Cluster island viz (main Phase 2 result)
│       ├── phase3_plots.py
│       ├── phase4_plots.py
│       └── phase5_plots.py
├── tests/                            # 41 tests (pytest)
├── data/
│   └── outputs/
│       ├── dimensions/               # Cached GPT-4o extractions (159 JSON files)
│       ├── embeddings/               # Saved ST embeddings + cluster labels
│       └── figures/                  # All output plots (PNG + interactive HTML)
└── .claude/
    └── launch.json                   # Pipeline launch configurations
```

---

## Running the Pipeline

```bash
# Requires Python 3.11+ (sentence-transformers/umap need it on macOS Apple Silicon)
python3.11 -m venv .venv311 && source .venv311/bin/activate
pip install -r requirements.txt

# Set your OpenAI key
cp .env.example .env
# edit .env: OPENAI_API_KEY=sk-...

# Run all phases
python main.py --phase all

# Or individual phases
python main.py --phase 1    # scrape + ingest
python main.py --phase 2    # axis derivation (requires Phase 1)
python main.py --phase 3    # scoring (requires Phase 2)
python main.py --phase viz  # regenerate all figures
python main.py --phase stats
```

**Note:** Phase 2 Step 2.1 (GPT-4o extraction across 159 papers) costs ~$3–5 in API credits and takes ~20 minutes. All extractions are cached to `data/outputs/dimensions/` so subsequent runs skip the API calls.

---

## Current Status

| Phase | Status | Output |
|-------|--------|--------|
| 1 — Data Collection | ✅ Complete | 159 papers, 348 reviews |
| 2 — Axis Derivation | ✅ Complete | 15 axes, silhouette=0.397 |
| 3 — Scoring | 🔜 Next | — |
| 4 — Human Diversity | 🔜 Pending | — |
| 5 — LLM Baseline | 🔜 Pending | — |
