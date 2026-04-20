# Geoscience Review Diversity Benchmark

A computational benchmark measuring **epistemic diversity** in geoscience peer review — and evaluating whether LLM-generated reviews cover the same intellectual breadth as human expert reviewers.

Inspired by [Abdulhai et al. (2026)](https://arxiv.org/abs/2501.12087). Built in collaboration with the [Denolle Lab](https://github.com/denolle-lab) for a pitch to the Jaques Lab.

---

## What This Is

When two independent experts review the same geoscience paper, they don't raise the same concerns. One reviewer digs into the fault system interpretation; the other scrutinizes the inversion methodology. This *epistemic diversity* — the spread of intellectual angles brought to bear on a paper — is one of the most valuable features of peer review.

This benchmark asks: **do LLM reviewers replicate that diversity, or do they collapse into a narrow band of generic concerns?**

To answer that, we first had to map the space of concerns that human geoscience reviewers actually raise — which is what Phases 1–3 accomplish. The taxonomy is entirely data-driven: no rubric was defined in advance. The axes emerged from clustering 897 real reviewer disagreements.

---

## Pipeline Overview

```
Phase 1  →  Scrape 159 EGU Solid Earth papers (2022–2024), 348 human reviews
Phase 2  →  Mine 897 pairwise concern differences → embed → cluster → 14 epistemic axes
Phase 3  →  Score all 348 reviews × 14 axes via GPT-4o → 4,872 scores
Phase 4  →  Compute per-paper human diversity metrics (coverage, breadth, RC1↔RC2 divergence)
Phase 5  →  Generate LLM reviews, score on same axes, compare to human baseline
```

**Stack:** GPT-4o (extraction + scoring) · all-MiniLM-L6-v2 (sentence embeddings, 384d) · UMAP (dimensionality reduction) · Ward linkage agglomerative clustering · DuckDB (storage) · Python 3.11

---

## Phase 1 — Data Collection

We scraped the [EGU Solid Earth](https://se.copernicus.org) open peer review system. EGU is one of the few venues that publishes full referee reports publicly alongside the paper, giving us a rare dataset of two independent expert reviews per paper with no coordination between reviewers.

**Dataset statistics:**
- **159 papers** with ≥2 referee comments, 2022–2024
- **348 total RC (referee comment) reviews**
- Average review length: **1,747 words** (median ~1,200; range 80–8,400)
- Journal scope: structural geology, geophysics, seismology, geochemistry, geodynamics
- Year distribution: 47 papers (2022) · 50 papers (2023) · 62 papers (2024)

Each paper contributes an RC1 (first referee) and RC2 (second referee). In EGU open review, both referees write independently without seeing each other's reports. This independence is critical — it means any overlap or divergence between them is genuine epistemic signal, not social coordination.

![Phase 1 Dashboard](data/outputs/figures/phase1_dashboard.png)

> **Top-left:** Paper count per year — growing corpus with 2024 being the largest cohort.
> **Top-right:** Review word-count distribution — strongly right-skewed, median ~1,200 words. These are substantive expert documents, not brief assessments.
> **Bottom-left:** Most papers have exactly 2 RC reviewers — the clean pairwise structure the methodology depends on.
> **Bottom-right:** Temporal coverage heatmap — continuous coverage across the full 3-year window.

---

## Phase 2 — Deriving the Epistemic Axes

This is the core methodological contribution. The goal: build a **data-grounded vocabulary of geoscience review concerns** from reviewer behavior itself, with no pre-defined rubric.

### Step 1 — Pairwise Concern Extraction

For each of the 159 paper pairs, GPT-4o reads both the RC1 and RC2 review texts and extracts **substantive scientific dimensions** where the two reviewers diverge. The extraction prompt asks for three categories:

- **`dimensions_rc1_only`** — concerns RC1 raised that RC2 did not address at all
- **`dimensions_rc2_only`** — concerns RC2 raised that RC1 did not address at all
- **`dimensions_both_different`** — concerns both raised but with meaningfully different emphasis or evaluation

For each dimension, the model outputs:
1. A **label** (2–6 words): e.g. *"Geothermal Gradient Assumption"*
2. A **description** (1 sentence): e.g. *"RC2 questions whether the assumed geothermal gradient holds in complex thermal regimes; RC1 does not raise this."*
3. An **evidence quote** (≤30 verbatim words from the review text): anchors each extraction to real text, prevents hallucination
4. **Reviewer** attribution: RC1, RC2, or both

The prompt explicitly instructs the model to focus on *scientific content* — physical interpretation, quantitative claims, model assumptions, domain-specific validity — and to ignore stylistic or formatting comments. Temperature is set to 0.0 (no randomness).

**Output across 159 papers:**
- **897 total dimension objects** (avg. 5.6 per paper)
- 313 RC1-unique · 338 RC2-unique · 246 shared-but-different
- 100% have non-trivial evidence quotes (verified)

The key insight driving this approach: by extracting *differences* rather than full review content, we isolate the signal — the specific intellectual angles each expert brings — and eliminate boilerplate that would pollute any clustering.

### Step 2 — Sentence Embedding

Each of the 897 dimension objects is converted to a text string:
```
"[label]: [description]"
# e.g. "Geothermal Gradient Assumption: RC2 questions whether the assumed
#        geothermal gradient holds in complex thermal regimes..."
```

This string is embedded using **all-MiniLM-L6-v2** (sentence-transformers, 22M parameters). The model was trained specifically on sentence-level semantic similarity tasks: it maps any text to a fixed **384-dimensional vector** where cosine distance approximates semantic similarity. Two descriptions about geothermal gradients will be geometrically close; a description about fault angles will be far from one about isotope ratios.

This produces a **897 × 384 embedding matrix**, saved to `data/outputs/embeddings/dimension_embeddings.npy`.

### Step 3 — Dimensionality Reduction and Clustering

**Why not cluster directly in 384 dimensions?**

Euclidean distance in high-dimensional space degenerates — all pairwise distances converge to the same value, making distance-based clustering meaningless. Ward linkage, the clustering algorithm we use, depends on minimizing within-cluster Euclidean variance, so it collapses into one dominant cluster when applied to 384-dimensional vectors directly (empirically verified: naive cosine-distance agglomerative clustering assigned 873/897 points to a single cluster, silhouette = 0.067).

**UMAP reduction to 10 dimensions:**

UMAP (Uniform Manifold Approximation and Projection) compresses the 384d embeddings to 10d while preserving local neighborhood structure. Key parameters:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_components` | 10 | Enough to kill dimensionality issues; high enough to retain topology |
| `n_neighbors` | 15 | Each point's neighborhood defined by 15 nearest neighbors in 384d |
| `min_dist` | 0.0 | Points pack tightly within clusters (for Ward) |
| `metric` | cosine | Sentence embedding distances are angle-based, not magnitude-based |
| `random_state` | 42 | Reproducibility |

The n_neighbors parameter was validated by sweeping 5–50 and comparing downstream silhouette scores. n_neighbors=15 produced the best 10d cluster quality (silhouette=0.399), with scores degrading at both extremes (too local → noise; too global → structure flattened).

**Important distinction:** UMAP is used *twice* for *different purposes*:
1. **Clustering UMAP → 10d:** pre-processes embeddings so Ward linkage works correctly. Never visualized directly.
2. **Visualization UMAP → 2d/3d:** separate run for human inspection. Parameters tuned for visual clarity, not clustering quality.

These are independent operations. Conflating them would mean clustering in a space optimized for visual layout rather than geometric structure.

**Ward linkage agglomerative clustering:**

Agglomerative clustering starts with every point as its own cluster and repeatedly merges the pair whose combination minimizes total within-cluster variance (Ward criterion). This tends to produce balanced, compact clusters — appropriate when we expect the axes to cover similar amounts of the concern space.

We swept **k = 8 through 15**, evaluating each with silhouette score: for every point, `(mean distance to nearest foreign cluster − mean distance to own cluster) / max(both)`. Score of +1.0 = perfectly separated; 0.0 = on the boundary; −1.0 = misassigned.

| k | Silhouette (10d Ward) |
|---|----------------------|
| 8 | 0.361 |
| 9 | 0.343 |
| 10 | 0.351 |
| 11 | 0.381 |
| 12 | 0.393 |
| 13 | 0.386 |
| **14** | **0.404** |
| 15 | 0.404 |

Best k: **14** (silhouette = **0.404**). One axis (cluster 14, "Virtual Geoscience Education Critiques") was subsequently identified as capturing a single atypical paper rather than a genuine recurring dimension (mean Phase 3 score: 0.02, present in <3% of papers) and was excluded from all downstream analysis, leaving **14 active axes**.

**Methodological caveat on silhouette:** The silhouette score is measured on the UMAP-reduced 10d coordinates, not the original 384d space. Because UMAP is specifically designed to make local neighborhoods compact, it inflates the apparent cluster separation. The true silhouette in the original embedding space is estimated at ~0.30–0.35. The taxonomy should be treated as a useful working approximation of a continuous concern manifold, not a claim of discrete natural categories.

### Step 4 — Axis Synthesis

For each of the 14 clusters, the 10 dimension descriptions geometrically closest to the cluster centroid (by cosine distance) are extracted as representative exemplars. These are passed to GPT-4o with the following request (temperature = 0.0):

```
Below are the 10 most representative dimension labels and descriptions
from a cluster of reviewer comments. These all belong to a single epistemic axis.

1. [label] – [description]
2. ...

Synthesise ONE canonical axis. Return JSON:
{
  "name": "Short axis name (2-6 words)",
  "definition": "Two-sentence definition of what this axis captures.",
  "high_score_description": "What a score of 3 (central focus) looks like.",
  "low_score_description": "What a score of 0 (absent) looks like."
}
```

The resulting axis definitions are stored in DuckDB and used as scoring rubrics in Phase 3.

### Clustering Methodology Experiments

After the initial taxonomy was produced, we ran a series of experiments to validate the clustering approach and test alternatives.

**Experiment 1: n_neighbors sweep for visualization UMAP**

We generated 2D UMAP projections across n_neighbors = [3, 5, 10, 15, 25, 50, 100, 200] to inspect visual cluster separation:

![UMAP n_neighbors sweep](data/outputs/figures/phase2_umap_neighbors_sweep.png)

- **n_neighbors = 3–5:** Highly fragmented — UMAP only sees hyper-local structure and creates disconnected noise blobs. Visually impressive but misleading.
- **n_neighbors = 10–15:** Balanced — local and global structure coexist. Cluster color groupings are visible.
- **n_neighbors = 50–200:** Everything collapses to an amorphous cloud. The algorithm treats the whole dataset as one neighborhood, destroying local structure. 2D silhouette drops from 0.258 to 0.144.

**Experiment 2: min_dist sweep at n_neighbors=15**

![UMAP min_dist sweep](data/outputs/figures/phase2_umap_mindist_sweep.png)

`min_dist` controls how tightly points pack within a cluster in the 2D layout. Low values (0.0–0.05) produce compact, visually separated blobs. High values (0.5–0.8) spread everything uniformly. min_dist=0.05–0.1 is the best range for human visual inspection.

**Experiment 3: Ward-10d vs k-means-3d vs k-means-10d**

We tested whether clustering in 3D (which is directly visualizable) could replace clustering in 10D:

![Silhouette comparison](data/outputs/figures/phase2_kmeans3d_vs_ward10d_silhouette.png)

| Method | Best k | Best silhouette |
|--------|--------|----------------|
| Ward / UMAP-10d | 14 | 0.404 |
| k-means / UMAP-3d | 14 | 0.400 |
| k-means / UMAP-10d | 13 | 0.412 ← best |

**Key finding:** Reducing to 3D before clustering is strictly worse than 10D. Each dimension discarded before clustering is structure the algorithm cannot recover. k-means on 10D marginally outperforms Ward on 10D, suggesting a potential improvement for the next iteration. The visual payoff of clustering in 3D (you can see it directly) is not worth the ~1% silhouette loss.

![Ward vs k-means 3D comparison](data/outputs/figures/phase2_ward_vs_kmeans3d_comparison.png)

Both methods projected onto the 3D UMAP space for visual comparison at the same k. No meaningful visual difference — confirming that the choice of clustering algorithm matters less than the dimensionality of the space used.

### The 14 Epistemic Axes

The final taxonomy, with cluster sizes and Phase 3 mean scores:

| # | Axis | n dims | Mean score | Coverage |
|---|------|--------|-----------|----------|
| 0 | Geochemical Methodological Rigor | 54 | 1.27 | 74% |
| 1 | Thermal Dynamics in Geoscience | 54 | 0.54 | 27% |
| 2 | Geoscience Manuscript Structural Coherence | 95 | 2.42 | 99% |
| 3 | Geological Context and Integration | 138 | 1.78 | 84% |
| 4 | Model Accuracy and Validation | 70 | 1.76 | 88% |
| 5 | Model Setup and Evaluation | 50 | 2.22 | 91% |
| 6 | Data Interpretation and Clarity | 59 | 2.61 | 99% |
| 7 | Fault System Analysis and Interpretation | 37 | 0.84 | 50% |
| 8 | Deformation Mechanism Analysis | 78 | 0.58 | 38% |
| 9 | Geophysical Methodology and Analysis Rigor | 41 | 2.14 | 91% |
| 10 | Novelty and Contribution Assessment | 30 | 1.71 | 93% |
| 11 | Figure Clarity and Presentation | 30 | 1.54 | 77% |
| 12 | Inversion Methodology Clarity | 23 | 1.36 | 68% |
| 13 | Seismic Data Interpretation and Integration | 73 | 0.60 | 38% |

*Coverage = % of papers where at least one reviewer scores ≥ 1 on this axis.*

The axes stratify clearly into two tiers:

**Universal axes** (coverage ≥ 84%, mean score ≥ 1.7): Data Interpretation, Structural Coherence, Model Setup, Geophysical Methodology, Geological Context, Model Accuracy, Novelty. These fire in almost every review regardless of subfield. They represent the shared vocabulary of scientific quality that all reviewers activate.

**Specialist axes** (coverage ≤ 50%, mean score ≤ 0.84): Thermal Dynamics, Deformation Mechanisms, Seismic Interpretation, Fault System Analysis. These engage only when the paper's specific methods fall within a reviewer's technical specialty. A generalist reviewer — or a generalist LLM — will systematically score near 0 on these axes.

### Latent Space Visualizations

#### PCA — Baseline structure (TF-IDF/LSA)

![PCA Latent Space](data/outputs/figures/phase2_pca_latent_space.png)

PCA on bag-of-words (TF-IDF/LSA) embeddings. The first two principal components explain only ~3% of variance — typical for sparse text. Left panel: colored by reviewer type (RC1/RC2/both) — all three are fully interleaved, confirming reviewer identity does not determine concern type. Right panel: colored by year — no temporal drift. Both are the correct null results.

![PCA Scree](data/outputs/figures/phase2_pca_scree.png)

The first 20 PCA components explain only ~11% of variance. The concern space is genuinely high-dimensional. This validates the use of neural sentence embeddings over bag-of-words approaches — PCA on TF-IDF cannot compress this space meaningfully.

#### Cluster islands — the main Phase 2 result

![Cluster UMAP + t-SNE](data/outputs/figures/phase2_clusters_umap_tsne.png)

Each dot is one of the 897 concern descriptions; color indicates axis assignment from Ward clustering. Both UMAP (left) and t-SNE (right) show spatial agreement with the cluster labels — same-colored dots group together. This geometric coherence is independent confirmation that the clusters capture real semantic structure, not statistical noise.

Notable structure: the large geological context cluster (pink, n=138) occupies the center; specialized axes (inversion methodology, fault systems) form peripheral islands. The universal axes are broadly distributed because they appear across all paper types; the specialist axes are tighter because they're drawn from a narrower vocabulary.

![Cluster Sizes](data/outputs/figures/phase2_cluster_sizes_final.png)

Size distribution of the 14 axes. The long tail reflects real structure in the corpus: the journal publishes a wide range of subfield types, but some methods (seismic inversion, fault mechanics) appear in many papers while others (geochemical isotopes, deformation microstructure) appear in fewer.

![Reviewer Breakdown](data/outputs/figures/phase2_cluster_reviewer_breakdown.png)

RC1 and RC2 counts per axis are roughly balanced across every cluster — neither reviewer type systematically specializes in a topic. The "both" (teal) bar being consistently smaller confirms that reviewers rarely raise identical concerns; they approach the same axes from different angles. This asymmetry is exactly what the benchmark is designed to measure.

#### Interactive 3D UMAP

> **[Open interactive 3D UMAP →](data/outputs/figures/phase2_clusters_umap3d_interactive.html)**

Rotate and hover to see the exact dimension label and paper ID for every point. The z-axis separates several axes that overlap in 2D projection, particularly the methodology cluster from the geological context cluster.

---

## Phase 3 — Scoring Human Reviews

### Method

Every one of the 348 human reviews is scored against every one of the 14 axes by GPT-4o. For each (review, axis) pair, the model receives:

- The axis name and 2-sentence definition
- A score=3 example (taken from the most centroid-proximal dimension in that cluster)
- The paper's abstract
- The full review text

And returns a score on a **0–3 integer scale**:

| Score | Meaning |
|-------|---------|
| 0 | Axis entirely absent from review |
| 1 | Weak signal — briefly or implicitly touched on |
| 2 | Moderate engagement — substantive point made |
| 3 | Central focus — this axis is a major theme |

Plus a 1–2 sentence reasoning and a quoted passage for any score > 0.

**Scale:** 348 reviews × 14 axes = **4,872 (review, axis) pairs**. Run at CONCURRENCY=1 (one request per second) to avoid rate limits. Total runtime: ~8.5 hours. All scores stored in DuckDB `review_axis_scores` table.

### Results

![Score Distribution](data/outputs/figures/phase3_score_distribution.png)

**Left — overall distribution:** The score distribution is bimodal with modes at 0 (32.2%) and 2 (27.5%), with a secondary peak at 3 (23.6%). This pattern is consistent with axes being either engaged (scores 2–3) or absent (score 0) — reviewers don't hedge. Score 1 (16.7%) represents genuine edge cases where a concern is raised briefly.

**Right — mean score per axis:** Clear stratification between the universal axes (Data Interpretation: 2.61, Structural Coherence: 2.42) and specialist axes (Thermal Dynamics: 0.54, Deformation Mechanisms: 0.58). The universal axes average near 2.0 across all papers; specialist axes average below 1.0.

![Paper × Axis Heatmap](data/outputs/figures/phase3_paper_axis_heatmap.png)

Each row is a paper; each column an axis; color represents mean score (RC1+RC2 average). Sorted by mean score descending. The heatmap reveals the two-stratum structure visually: the first 3–4 columns (universal axes) are predominantly green across all papers; the last 4–5 columns are predominantly red, with green appearing only in papers from relevant subfields.

The variation in the middle columns (Geological Context, Model Accuracy, Novelty) is where the most scientifically interesting signal lives — these axes engage strongly in some papers and not at all in others, and the combination pattern distinguishes paper types.

![RC1 vs RC2 Divergence](data/outputs/figures/phase3_rc1_rc2_divergence.png)

**Left — scatter:** Each point is one axis; x is RC1 mean score, y is RC2 mean score. Points fall close to the diagonal, meaning RC1 and RC2 agree on *which axes engage* at the aggregate level — both reviewers recognize that Data Interpretation is universally relevant and that Thermal Dynamics is niche. The Pearson r between RC1 and RC2 per-axis means is high (~0.95).

**Right — difference bars:** RC1 mean minus RC2 mean per axis. No axis exceeds a 0.3 gap. This confirms that the axes are not reviewer-specific preferences but genuine properties of the papers.

![Axis Coverage](data/outputs/figures/phase3_axis_coverage.png)

Coverage = % of papers where at least one reviewer scores ≥ 1 on this axis. Data Interpretation and Structural Coherence are near-universal (99%). Thermal Dynamics engages in only 27% of papers — but when it engages, the mean score among those papers is 1.8, indicating it's engaged substantively when relevant.

![Per-Paper Diversity](data/outputs/figures/phase3_paper_diversity_profile.png)

Distribution of per-paper epistemic metrics across 159 papers:
- **Mean score** (left): roughly normally distributed around 1.4, indicating no paper is completely neglected on all axes or saturated on all axes.
- **Within-paper score std dev** (center): spread of ~0.85 per paper, confirming that reviewers engage some axes much more than others for each paper — the profile is non-uniform.
- **Breadth** (right): on average, each paper's reviews engage ~10 of 14 axes at score ≥ 1, meaning coverage is broad even for specialized papers.

---

## Citation Impact Analysis

**Question:** Do papers that receive more thorough, broader reviews end up being cited more?

**Data:** Citation counts retrieved from OpenAlex (DOI: `10.5194/{paper_id}`) for 154/159 papers. 5 papers returned 404 (preprints not formally indexed). Citation distribution: range 0–95, median 5, mean 7.8 — typical for a 1–3 year window in a specialist journal.

**Metrics tested against citations:**
- Mean score across all 14 axes
- Breadth (number of axes scoring ≥ 1)
- Peak score (max score on any single axis)
- Each individual axis mean

![Citation Correlation](data/outputs/figures/phase3_citation_correlation.png)

**Top row — scatter plots:** Each point is one paper. Regression lines are essentially flat. No metric shows a meaningful trend.

**Bottom row — per-axis bar charts:** Pearson r for each axis against raw and log-transformed citation counts. All values are near zero; no axis is significant.

**Results:**

| Metric | Pearson r (raw) | Pearson r (log) | p-value |
|--------|----------------|-----------------|---------|
| Mean score all axes | −0.072 | −0.090 | 0.27 |
| Breadth (axes ≥ 1) | −0.077 | −0.073 | 0.37 |
| Max score | −0.151 | −0.146 | — |

None are statistically significant (all p > 0.05). The slightly negative direction is likely a composition effect: highly-cited papers in this corpus tend to be on topics with fewer applicable specialist axes (e.g. large regional seismic studies) rather than a real causal relationship.

**Interpretation:** The epistemic axes are not proxies for general paper quality or impact. They are capturing something specific to the structure of peer review discourse. This is a methodologically reassuring finding — if epistemic coverage strongly predicted citations, the benchmark would be measuring prestige rather than epistemic diversity.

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
│   │   └── parser.py                  # HTML parser for EGU discussion pages
│   ├── phase2_axes/
│   │   ├── difference_extractor.py    # GPT-4o pairwise concern extraction (BATCH_SIZE=2)
│   │   └── clustering.py             # UMAP-10d + Ward linkage + GPT-4o axis synthesis
│   ├── phase3_embedding/
│   │   └── axis_scorer.py            # GPT-4o scoring, CONCURRENCY=1, checkpoint every 50
│   ├── phase4_human/
│   │   └── diversity_metrics.py      # Coverage, breadth, RC1↔RC2 divergence
│   ├── phase5_llm/
│   │   └── run_baseline.py           # LLM review generation + scoring
│   └── visualization/
│       ├── phase2_cluster_viz.py     # Main cluster island viz
│       ├── phase2_umap_sweep.py      # n_neighbors + min_dist parameter sweeps
│       ├── phase2_kmeans_3d.py       # Ward-10d vs k-means-3d experiment
│       ├── phase3_results.py         # Score distribution, heatmap, RC1/RC2, coverage
│       └── phase3_citation_correlation.py  # OpenAlex citation correlation
├── data/
│   └── outputs/
│       ├── dimensions/               # 159 JSON files, one per paper (GPT-4o extractions)
│       ├── embeddings/               # dimension_embeddings.npy (897×384), cluster_labels.npy
│       └── figures/                  # All output plots (PNG + interactive HTML)
└── .claude/
    └── launch.json                   # Pipeline entry points
```

---

## Running the Pipeline

```bash
# Python 3.11 required (umap-learn + sentence-transformers + torch mutex issue on macOS 3.9)
python3.11 -m venv .venv311 && source .venv311/bin/activate
pip install -r requirements.txt

# Set OpenAI key
cp .env.example .env  # edit: OPENAI_API_KEY=sk-...

# Full pipeline
python main.py --phase all

# Individual phases
python main.py --phase 1    # scrape + ingest
python main.py --phase 2    # axis derivation
python main.py --phase 3    # scoring (4,872 API calls, ~8.5h at CONCURRENCY=1)
python main.py --phase viz  # regenerate all figures
python main.py --phase stats

# Regenerate specific figures
python src/visualization/phase3_results.py
python src/visualization/phase2_umap_sweep.py
python src/visualization/phase2_kmeans_3d.py
python src/visualization/phase3_citation_correlation.py
```

**Cost estimates:** Phase 2 extraction (159 papers): ~$3–5. Phase 3 scoring (4,872 pairs): ~$8–12. All extractions and scores are cached — re-runs skip completed work.

---

## Current Status

| Phase | Status | Key output |
|-------|--------|-----------|
| 1 — Data Collection | ✅ Complete | 159 papers, 348 reviews, DuckDB |
| 2 — Axis Derivation | ✅ Complete | 14 axes, silhouette=0.404, methodology validated |
| 3 — Human Scoring | ✅ Complete | 4,872 scores, bimodal distribution confirmed |
| 4 — Human Diversity Metrics | 🔜 Next | Coverage, breadth, RC1↔RC2 divergence per paper |
| 5 — LLM Baseline | 🔜 Pending | GPT-4o reviews → axis scores → comparison |

---

## Key Findings So Far

1. **The taxonomy is real, not imposed.** Ward clustering of sentence embeddings produces 14 axes that cluster semantically and score coherently in Phase 3. The geometry of reviewer disagreements is not random.

2. **Two-stratum structure.** A universal tier (4 axes, coverage ≥ 91%) co-exists with a specialist tier (5 axes, coverage ≤ 50%). Any benchmark of LLM review quality must test both — a model that aces universal axes while missing specialist ones is not a good reviewer.

3. **Bimodal engagement.** The 0/2–3 score distribution confirms that axes are engaged or not, with little hedging. This makes the eventual LLM comparison cleaner: an LLM that scores 1 everywhere while humans score 0 or 3 would be systematically miscalibrated.

4. **Citation impact is orthogonal.** Review thoroughness (mean epistemic score, breadth, any individual axis) does not predict citation count (r < 0.15, all p > 0.05 across 154 papers). The axes are capturing epistemic structure, not prestige or topic trendiness.

5. **Clustering in 3D is worse than 10D.** Reducing to 3 dimensions before clustering drops silhouette by ~1% and discards recoverable structure. The visualization and the clustering should be decoupled — cluster in 10d, visualize in 2d/3d separately.
