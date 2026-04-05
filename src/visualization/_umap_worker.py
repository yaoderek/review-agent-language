"""Standalone UMAP worker — runs in isolation to avoid torch/numba mutex conflict."""
import json, sys, numpy as np
from pathlib import Path

DIMS_DIR = Path(__file__).parent.parent.parent / "data" / "outputs" / "dimensions"

def load():
    records = []
    for path in sorted(DIMS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        paper_id = data.get("paper_id", path.stem)
        parts = paper_id.split("-")
        year = parts[-1] if len(parts) >= 4 else "?"
        for key, rv in [("dimensions_rc1_only","RC1"),("dimensions_rc2_only","RC2"),("dimensions_both_different","both")]:
            for dim in data.get(key, []):
                records.append({"text": dim["label"]+". "+dim.get("description",""), "reviewer": rv, "year": year, "label": dim["label"], "paper_id": paper_id})
    return records

records = load()
texts = [r["text"] for r in records]
print(f"Loaded {len(records)} dims", flush=True)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.95, sublinear_tf=True, stop_words="english"),
    TruncatedSVD(n_components=100, random_state=42),
    Normalizer(copy=False),
)
lsa = pipe.fit_transform(texts)
print("LSA done", flush=True)

import umap
print("UMAP imported", flush=True)

um2 = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(lsa)
print("UMAP 2D done", flush=True)
um3 = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(lsa)
print("UMAP 3D done", flush=True)

out = Path(__file__).parent.parent.parent / "data" / "outputs" / "figures"
out.mkdir(parents=True, exist_ok=True)

reviewers = [r["reviewer"] for r in records]
years     = [r["year"]     for r in records]
labels    = [r["label"]    for r in records]
paper_ids = [r["paper_id"] for r in records]

np.save(str(out / "_umap2.npy"), um2)
np.save(str(out / "_umap3.npy"), um3)
np.save(str(out / "_umap_reviewers.npy"), np.array(reviewers))
np.save(str(out / "_umap_years.npy"), np.array(years))
np.save(str(out / "_umap_labels.npy"), np.array(labels))
np.save(str(out / "_umap_papers.npy"), np.array(paper_ids))
print("Arrays saved", flush=True)
