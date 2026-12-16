"""Dialogue embeddings + UMAP/Ward clustering (STAR Sec. 5.1).

STAR used Gecko embeddings (proprietary). We default to the open
`all-MiniLM-L6-v2` sentence-transformer and fall back to TF-IDF+SVD when it
is not installed (the fallback is only for offline smoke tests).
"""
from __future__ import annotations

import numpy as np


def embed(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model_name)
        return np.asarray(m.encode(texts, normalize_embeddings=True, show_progress_bar=False))
    except Exception as e:  # pragma: no cover
        print(f"[embed] sentence-transformers unavailable ({type(e).__name__}); using TF-IDF+SVD fallback")
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(min_df=1, ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
        k = max(2, min(64, X.shape[1] - 1, X.shape[0] - 1))
        return TruncatedSVD(k, random_state=0).fit_transform(X)


def umap_2d(X: np.ndarray, seed: int = 0) -> np.ndarray:
    try:
        import umap
        return umap.UMAP(n_neighbors=5, metric="cosine", random_state=seed).fit_transform(X)
    except Exception:  # pragma: no cover
        from sklearn.decomposition import PCA
        return PCA(2, random_state=seed).fit_transform(X)


def ward_clusters(Y: np.ndarray, k: int = 20) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering
    k = min(k, len(Y))
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Y)
