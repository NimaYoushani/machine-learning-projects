"""
خوشه‌بندی و PCA

این فایل:
- کاربران را بر اساس بردارهای Theta خوشه‌بندی می‌کند (K-means)
- با PCA به 2 بعد نگاشت می‌کند تا قابل رسم شود
- خوشه‌ها را با استفاده از ژانر فیلم‌ها تفسیر می‌کند
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def pca_2d(X: np.ndarray, random_state: int = 42):
    pca = PCA(n_components=2, random_state=random_state)
    Z = pca.fit_transform(X)
    return Z, pca

def kmeans_cluster(X: np.ndarray, n_clusters: int = 6, random_state: int = 42):
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = km.fit_predict(X)
    return labels, km

def cluster_genre_profile(labels: np.ndarray, user_ids: np.ndarray, ratings: pd.DataFrame, movies: pd.DataFrame, genre_cols: list[str]) -> pd.DataFrame:
    """Interpret clusters by average genre preference.
    For each user, compute average rating per genre and then aggregate by cluster.
    """
    # Map movie_id -> genre vector
    m = movies.set_index("movie_id")[genre_cols]
    df = ratings[["user_id","movie_id","rating"]].copy()
    df = df.join(m, on="movie_id", how="left")
    # Expand rating * genre_flag (so each rated movie contributes to its genres)
    for g in genre_cols:
        df[g] = df[g] * df["rating"]
    # Per-user mean "genre rating" (divide by count of movies in that genre rated)
    counts = ratings[["user_id","movie_id"]].join(m, on="movie_id", how="left").groupby("user_id")[genre_cols].sum()
    sums = df.groupby("user_id")[genre_cols].sum()
    user_genre_mean = (sums / counts.replace(0, np.nan)).fillna(0.0)

    # Attach cluster labels
    cl = pd.DataFrame({"user_id": user_ids, "cluster": labels})
    user_genre_mean = user_genre_mean.join(cl.set_index("user_id"), how="inner")
    prof = user_genre_mean.groupby("cluster")[genre_cols].mean().sort_index()
    return prof
