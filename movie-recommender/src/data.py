"""
خواندن دیتاست MovieLens 100K و ساخت ماتریس‌های Y و R

این فایل:
- فایل‌های MovieLens را می‌خواند (ratings, users, movies)
- ماتریس‌های امتیازدهی Y و ماسک مشاهده R را می‌سازد
- mean normalization برای collaborative filtering را انجام می‌دهد
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

GENRE_COLUMNS = [
    "unknown","Action","Adventure","Animation","Children's","Comedy","Crime",
    "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
    "Romance","Sci-Fi","Thriller","War","Western"
]

@dataclass(frozen=True)
class MovieLensData:
    ratings_train: pd.DataFrame
    ratings_test: pd.DataFrame
    users: pd.DataFrame
    movies: pd.DataFrame

def _read_ratings(path: Path) -> pd.DataFrame:
    # user_id, item_id, rating, timestamp
    df = pd.read_csv(
        path, sep="\t", header=None,
        names=["user_id","movie_id","rating","timestamp"],
        dtype={"user_id":int,"movie_id":int,"rating":int,"timestamp":int},
    )
    return df

def read_movielens_100k(data_dir: str, fold: int = 1) -> MovieLensData:
    """Load MovieLens 100K with the official u{fold}.base/u{fold}.test split."""
    d = Path(data_dir)
    if not d.exists():
        raise FileNotFoundError(f"Data directory not found: {d}")
    train_path = d / f"u{fold}.base"
    test_path = d / f"u{fold}.test"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Split files not found for fold={fold}.")

    ratings_train = _read_ratings(train_path)
    ratings_test = _read_ratings(test_path)

    users = pd.read_csv(
        d / "u.user", sep="|", header=None,
        names=["user_id","age","gender","occupation","zip_code"],
        dtype={"user_id":int,"age":int,"gender":str,"occupation":str,"zip_code":str},
        encoding="latin-1",
    )

    # u.item has 24 fields: movie_id | title | release_date | video_release_date | imdb_url | 19 genre flags
    movie_cols = ["movie_id","title","release_date","video_release_date","imdb_url"] + GENRE_COLUMNS
    movies = pd.read_csv(
        d / "u.item", sep="|", header=None, names=movie_cols,
        encoding="latin-1"
    )
    movies["movie_id"] = movies["movie_id"].astype(int)
    # Convert genre flags to int
    for g in GENRE_COLUMNS:
        movies[g] = movies[g].astype(int)

    return MovieLensData(
        ratings_train=ratings_train,
        ratings_test=ratings_test,
        users=users,
        movies=movies,
    )

def build_rating_matrices(ratings: pd.DataFrame, n_users: int, n_movies: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (Y, R) matrices:
    - Y: shape (n_movies, n_users), rating value (0 if missing)
    - R: shape (n_movies, n_users), 1 if rating exists else 0
    """
    Y = np.zeros((n_movies, n_users), dtype=np.float32)
    R = np.zeros((n_movies, n_users), dtype=np.int8)

    # MovieLens ids are 1-indexed and consecutive for users and items in 100k
    for row in ratings.itertuples(index=False):
        u = row.user_id - 1
        m = row.movie_id - 1
        Y[m, u] = float(row.rating)
        R[m, u] = 1
    return Y, R

def mean_normalize(Y: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean-normalize ratings per movie (row-wise). Returns (Y_norm, Y_mean)."""
    n_movies = Y.shape[0]
    Y_mean = np.zeros((n_movies, 1), dtype=np.float32)
    Y_norm = np.zeros_like(Y, dtype=np.float32)

    for i in range(n_movies):
        idx = R[i, :] == 1
        if np.any(idx):
            Y_mean[i] = np.mean(Y[i, idx])
            Y_norm[i, idx] = Y[i, idx] - Y_mean[i]
        else:
            Y_mean[i] = 0.0
    return Y_norm, Y_mean
