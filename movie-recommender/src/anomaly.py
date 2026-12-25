"""
کشف ناهنجاری کاربران (Anomaly Detection)

این فایل:
- از ratingها ویژگی‌های ساده کاربر می‌سازد
- مدل گوسی با کوواریانس قطری را فیت می‌کند
- کاربرهای با احتمال بسیار پایین را ناهنجار علامت می‌زند
"""

from __future__ import annotations
import numpy as np
import pandas as pd

def user_feature_table(ratings: pd.DataFrame) -> pd.DataFrame:
    """Create a user-level feature table from ratings.
    Features are intentionally simple and interpretable (Andrew Ng-style).
    """
    df = ratings.copy()
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    # per-user aggregates
    g = df.groupby("user_id")
    out = pd.DataFrame({
        "user_id": g["user_id"].first(),
        "n_ratings": g.size().astype(int),
        "mean_rating": g["rating"].mean(),
        "std_rating": g["rating"].std(ddof=0).fillna(0.0),
        "min_rating": g["rating"].min(),
        "max_rating": g["rating"].max(),
        "frac_5": g.apply(lambda x: float((x["rating"] == 5).mean())),
        "frac_1": g.apply(lambda x: float((x["rating"] == 1).mean())),
    }).reset_index(drop=True)

    # Inter-rating time stats
    def _mean_gap_days(x: pd.DataFrame) -> float:
        t = x.sort_values("timestamp")["timestamp"].to_numpy()
        if len(t) < 2:
            return 0.0
        gaps = np.diff(t) / (60*60*24)
        return float(np.mean(gaps))

    out["mean_gap_days"] = g.apply(_mean_gap_days).to_numpy()
    return out

def estimate_gaussian(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate mean and variance for each feature (diagonal covariance)."""
    mu = np.mean(X, axis=0)
    var = np.var(X, axis=0, ddof=0)
    # Avoid zero variance
    var = np.maximum(var, 1e-12)
    return mu, var

def multivariate_gaussian(X: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Diagonal-covariance multivariate Gaussian probability density."""
    k = mu.size
    coeff = (2 * np.pi) ** (-k / 2) * np.prod(var ** -0.5)
    exp_term = -0.5 * np.sum(((X - mu) ** 2) / var, axis=1)
    return coeff * np.exp(exp_term)

def flag_anomalies(p: np.ndarray, percentile: float = 1.0) -> tuple[float, np.ndarray]:
    """Flag the lowest percentile of probabilities as anomalies."""
    if not (0.0 < percentile < 100.0):
        raise ValueError("percentile must be in (0,100)")
    eps = np.percentile(p, percentile)
    flags = p <= eps
    return float(eps), flags
