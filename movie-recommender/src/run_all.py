"""
اجرای کامل پروژه (Pipeline)

این فایل همه بخش‌ها را پشت سر هم اجرا می‌کند:
1) بارگذاری داده و ساخت Y/R
2) آموزش collaborative filtering و محاسبه RMSE تست
3) تولید چند پیشنهاد نمونه
4) anomaly detection و ذخیره CSV
5) خوشه‌بندی کاربران (Theta) + PCA و ذخیره شکل
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import DATA_DIR, FOLD, N_FACTORS, LAMBDA, MAX_ITER, N_CLUSTERS, RANDOM_STATE, ANOMALY_PERCENTILE
from .data import read_movielens_100k, build_rating_matrices, mean_normalize, GENRE_COLUMNS
from .collaborative_filtering import train_cf, predict_ratings, recommend_for_user
from .metrics import rmse
from .anomaly import user_feature_table, estimate_gaussian, multivariate_gaussian, flag_anomalies
from .cluster import pca_2d, kmeans_cluster, cluster_genre_profile

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
REP_DIR = ROOT / "reports"
FIG_DIR.mkdir(exist_ok=True)
REP_DIR.mkdir(exist_ok=True)

def main():
    # 1) Load data
    ml = read_movielens_100k(DATA_DIR, fold=FOLD)
    n_users = int(max(ml.ratings_train["user_id"].max(), ml.ratings_test["user_id"].max()))
    n_movies = int(max(ml.ratings_train["movie_id"].max(), ml.ratings_test["movie_id"].max()))

    # 2) Build train matrices + mean normalize
    Y_train, R_train = build_rating_matrices(ml.ratings_train, n_users=n_users, n_movies=n_movies)
    Y_norm, Y_mean = mean_normalize(Y_train, R_train)

    # 3) Train collaborative filtering
    model = train_cf(Y_norm, R_train, Y_mean, n_factors=N_FACTORS, lam=LAMBDA, max_iter=MAX_ITER, random_state=RANDOM_STATE)

    # 4) Evaluate on test (RMSE on observed ratings in test set)
    Y_pred = predict_ratings(model)
    # Build test matrix
    Y_test, R_test = build_rating_matrices(ml.ratings_test, n_users=n_users, n_movies=n_movies)
    idx = R_test == 1
    test_rmse = rmse(Y_test[idx], Y_pred[idx])

    # 5) Save recommender results
    out_lines = []
    out_lines.append(f"Fold: u{FOLD} (official MovieLens 100K split)")
    out_lines.append(f"Collaborative Filtering: factors={N_FACTORS}, lambda={LAMBDA}, max_iter={MAX_ITER}")
    out_lines.append(f"Test RMSE: {test_rmse:.4f}")
    out_lines.append("")
    # Example recommendations for user 1
    u0 = 0
    already = R_train[:, u0] == 1
    rec_idx = recommend_for_user(model, u0, already_rated_mask=already, top_n=10)
    rec_movie_ids = [i+1 for i in rec_idx]
    titles = ml.movies.set_index("movie_id").loc[rec_movie_ids]["title"].tolist()
    out_lines.append("Top-10 recommendations for user_id=1:")
    for rank, (mid, title) in enumerate(zip(rec_movie_ids, titles), start=1):
        out_lines.append(f"{rank:>2}. {title} (movie_id={mid})")
    (REP_DIR / "01_recommender_results.txt").write_text("\n".join(out_lines), encoding="utf-8")

    # 6) Anomaly detection on user feature table (using training ratings)
    uf = user_feature_table(ml.ratings_train)
    X = uf.drop(columns=["user_id"]).to_numpy(dtype=float)
    mu, var = estimate_gaussian(X)
    p = multivariate_gaussian(X, mu, var)
    eps, flags = flag_anomalies(p, percentile=ANOMALY_PERCENTILE)
    uf["p"] = p
    uf["is_anomaly"] = flags
    anomalies = uf[uf["is_anomaly"]].sort_values("p").head(20)
    anomalies.to_csv(REP_DIR / "02_user_anomalies.csv", index=False)

    # 7) Clustering users using learned Theta
    Theta = model.Theta  # (n_users, n_factors)
    labels, km = kmeans_cluster(Theta, n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
    Z, pca = pca_2d(Theta, random_state=RANDOM_STATE)

    # Plot PCA scatter
    plt.figure()
    plt.scatter(Z[:, 0], Z[:, 1], s=8, c=labels)
    plt.title("Users projected by PCA (2D) colored by K-means cluster")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pca_users_clusters.png", dpi=180)
    plt.close()

    # Cluster interpretation via genres
    # Ensure we only interpret users that exist in uf (all should)
    user_ids = np.arange(1, n_users+1)
    genre_cols = GENRE_COLUMNS
    prof = cluster_genre_profile(labels, user_ids, ml.ratings_train, ml.movies, genre_cols)
    prof.to_csv(REP_DIR / "03_cluster_genre_profile.csv")

    # Save a short summary
    summary = []
    summary.append(f"Anomaly threshold epsilon (percentile={ANOMALY_PERCENTILE}%): {eps:.3e}")
    summary.append(f"Flagged anomalies: {int(flags.sum())} / {len(flags)} users")
    summary.append(f"K-means clusters: {N_CLUSTERS} (on Theta latent vectors)")
    (REP_DIR / "04_summary.txt").write_text("\n".join(summary), encoding="utf-8")

    print("Done.")
    print(f"- Results: {REP_DIR}")
    print(f"- Figures: {FIG_DIR}")

if __name__ == "__main__":
    main()
