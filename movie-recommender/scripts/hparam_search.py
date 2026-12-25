from pathlib import Path
import csv
import numpy as np

from src.data import read_movielens_100k, build_rating_matrices, mean_normalize
from src.collaborative_filtering import train_cf, predict_ratings
from src.metrics import rmse

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ml-100k"
OUT = ROOT / "reports" / "hparam_rmse_search.csv"
OUT.parent.mkdir(exist_ok=True)

FOLDS = [1, 2]
N_FACTORS_LIST = [10, 30, 80]
LAMBDA_LIST = [0.1, 1.0, 10.0]
MAX_ITER = 50          # غربالگری
RANDOM_STATE = 42

def eval_combo(fold, n_factors, lam):
    ml = read_movielens_100k(str(DATA_DIR), fold=fold)
    n_users = int(max(ml.ratings_train.user_id.max(), ml.ratings_test.user_id.max()))
    n_movies = int(max(ml.ratings_train.movie_id.max(), ml.ratings_test.movie_id.max()))

    Y_train, R_train = build_rating_matrices(ml.ratings_train, n_users, n_movies)
    Y_norm, Y_mean = mean_normalize(Y_train, R_train)
    Y_test, R_test = build_rating_matrices(ml.ratings_test, n_users, n_movies)

    model = train_cf(Y_norm, R_train, Y_mean, n_factors=n_factors, lam=lam, max_iter=MAX_ITER, random_state=RANDOM_STATE)
    Y_pred = predict_ratings(model)
    idx = (R_test == 1)
    return rmse(Y_test[idx], Y_pred[idx])

def main():
    header = ["fold","n_factors","lambda","max_iter","test_rmse"]
    rows = []
    for fold in FOLDS:
        for nf in N_FACTORS_LIST:
            for lam in LAMBDA_LIST:
                r = eval_combo(fold, nf, lam)
                rows.append([fold, nf, lam, MAX_ITER, r])
                print(f"fold={fold} nf={nf} lam={lam} rmse={r:.4f}")

    rows.sort(key=lambda x: (x[0], x[4]))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print("Saved:", OUT)

if __name__ == "__main__":
    main()
