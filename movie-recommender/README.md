# Movie recommender (MovieLens 100K)

- Regularised collaborative filtering implemented with NumPy and optimised with SciPy: **test RMSE 0.955** on the `u1` split
- Gaussian anomaly detection over user rating behaviour
- K-means clustering of users, visualised with PCA

![User clusters](docs/pca_users_clusters.png)

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python -m src.run_all
```

Notebooks with outputs are in [notebooks/](notebooks). The dataset is by [GroupLens](https://grouplens.org/datasets/movielens/100k/) and is not redistributed here.
