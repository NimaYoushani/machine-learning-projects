<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=wave&color=0:172554,55:4338CA,100:0EA5E9&height=165&section=header&text=Movie%20Recommender&fontSize=42&fontColor=FFFFFF&fontAlignY=38&desc=Collaborative%20Filtering%20%7C%20Anomaly%20Detection%20%7C%20Clustering&descAlignY=60&descSize=13" alt="Movie recommender banner" width="100%" />
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Dataset-MovieLens%20100K-0F766E?style=for-the-badge" alt="MovieLens 100K" />
  <img src="https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/SciPy-Optimization-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
</p>

# Movie recommender & user analysis

A compact machine-learning study on the **MovieLens 100K** ratings dataset. The project combines a recommender system with anomaly detection and user clustering to explore different ways of analysing rating behaviour.

## 🧠 What's inside

### Collaborative filtering

- Regularised collaborative filtering implemented with NumPy.
- SciPy optimisation for model fitting.
- Recorded test result: **RMSE 0.955** on the **u1** split.

### Anomaly detection

- Gaussian anomaly detection over user rating behaviour.
- A separate notebook explores the anomaly-detection workflow.

### User clustering

- K-means clustering of users.
- PCA projection for visual inspection of the clusters.

<p align="center">
  <img src="docs/pca_users_clusters.png" alt="PCA projection of MovieLens user clusters" width="85%" />
</p>

## 🧰 Requirements

Python packages are listed in [requirements.txt](requirements.txt): NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

## 🚀 Reproduce the workflow

Run these commands from this directory:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python scripts/download_data.py
python -m src.run_all
```

## 📓 Notebooks

The notebooks include executed analysis and visual outputs:

- [01 — Recommender](notebooks/01_recommender.ipynb)
- [02 — Anomaly detection](notebooks/02_anomaly_detection.ipynb)
- [03 — Clustering and PCA](notebooks/03_clustering_pca.ipynb)

## 📦 Dataset

The data is provided by [GroupLens — MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). It is downloaded by the project's data script and is not redistributed in this repository.

## 📌 Interpreting the result

The RMSE value is specific to the experiment and the **u1** split used here. It is useful for reproducing and comparing this implementation, not as a guarantee of recommendation quality on other datasets.

---

<p align="center"><sub>Recommendation systems and unsupervised analysis with a classic ratings dataset.</sub></p>