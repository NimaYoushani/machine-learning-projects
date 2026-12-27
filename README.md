<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:111827,55:4338CA,100:0F766E&height=180&section=header&text=Machine%20Learning%20Projects&fontSize=38&fontColor=FFFFFF&fontAlignY=38&desc=Experiments%20in%20Recommendation%20and%20Classification&descAlignY=60&descSize=14" alt="Machine Learning Projects banner" width="100%" />
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--learn-Modeling-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
</p>

# Machine Learning Projects

A collection of hands-on machine-learning studies focused on recommender systems, unsupervised learning, and multi-label classification. Each subproject has its own code, dependencies, results, and setup instructions.

## 🧭 Projects

### 1. Movie recommender and user analysis

Explore collaborative filtering and complementary analysis on the **MovieLens 100K** dataset.

- Regularised collaborative filtering implemented with NumPy and optimised with SciPy.
- Gaussian anomaly detection over user rating behaviour.
- K-means clustering of users, with PCA visualisation.
- Recorded test result: **RMSE 0.955** on the MovieLens **u1** split.

**Explore:** [Source and notebooks](movie-recommender/) · [Project README](movie-recommender/README.md)

<p align="center">
  <img src="movie-recommender/docs/pca_users_clusters.png" alt="PCA visualisation of user clusters" width="78%" />
</p>

### 2. Multi-label emotion classification

Compare classical classifiers on the Emotions music dataset using a Binary Relevance strategy.

- Random Forest, Logistic Regression, and Decision Tree.
- OneVsRestClassifier / Binary Relevance approach.
- Multiple evaluation metrics, cross-validation, and paired t-tests.
- Recorded cross-validated micro-F1 for the best model: approximately **0.68**.

**Explore:** [Source and outputs](multilabel-emotions/) · [Project README](multilabel-emotions/README.md)

<p align="center">
  <img src="multilabel-emotions/outputs/metric_comparison.png" alt="Multi-label model metric comparison" width="48%" />
  <img src="multilabel-emotions/outputs/hamming_jaccard_comparison.png" alt="Hamming loss and Jaccard comparison" width="48%" />
</p>

## 🧪 Reproducibility

Each project is self-contained and has its own **requirements.txt**. Follow the setup instructions in that project's README rather than installing all dependencies into one environment.

| Project | Main libraries | Entry point |
|---|---|---|
| Movie recommender | NumPy, pandas, SciPy, scikit-learn, Matplotlib | **python -m src.run_all** |
| Emotion classification | NumPy, pandas, SciPy, scikit-learn, Matplotlib | **python main.py** |

## 📁 Repository layout

```text
.
├── movie-recommender/
│   ├── notebooks/
│   ├── scripts/
│   ├── src/
│   └── README.md
└── multilabel-emotions/
    ├── data/
    ├── outputs/
    ├── main.py
    └── README.md
```

## 📝 Notes

- Metrics are tied to the datasets, splits, and evaluation procedures used in each experiment; they should not be interpreted as universal performance guarantees.
- The MovieLens dataset is provided by [GroupLens](https://grouplens.org/datasets/movielens/100k/) and is downloaded by the project's data script rather than redistributed here.

---

<p align="center"><sub>Learning by implementing, evaluating, and comparing models.</sub></p>