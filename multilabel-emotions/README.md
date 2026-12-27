<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=wave&color=0:312E81,55:7C3AED,100:DB2777&height=165&section=header&text=Multi-label%20Emotion%20Classification&fontSize=34&fontColor=FFFFFF&fontAlignY=38&desc=Classical%20Models%20%7C%20Binary%20Relevance%20%7C%20Evaluation&descAlignY=60&descSize=13" alt="Multi-label emotion classification banner" width="100%" />
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Task-Multi--label%20Classification-7C3AED?style=for-the-badge" alt="Multi-label classification" />
  <img src="https://img.shields.io/badge/scikit--learn-Model%20Evaluation-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Python-Data%20Science-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
</p>

# Multi-label emotion classification

This project compares classical machine-learning models on the **Emotions music dataset**. Each example can belong to multiple emotion labels, so the experiment uses a Binary Relevance strategy to turn the multi-label task into a set of related binary classification problems.

## 🔬 Models and method

- **Random Forest**
- **Logistic Regression**
- **Decision Tree**
- Binary Relevance with OneVsRestClassifier
- Cross-validation and multiple evaluation metrics
- Paired t-tests to compare model results

The current experiment reports a cross-validated **micro-F1 of approximately 0.68** for the best-performing model (Random Forest).

## 📊 Results

The repository includes result tables, metric comparisons, confusion-matrix data, and paired statistical comparisons.

<p align="center">
  <img src="outputs/metric_comparison.png" alt="Comparison of classification metrics" width="48%" />
  <img src="outputs/hamming_jaccard_comparison.png" alt="Hamming loss and Jaccard score comparison" width="48%" />
</p>

- [Results table](outputs/results_table.csv)
- [Cross-validation summary](outputs/cv_summary.csv)
- [Paired t-tests](outputs/paired_ttests.csv)

## 🧰 Requirements

Install the packages listed in [requirements.txt](requirements.txt): NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

## 🚀 Run

Run from this directory:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

The script writes experiment outputs to the outputs directory.

## 📌 Notes

The reported score depends on the dataset, split, randomisation, and evaluation procedure. Use the saved result files and the script to inspect the experiment details before comparing it with results from other studies.

---

<p align="center"><sub>Comparing classical models for a multi-label learning task.</sub></p>