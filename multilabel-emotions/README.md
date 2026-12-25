# Multi-label emotion classification

Compares Random Forest, Logistic Regression and Decision Tree under Binary Relevance (`OneVsRestClassifier`) on the Emotions (music) dataset, with several metrics, cross-validation and paired t-tests. Random Forest scored best (cross-validated micro-F1 about 0.68).

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py```

Result tables are in [outputs/](outputs).
