import os
import numpy as np
import pandas as pd
from scipy.io import arff

from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score, multilabel_confusion_matrix
)
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_STATE = 42
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LABEL_NAMES = [
    "amazed-suprised", "happy-pleased", "relaxing-calm",
    "quiet-still", "sad-lonely", "angry-aggresive"
]



def load_emotions_dataset():
    train_path = os.path.join(DATA_DIR, "emotions-train1.arff")
    test_path = os.path.join(DATA_DIR, "emotions-test1.arff")

    train_data, meta = arff.loadarff(train_path)
    test_data, _ = arff.loadarff(test_path)

    df_train = pd.DataFrame(train_data)
    df_test = pd.DataFrame(test_data)
    df = pd.concat([df_train, df_test], ignore_index=True)

    # ستون‌های برچسب در انتهای دیتافریم قرار دارند (نوع bytes -> باید به int تبدیل شوند)
    label_cols = LABEL_NAMES
    feature_cols = [c for c in df.columns if c not in label_cols]

    X = df[feature_cols].astype(float).values
    Y = df[label_cols].apply(lambda col: col.str.decode("utf-8").astype(int)).values

    return X, Y, feature_cols


def build_models():
    return {
        "Random Forest": OneVsRestClassifier(
            RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
        ),
        "Logistic Regression": OneVsRestClassifier(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "Decision Tree": OneVsRestClassifier(
            DecisionTreeClassifier(random_state=RANDOM_STATE)
        ),
    }


def evaluate_model(y_true, y_pred):
    return {
        "Accuracy (Subset)": accuracy_score(y_true, y_pred),
        "Precision (micro)": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "Recall (micro)": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "F1 (micro)": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "Precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1 (macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Hamming Loss": hamming_loss(y_true, y_pred),
        "Jaccard (micro)": jaccard_score(y_true, y_pred, average="micro", zero_division=0),
        "Jaccard (samples)": jaccard_score(y_true, y_pred, average="samples", zero_division=0),
    }


def plot_metric_comparison(results_df, out_path):
    metrics = ["Accuracy (Subset)", "Precision (micro)", "Recall (micro)", "F1 (micro)"]
    models = results_df.index.tolist()
    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, metric in enumerate(metrics):
        ax.bar(x + (i - 1.5) * width, results_df[metric], width, label=metric)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Value")
    ax.set_title("Model Evaluation Metrics Comparison (Emotions Dataset)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hamming_jaccard(results_df, out_path):
    models = results_df.index.tolist()
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, results_df["Hamming Loss"], width, label="Hamming Loss", color="#c44e52")
    ax.bar(x + width / 2, results_df["Jaccard (samples)"], width, label="Jaccard (samples)", color="#55a868")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_title("Hamming Loss vs Jaccard Similarity Across Models")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def cross_validate_models(X, Y, models, cv_folds=5):
    """چون معیارهای چندبرچسبی به صورت پیش‌فرض در cross_val_score محدودند،
    اعتبارسنجی را دستی با KFold انجام می‌دهیم."""
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {name: [] for name in models}

    for name, model in models.items():
        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = Y[train_idx], Y[val_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)

            # هر بار یک نمونه تازه از مدل ساخته می‌شود تا نشتی بین فولدها رخ ندهد
            fresh_model = build_models()[name]
            fresh_model.fit(X_tr_s, y_tr)
            y_pred = fresh_model.predict(X_val_s)
            cv_scores[name].append(f1_score(y_val, y_pred, average="micro", zero_division=0))

    return {name: np.array(scores) for name, scores in cv_scores.items()}


def paired_ttests(cv_scores):
    names = list(cv_scores.keys())
    results = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            t_stat, p_val = stats.ttest_rel(cv_scores[a], cv_scores[b])
            results.append({
                "مدل ۱": a, "مدل ۲": b,
                "میانگین F1 مدل۱": cv_scores[a].mean(),
                "میانگین F1 مدل۲": cv_scores[b].mean(),
                "t-statistic": t_stat, "p-value": p_val
            })
    return pd.DataFrame(results)

def main():
    print("در حال بارگذاری دیتاست Emotions ...")
    X, Y, feature_cols = load_emotions_dataset()
    print(f"تعداد نمونه‌ها: {X.shape[0]}, تعداد ویژگی‌ها: {X.shape[1]}, تعداد برچسب‌ها: {Y.shape[1]}")

    # تقسیم Train/Test مطابق روش گزارش (۸۰٪/۲۰٪ با random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=RANDOM_STATE
    )

    # استانداردسازی ویژگی‌ها (fit فقط روی train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = build_models()
    all_results = {}
    all_preds = {}

    for name, model in models.items():
        print(f"در حال آموزش مدل: {name} ...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        all_preds[name] = y_pred
        all_results[name] = evaluate_model(y_test, y_pred)

    results_df = pd.DataFrame(all_results).T
    results_df = results_df[[
        "Accuracy (Subset)", "Precision (micro)", "Recall (micro)", "F1 (micro)",
        "Precision (macro)", "Recall (macro)", "F1 (macro)",
        "Hamming Loss", "Jaccard (micro)", "Jaccard (samples)"
    ]]
    print("\n=== جدول نتایج نهایی ===")
    print(results_df.round(3).to_string())

    results_csv_path = os.path.join(OUT_DIR, "results_table.csv")
    results_df.to_csv(results_csv_path, encoding="utf-8-sig")

    # ماتریس‌های سردرگمی برای هر برچسب (برای بهترین مدل بر اساس F1 micro)
    best_model_name = results_df["F1 (micro)"].astype(float).idxmax()
    print(f"\nبهترین مدل بر اساس F1 (micro): {best_model_name}")
    mcm = multilabel_confusion_matrix(y_test, all_preds[best_model_name])
    cm_rows = []
    for i, label in enumerate(LABEL_NAMES):
        tn, fp, fn, tp = mcm[i].ravel()
        cm_rows.append({"برچسب": label, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    cm_df = pd.DataFrame(cm_rows)
    cm_csv_path = os.path.join(OUT_DIR, f"confusion_matrices_{best_model_name.replace(' ', '_')}.csv")
    cm_df.to_csv(cm_csv_path, index=False, encoding="utf-8-sig")
    print("\n=== ماتریس سردرگمی هر برچسب (بهترین مدل) ===")
    print(cm_df.to_string(index=False))

    # نمودارهای مقایسه‌ای
    plot_metric_comparison(results_df, os.path.join(OUT_DIR, "metric_comparison.png"))
    plot_hamming_jaccard(results_df, os.path.join(OUT_DIR, "hamming_jaccard_comparison.png"))

    # اعتبارسنجی متقاطع ۵-تایی و آزمون t
    print("\nدر حال اجرای اعتبارسنجی متقاطع ۵-تایی (ممکن است کمی طول بکشد) ...")
    cv_scores = cross_validate_models(X, Y, models, cv_folds=5)
    cv_summary = pd.DataFrame({
        name: {"میانگین F1 (micro)": s.mean(), "انحراف معیار": s.std()}
        for name, s in cv_scores.items()
    }).T
    print("\n=== خلاصه اعتبارسنجی متقاطع ===")
    print(cv_summary.round(4).to_string())
    cv_summary.to_csv(os.path.join(OUT_DIR, "cv_summary.csv"), encoding="utf-8-sig")

    ttest_df = paired_ttests(cv_scores)
    print("\n=== آزمون t زوجی بین مدل‌ها (بر اساس F1 میکرو در ۵ فولد) ===")
    print(ttest_df.round(4).to_string(index=False))
    ttest_df.to_csv(os.path.join(OUT_DIR, "paired_ttests.csv"), index=False, encoding="utf-8-sig")

    print(f"\nهمه خروجی‌ها (جداول CSV و نمودارها) در پوشه زیر ذخیره شدند:\n{OUT_DIR}")


if __name__ == "__main__":
    main()
