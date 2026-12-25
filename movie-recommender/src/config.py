"""
تنظیمات پروژه

این فایل محل تنظیم هایپرپارامترهای اصلی است:
- انتخاب فولد دیتاست (FOLD)
- تعداد فاکتورهای نهفته (N_FACTORS)
- شدت regularization (LAMBDA)
- تعداد خوشه‌ها (N_CLUSTERS)
- درصد ناهنجارها (ANOMALY_PERCENTILE)
"""

# Configuration for the project

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = str(ROOT / "data" / "ml-100k")

# Which official split to use (1..5). We use u{FOLD}.base and u{FOLD}.test
FOLD = 1

# Recommender hyperparameters
N_FACTORS = 10        # latent features
LAMBDA = 10.0         # regularization strength
MAX_ITER = 100        # optimizer iterations (L-BFGS)

# Clustering/PCA
N_CLUSTERS = 6
RANDOM_STATE = 42

# Anomaly detection
ANOMALY_PERCENTILE = 1.0  # flag the lowest p(x) users (e.g., 1%)
