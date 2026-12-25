"""
متریک‌ها (معیارهای ارزیابی)

فعلاً:
- RMSE برای پیش‌بینی rating

پیشنهاد اختیاری:
- Precision@K / Recall@K برای ارزیابی کیفیت پیشنهادها
"""

from __future__ import annotations
import numpy as np

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def precision_recall_at_k(recommended: list[int], relevant: set[int], k: int) -> tuple[float, float]:
    """recommended: list of item ids (descending score)
       relevant: set of truly liked item ids
    """
    topk = recommended[:k]
    if k == 0:
        return 0.0, 0.0
    hits = sum(1 for i in topk if i in relevant)
    precision = hits / k
    recall = hits / max(1, len(relevant))
    return precision, recall
