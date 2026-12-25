"""Directional confusion matrix and lag-0 vs lag-1 prediction persistence check."""
import numpy as np
from typing import Dict, Any


def compute_confusion_metrics(actual_ret: np.ndarray, pred_ret: np.ndarray) -> Dict[str, Any]:
    y_true = (actual_ret > 0).astype(int)
    y_pred = (pred_ret > 0).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision_pct": round(prec * 100.0, 2),
        "recall_sensitivity_pct": round(rec * 100.0, 2),
        "specificity_pct": round(spec * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
    }


def compute_prediction_lag(actual_ret: np.ndarray, pred_ret: np.ndarray) -> Dict[str, float]:
    """Compares true forecast correlation (lag 0) against persistence echo (lag 1)."""
    if len(actual_ret) < 10 or np.std(pred_ret) < 1e-12:
        return {"corr_lag0_true_skill": 0.0, "corr_lag1_persistence": 0.0}
    c0 = float(np.corrcoef(pred_ret, actual_ret)[0, 1])
    c1 = float(np.corrcoef(pred_ret[1:], actual_ret[:-1])[0, 1])
    return {
        "corr_lag0_true_skill": round(c0, 4),
        "corr_lag1_persistence": round(c1, 4),
    }
