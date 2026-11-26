"""Regression and classification metrics (macro and weighted reported separately and labelled)."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


def regression(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        "n": int(len(y)),
    }


def classification(c, q, n_classes: int) -> dict:
    """Macro averages are over the classes present in `c` (a class absent from a test fold is not scored as 0);
    per-class arrays and the confusion matrix always cover all n_classes. Pooled out-of-fold metrics are computed
    from concatenated predictions, not by averaging these per-fold values."""
    labels = list(range(n_classes))
    present = sorted(set(np.asarray(c).tolist()))
    out = {"accuracy": float(accuracy_score(c, q)), "balanced_accuracy": float(balanced_accuracy_score(c, q)),
           "classes_present": present}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(c, q, labels=present, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = float(p), float(r), float(f)
    p, r, f, s = precision_recall_fscore_support(c, q, labels=labels, average=None, zero_division=0)
    out["per_class"] = {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()}
    out["confusion"] = confusion_matrix(c, q, labels=labels).tolist()
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))
