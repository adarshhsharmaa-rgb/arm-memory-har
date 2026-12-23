"""Equal weight per observed activity, then per person."""

import numpy as np


def confusion(y, pred):
    # Column six represents a rejected prediction (-1). It still costs recall.
    y, pred = np.asarray(y), np.asarray(pred)
    if (
        y.ndim != 1
        or y.shape != pred.shape
        or not y.size
        or np.any((y < 0) | (y >= 6))
        or np.any((pred < -1) | (pred >= 6))
    ):
        raise ValueError("Expected paired labels 0..5 and predictions -1..5")
    return np.bincount(7 * y.astype(np.int64) + np.where(pred < 0, 6, pred), minlength=42).reshape(
        6, 7
    )


def macro_f1(matrix):
    support = matrix.sum(1)
    keep = support > 0
    denom = support + matrix[:, :6].sum(0)
    return float((2 * matrix.diagonal()[keep] / denom[keep]).mean())


def scores(y, pred, subject):
    per_person = {}
    for person in np.unique(subject):
        idx = subject == person
        per_person[str(person)] = macro_f1(confusion(y[idx], pred[idx]))
    cm = confusion(y, pred)
    return {
        "macro_f1": float(np.mean(list(per_person.values()))),
        "per_person": per_person,
        "accuracy": float(cm.trace() / cm.sum()),
        "recall": (cm.diagonal() / np.maximum(cm.sum(1), 1)).tolist(),
        "confusion": cm.tolist(),
        "missed": int(cm[:, -1].sum()),
    }
