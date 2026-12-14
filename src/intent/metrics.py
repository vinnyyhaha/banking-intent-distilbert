"""Shared evaluation so the baseline and DistilBERT are scored the same way."""
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def worst_classes(y_true, y_pred, n: int = 5) -> list[dict]:
    """The intents with the lowest F1, i.e. where the model struggles most."""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    per_class = [
        {"intent": k, "f1": round(v["f1-score"], 3), "support": int(v["support"])}
        for k, v in report.items() if k not in {"accuracy", "macro avg", "weighted avg"}
    ]
    return sorted(per_class, key=lambda r: r["f1"])[:n]


def top_confusions(y_true, y_pred, n: int = 8) -> list[dict]:
    """Most frequent (true intent -> predicted intent) mistakes."""
    pairs = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    return [{"true": t, "predicted": p, "count": c} for (t, p), c in pairs.most_common(n)]


def coverage_at_confidence(confidences, correct, thresholds=(0.5, 0.7, 0.9)) -> list[dict]:
    """If low-confidence messages go to a human, how many are automated and how accurate are they?"""
    confidences, correct = np.asarray(confidences), np.asarray(correct)
    rows = []
    for t in thresholds:
        kept = confidences >= t
        rows.append({
            "threshold": t,
            "automated_share": round(float(kept.mean()), 4),
            "accuracy_on_automated": round(float(correct[kept].mean()), 4) if kept.any() else None,
        })
    return rows
