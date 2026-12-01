"""Predictive-quality metrics for binary classifiers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

CLIP = 1e-4


def _clip(p):
    return np.clip(p, CLIP, 1 - CLIP)


def accuracy(p1, y):
    return float(np.mean((p1 >= 0.5) == (y >= 0.5)))


def nll(p1, y):
    p = _clip(p1)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p1, y):
    return float(np.mean((p1 - y) ** 2))


def ece(p1, y, n_bins: int = 15):
    conf = np.maximum(p1, 1 - p1)
    pred = (p1 >= 0.5).astype(float)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def entropy(p1):
    p = _clip(p1)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def mutual_information(p_samples):
    """Epistemic uncertainty I[y; theta | x] from per-sample probabilities (S, N)."""
    return entropy(p_samples.mean(0)) - entropy(p_samples).mean(0)


def misclassification_auroc(p1, y):
    err = ((p1 >= 0.5) != (y >= 0.5)).astype(int)
    if err.min() == err.max():
        return float("nan")
    return float(roc_auc_score(err, entropy(p1)))


def ood_auroc(score_in, score_out):
    lab = np.concatenate([np.zeros(len(score_in)), np.ones(len(score_out))])
    return float(roc_auc_score(lab, np.concatenate([score_in, score_out])))


def summarise(p1, y):
    return {"acc": accuracy(p1, y), "nll": nll(p1, y), "ece": ece(p1, y), "brier": brier(p1, y),
            "auroc_err": misclassification_auroc(p1, y)}
