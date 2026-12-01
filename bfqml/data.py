"""Datasets: two moons and random (sklearn ``make_classification``), in two
and in multiple dimensions, plus out-of-distribution probes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification, make_moons


@dataclass
class Dataset:
    name: str
    d: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_ood: np.ndarray
    X_server: np.ndarray          # unlabelled pool (only FedBE uses it)
    mean: np.ndarray
    std: np.ndarray


def _random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))


def make_dataset(name: str, d: int, n_train: int, n_test: int, seed: int,
                 moons_noise: float = 0.2, n_server: int = 200) -> Dataset:
    """Generate a standardised binary classification problem.

    moons  : 2D two-moons; for d > 2 the 2D moons are padded with d-2
             Gaussian nuisance coordinates (std 0.5) and rotated by a random
             orthogonal matrix, so the class structure lives on a 2D plane
             embedded in R^d.
    random : ``make_classification`` with d features, max(2, d//2)
             informative ones, two Gaussian clusters per class, 3% label noise.
    """
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test + n_server
    if name == "moons":
        X2, y = make_moons(n_total, noise=moons_noise, random_state=seed)
        X2 = X2 - X2.mean(0)
        if d == 2:
            X = X2
        else:
            Z = rng.normal(0.0, 0.5, size=(n_total, d - 2))
            X = np.concatenate([X2, Z], 1) @ _random_orthogonal(d, rng).T
    elif name == "random":
        n_inf = max(2, d // 2)
        X, y = make_classification(n_samples=n_total, n_features=d, n_informative=n_inf,
                                   n_redundant=0, n_repeated=0, n_classes=2,
                                   n_clusters_per_class=2, class_sep=1.0, flip_y=0.03,
                                   random_state=seed)
    else:
        raise ValueError(name)
    perm = rng.permutation(n_total)
    X, y = X[perm], y[perm].astype(np.float64)
    Xtr, ytr = X[:n_train], y[:n_train]
    Xte, yte = X[n_train:n_train + n_test], y[n_train:n_train + n_test]
    Xsv = X[n_train + n_test:]
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-12
    norm = lambda A: (A - mean) / std
    # OOD probe: Gaussian blob displaced by 3.5 standard deviations along a
    # random direction (outside the support of the training data).
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    X_ood = 3.5 * direction + 0.35 * rng.normal(size=(n_test // 2, d))
    return Dataset(name, d, norm(Xtr), ytr, norm(Xte), yte, X_ood, norm(Xsv), mean, std)
