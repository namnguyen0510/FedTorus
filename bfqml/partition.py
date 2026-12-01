"""Client partitions: IID and Dirichlet label skew (Hsu et al., 2019)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Client:
    X: np.ndarray
    y: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray

    @property
    def n(self) -> int:
        return len(self.y)


def iid_partition(n: int, K: int, rng: np.random.Generator) -> List[np.ndarray]:
    return np.array_split(rng.permutation(n), K)


def dirichlet_partition(y: np.ndarray, K: int, alpha: float, rng: np.random.Generator,
                        min_size: int = 12, max_tries: int = 1000) -> List[np.ndarray]:
    classes = np.unique(y)
    for _ in range(max_tries):
        parts = [[] for _ in range(K)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [rng.permutation(np.array(p)) for p in parts]
    raise RuntimeError("could not satisfy min_size; increase alpha or data size")


def dirichlet_equal_partition(y: np.ndarray, K: int, alpha: float, rng: np.random.Generator) -> List[np.ndarray]:
    """Equal-size label skew: every client holds N/K points whose class
    proportions are drawn from Dir(alpha).  Class pools are sampled without
    replacement; when a pool is exhausted the remaining slots are filled from
    the other class."""
    classes = np.unique(y)
    pools = {c: list(rng.permutation(np.where(y == c)[0])) for c in classes}
    size = len(y) // K
    parts = []
    for k in range(K):
        p = rng.dirichlet(alpha * np.ones(len(classes)))
        want = rng.multinomial(size, p)
        idx = []
        for c, m in zip(classes, want):
            take = min(m, len(pools[c]))
            idx += [pools[c].pop() for _ in range(take)]
        while len(idx) < size:
            c = max(classes, key=lambda cc: len(pools[cc]))
            idx.append(pools[c].pop())
        parts.append(rng.permutation(np.array(idx)))
    return parts


def make_clients(X: np.ndarray, y: np.ndarray, K: int, alpha: float, seed: int,
                 val_frac: float = 0.15) -> List[Client]:
    """alpha = inf gives an IID split, otherwise equal-size Dirichlet label
    skew.  Each client keeps `val_frac` of its data as a private validation
    set (used only for federated tempering)."""
    rng = np.random.default_rng(seed + 7919)
    parts = iid_partition(len(y), K, rng) if np.isinf(alpha) else dirichlet_equal_partition(y, K, alpha, rng)
    clients = []
    for idx in parts:
        nv = max(2, int(round(val_frac * len(idx))))
        v, t = idx[:nv], idx[nv:]
        clients.append(Client(X[t], y[t], X[v], y[v]))
    return clients


def label_skew(clients: List[Client]) -> float:
    """Mean total-variation distance between client and global label rates."""
    ys = np.concatenate([c.y for c in clients])
    g = ys.mean()
    return float(np.mean([abs(c.y.mean() - g) for c in clients]))
