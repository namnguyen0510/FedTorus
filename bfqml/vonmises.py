"""Von Mises (circular) utilities on the parameter torus.

A von Mises density on one angle is vM(theta; mu, kappa) proportional to
exp(kappa cos(theta - mu)).  It is an exponential family with natural
parameter eta = kappa (cos mu, sin mu) in R^2 and sufficient statistic
u(theta) = (cos theta, sin theta).  Products of von Mises densities are von
Mises with summed natural parameters, and every eta in R^2 is a proper
density.  These two facts give the closed-form, always-proper aggregation
used by FedTorus.
"""
from __future__ import annotations

import numpy as np
from scipy.special import i0e, i1e


def A(kappa):
    """Mean resultant length E[cos(theta - mu)] = I1(kappa)/I0(kappa)."""
    k = np.asarray(kappa, dtype=float)
    out = np.where(k < 1e-8, k / 2.0, i1e(np.maximum(k, 1e-300)) / i0e(np.maximum(k, 1e-300)))
    return out


def A_inv(r, iters: int = 30):
    """Inverse of A by safeguarded Newton iterations (Banerjee et al. start)."""
    r = np.clip(np.asarray(r, dtype=float), 0.0, 1 - 1e-12)
    k = r * (2 - r ** 2) / (1 - r ** 2)
    for _ in range(iters):
        a = A(k)
        dA = 1 - a / np.maximum(k, 1e-12) - a ** 2
        k = np.maximum(k - (a - r) / np.maximum(dA, 1e-12), 0.0)
    return k


def log_i0(kappa):
    k = np.asarray(kappa, dtype=float)
    return np.log(i0e(k)) + k


def nat_to_mu_kappa(eta):
    eta = np.asarray(eta, dtype=float)
    kappa = np.linalg.norm(eta, axis=-1)
    mu = np.arctan2(eta[..., 1], eta[..., 0])
    return mu, kappa


def mu_kappa_to_nat(mu, kappa):
    return np.stack([kappa * np.cos(mu), kappa * np.sin(mu)], axis=-1)


def u(theta):
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def v(theta):
    return np.stack([-np.sin(theta), np.cos(theta)], axis=-1)


def kl(mu1, k1, mu2, k2):
    """KL(vM(mu1,k1) || vM(mu2,k2)), elementwise."""
    return log_i0(k2) - log_i0(k1) + A(k1) * (k1 - k2 * np.cos(mu1 - mu2))


def wrap(theta):
    return (np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi


def circ_dist(a, b):
    return np.abs(wrap(np.asarray(a) - np.asarray(b)))


def sample(mu, kappa, size, rng: np.random.Generator):
    mu = np.asarray(mu, float)
    kappa = np.asarray(kappa, float)
    return mu + rng.vonmises(0.0, np.broadcast_to(kappa, (size,) + kappa.shape))
