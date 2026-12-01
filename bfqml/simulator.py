"""JAX simulators for compiled RY/CZ programmes.

Three execution modes share one compiled :class:`~bfqml.circuits.Program`:

* ``statevector``   exact pure-state simulation (real amplitudes), used for
  training, point predictions, per-sample Jacobians and Monte Carlo
  posterior averages;
* ``dephased``      exact density-matrix simulation of the circuit in which
  every trainable rotation ``RY(phi_k)`` is replaced by the channel
  ``E_{theta ~ q_k}[RY(phi_k) . RY(phi_k)^T]``.  For any product posterior
  this channel is ``RY(mu_k)`` followed by Pauli-Y dephasing with
  probability ``(1 - a_k)/2``, where ``a_k = |E e^{i theta_k}|`` is the mean
  resultant length.  The Born readout of this circuit is the exact Bayesian
  model average (Proposition 2 of the paper);
* ``shots``         binomial emulation of finite-shot estimators, including
  the per-shot posterior sampling estimator.

All public functions process the data in fixed-size chunks so that XLA
compiles each kernel only once.
"""
from __future__ import annotations

import os
from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from .circuits import DiagOp, Program, RYOp, compile_circuit, reuploading_circuit

EPS = 1e-6


def _bits(n: int) -> np.ndarray:
    idx = np.arange(2 ** n)
    return (idx[:, None] >> np.arange(n)[None, :]) & 1


class QModel:
    """Born-rule binary classifier.

    readout="z0":     p(y=1|x,theta) = P(qubit 0 is measured in |1>)
    readout="parity": p(y=1|x,theta) = P(parity of all measured bits is odd)
    readout="maj3":   p(y=1|x,theta) = P(at least two of qubits 0, 1, 2 are
                      measured in |1>)  (used for every experiment with n >= 3)
    readout="majall": majority of all qubits, ties broken by qubit 0
    Every readout is a projector Pi on the measured bitstrings, so
    p = Tr[Pi rho] is linear in the output state, which keeps the Bayesian
    model average exact under the dephasing identity."""

    def __init__(self, n_qubits: int, n_layers: int, n_features: int, input_scale: float = 1.0,
                 chunk: Optional[int] = None, dtype=jnp.float32, readout: str = "z0"):
        self.readout = readout
        self.qc, self.x_params, self.theta_params = reuploading_circuit(n_qubits, n_layers, n_features, input_scale)
        self.prog: Program = compile_circuit(self.qc, self.x_params, self.theta_params)
        self.n, self.L, self.d = n_qubits, n_layers, n_features
        self.P = self.prog.n_params
        self.dim = 2 ** n_qubits
        self.dtype = dtype
        if chunk is None:
            chunk = 512 if n_qubits <= 8 else (128 if n_qubits <= 12 else 32)
        self.chunk = chunk
        self._prepare()
        self._build()

    # ------------------------------------------------------------------ setup
    def _prepare(self):
        n, bits = self.n, _bits(self.n)
        ry = [o for o in self.prog.ops if isinstance(o, RYOp)]
        self.ry_qubit = [o.qubit for o in ry]
        self.ry_xi = np.array([max(o.x_index, 0) for o in ry])
        self.ry_xc = np.array([o.x_coef if o.x_index >= 0 else 0.0 for o in ry], dtype=np.float32)
        self.ry_ti = np.array([max(o.theta_index, 0) for o in ry])
        self.ry_tc = np.array([o.theta_coef if o.theta_index >= 0 else 0.0 for o in ry], dtype=np.float32)
        self.ry_has_t = np.array([o.theta_index >= 0 for o in ry])
        self.ry_c0 = np.array([o.const for o in ry], dtype=np.float32)
        if np.any(self.ry_has_t & (np.abs(self.ry_tc - 1.0) > 1e-12)):
            raise ValueError("dephasing identity implemented for unit theta coefficients")
        self.sched = []          # ("ry", k) or ("diag", sign)
        k = 0
        for o in self.prog.ops:
            if isinstance(o, RYOp):
                self.sched.append(("ry", k))
                k += 1
            else:
                sign = np.ones(self.dim, dtype=np.float32)
                for (a, b) in o.pairs:
                    sign *= (1 - 2 * (bits[:, a] & bits[:, b])).astype(np.float32)
                self.sched.append(("diag", jnp.asarray(sign, dtype=self.dtype)))
        if self.readout == "z0":
            z = 1 - 2 * bits[:, self.prog.readout_qubit]
        elif self.readout == "parity":       # label = parity of all measured bits
            z = 1 - 2 * (bits.sum(1) % 2)
        elif self.readout == "maj3":         # label = majority vote of qubits 0, 1, 2
            z = 1 - 2 * (bits[:, :3].sum(1) >= 2)
        elif self.readout == "majall":       # majority of all qubits, ties broken by qubit 0
            pc = bits.sum(1)
            z = 1 - 2 * np.where(2 * pc == n, bits[:, 0], (2 * pc > n).astype(int))
        else:
            raise ValueError(self.readout)
        self.zread = jnp.asarray(z.astype(np.float32), dtype=self.dtype)

    def _angles(self, theta, x):
        xs = jnp.asarray(x)[self.ry_xi] * self.ry_xc
        th = jnp.where(self.ry_has_t, theta[self.ry_ti], 0.0)
        return self.ry_c0 + xs + th

    # ----------------------------------------------------------- kernels
    @staticmethod
    def _ry_vec(psi, q, phi, n):
        c, s = jnp.cos(phi / 2), jnp.sin(phi / 2)
        v = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q)
        v0, v1 = v[:, 0, :], v[:, 1, :]
        return jnp.stack([c * v0 - s * v1, s * v0 + c * v1], axis=1).reshape(-1)

    @staticmethod
    def _j_vec(psi, q, n):
        """J = [[0,-1],[1,0]] = RY(pi) acting on qubit q of a state vector."""
        v = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q)
        return jnp.stack([-v[:, 1, :], v[:, 0, :]], axis=1).reshape(-1)

    @staticmethod
    def _j_rows(m, q, n):
        dim = 2 ** n
        v = m.reshape(2 ** (n - 1 - q), 2, 2 ** q * dim)
        return jnp.stack([-v[:, 1, :], v[:, 0, :]], axis=1).reshape(dim, dim)

    @staticmethod
    def _j_cols(m, q, n):
        dim = 2 ** n
        v = m.reshape(dim * 2 ** (n - 1 - q), 2, 2 ** q)
        return jnp.stack([-v[:, 1, :], v[:, 0, :]], axis=1).reshape(dim, dim)

    def _sv_single(self, theta, x):
        n = self.n
        phi = self._angles(theta, x)
        psi = jnp.zeros(self.dim, dtype=self.dtype).at[0].set(1.0)
        for kind, arg in self.sched:
            if kind == "ry":
                psi = self._ry_vec(psi, self.ry_qubit[arg], phi[arg], n)
            else:
                psi = psi * arg
        return jnp.sum(psi * psi * self.zread)            # <Z_r>

    def _fj_single(self, theta, x):
        """Adjoint differentiation: <Z_r> and d<Z_r>/dtheta with O(1) memory.

        For RY(phi) = cI + sJ one has dRY/dphi = J RY(phi) / 2, hence
        df/dphi_k = lambda_k^T J psi_k with lambda_k = U_{>k}^T Z psi_G.
        """
        n = self.n
        phi = self._angles(theta, x)
        psi = jnp.zeros(self.dim, dtype=self.dtype).at[0].set(1.0)
        for kind, arg in self.sched:
            if kind == "ry":
                psi = self._ry_vec(psi, self.ry_qubit[arg], phi[arg], n)
            else:
                psi = psi * arg
            psi = jax.lax.optimization_barrier(psi)
        f = jnp.sum(psi * psi * self.zread)
        lam = psi * self.zread
        gphi = [None] * len(self.ry_qubit)
        for kind, arg in reversed(self.sched):
            if kind == "ry":
                q = self.ry_qubit[arg]
                gphi[arg] = jnp.dot(lam, self._j_vec(psi, q, n))
                psi = self._ry_vec(psi, q, -phi[arg], n)
                lam = self._ry_vec(lam, q, -phi[arg], n)
            else:
                psi = psi * arg
                lam = lam * arg
            psi, lam = jax.lax.optimization_barrier((psi, lam))
        gphi = jnp.stack(gphi)
        jac = jnp.zeros(self.P, dtype=self.dtype).at[self.ry_ti].add(jnp.where(self.ry_has_t, gphi, 0.0))
        return f, jac

    def _dm_single(self, mu, a, x):
        """Exact Bayesian model average for a product posterior with
        circular means ``mu`` and mean resultant lengths ``a``."""
        n = self.n
        phi = self._angles(mu, x)
        aa = jnp.where(self.ry_has_t, a[self.ry_ti], 1.0)
        rho = jnp.zeros((self.dim, self.dim), dtype=self.dtype).at[0, 0].set(1.0)
        for kind, arg in self.sched:
            if kind == "ry":
                q, m, r = self.ry_qubit[arg], phi[arg], aa[arg]
                c2 = (1 + r * jnp.cos(m)) / 2
                s2 = (1 - r * jnp.cos(m)) / 2
                cs = r * jnp.sin(m) / 2
                A = self._j_rows(rho, q, n)       # J rho
                B = self._j_cols(rho, q, n)       # rho J^T
                C = self._j_cols(A, q, n)         # J rho J^T
                rho = c2 * rho + cs * (A + B) + s2 * C
            else:
                rho = rho * jnp.outer(arg, arg)
            rho = jax.lax.optimization_barrier(rho)   # stop cross-gate fusion/recomputation
        return jnp.sum(jnp.diagonal(rho) * self.zread)

    def _dm_device_single(self, theta, a_dev, x):
        """Expectation value on a noisy device: Pauli-Y dephasing with mean
        resultant length a_dev after *every* RY gate (data and trainable)."""
        n = self.n
        phi = self._angles(theta, x)
        rho = jnp.zeros((self.dim, self.dim), dtype=self.dtype).at[0, 0].set(1.0)
        for kind, arg in self.sched:
            if kind == "ry":
                q, m = self.ry_qubit[arg], phi[arg]
                c2 = (1 + a_dev * jnp.cos(m)) / 2
                s2 = (1 - a_dev * jnp.cos(m)) / 2
                cs = a_dev * jnp.sin(m) / 2
                A = self._j_rows(rho, q, n)
                B = self._j_cols(rho, q, n)
                C = self._j_cols(A, q, n)
                rho = c2 * rho + cs * (A + B) + s2 * C
            else:
                rho = rho * jnp.outer(arg, arg)
            rho = jax.lax.optimization_barrier(rho)
        return jnp.sum(jnp.diagonal(rho) * self.zread)

    def _build(self):
        sv = self._sv_single
        f_batch = jax.vmap(sv, in_axes=(None, 0))
        self._f = jax.jit(f_batch)
        fj_batch = jax.vmap(self._fj_single, in_axes=(None, 0))

        def nll(theta, X, y, w):
            f, jac = fj_batch(theta, X)
            p1 = jnp.clip((1 - f) / 2, EPS, 1 - EPS)
            l = -(y * jnp.log(p1) + (1 - y) * jnp.log(1 - p1))
            inside = ((1 - f) / 2 > EPS) & ((1 - f) / 2 < 1 - EPS)
            dl_df = jnp.where(inside, 0.5 * (y / p1 - (1 - y) / (1 - p1)), 0.0)
            g = jnp.sum((w * dl_df)[:, None] * jac, axis=0)
            return jnp.sum(w * l), g, f, jac

        self._nll_grad = jax.jit(nll)
        self._f_jac = jax.jit(fj_batch)
        self._f_jac_autodiff = jax.jit(jax.vmap(jax.value_and_grad(sv), in_axes=(None, 0)))
        self._dm = jax.jit(jax.vmap(self._dm_single, in_axes=(None, None, 0)))
        self._mc = jax.jit(jax.vmap(f_batch, in_axes=(0, None)))
        self._dev_fj = jax.jit(jax.vmap(jax.value_and_grad(self._dm_device_single), in_axes=(None, None, 0)))

    # ------------------------------------------------------------ helpers
    def _chunks(self, X, size):
        N = X.shape[0]
        for s in range(0, N, size):
            xb = X[s:s + size]
            m = xb.shape[0]
            if m < size:
                xb = np.concatenate([xb, np.zeros((size - m, X.shape[1]), dtype=X.dtype)], 0)
            yield s, m, xb

    # ------------------------------------------------------------ public API
    def expval(self, theta, X):
        """<Z_r>(x; theta) for each row of X (point parameters)."""
        X = np.asarray(X, np.float32)
        out = np.empty(X.shape[0], np.float64)
        th = jnp.asarray(theta, self.dtype)
        for s, m, xb in self._chunks(X, self.chunk):
            out[s:s + m] = np.asarray(self._f(th, xb))[:m]
        return out

    def prob(self, theta, X):
        return np.clip((1 - self.expval(theta, X)) / 2, 0.0, 1.0)

    def prob_bma_exact(self, mu, a, X, chunk=None):
        """Exact BMA probability via the dephased density-matrix circuit."""
        X = np.asarray(X, np.float32)
        size = chunk or (256 if self.n <= 6 else 64 if self.n <= 8 else 8)
        out = np.empty(X.shape[0], np.float64)
        mu_j, a_j = jnp.asarray(mu, self.dtype), jnp.asarray(a, self.dtype)
        for s, m, xb in self._chunks(X, size):
            out[s:s + m] = np.asarray(self._dm(mu_j, a_j, xb))[:m]
        return np.clip((1 - out) / 2, 0.0, 1.0)

    def prob_samples(self, thetas, X):
        """Per-sample probabilities, shape (S, N), for a set of parameter samples."""
        X = np.asarray(X, np.float32)
        thetas = np.asarray(thetas, np.float32)
        S = thetas.shape[0]
        out = np.empty((S, X.shape[0]), np.float64)
        size = max(1, self.chunk // max(1, min(S, 8)))
        size = min(size, X.shape[0]) if X.shape[0] > 0 else 1
        sb = 8 if self.n >= 12 else S
        for s0 in range(0, S, sb):
            th = jnp.asarray(thetas[s0:s0 + sb])
            for s, m, xb in self._chunks(X, size):
                out[s0:s0 + th.shape[0], s:s + m] = np.asarray(self._mc(th, xb))[:, :m]
        return np.clip((1 - out) / 2, 0.0, 1.0)

    def nll_and_grad(self, theta, X, y, w=None, return_jac=False):
        """Sum of (weighted) NLL over the batch and its gradient (adjoint
        differentiation).  The batch must already have the training batch
        size (pad with w=0) to avoid recompilation."""
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float32)
        w = np.ones(len(y), np.float32) if w is None else np.asarray(w, np.float32)
        val, g, f, jac = self._nll_grad(jnp.asarray(theta, self.dtype), X, y, w)
        if return_jac:
            return float(val), np.asarray(g, np.float64), np.asarray(f, np.float64), np.asarray(jac, np.float64)
        return float(val), np.asarray(g, np.float64), np.asarray(f, np.float64)

    def f_and_jac(self, theta, X):
        """Per-sample expectation values f (N,) and Jacobian df/dtheta (N, P)."""
        X = np.asarray(X, np.float32)
        th = jnp.asarray(theta, self.dtype)
        size = self.chunk if self.n <= 8 else max(8, self.chunk // 2)
        F = np.empty(X.shape[0])
        J = np.empty((X.shape[0], self.P))
        for s, m, xb in self._chunks(X, size):
            f, j = self._f_jac(th, xb)
            F[s:s + m] = np.asarray(f)[:m]
            J[s:s + m] = np.asarray(j)[:m]
        return F, J


# ---------------------------------------------------------------------------
# client-side views: noisy devices and finite-shot gradient estimators
# ---------------------------------------------------------------------------

class ClientView:
    """What a client's quantum device returns during training.

    p_dev  : Pauli-Y dephasing probability after every RY gate of the client
             device (heterogeneous hardware noise); exact density matrix.
    shots  : if > 0, expectation values and parameter-shift derivatives are
             replaced by finite-shot estimates (Gaussian approximation of the
             binomial noise: Var f = (1 - f^2)/shots, Var df = 1/(2 shots)).
    Evaluation of the global model always uses the ideal device."""

    def __init__(self, model: "QModel", p_dev: float = 0.0, shots: int = 0, seed: int = 0):
        self.m, self.p_dev, self.shots = model, float(p_dev), int(shots)
        self.a_dev = 1.0 - 2.0 * self.p_dev
        self.rng = np.random.default_rng(seed)
        self.P, self.n = model.P, model.n

    def _fj(self, theta, X):
        if self.p_dev > 0:
            f, J = self.m._dev_fj(jnp.asarray(theta, self.m.dtype), jnp.asarray(self.a_dev, self.m.dtype),
                                  jnp.asarray(X, np.float32))
            f, J = np.asarray(f, np.float64), np.asarray(J, np.float64)
        else:
            f, J = self.m.f_and_jac(theta, X)
        if self.shots > 0:
            f = np.clip(f + self.rng.normal(size=f.shape) * np.sqrt(np.maximum(1 - f ** 2, 0) / self.shots), -1, 1)
            J = J + self.rng.normal(size=J.shape) * np.sqrt(1.0 / (2 * self.shots))
        return f, J

    def f_and_jac(self, theta, X):
        return self._fj(theta, np.asarray(X, np.float32))

    def nll_and_grad(self, theta, X, y, w=None, return_jac=False):
        if self.p_dev == 0 and self.shots == 0:
            return self.m.nll_and_grad(theta, X, y, w, return_jac)
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float64)
        w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
        f, J = self._fj(theta, X)
        p1 = np.clip((1 - f) / 2, EPS, 1 - EPS)
        l = -(y * np.log(p1) + (1 - y) * np.log(1 - p1))
        dl = 0.5 * (y / p1 - (1 - y) / (1 - p1))
        g = ((w * dl)[:, None] * J).sum(0)
        if return_jac:
            return float((w * l).sum()), g, f, J
        return float((w * l).sum()), g, f

    # ideal-device passthroughs used for evaluation
    def __getattr__(self, item):
        return getattr(self.m, item)


# ---------------------------------------------------------------------------
# finite-shot estimators
# ---------------------------------------------------------------------------

def shots_point(p1: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Estimate p(y=1|x) from `shots` Born samples of a single circuit."""
    return rng.binomial(shots, np.clip(p1, 0, 1)) / shots


def shots_per_shot_posterior(p1_bma: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Per-shot posterior sampling: each shot uses a fresh posterior draw.
    The outcomes are i.i.d. Bernoulli(p_BMA), so the estimator is
    Binomial(shots, p_BMA)/shots exactly (no extra circuit executions)."""
    return rng.binomial(shots, np.clip(p1_bma, 0, 1)) / shots


def shots_mc_bma(p1_samples: np.ndarray, shots_total: int, rng: np.random.Generator) -> np.ndarray:
    """Classical Monte Carlo BMA: S parameter samples, shots_total/S shots each."""
    S = p1_samples.shape[0]
    per = max(1, shots_total // S)
    est = rng.binomial(per, np.clip(p1_samples, 0, 1)) / per
    return est.mean(0)
