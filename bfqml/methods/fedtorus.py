"""FedTorus: Bayesian federated learning on the parameter torus of a PQC.

Every trainable angle of the circuit lives on the circle, so the parameter
space of a PQC is the torus T^P.  FedTorus represents client and global
posteriors by products of von Mises densities, which gives

  * a closed-form, always-proper product aggregation: natural parameters
    eta = kappa (cos mu, sin mu) simply add;
  * invariance to theta -> theta + 2 pi m (angles reduced modulo 2 pi on
    upload do not change the aggregate);
  * a conflict-aware concentration: |sum_k eta_k| < sum_k |eta_k| whenever
    clients disagree, so disagreement becomes epistemic uncertainty instead of
    being averaged away (a Gaussian product always adds precisions);
  * an exact Bayesian model average for Born-rule readouts: the BMA equals
    the circuit at the circular means with Pauli-Y dephasing (1 - A(kappa))/2
    after every trainable rotation, and on hardware it is estimated without
    extra shots by drawing a fresh posterior sample for every shot.

Round r of FedTorus:
  1. server broadcasts (mu_g, kappa_g) (2P floats);
  2. client k runs E local epochs of Adam from mu_g on its local NLL;
  3. client k evaluates the Born-Bernoulli Fisher of its local data at its
     local mode theta_k on its own device, F_k = sum_n J_n^2 / (1 - f_n^2)
     (parameter-shift compatible; a noisy device yields a smaller F_k), and
     uploads eta_k = (F_k + kappa_min) u(theta_k) (2P floats);
  4. server forms the information-weighted circular mean (client Fisher
     weights shrunk towards data-size weights by `shrink`) and the
     equal-weight circular mean; with `select_val` the clients score both on
     their private validation splits (two scalars each) and the server keeps
     the better one as mu_g (validated aggregation);
  5. kappa_g = <sum_k F_k u(theta_k), u(mu_g)> (projected von Mises resultant).
The predictive is the exact BMA followed by federated calibration: the
posterior scale and a logit temperature are chosen on the clients' private
validation sets (only K scalars per candidate are communicated).

`FedTorusEP` keeps persistent EP/PVI sites with trigonometric Laplace site
updates.  It is retained as an ablation because it was unstable under strong
label skew in our development runs.
"""
from __future__ import annotations

import numpy as np

from .. import vonmises as vm
from ..fl import MixtureOfProducts, PointPredictive, ProductPredictive, dloss_df
from .baselines import FLMethod


def born_fisher(view, theta, X, y):
    """Born-Bernoulli Fisher information sum_n J_n^2 / (1 - f_n^2).

    With finite shots the parameter-shift derivative has known variance
    1/(2 S) and E[J_hat^2] = J^2 + 1/(2 S), so the squared derivative is
    debiased and floored at zero; 1 - f^2 is debiased by the factor S/(S-1)
    and floored, which stops shot noise from inflating the concentration."""
    f, J = view.f_and_jac(theta, X)
    S = getattr(view, "shots", 0) or 0
    if S > 0:
        J2 = np.maximum(J ** 2 - 1.0 / (2 * S), 0.0)
        den = np.maximum((1 - f ** 2) * S / max(S - 1, 1), 0.05)
    else:
        J2, den = J ** 2, np.maximum(1 - f ** 2, 1e-4)
    F = (J2 / den[:, None]).sum(0)
    G = -(dloss_df(f, y)[:, None] * J).sum(0)
    return F, G


def born_fisher_blocks(view, theta, X, y, b):
    """Block-diagonal Born-Bernoulli Fisher, one b x b block per group of b
    consecutive angles (b = 2n is one circuit layer).  Only the diagonal is
    biased by shot noise (independent shots per derivative), so only the
    diagonal is debiased.  Returns the diagonal and the list of blocks."""
    f, J = view.f_and_jac(theta, X)
    S = getattr(view, "shots", 0) or 0
    den = np.maximum((1 - f ** 2) * S / max(S - 1, 1), 0.05) if S > 0 else np.maximum(1 - f ** 2, 1e-4)
    Jw = J / np.sqrt(den)[:, None]
    blocks = []
    for s0 in range(0, J.shape[1], b):
        B = Jw[:, s0:s0 + b]
        M = B.T @ B
        if S > 0:
            M[np.diag_indices_from(M)] = np.maximum(np.diag(M) - (1.0 / (2 * S * den)).sum(), 0.0)
        blocks.append(M)
    return np.concatenate([np.diag(M) for M in blocks]), blocks


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class FedTorus(FLMethod):
    name = "FedTorus"
    bayesian = True
    predictive_kind = "bma"

    def __init__(self, model, clients, cfg, data=None, family: str = "vm", name: str = None):
        super().__init__(model, clients, cfg, data)
        if name is not None:
            self.name = name
            self.hp = dict(cfg.hp.get(name, cfg.hp.get("FedTorus", {})))
        self.family = family
        self.kappa = np.zeros(model.P)
        self.comm_up = 2 * model.P
        self.comm_down = 2 * model.P
        if self.hp.get("select_val", False):      # second candidate down, two validation scores up
            self.comm_up += 2
            self.comm_down += model.P
        self.history_kappa = []

    def round(self, r):
        hp = self.hp
        gamma, kmin = hp.get("gamma", 1.0), hp.get("kappa_min", 1e-3)
        mu_g, k_g = self.theta.copy(), self.kappa.copy()
        lam = hp.get("prior_lam", 0.0)
        reg = None
        if lam > 0 and r > 1:      # periodic Bayesian prior: lam * kappa_g/N * (1 - cos(theta - mu_g))
            def reg(th, mu_g=mu_g, k_g=k_g):
                return lam * (k_g / self.N) * np.sin(th - mu_g)
        thetas, Fs = [], []
        at_global = hp.get("fisher_at", "local") == "global"
        perturb = None
        if hp.get("posterior_train", False) and r > 1:
            # BMA-consistent local training: gradients evaluated at angles drawn
            # from the current global posterior (equivalently, under the
            # dephasing channel that the BMA applies at prediction time)
            kap = np.maximum(k_g * hp.get("train_scale", 1.0), hp.get("train_kappa_floor", 20.0))

            def perturb(kap=kap):
                return self.rng.vonmises(0.0, kap)
        block = hp.get("posterior", "diag") == "block"
        bsize = int(hp.get("block_size", 2 * self.model.n))
        Fblocks = []
        for k in range(self.K):
            th = self.local(k, mu_g, reg_grad=reg, perturb=perturb)
            if block:
                F, Bk = born_fisher_blocks(self.cm(k), th, self.clients[k].X, self.clients[k].y, bsize)
                Fblocks.append(Bk)
            else:
                F, _ = born_fisher(self.cm(k), mu_g if (at_global and r > 1) else th, self.clients[k].X,
                                   self.clients[k].y)
            self.cost.grad += self.clients[k].n
            thetas.append(th)
            Fs.append(F + kmin)
        thetas, Fs = np.array(thetas), np.array(Fs)
        ema = hp.get("ema", 0.0)
        if ema > 0:                       # online (exponentially averaged) client precisions
            if getattr(self, "F_ema", None) is None:
                self.F_ema = Fs.copy()
            self.F_ema = ema * self.F_ema + (1 - ema) * Fs
            Fs = self.F_ema
        beta = hp.get("shrink", 0.0)
        if hp.get("weighting", "param") == "client":
            # client-level information weights: one scalar per client (its mean per-sample
            # Born-Fisher relative to the federation), so models are averaged coherently
            per = Fs.sum(1) / self.nk
            rel = per / (self.w * per).sum()
            wts = np.repeat((self.w * ((1 - beta) * rel + beta))[:, None], Fs.shape[1], 1)
        elif beta > 0:                    # shrink per-sample client precision towards the federation mean
            per = Fs / self.nk[:, None]
            mean_per = (self.w[:, None] * per).sum(0, keepdims=True)
            wts = self.w[:, None] * ((1 - beta) * per / mean_per + beta)
        else:
            wts = Fs if gamma == 1.0 else self.w[:, None] * Fs ** gamma
        if self.family == "vm":
            U = vm.u(thetas)
            z = (self.w[:, None, None] * U).sum(0)
            mean_eq = np.arctan2(z[:, 1], z[:, 0])                 # equal-weight circular mean
            if block:
                self.theta = self._block_aggregate(thetas, Fblocks, bsize, beta, mean_eq)
            else:
                eta_mean = (wts[:, :, None] * U).sum(0)
                self.theta = np.arctan2(eta_mean[:, 1], eta_mean[:, 0])
            if hp.get("select_val", False):
                self.theta = self._validated(self.theta, mean_eq)
            eta_post = (Fs[:, :, None] * U).sum(0)
            gam = hp.get("server_mom", 0.0)
            if gam > 0:                       # circular heavy-ball server step on the torus
                g = _wrap(self.theta - mu_g)
                ms = hp.get("mom_scale", "none")
                if ms == "agree":             # damp angles on which the clients disagree
                    g = g * np.linalg.norm(z, axis=-1)
                elif ms == "kappa":           # larger steps where the posterior is uncertain
                    kk = np.maximum((eta_post * vm.u(self.theta)).sum(-1), kmin)
                    g = g * np.clip(np.sqrt(np.median(kk) / kk), 0.25, 4.0)
                self.mom_v = gam * getattr(self, "mom_v", np.zeros_like(g)) + g
                self.theta = _wrap(mu_g + hp.get("server_lr", 1.0) * self.mom_v)
            self.kappa = np.maximum((eta_post * vm.u(self.theta)).sum(-1), kmin)
        else:   # Euclidean (Gaussian) ablation: precision-weighted mean, precisions add
            self.theta = (wts * thetas).sum(0) / wts.sum(0)
            if hp.get("select_val", False):
                self.theta = self._validated(self.theta, (self.w[:, None] * thetas).sum(0))
            self.kappa = Fs.sum(0)
        self.history_kappa.append(self.kappa.copy())
        self.states = getattr(self, "states", []) + [(self.theta.copy(), self.kappa.copy())]

    def _block_aggregate(self, thetas, Fblocks, b, beta, start, iters=3):
        """Circular Gauss-Newton product of block-diagonal Laplace posteriors.
        Per-sample block Fisher matrices are normalised per block and shrunk
        towards data-size weights, then mu solves sum_k A_k wrap(theta_k - mu) = 0
        on the torus, starting from the equal-weight circular mean."""
        K, P = thetas.shape
        mu = start.copy()
        for j in range(len(Fblocks[0])):
            sl = slice(j * b, min((j + 1) * b, P))
            per = [Fblocks[k][j] / self.nk[k] for k in range(K)]
            m = sum(self.w[k] * np.trace(per[k]) for k in range(K)) / per[0].shape[0] + 1e-12
            eye = np.eye(per[0].shape[0])
            A = [self.w[k] * ((1 - beta) * per[k] / m + beta * eye) for k in range(K)]
            H = sum(A) + 1e-6 * eye
            for _ in range(iters):
                g = sum(A[k] @ _wrap(thetas[k, sl] - mu[sl]) for k in range(K))
                mu[sl] = _wrap(mu[sl] + np.linalg.solve(H, g))
        return mu

    def _validated(self, cand, alt):
        """Validated aggregation.  Every client scores the information-weighted
        aggregate and the equal-weight aggregate on its private validation split,
        on its own device, and returns two log-likelihood sums.  The server keeps
        the candidate with the higher pooled validation likelihood.  This guards
        against the incoherent models that per-angle weighting can produce when
        clients disagree under label skew."""
        from .. import metrics as M
        scores = []
        for th in (cand, alt):
            tot = 0.0
            for k, c in enumerate(self.clients):
                v = self.cm(k)
                if v is self.model:
                    p = self.model.prob(th, c.X_val)
                else:
                    f, _ = v.f_and_jac(th, c.X_val)
                    p = np.clip((1 - f) / 2, 0.0, 1.0)
                tot += M.nll(p, c.y_val) * len(c.y_val)
                self.cost.fwd += len(c.y_val)
            scores.append(tot)
        self.select_history = getattr(self, "select_history", []) + [int(scores[1] < scores[0])]
        return alt if scores[1] < scores[0] else cand

    def predictive(self, scale: float = 1.0):
        R_e = int(self.hp.get("temporal", 0))
        if R_e > 1 and len(getattr(self, "states", [])) >= 2:
            comps = []
            for th, ka in self.states[-R_e:]:
                comps.append(ProductPredictive("vm", th, ka * scale) if self.family == "vm"
                             else ProductPredictive("gauss", th, 1.0 / np.sqrt(ka * scale)))
            return MixtureOfProducts(comps)
        if self.family == "vm":
            return ProductPredictive("vm", self.theta, self.kappa * scale)
        return ProductPredictive("gauss", self.theta, 1.0 / np.sqrt(self.kappa * scale))

    def predictive_candidates(self):
        if self.hp.get("only_point", False):
            return {"point": PointPredictive(self.theta)}
        c = {f"s={s}": self.predictive(s) for s in self.hp.get("scales", [1.0, 4.0, 16.0])}
        c["point"] = PointPredictive(self.theta)
        return c


class FedTorusEP(FLMethod):
    """Ablation: persistent von Mises EP sites with trigonometric Laplace
    updates tau_new = F u(theta*) + G v(theta*), damping delta."""
    name = "FedTorus-EP"
    bayesian = True
    predictive_kind = "bma"

    def __init__(self, model, clients, cfg, data=None):
        super().__init__(model, clients, cfg, data)
        P = model.P
        self.delta = self.hp.get("damping", 0.5)
        self.eta0 = vm.mu_kappa_to_nat(self.theta, np.full(P, self.hp.get("kappa0", 0.0)))
        self.tau = np.zeros((self.K, P, 2))
        self.eta = self.eta0.copy()
        self.kappa = np.zeros(P)
        self.comm_up = 2 * P
        self.comm_down = 2 * P

    def round(self, r):
        mu, kap = vm.nat_to_mu_kappa(self.eta)
        mu_g = np.where(kap > 1e-12, mu, self.theta)
        for k in range(self.K):
            cav, nk = self.eta - self.tau[k], self.clients[k].n

            def reg(th, cav=cav, nk=nk):
                return (cav[:, 0] * np.sin(th) - cav[:, 1] * np.cos(th)) / nk
            th = self.local(k, mu_g, reg_grad=reg)
            F, G = born_fisher(self.cm(k), th, self.clients[k].X, self.clients[k].y)
            self.cost.grad += nk
            tau_new = F[:, None] * vm.u(th) + G[:, None] * vm.v(th)
            self.tau[k] = (1 - self.delta) * self.tau[k] + self.delta * tau_new
        self.eta = self.eta0 + self.tau.sum(0)
        mu, kap = vm.nat_to_mu_kappa(self.eta)
        self.theta = np.where(kap > 1e-12, mu, self.theta)
        self.kappa = kap

    def predictive(self, scale: float = 1.0):
        return ProductPredictive("vm", self.theta, np.maximum(self.kappa, 1e-6) * scale)

    def predictive_candidates(self):
        c = {f"s={s}": self.predictive(s) for s in [1.0, 4.0, 16.0]}
        c["point"] = PointPredictive(self.theta)
        return c


class Ensemble:
    """M independent federated runs from different initialisations, combined
    into one mixture predictive.  On hardware the mixture costs no extra shots
    with per-shot sampling of (member, angles); classically it costs M
    forward passes.  Training cost and communication are M times larger."""
    bayesian = True

    def __init__(self, factory, M: int, cfg, name: str):
        self.members = [factory(cfg.seed * 1000 + 17 * i) for i in range(M)]
        self.name = name
        m0 = self.members[0]
        self.model, self.K = m0.model, m0.K
        self.comm_up = M * m0.comm_up
        self.comm_down = M * m0.comm_down

    @property
    def cost(self):
        from ..fl import CostCounter
        c = CostCounter()
        c.fwd = sum(m.cost.fwd for m in self.members)
        c.grad = sum(m.cost.grad for m in self.members)
        return c

    def round(self, r):
        for m in self.members:
            m.round(r)

    def _mix(self, preds):
        from ..fl import MixtureOfProducts, MixturePredictive, ProductPredictive
        comps = []
        for p in preds:
            comps += list(p.comps) if isinstance(p, MixtureOfProducts) else [p]
        if all(isinstance(c, PointPredictive) for c in comps):
            return MixturePredictive(np.array([c.theta for c in comps]))
        if all(isinstance(c, ProductPredictive) for c in comps):
            return MixtureOfProducts(comps)
        raise ValueError("mixed predictive types")

    def predictive(self):
        return self._mix([m.predictive() for m in self.members])

    def predictive_candidates(self):
        if not hasattr(self.members[0], "predictive_candidates"):
            return {"default": self.predictive()}
        keys = self.members[0].predictive_candidates().keys()
        return {k: self._mix([m.predictive_candidates()[k] for m in self.members]) for k in keys}
