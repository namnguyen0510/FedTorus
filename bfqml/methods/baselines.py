"""Existing federated methods adapted to parameterised quantum circuits.

Every method shares the same circuit, Born likelihood, initialisation,
local optimiser (Adam), number of local epochs and batch size.  Method
specific choices follow the original papers; adaptations needed for PQCs are
stated in each docstring.
"""
from __future__ import annotations

import numpy as np

from ..fl import (Adam, CostCounter, FLConfig, MixturePredictive, PointPredictive,
                  ProductPredictive, dloss_df, local_adam, minibatches)


def softplus(x):
    return np.logaddexp(0.0, x)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class FLMethod:
    name = "base"
    bayesian = False
    predictive_kind = "point"

    def __init__(self, model, clients, cfg: FLConfig, data=None):
        self.model, self.clients, self.cfg, self.data = model, clients, cfg, data
        self.K = len(clients)
        self.nk = np.array([c.n for c in clients], float)
        self.w = self.nk / self.nk.sum()
        self.N = float(self.nk.sum())
        self.theta = np.random.default_rng(cfg.seed).normal(0.0, cfg.init_std, model.P)
        self.rng = np.random.default_rng(cfg.seed + 101)
        self.cost = CostCounter()
        self.comm_up = model.P          # floats per client per round
        self.comm_down = model.P
        self.hp = dict(cfg.hp.get(self.name, {}))
        self.views = [model] * self.K       # per-client device views (noise / shots)
        self.wrap = bool(cfg.hp.get("_wrap_upload", False))   # angles reduced mod 2*pi on upload

    def cm(self, k):
        return self.views[k]

    def upload(self, theta):
        """Communication model: optionally the client transmits angles reduced
        to [-pi, pi) (e.g. fixed-point angle encodings or firmware wrapping)."""
        return (theta + np.pi) % (2 * np.pi) - np.pi if self.wrap else theta

    def predictive(self):
        return PointPredictive(self.theta)

    def local(self, k, theta0, reg_grad=None, hook=None, epochs=None, perturb=None):
        c = self.cfg
        th = local_adam(self.views[k], theta0, self.clients[k], epochs or c.local_epochs, c.batch, c.lr,
                        self.rng, self.cost, reg_grad=reg_grad, hook=hook, perturb=perturb)
        return self.upload(th)


# ---------------------------------------------------------------------------
class FedAvg(FLMethod):
    """FedAvg [McMahan et al., 2017]; the standard QFL aggregator
    [Chen and Yoo, 2021; Huang et al., 2022]."""
    name = "FedAvg"

    def round(self, r):
        thetas = [self.local(k, self.theta) for k in range(self.K)]
        self.theta = np.sum(self.w[:, None] * np.array(thetas), 0)


class FedAvgM(FLMethod):
    """FedAvg with server momentum [Hsu et al., 2019]:
    v <- gamma v + (theta_avg - theta), theta <- theta + v."""
    name = "FedAvgM"

    def round(self, r):
        old = self.theta.copy()
        thetas = [self.local(k, old) for k in range(self.K)]
        avg = np.sum(self.w[:, None] * np.array(thetas), 0)
        self.mom_v = self.hp.get("server_mom", 0.5) * getattr(self, "mom_v", np.zeros_like(old)) + (avg - old)
        self.theta = old + self.hp.get("server_lr", 1.0) * self.mom_v


class FedProx(FLMethod):
    """FedProx [Li et al., 2020]: proximal term (mu/2)||theta - theta_g||^2."""
    name = "FedProx"

    def round(self, r):
        mu, tg = self.hp.get("mu", 0.01), self.theta.copy()
        thetas = [self.local(k, tg, reg_grad=lambda th: mu * (th - tg)) for k in range(self.K)]
        self.theta = np.sum(self.w[:, None] * np.array(thetas), 0)


class FedPA(FLMethod):
    """FedPA [Al-Shedivat et al., 2021], diagonal version.

    Each client runs Adam burn-in followed by constant-step SGD whose iterates
    serve as approximate local posterior samples (iterate-averaged SGD view).
    The diagonal sample covariance is shrunk towards its own mean,
    Sigma_k = rho * mean(S_k) + (1 - rho) * S_k, and the server returns the
    mode of the product of the local Gaussian posteriors (precision-weighted
    mean, i.e. one Newton step on the FedPA quadratic surrogate).  Predictions
    use the posterior mode, as in the original algorithm.
    """
    name = "FedPA"
    bayesian = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.comm_up = 2 * self.model.P
        self.prec = np.ones(self.model.P)

    def round(self, r):
        hp = self.hp
        if r <= int(hp.get("burnin_frac", 0.3) * self.cfg.rounds):     # FedAvg burn-in rounds (Al-Shedivat et al.)
            thetas = [self.local(k, self.theta) for k in range(self.K)]
            self.theta = np.sum(self.w[:, None] * np.array(thetas), 0)
            return
        rho, sgd_lr = hp.get("rho", 0.5), hp.get("sgd_lr", 0.02)
        burn, samp_ep, bs = hp.get("burn_epochs", 1), hp.get("sample_epochs", 2), hp.get("sample_batch", 16)
        mus, precs = [], []
        for k in range(self.K):
            th = self.local(k, self.theta, epochs=burn)
            cl = self.clients[k]
            it = []
            for _ in range(samp_ep):
                for idx, w in minibatches(cl.n, bs, self.rng):
                    _, g, _ = self.cm(k).nll_and_grad(th, cl.X[idx], cl.y[idx], w)
                    self.cost.grad += int(w.sum())
                    th = th - sgd_lr * g / w.sum()
                    it.append(th.copy())
            it = np.array(it)
            mu_k, S_k = self.upload(it.mean(0)), it.var(0) + 1e-12
            Sig = rho * S_k.mean() + (1 - rho) * S_k
            mus.append(mu_k)
            precs.append(1.0 / Sig)
        mus, precs = np.array(mus), np.array(precs)
        self.prec = precs.sum(0)
        self.theta = (precs * mus).sum(0) / self.prec


class FOLA(FLMethod):
    """FOLA [Liu et al., TPAMI 2023]: online Laplace approximation.

    Client loss = mean NLL + lambda * 1/2 sum_i P_g,i (theta_i - mu_g,i)^2,
    diagonal empirical Fisher averaged over the local steps, online blending
    Lambda_k = F_k / r + (r-1)/r * P_g, and a weighted Gaussian product at the
    server.  Predictions use the global mean (point), as in the paper.
    """
    name = "FOLA"
    bayesian = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.comm_up = 2 * self.model.P
        self.comm_down = 2 * self.model.P
        self.prec = np.full(self.model.P, self.hp.get("gamma", 1e-3))

    def round(self, r):
        lam = self.hp.get("lam", 1.0)
        mu_g, P_g = self.theta.copy(), self.prec.copy()
        thetas, Lams = [], []
        for k in range(self.K):
            acc = {"F": np.zeros(self.model.P), "n": 0}
            cl = self.clients[k]

            def hook(theta, g, f, jac, idx, w, acc=acc, cl=cl):
                gl = (dloss_df(f, cl.y[idx]) * w)[:, None] * jac
                acc["F"] += (gl ** 2).sum(0) / w.sum()
                acc["n"] += 1

            th = self.local(k, mu_g, reg_grad=lambda t: lam * P_g * (t - mu_g), hook=hook)
            Fk = acc["F"] / max(acc["n"], 1)
            Lams.append(Fk / r + (r - 1) / r * P_g)
            thetas.append(th)
        Lams, thetas = np.array(Lams), np.array(thetas)
        self.prec = (self.w[:, None] * Lams).sum(0) + 1e-12
        self.theta = (self.w[:, None] * Lams * thetas).sum(0) / self.prec


class PFedBayes(FLMethod):
    """pFedBayes [Zhang et al., ICML 2022]: Gaussian mean-field VI with the
    global distribution as prior (KL weight zeta), reparameterisation with
    sigma = softplus(rho), rho initialised at -2.5, and server averaging of
    (mu, rho).  The global model predicts with its Bayesian model average."""
    name = "pFedBayes"
    bayesian = True
    predictive_kind = "bma"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rho = np.full(self.model.P, self.hp.get("rho0", -2.5))
        self.comm_up = 2 * self.model.P
        self.comm_down = 2 * self.model.P

    def round(self, r):
        zeta, S, beta = self.hp.get("zeta", 10.0), self.hp.get("mc", 1), self.hp.get("beta", 1.0)
        mu_g, rho_g = self.theta.copy(), self.rho.copy()
        sg = softplus(rho_g)
        mus, rhos = [], []
        for k in range(self.K):
            cl = self.clients[k]
            mu, rho = mu_g.copy(), rho_g.copy()
            opt = Adam(2 * self.model.P, self.cfg.lr)
            for _ in range(self.cfg.local_epochs):
                for idx, w in minibatches(cl.n, self.cfg.batch, self.rng):
                    sig = softplus(rho)
                    gmu, grho = np.zeros_like(mu), np.zeros_like(rho)
                    for _s in range(S):
                        eps = self.rng.normal(size=mu.shape)
                        th = mu + sig * eps
                        _, g, _ = self.cm(k).nll_and_grad(th, cl.X[idx], cl.y[idx], w)
                        self.cost.grad += int(w.sum())
                        g = g * cl.n / w.sum()
                        gmu += g / S
                        grho += g * eps * sigmoid(rho) / S
                    gmu += zeta * (mu - mu_g) / sg ** 2
                    grho += zeta * (-1.0 / sig + sig / sg ** 2) * sigmoid(rho)
                    z = opt.step(np.concatenate([mu, rho]), np.concatenate([gmu, grho]))
                    mu, rho = z[:mu.size], z[mu.size:]
            mus.append(self.upload(mu))
            rhos.append(rho)
        self.theta = (1 - beta) * mu_g + beta * np.mean(mus, 0)
        self.rho = (1 - beta) * rho_g + beta * np.mean(rhos, 0)

    def predictive(self, scale: float = 1.0):
        return ProductPredictive("gauss", self.theta, softplus(self.rho) / np.sqrt(scale))

    def predictive_candidates(self):      # same posterior-scale grid as FedTorus
        c = {f"s={s}": self.predictive(s) for s in self.hp.get("scales", [1.0, 4.0, 16.0])}
        c["point"] = PointPredictive(self.theta)
        return c


class FedBE(FLMethod):
    """FedBE [Chen and Chao, ICLR 2021]: diagonal Gaussian over client
    models, Bayesian model ensemble (clients + M samples + mean) on unlabelled
    server data, distilled into the global model with stochastic weight
    averaging.  Requires an unlabelled server pool (200 points here)."""
    name = "FedBE"
    bayesian = True

    def round(self, r):
        M, ep_d, lr_d = self.hp.get("M", 10), self.hp.get("distill_epochs", 5), self.hp.get("distill_lr", 0.01)
        thetas = np.array([self.local(k, self.theta) for k in range(self.K)])
        m = (self.w[:, None] * thetas).sum(0)
        v = (self.w[:, None] * (thetas - m) ** 2).sum(0)
        samples = m + np.sqrt(v) * self.rng.normal(size=(M, m.size))
        ens = np.concatenate([thetas, samples, m[None]], 0)
        Xs = self.data.X_server
        targets = self.model.prob_samples(ens, Xs).mean(0)
        self.cost.fwd += len(ens) * len(Xs)
        th, opt, swa, n_swa = m.copy(), Adam(m.shape, lr_d), np.zeros_like(m), 0
        for e in range(ep_d):
            for idx, w in minibatches(len(Xs), self.cfg.batch, self.rng):
                _, g, _ = self.model.nll_and_grad(th, Xs[idx], targets[idx], w)
                self.cost.grad += int(w.sum())
                th = opt.step(th, g / w.sum())
            if e >= ep_d // 2:
                swa += th
                n_swa += 1
        self.theta = swa / n_swa


class FALD(FLMethod):
    """Federated averaging Langevin dynamics [Deng et al., UAI 2024].

    Local SGLD on the full-data potential estimated from local data, with
    independent client noise of variance 2*eta/w_k so that the averaged
    update carries variance 2*eta.  A weak N(0, (2*pi)^2) prior keeps the
    posterior proper on R^P.  After `burn` rounds every averaged iterate is
    stored and the predictive is the mixture over stored samples."""
    name = "FA-LD"
    bayesian = True
    predictive_kind = "bma"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.samples = []

    def round(self, r):
        eta, burn = self.hp.get("eta", 2e-3), self.hp.get("burn_frac", 0.5)
        prior_var = (2 * np.pi) ** 2
        news = []
        for k in range(self.K):
            cl = self.clients[k]
            th = self.theta.copy()
            for _ in range(self.cfg.local_epochs):
                for idx, w in minibatches(cl.n, self.cfg.batch, self.rng):
                    _, g, _ = self.cm(k).nll_and_grad(th, cl.X[idx], cl.y[idx], w)
                    self.cost.grad += int(w.sum())
                    gU = g * self.N / w.sum() + th / prior_var
                    th = th - eta * gU + np.sqrt(2 * eta / self.w[k]) * self.rng.normal(size=th.shape)
            news.append(self.upload(th))
        self.theta = (self.w[:, None] * np.array(news)).sum(0)
        if r > int(burn * self.cfg.rounds):
            self.samples.append(self.theta.copy())

    def predictive(self):
        if len(self.samples) == 0:
            return PointPredictive(self.theta)
        return MixturePredictive(np.array(self.samples))

    def predictive_candidates(self):      # sample mixture or posterior mean, chosen on validation data
        c = {"mixture": self.predictive()}
        if self.samples:
            c["point"] = PointPredictive(np.mean(np.array(self.samples), 0))
        return c
