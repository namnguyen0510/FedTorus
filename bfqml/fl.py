"""Federated-learning infrastructure shared by all methods: batching, local
optimisers, predictive distributions, evaluation and cost accounting."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from . import metrics as M
from . import vonmises as vm
from .partition import Client
from .simulator import QModel


@dataclass
class FLConfig:
    K: int = 8
    rounds: int = 30
    local_epochs: int = 2
    batch: int = 32
    lr: float = 0.05
    init_std: float = 0.1
    seed: int = 0
    eval_every: int = 5
    mc_samples: int = 64          # Monte Carlo samples for non-product or large-n predictives
    exact_max_qubits: int = 8     # use the exact dephased density matrix up to this size
    hp: Dict = field(default_factory=dict)


class CostCounter:
    """Counts per-sample circuit simulations.  `grad` counts per-sample
    gradient evaluations (each costs 2P circuits with the parameter-shift
    rule on hardware)."""

    def __init__(self):
        self.fwd = 0
        self.grad = 0

    def hardware_circuits(self, P: int) -> int:
        return int(self.fwd + 2 * P * self.grad)


# ----------------------------------------------------------------------------
# predictive distributions
# ----------------------------------------------------------------------------

class Predictive:
    stochastic = False

    def prob(self, model: QModel, X, cfg: FLConfig, rng) -> np.ndarray:
        raise NotImplementedError

    def samples(self, model: QModel, X, S: int, rng) -> Optional[np.ndarray]:
        return None


class PointPredictive(Predictive):
    def __init__(self, theta):
        self.theta = np.asarray(theta, float)

    def prob(self, model, X, cfg, rng):
        return model.prob(self.theta, X)


class ProductPredictive(Predictive):
    """Product posterior over angles: von Mises (mu, kappa) or Gaussian
    (mu, sigma).  The BMA only depends on the circular first moments
    m_k = a_k exp(i mu_k) (Proposition 2 of the paper), so it is computed exactly with the
    dephased circuit whenever the density matrix fits in memory."""
    stochastic = True

    def __init__(self, kind: str, mu, conc):
        self.kind, self.mu, self.conc = kind, np.asarray(mu, float), np.asarray(conc, float)

    def mean_resultant(self):
        if self.kind == "vm":
            return vm.A(self.conc)
        return np.exp(-0.5 * self.conc ** 2)

    def draw(self, S, rng):
        if self.kind == "vm":
            return vm.sample(self.mu, self.conc, S, rng)
        return self.mu + self.conc * rng.normal(size=(S, self.mu.size))

    def prob(self, model, X, cfg, rng):
        if model.n <= cfg.exact_max_qubits:
            return model.prob_bma_exact(self.mu, self.mean_resultant(), X)
        return model.prob_samples(self.draw(cfg.mc_samples, rng), X).mean(0)

    def samples(self, model, X, S, rng):
        return model.prob_samples(self.draw(S, rng), X)


class MixtureOfProducts(Predictive):
    """Uniform mixture of product posteriors (e.g. the global posteriors of
    the last rounds).  The BMA is the average of exact BMAs; on hardware a
    per-shot draw of (component, angles) gives it at no extra shot cost."""
    stochastic = True

    def __init__(self, comps):
        self.comps = comps

    def prob(self, model, X, cfg, rng):
        if model.n <= cfg.exact_max_qubits:
            return np.mean([c.prob(model, X, cfg, rng) for c in self.comps], 0)
        per = max(1, cfg.mc_samples // len(self.comps))     # MC budget shared across components
        th = np.concatenate([c.draw(per, rng) for c in self.comps], 0)
        return model.prob_samples(th, X).mean(0)

    def samples(self, model, X, S, rng):
        per = max(1, S // len(self.comps))
        return np.concatenate([c.samples(model, X, per, rng) for c in self.comps], 0)


class MixturePredictive(Predictive):
    """Equally weighted mixture of parameter samples (ensembles, SG-MCMC)."""
    stochastic = True

    def __init__(self, thetas):
        self.thetas = np.asarray(thetas, float)

    def prob(self, model, X, cfg, rng):
        return model.prob_samples(self.thetas, X).mean(0)

    def samples(self, model, X, S, rng):
        idx = np.arange(len(self.thetas)) if S >= len(self.thetas) else rng.choice(len(self.thetas), S, replace=False)
        return model.prob_samples(self.thetas[idx], X)


# ----------------------------------------------------------------------------
# local optimisation helpers
# ----------------------------------------------------------------------------

def minibatches(n: int, B: int, rng: np.random.Generator):
    """Shuffled minibatch indices, every batch padded to size B (weights 0)."""
    perm = rng.permutation(n)
    for s in range(0, n, B):
        idx = perm[s:s + B]
        w = np.ones(B, np.float32)
        if len(idx) < B:
            w[len(idx):] = 0.0
            idx = np.concatenate([idx, np.full(B - len(idx), idx[0])])
        yield idx, w


class Adam:
    def __init__(self, shape, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, x, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return x - self.lr * mh / (np.sqrt(vh) + self.eps)


def dloss_df(f, y):
    """d(NLL)/df for the Born likelihood p1 = (1 - f)/2."""
    p1 = np.clip((1 - f) / 2, 1e-6, 1 - 1e-6)
    return 0.5 * (y / p1 - (1 - y) / (1 - p1))


def local_adam(model: QModel, theta0, client: Client, epochs: int, B: int, lr: float,
               rng: np.random.Generator, cost: CostCounter,
               reg_grad: Optional[Callable] = None, hook: Optional[Callable] = None,
               soft_X=None, soft_y=None, perturb: Optional[Callable] = None):
    """Minimise mean NLL (+ regulariser) with Adam.  `reg_grad(theta)` returns
    the gradient of the regulariser on the mean-loss scale.  `hook(theta, g,
    f, jac, idx, w)` is called after every step (used by FOLA/FedPA)."""
    X = client.X if soft_X is None else soft_X
    y = client.y if soft_y is None else soft_y
    theta = np.array(theta0, float)
    opt = Adam(theta.shape, lr)
    for _ in range(epochs):
        for idx, w in minibatches(len(y), B, rng):
            need_jac = hook is not None
            th_eval = theta if perturb is None else theta + perturb()
            out = model.nll_and_grad(th_eval, X[idx], y[idx], w, return_jac=need_jac)
            nb = float(w.sum())
            g = out[1] / nb
            cost.grad += int(nb)
            if reg_grad is not None:
                g = g + reg_grad(theta)
            theta = opt.step(theta, g)
            if hook is not None:
                hook(theta, g, out[2], out[3], idx, w)
    return theta


# ----------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log(1 - p)


def fit_temperature(p_val, y_val, prior_sd: float = 0.5):
    """Federated temperature scaling with a log-normal prior on T.

    The pooled validation NLL is the sum of the clients' local validation
    NLLs, so the server only needs K scalars per evaluation of the 1D
    objective.  Client validation sets are small (about 6 points each), so
    the MAP temperature uses the prior log T ~ N(0, prior_sd^2), which avoids
    the over-sharpening that an unregularised fit produces when every
    validation point is classified correctly.  Returns (T, mean val NLL)."""
    from scipy.optimize import minimize_scalar
    lg = _logit(p_val)
    n = len(y_val)
    obj = lambda lt: n * M.nll(1 / (1 + np.exp(-lg / np.exp(lt))), y_val) + 0.5 * (lt / prior_sd) ** 2
    res = minimize_scalar(obj, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    T = float(np.exp(res.x))
    return T, float(res.fun / n)


def apply_temperature(p, T):
    return 1 / (1 + np.exp(-_logit(p) / T))


def evaluate(method, model: QModel, data, cfg: FLConfig, rng, val=None, full: bool = False) -> Dict:
    t0 = time.time()
    pred = method.predictive()
    p_test = pred.prob(model, data.X_test, cfg, rng)
    out = M.summarise(p_test, data.y_test)
    if full and val is not None:
        Xv, yv = val
        cands = method.predictive_candidates() if hasattr(method, "predictive_candidates") else {"default": pred}
        best = None
        for key, cp in cands.items():
            pv = cp.prob(model, Xv, cfg, rng)
            T, v = fit_temperature(pv, yv)
            if best is None or v < best[0]:
                best = (v, key, cp, T)
        out["val_cal_nll"] = best[0]
        _, key, cp, T = best
        pt = cp.prob(model, data.X_test, cfg, rng) if key != "default" else p_test
        cal = M.summarise(apply_temperature(pt, T), data.y_test)
        for k2, v2 in cal.items():
            out[f"cal_{k2}"] = v2
        out["cal_choice"] = key
        out["cal_T"] = T
        p_ood = cp.prob(model, data.X_ood, cfg, rng)
        out["ood_auroc_entropy"] = M.ood_auroc(M.entropy(pt), M.entropy(p_ood))
        if cp.stochastic:
            S = 32
            ps_in = cp.samples(model, data.X_test, S, rng)
            ps_out = cp.samples(model, data.X_ood, S, rng)
            mi_in, mi_out = M.mutual_information(ps_in), M.mutual_information(ps_out)
            out["ood_auroc_mi"] = M.ood_auroc(mi_in, mi_out)
            out["mi_test_mean"] = float(mi_in.mean())
            out["mi_ood_mean"] = float(mi_out.mean())
        else:
            out["ood_auroc_mi"] = float("nan")
            out["mi_test_mean"] = 0.0
            out["mi_ood_mean"] = 0.0
        p_ood_T = apply_temperature(p_ood, T)
        out["mean_conf_ood"] = float(np.mean(np.maximum(p_ood_T, 1 - p_ood_T)))
    out["eval_seconds"] = time.time() - t0
    return out


_CKPT_SKIP = {"model", "clients", "views", "data", "cfg"}


def _save_checkpoint(path, method, rng, history, r, elapsed):
    """Pickle the method state after round r so that a killed run resumes
    exactly: the method RNG, the evaluation RNG and every array the method
    keeps between rounds are restored, the model and data are rebuilt."""
    import os
    import pickle
    state = {}
    for k, v in method.__dict__.items():
        if k in _CKPT_SKIP or callable(v):
            continue
        try:
            pickle.dumps(v)
        except Exception:
            continue
        state[k] = v
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump({"round": r, "method": state, "rng": rng.bit_generator.state,
                     "history": history, "elapsed": elapsed}, fh)
    os.replace(tmp, path)


def run_federated(method, model, data, cfg: FLConfig, rng, log_prefix: str = "", verbose: bool = False, val=None,
                  ckpt: Optional[str] = None):
    history = []
    t_start = time.time()
    r0 = 1
    if ckpt is not None:
        import os
        import pickle
        if os.path.exists(ckpt):
            with open(ckpt, "rb") as fh:
                st = pickle.load(fh)
            method.__dict__.update(st["method"])
            rng.bit_generator.state = st["rng"]
            history = st["history"]
            r0 = st["round"] + 1
            t_start -= st["elapsed"]
            method._resumed_elapsed = st["elapsed"]
            print(f"{log_prefix} resumed after round {st['round']}", flush=True)
    for r in range(r0, cfg.rounds + 1):
        method.round(r)
        if r % cfg.eval_every == 0 or r == cfg.rounds:
            full = r == cfg.rounds
            ev = evaluate(method, model, data, cfg, rng, val=val, full=full)
            ev["round"] = r
            ev["train_seconds"] = time.time() - t_start
            history.append(ev)
            if verbose:
                print(f"{log_prefix} r={r:3d} acc={ev['acc']:.3f} nll={ev['nll']:.3f} ece={ev['ece']:.3f}", flush=True)
        if ckpt is not None and r < cfg.rounds:
            _save_checkpoint(ckpt, method, rng, history, r, time.time() - t_start)
    return history
