"""Diagnostics of quantum-specific failure modes of existing Bayesian FL.

D1 wrap-around: Euclidean averaging of angles reduced modulo 2*pi.
D2 conflict blindness: Gaussian products add precision when clients disagree.
D3 posterior-induced damping: under a product posterior of width sigma the
   BMA output and its gradient decay exponentially with the number of
   uncertain gates (exact, via the dephased circuit).
D5 shot cost of Bayesian prediction: Monte Carlo BMA versus per-shot
   posterior sampling at equal total shot budgets.
Outputs: results/tables/drawbacks.json and results/raw/drawbacks_*.npz.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from bfqml import vonmises as vm  # noqa: E402
from bfqml.data import make_dataset  # noqa: E402
from bfqml.fl import FLConfig  # noqa: E402
from bfqml.methods.fedtorus import FedTorus  # noqa: E402
from bfqml.partition import make_clients  # noqa: E402
from bfqml.simulator import QModel, shots_mc_bma, shots_per_shot_posterior  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))   # repository root
RAW, TAB = os.path.join(ROOT, "results", "raw"), os.path.join(ROOT, "results", "tables")


def d1_wraparound(rng):
    """K clients report theta_k = mu + local update; uploads reduced to [-pi, pi)."""
    K, trials = 8, 4000
    mus = np.linspace(-np.pi, np.pi, 181)
    spread = 0.15
    err_euc, err_circ = [], []
    for mu in mus:
        th = mu + spread * rng.normal(size=(trials, K))
        up = vm.wrap(th)
        true = vm.wrap(np.angle(np.exp(1j * th).mean(1)))
        euc = vm.wrap(up.mean(1))
        circ = np.angle(np.exp(1j * up).mean(1))
        err_euc.append(np.mean(vm.circ_dist(euc, true)))
        err_circ.append(np.mean(vm.circ_dist(circ, true)))
    return {"mu": mus.tolist(), "err_euclidean": err_euc, "err_circular": err_circ, "spread": spread, "K": K}


def d2_conflict():
    """Two clients with identical concentration kappa at +-delta/2."""
    kappa = 20.0
    deltas = np.linspace(0, np.pi, 91)
    k_vm = np.abs(kappa * np.exp(1j * deltas / 2) + kappa * np.exp(-1j * deltas / 2))   # = 2 kappa cos(delta/2)
    k_gauss = np.full_like(deltas, 2 * kappa)
    # BMA of <Z> = cos(theta) for a single rotation from |0>, at the aggregated mean (0)
    bma_vm = vm.A(k_vm)
    bma_gauss = np.exp(-1.0 / (2 * k_gauss))
    # exact predictive of an equal mixture of the two client posteriors (what the data support)
    bma_mix = vm.A(kappa) * np.cos(deltas / 2)
    return {"delta": deltas.tolist(), "kappa_vm": k_vm.tolist(), "kappa_gauss": k_gauss.tolist(),
            "bma_vm": bma_vm.tolist(), "bma_gauss": bma_gauss.tolist(), "bma_mixture": bma_mix.tolist(), "kappa": kappa}


def d3_damping(rng):
    """|E_q f| and ||d E_q f / d mu|| versus posterior width, exact via the dephased circuit."""
    out = {}
    sigmas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    for n, L in [(4, 2), (4, 4), (4, 6), (6, 4), (8, 4)]:
        m = QModel(n, L, n, input_scale=0.5, readout="z0")
        grad_dm = jax.jit(jax.vmap(jax.grad(m._dm_single, argnums=0), in_axes=(None, None, 0)))
        X = rng.normal(size=(32, n)).astype(np.float32)
        amp, gn = [], []
        reps = 8
        for s in sigmas:
            a = np.full(m.P, np.exp(-0.5 * s ** 2))
            A_, G_ = [], []
            for r in range(reps):
                mu = rng.uniform(-np.pi, np.pi, m.P)
                p = m.prob_bma_exact(mu, a, X)
                A_.append(np.mean(np.abs(1 - 2 * p)))
                g = np.asarray(grad_dm(jnp.asarray(mu, jnp.float32), jnp.asarray(a, jnp.float32), jnp.asarray(X)))
                G_.append(np.mean(np.linalg.norm(g, axis=1)))
            amp.append(float(np.mean(A_)))
            gn.append(float(np.mean(G_)))
        out[f"n{n}_L{L}"] = {"P": m.P, "sigma": sigmas, "mean_abs_output": amp, "mean_grad_norm": gn}
        print("D3", n, L, [round(v, 4) for v in gn], flush=True)
    return out


def d5_shot_cost(rng):
    """Train FedTorus once (moons 2D, alpha=0.3) and compare BMA estimators."""
    data = make_dataset("moons", 2, 320, 400, 0)
    clients = make_clients(data.X_train, data.y_train, 8, 0.3, 0)
    model = QModel(4, 4, 2, input_scale=0.75, readout="maj3")
    cfg = FLConfig(K=8, rounds=30, local_epochs=3, batch=16, seed=0, hp={"FedTorus": {"temporal": 0, "shrink": 0.5}})
    ft = FedTorus(model, clients, cfg, data)
    for r in range(1, 31):
        ft.round(r)
    X = data.X_test[:400]
    a = vm.A(ft.kappa)
    p_exact = model.prob_bma_exact(ft.theta, a, X)
    p_point = model.prob(ft.theta, X)
    budgets = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    res = {"budgets": budgets, "per_shot": [], "point_bias_rmse": float(np.sqrt(np.mean((p_point - p_exact) ** 2)))}
    S_list = [8, 32, 128]
    samples = vm.sample(ft.theta, ft.kappa, max(S_list), rng)
    p_samp = model.prob_samples(samples, X)
    for S in S_list:
        res[f"mc_S{S}"] = []
    reps = 20
    for B in budgets:
        e = [np.sqrt(np.mean((shots_per_shot_posterior(p_exact, B, rng) - p_exact) ** 2)) for _ in range(reps)]
        res["per_shot"].append(float(np.mean(e)))
        for S in S_list:
            if B < S:
                res[f"mc_S{S}"].append(float("nan"))
                continue
            e = []
            for _ in range(reps):
                idx = rng.choice(max(S_list), S, replace=False)
                e.append(np.sqrt(np.mean((shots_mc_bma(p_samp[idx], B, rng) - p_exact) ** 2)))
            res[f"mc_S{S}"].append(float(np.mean(e)))
    res["kappa_median"] = float(np.median(ft.kappa))
    res["mean_abs_bma_minus_point"] = float(np.mean(np.abs(p_exact - p_point)))
    print("D5", res["per_shot"], res["mc_S32"], flush=True)
    return res


def main():
    rng = np.random.default_rng(2026)
    out = {"D1_wraparound": d1_wraparound(rng), "D2_conflict": d2_conflict()}
    out["D3_damping"] = d3_damping(rng)
    out["D5_shot_cost"] = d5_shot_cost(rng)
    with open(os.path.join(TAB, "drawbacks.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("written", os.path.join(TAB, "drawbacks.json"))


if __name__ == "__main__":
    main()
