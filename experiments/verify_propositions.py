"""Checks of Proposition 1, Proposition 2, Corollary 1 and the Monte Carlo
variance law (Eq. mcvar) of the paper.

Part A, symbolic (SymPy): every algebraic identity that the proofs in the
appendix use.  Part B, numerical: the statements themselves.

  B1  Proposition 1 on random clients (product density on a fine grid).
  B2  Proposition 2 on the 4-qubit, 4-layer circuit of the paper (P = 32,
      majority readout), simulated independently with Qiskit:
        (a) exact check: six angles follow asymmetric three-point
            distributions, so the posterior average is an exact sum over
            3^6 = 729 circuits (Qiskit Statevector); it is compared with one
            dephased circuit (Qiskit DensityMatrix with Kraus channels) and
            with the JAX simulator of the package (bfqml);
        (b) von Mises check: the posterior of a trained FedTorus run; Monte
            Carlo averages over M posterior draws converge to the dephased
            circuit at the rate sqrt(Var/M).
  B3  Corollary 1 and Eq. (mcvar): empirical variance of per-shot posterior
      sampling and of Monte Carlo averaging at a fixed shot budget N.

usage: python experiments/verify_propositions.py
writes results/tables/propositions.json and results/raw/propositions.npz
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import DensityMatrix, Kraus, Statevector  # noqa: E402
from scipy.special import i0e  # noqa: E402

from bfqml import vonmises as vm  # noqa: E402
from bfqml.circuits import reuploading_circuit  # noqa: E402
from bfqml.data import make_dataset  # noqa: E402
from bfqml.fl import FLConfig  # noqa: E402
from bfqml.methods.fedtorus import FedTorus  # noqa: E402
from bfqml.partition import make_clients  # noqa: E402
from bfqml.simulator import QModel  # noqa: E402
from experiments.orchestrate import HP  # noqa: E402

TAB, RAW = os.path.join(ROOT, "results", "tables"), os.path.join(ROOT, "results", "raw")


# =============================================================================
# Part A: symbolic identities
# =============================================================================
def symbolic_checks():
    out = {}
    th, d, k0, t, mu = sp.symbols("theta delta kappa0 t mu", real=True)
    K = 3
    ks = sp.symbols(f"kappa1:{K + 1}", nonnegative=True)
    ms = sp.symbols(f"mu1:{K + 1}", real=True)
    X = sum(k * sp.cos(m) for k, m in zip(ks, ms))
    Y = sum(k * sp.sin(m) for k, m in zip(ks, ms))
    # A1 (Prop. 1(i)): sum_k kappa_k cos(theta - mu_k) = X cos theta + Y sin theta, and
    #     X cos theta + Y sin theta = kappa cos(theta - mu) for X = kappa cos mu, Y = kappa sin mu
    lhs = sum(k * sp.cos(th - m) for k, m in zip(ks, ms))
    out["A1_sum_of_cosines"] = sp.simplify(sp.expand_trig(lhs) - (X * sp.cos(th) + Y * sp.sin(th))) == 0
    r = sp.symbols("kappa", nonnegative=True)
    out["A1_polar_form"] = sp.simplify(sp.expand_trig(r * sp.cos(th - mu))
                                       - (r * sp.cos(mu) * sp.cos(th) + r * sp.sin(mu) * sp.sin(th))) == 0
    # A2 (Prop. 1(iii)): two clients at +-delta/2 with equal concentration
    z = k0 * sp.exp(sp.I * d / 2) + k0 * sp.exp(-sp.I * d / 2)
    out["A2_two_clients"] = sp.simplify((z - 2 * k0 * sp.cos(d / 2)).rewrite(sp.cos)) == 0
    # A3 (Prop. 2): one rotation R_Y(t) = cos(t/2) I - i sin(t/2) Y acting on a general 2x2 matrix
    a11, a12, a21, a22 = sp.symbols("r11 r12 r21 r22")
    rho = sp.Matrix([[a11, a12], [a21, a22]])
    I2, Ym = sp.eye(2), sp.Matrix([[0, -sp.I], [sp.I, 0]])

    def RY(x):
        return sp.cos(x / 2) * I2 - sp.I * sp.sin(x / 2) * Ym

    conj = RY(t) * rho * RY(t).H.subs({sp.conjugate(t): t})
    affine = (1 + sp.cos(t)) / 2 * rho + (1 - sp.cos(t)) / 2 * Ym * rho * Ym \
        + sp.I * sp.sin(t) / 2 * (rho * Ym - Ym * rho)
    out["A3_conjugation_affine_in_cos_sin"] = sp.simplify((conj - affine).applyfunc(
        lambda e: sp.simplify(sp.expand_trig(sp.expand(e))))) == sp.zeros(2)
    a = sp.symbols("a", real=True)
    # expectation: E cos t = a, E sin t = 0 (t = theta - mu, mean direction 0)
    channel = (1 + a) / 2 * rho + (1 - a) / 2 * Ym * rho * Ym
    eps = (1 - a) / 2
    out["A3_expectation_is_dephasing"] = sp.simplify(affine.subs({sp.cos(t): a, sp.sin(t): 0})
                                                     - ((1 - eps) * rho + eps * Ym * rho * Ym)) == sp.zeros(2) \
        and sp.simplify(affine.subs({sp.cos(t): a, sp.sin(t): 0}) - channel) == sp.zeros(2)
    out["A3_rotations_compose"] = sp.simplify((RY(mu + t) - RY(mu) * RY(t)).applyfunc(
        lambda e: sp.simplify(sp.expand_trig(e)))) == sp.zeros(2)
    out["A3_Y_commutes_with_RY"] = sp.simplify(RY(mu) * Ym - Ym * RY(mu)) == sp.zeros(2)
    # A4 (Cor. 1 and Eq. mcvar): law of total variance for M draws and N/M shots each
    pbar, V, N, M = sp.symbols("pbar V N M", positive=True)
    e_cond_var = (pbar * (1 - pbar) - V) / N          # E[Var(p_hat | draws)] since E[p(1-p)] = pbar(1-pbar) - V
    var_cond_mean = V / M                            # Var(E[p_hat | draws])
    out["A4_mc_variance"] = sp.simplify(e_cond_var + var_cond_mean
                                        - (pbar * (1 - pbar) / N + V * (1 / M - 1 / N))) == 0
    out["A4_per_shot_is_M_equal_N"] = sp.simplify((pbar * (1 - pbar) / N + V * (1 / M - 1 / N)).subs(M, N)
                                                  - pbar * (1 - pbar) / N) == 0
    return {k: bool(v) for k, v in out.items()}


# =============================================================================
# Part B1: Proposition 1
# =============================================================================
def vm_pdf(th, mu, kappa):
    return np.exp(kappa * (np.cos(th - mu) - 1.0)) / (2 * np.pi * i0e(kappa))


def check_prop1(rng):
    G = 2 ** 14
    th = -np.pi + 2 * np.pi * np.arange(G) / G
    err_i, err_ii, worst_ratio, eq_gap = 0.0, 0.0, 0.0, 0.0
    for _ in range(200):
        K = rng.integers(2, 9)
        kap, mus = rng.uniform(0.1, 30.0, K), rng.uniform(-np.pi, np.pi, K)
        logp = (kap[:, None] * np.cos(th[None, :] - mus[:, None])).sum(0)
        prod = np.exp(logp - logp.max())
        prod /= prod.sum() * (2 * np.pi / G)                   # numerically normalised product
        zc = (kap * np.exp(1j * mus)).sum()
        err_i = max(err_i, np.max(np.abs(prod - vm_pdf(th, np.angle(zc), np.abs(zc)))) / prod.max())
        shifted = (kap * np.exp(1j * (mus + 2 * np.pi * rng.integers(-3, 4, K)))).sum()
        err_ii = max(err_ii, abs(shifted - zc) / abs(zc))
        worst_ratio = max(worst_ratio, np.abs(zc) / kap.sum())
        same = (kap * np.exp(1j * np.full(K, mus[0]))).sum()
        eq_gap = max(eq_gap, abs(np.abs(same) - kap.sum()) / kap.sum())
    # two clients with kappa0 at +-delta/2: concentration of the normalised product
    k0, deltas = 10.0, np.linspace(0.0, np.pi, 25)
    k_num = []
    for dl in deltas:
        logp = k0 * np.cos(th - dl / 2) + k0 * np.cos(th + dl / 2)
        p = np.exp(logp - logp.max())
        p /= p.sum()
        k_num.append(float(vm.A_inv(np.abs((p * np.exp(1j * th)).sum()))))
    k_num = np.array(k_num)
    return ({"max_rel_error_product_vs_vm": float(err_i), "max_rel_change_under_2pi_shifts": float(err_ii),
             "max_ratio_kappa_over_sum": float(worst_ratio), "equality_gap_when_means_coincide": float(eq_gap),
             "two_clients_max_abs_error_kappa": float(np.max(np.abs(k_num - 2 * k0 * np.cos(deltas / 2))))},
            {"p1_delta": deltas, "p1_kappa_num": k_num, "p1_kappa_formula": 2 * k0 * np.cos(deltas / 2),
             "p1_kappa_gauss": np.full_like(deltas, 2 * k0), "p1_kappa0": np.array(k0)})


# =============================================================================
# Part B2: Proposition 2 with Qiskit (independent of the JAX simulator)
# =============================================================================
class QiskitCircuit:
    """The re-uploading circuit of bfqml.circuits, simulated with Qiskit.
    Readout: y = 1 iff at least two of qubits 0, 1, 2 are measured in |1>."""

    def __init__(self, n=4, L=4, d=2, scale=0.75):
        self.qc, self.x, self.theta = reuploading_circuit(n, L, d, scale)
        self.n = n
        idx = np.arange(2 ** n)
        bits = (idx[:, None] >> np.arange(n)[None, :]) & 1        # Qiskit little-endian
        self.label1 = bits[:, :3].sum(1) >= 2
        tn = {p.name: j for j, p in enumerate(self.theta)}
        self.gate_theta = []                                      # theta index of every RY (or None)
        for inst in self.qc.data:
            if inst.operation.name == "ry":
                js = [tn[p.name] for p in inst.operation.params[0].parameters if p.name in tn]
                self.gate_theta.append(js[0] if js else None)

    def _bind(self, theta, x):
        vals = {p: float(v) for p, v in zip(self.theta, theta)}
        vals.update({p: float(v) for p, v in zip(self.x, x)})
        return self.qc.assign_parameters(vals)

    def p1(self, theta, x):
        probs = Statevector(self._bind(theta, x)).probabilities()
        return float(probs[self.label1].sum())

    def p1_dephased(self, mu, a, x):
        """Circuit at the circular means with Y-dephasing (1 - a_j)/2 after
        every trainable rotation (Proposition 2)."""
        bound = self._bind(mu, x)
        qc = QuantumCircuit(self.n)
        Y = np.array([[0, -1j], [1j, 0]])
        k = 0
        for inst in bound.data:
            qubits = [bound.find_bit(b).index for b in inst.qubits]
            qc.append(inst.operation, qubits)
            if inst.operation.name == "ry":
                j = self.gate_theta[k]
                k += 1
                if j is not None and a[j] < 1.0:
                    eps = (1.0 - a[j]) / 2.0
                    qc.append(Kraus([np.sqrt(1 - eps) * np.eye(2), np.sqrt(eps) * Y]).to_instruction(), qubits)
        probs = DensityMatrix(qc).probabilities()
        return float(probs[self.label1].sum())


def trained_posterior(seed=5):
    """FedTorus on moons, d = 2, 4 qubits, Dir(0.3), as in the benchmark
    (rounds only, no evaluation).  Returns the model, the data and the last
    W = 5 global posteriors (mu, kappa)."""
    model = QModel(4, 4, 2, input_scale=0.75, readout="maj3")
    data = make_dataset("moons", 2, 320, 1000, seed)
    clients = make_clients(data.X_train, data.y_train, 8, 0.3, seed)
    cfg = FLConfig(K=8, rounds=30, local_epochs=3, batch=16, seed=seed, hp=dict(HP))
    m = FedTorus(model, clients, cfg, data)
    for r in range(1, 31):
        m.round(r)
    return model, data, m.states[-int(HP["FedTorus"]["temporal"]):]


def check_prop2(rng, model, data, states):
    qk = QiskitCircuit()
    P = model.P
    X = data.X_test[:20]
    # (a) exact: asymmetric three-point distributions on six angles
    mu0, _ = states[-1]
    rand_idx = np.sort(rng.choice(P, 6, replace=False))
    offs = rng.uniform(-1.2, 1.2, (6, 3))
    wts = rng.dirichlet(np.ones(3), 6)
    m1 = np.ones(P, complex) * np.exp(1j * mu0)                  # first circular moments
    for i, j in enumerate(rand_idx):
        m1[j] = (wts[i] * np.exp(1j * (mu0[j] + offs[i]))).sum()
    mu_c, a_c = np.angle(m1), np.abs(m1)
    t0 = time.time()
    p_enum = np.zeros(len(X))
    for combo in itertools.product(range(3), repeat=6):
        th = mu0.copy()
        w = 1.0
        for i, j in enumerate(rand_idx):
            th[j] = mu0[j] + offs[i, combo[i]]
            w *= wts[i, combo[i]]
        p_enum += w * np.array([qk.p1(th, x) for x in X])
    t_enum = time.time() - t0
    p_deph_q = np.array([qk.p1_dephased(mu_c, a_c, x) for x in X])
    p_deph_j = model.prob_bma_exact(mu_c, a_c, X)
    p_point = np.array([qk.p1(mu_c, x) for x in X])
    res = {"exact_inputs": len(X), "exact_circuits_per_input": 3 ** 6,
           "exact_max_abs_enum_vs_dephased_qiskit": float(np.max(np.abs(p_enum - p_deph_q))),
           "exact_max_abs_enum_vs_dephased_jax": float(np.max(np.abs(p_enum - p_deph_j))),
           "exact_max_abs_enum_vs_point_at_means": float(np.max(np.abs(p_enum - p_point))),
           "exact_seconds": t_enum}
    # (b) von Mises posterior of the trained run (last global posterior, s = 1)
    mu, kap = states[-1]
    a = vm.A(kap)
    Xb = data.X_test[:64]
    p_deph = model.prob_bma_exact(mu, a, Xb)
    p_deph_q = np.array([qk.p1_dephased(mu, a, x) for x in Xb[:8]])
    Mmax = 2 ** 16
    draws = vm.sample(mu, kap, Mmax, rng)
    ps = model.prob_samples(draws, Xb)                           # (Mmax, 64)
    Ms = 2 ** np.arange(2, 17)
    rms, ref = [], []
    var = ps.var(0, ddof=1)
    for M in Ms:
        G = Mmax // M                                            # disjoint batches of M draws
        means = ps[:G * M].reshape(G, M, -1).mean(1)
        rms.append(float(np.sqrt(np.mean((means - p_deph[None, :]) ** 2))))
        ref.append(float(np.sqrt(np.mean(var / M))))
    res.update({"vm_inputs": len(Xb), "vm_median_kappa": float(np.median(kap)),
                "vm_max_abs_dephased_jax_vs_qiskit": float(np.max(np.abs(p_deph[:8] - p_deph_q))),
                "vm_mc_mean_all_draws_max_abs_dev": float(np.max(np.abs(ps.mean(0) - p_deph))),
                "vm_mc_standard_error_max": float(np.max(np.sqrt(var / Mmax))),
                "vm_rms_ratio_to_sqrt_var_over_M": [r / f for r, f in zip(rms, ref)]})
    plot = {"p2_M": Ms, "p2_rms": np.array(rms), "p2_ref": np.array(ref),
            "p2_enum": p_enum, "p2_deph_qiskit": np.array([qk.p1_dephased(mu_c, a_c, x) for x in X])}
    return res, plot


# =============================================================================
# Part B3: Corollary 1 and Eq. (mcvar)
# =============================================================================
def check_cor1(rng, model, data, states, reps=4000):
    comps = [(mu, kap) for mu, kap in states]                    # mixture, s = 1
    Xc = data.X_test[:200]
    # pool of exact per-draw probabilities: draw a component uniformly, then the angles
    pool = 2 ** 17
    comp = rng.integers(0, len(comps), pool)
    draws = np.empty((pool, model.P))
    for c, (mu, kap) in enumerate(comps):
        idx = np.where(comp == c)[0]
        draws[idx] = vm.sample(mu, kap, len(idx), rng)
    ps_small = model.prob_samples(draws[:4096], Xc)
    x_star = int(np.argmax(ps_small.var(0)))                     # input whose prediction varies most
    p = model.prob_samples(draws, Xc[x_star:x_star + 1])[:, 0]
    pbar, V = float(p.mean()), float(p.var())
    p_bma = float(np.mean([model.prob_bma_exact(mu, vm.A(kap), Xc[x_star:x_star + 1])[0] for mu, kap in comps]))
    Ns = np.array([64, 256, 1024, 4096, 16384])
    Mlist = [8, 32, 128]
    emp = {"per-shot": [], **{f"M={M}": [] for M in Mlist}}
    for N in Ns:
        # per-shot: N fresh draws, one shot each
        th_idx = rng.integers(0, pool, (reps, N))
        est = rng.binomial(1, p[th_idx]).mean(1)
        emp["per-shot"].append(float(est.var(ddof=1)))
        for M in Mlist:
            if M > N:                                            # needs at least one shot per draw
                emp[f"M={M}"].append(float("nan"))
                continue
            di = rng.integers(0, pool, (reps, M))
            est = (rng.binomial(N // M, p[di]) / (N // M)).mean(1)
            emp[f"M={M}"].append(float(est.var(ddof=1)))
    theory = {"per-shot": [pbar * (1 - pbar) / N for N in Ns],
              **{f"M={M}": [pbar * (1 - pbar) / N + V * (1 / M - 1 / N) if M <= N else float("nan") for N in Ns]
                 for M in Mlist}}
    ratios = {k: [e / t for e, t in zip(emp[k], theory[k])] for k in emp}
    res = {"input_index": x_star, "pbar_pool": pbar, "pbar_dephased_exact": p_bma, "var_p_over_posterior": V,
           "repetitions": reps, "pool_draws": pool, "shot_budgets": Ns.tolist(),
           "empirical_over_theory_variance": ratios,
           "max_abs_log_ratio": float(np.nanmax(np.abs(np.log(np.concatenate([np.array(v) for v in ratios.values()])))))}
    plot = {"c1_N": Ns, "c1_pbar": np.array(pbar), "c1_V": np.array(V)}
    for k in emp:
        key = k.replace("=", "").replace("-", "")
        plot[f"c1_emp_{key}"] = np.array(emp[k])
        plot[f"c1_th_{key}"] = np.array(theory[k])
    return res, plot


def main():
    rng = np.random.default_rng(2027)
    t0 = time.time()
    report = {"A_symbolic": symbolic_checks()}
    print("A", report["A_symbolic"], flush=True)
    r1, pl1 = check_prop1(rng)
    report["B1_proposition1"] = r1
    print("B1", r1, flush=True)
    model, data, states = trained_posterior()
    r2, pl2 = check_prop2(rng, model, data, states)
    report["B2_proposition2"] = r2
    print("B2", json.dumps(r2), flush=True)
    r3, pl3 = check_cor1(rng, model, data, states)
    report["B3_corollary1_mcvar"] = r3
    print("B3", json.dumps(r3), flush=True)
    report["all_symbolic_identities_hold"] = all(report["A_symbolic"].values())
    report["seconds"] = time.time() - t0
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(TAB, "propositions.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    np.savez_compressed(os.path.join(RAW, "propositions.npz"), **pl1, **pl2, **pl3)
    print("written results/tables/propositions.json and results/raw/propositions.npz")


if __name__ == "__main__":
    main()
