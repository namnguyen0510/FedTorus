"""Cross-check the JAX simulators against Qiskit and Qiskit Aer.

Checks
  (1) <Z_0> from the compiled statevector simulator vs qiskit Statevector.
  (2) per-sample Jacobian vs the parameter-shift rule evaluated with Qiskit.
  (3) exact dephased-circuit BMA vs Qiskit Aer density-matrix simulation in
      which every trainable RY is followed by a Pauli-Y error channel.
  (4) exact dephased-circuit BMA vs Monte Carlo averaging over von Mises
      posterior samples (Proposition 1).
  (5) finite-shot Aer sampling vs the binomial shot emulator.
Writes results/tables/validation_qiskit.json.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from qiskit.quantum_info import SparsePauliOp, Statevector  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_aer.noise import pauli_error  # noqa: E402
from qiskit import QuantumCircuit, transpile  # noqa: E402

from bfqml.simulator import QModel  # noqa: E402
from bfqml.vonmises import A as mean_resultant  # noqa: E402


def bind(model, theta, x):
    vals = {p: float(v) for p, v in zip(model.theta_params, theta)}
    vals.update({p: float(v) for p, v in zip(model.x_params, x)})
    return model.qc.assign_parameters(vals)


def z_op(n, q=0):
    lab = ["I"] * n
    lab[n - 1 - q] = "Z"
    return SparsePauliOp("".join(lab))


def dephased_qiskit_circuit(model, mu, p_err, x):
    """Rebuild the circuit with RY(mu_k + data) followed by Pauli-Y errors."""
    n = model.n
    qc = QuantumCircuit(n)
    k = 0
    for o in model.prog.ops:
        if hasattr(o, "qubit"):
            ang = o.const + (o.x_coef * x[o.x_index] if o.x_index >= 0 else 0.0)
            if o.theta_index >= 0:
                ang += mu[o.theta_index]
            qc.ry(float(ang), o.qubit)
            if o.theta_index >= 0 and p_err[o.theta_index] > 0:
                qc.append(pauli_error([("Y", float(p_err[o.theta_index])), ("I", 1 - float(p_err[o.theta_index]))]), [o.qubit])
        else:
            for (a, b) in o.pairs:
                qc.cz(a, b)
    return qc


def main():
    rng = np.random.default_rng(7)
    report = {}
    # (1)+(2): statevector and gradients for several sizes
    for (n, L, d) in [(3, 2, 2), (4, 3, 2), (6, 3, 6)]:
        m = QModel(n, L, d, input_scale=1.0, dtype=jnp.float64)
        errs, gerrs = [], []
        for _ in range(4):
            th = rng.uniform(-np.pi, np.pi, m.P)
            x = rng.normal(size=d)
            ref = Statevector(bind(m, th, x)).expectation_value(z_op(n)).real
            val = m.expval(th, x[None])[0]
            errs.append(abs(ref - val))
            f, J = m.f_and_jac(th, x[None])
            for k in rng.choice(m.P, size=min(5, m.P), replace=False):
                tp, tm = th.copy(), th.copy()
                tp[k] += np.pi / 2
                tm[k] -= np.pi / 2
                ps = 0.5 * (Statevector(bind(m, tp, x)).expectation_value(z_op(n)).real
                            - Statevector(bind(m, tm, x)).expectation_value(z_op(n)).real)
                gerrs.append(abs(ps - J[0, k]))
        report[f"statevector_n{n}"] = {"max_abs_err": float(max(errs))}
        report[f"param_shift_n{n}"] = {"max_abs_err": float(max(gerrs))}
        print(n, "sv err", max(errs), "grad err", max(gerrs))

    # (3)+(4): dephased BMA vs Aer density matrix and vs Monte Carlo
    sim = AerSimulator(method="density_matrix")
    for (n, L, d) in [(3, 2, 2), (4, 3, 2)]:
        m = QModel(n, L, d, input_scale=1.0, dtype=jnp.float64)
        mu = rng.uniform(-np.pi, np.pi, m.P)
        kappa = rng.uniform(0.5, 20.0, m.P)
        a = mean_resultant(kappa)
        p_err = (1 - a) / 2
        X = rng.normal(size=(5, d))
        exact = m.prob_bma_exact(mu, a, X)
        aer_vals = []
        for x in X:
            qc = dephased_qiskit_circuit(m, mu, p_err, x)
            qc.save_expectation_value(z_op(n), list(range(n)))
            res = sim.run(transpile(qc, sim)).result()
            ev = float(np.real(res.data(0)["expectation_value"]))
            aer_vals.append((1 - ev) / 2)
        aer_vals = np.array(aer_vals)
        S = 20000
        samples = (mu[None, :] + rng.vonmises(0.0, kappa[None, :].repeat(S, 0)))
        mc = m.prob_samples(samples, X).mean(0)
        mc_se = m.prob_samples(samples[:2000], X).std(0) / np.sqrt(S)
        report[f"bma_vs_aer_n{n}"] = {"max_abs_err": float(np.max(np.abs(exact - aer_vals)))}
        report[f"bma_vs_mc_n{n}"] = {"max_abs_err": float(np.max(np.abs(exact - mc))),
                                     "mc_standard_error": float(np.max(mc_se)), "samples": S}
        print(n, "BMA-Aer", np.max(np.abs(exact - aer_vals)), "BMA-MC", np.max(np.abs(exact - mc)), "MC se", np.max(mc_se))

    # (5) finite-shot sampling with Aer vs binomial emulation
    n, L, d = 3, 2, 2
    m = QModel(n, L, d, input_scale=1.0, dtype=jnp.float64)
    th = rng.uniform(-np.pi, np.pi, m.P)
    x = rng.normal(size=d)
    p1 = m.prob(th, x[None])[0]
    qc = bind(m, th, x)
    qc.measure_all()
    shots, reps = 200, 200
    simq = AerSimulator()
    ests = []
    for r in range(reps):
        counts = simq.run(transpile(qc, simq), shots=shots, seed_simulator=1000 + r).result().get_counts()
        ones = sum(v for k, v in counts.items() if k[-1] == "1")
        ests.append(ones / shots)
    ests = np.array(ests)
    report["shots_aer_vs_binomial"] = {"p1_exact": float(p1), "aer_mean": float(ests.mean()),
                                       "aer_var": float(ests.var()), "binomial_var": float(p1 * (1 - p1) / shots)}
    print("shots", report["shots_aer_vs_binomial"])
    out = os.path.join(os.path.dirname(__file__), "..", "results", "tables", "validation_qiskit.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("time", time.time() - t0)
