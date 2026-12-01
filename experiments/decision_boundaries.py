"""Decision regions of the deployed global models, drawn on the 2D plane of
the input space that carries the class structure.

Every protocol is retrained with the same call as experiments/run_benchmark.py
(K = 8 clients, R = 30 rounds of E = 3 local epochs, batch 16), and the
predictive that federated calibration deploys (posterior scale and logit
temperature chosen on the pooled client validation sets) is evaluated on a
grid of that plane.  The test accuracy of every retrained run is compared
with its record in results/raw/main.jsonl.

The class plane:
  * d = 2: the input plane itself;
  * moons, d > 2: the plane of the two moons coordinates (bfqml.data pads the
    moons with d - 2 Gaussian nuisance coordinates and rotates them by a
    random orthogonal matrix Q); the nuisance coordinates are set to zero;
  * random, d = 4: the plane of the two informative features of
    make_classification (the other two features are noise and are set to
    their training mean).  For d >= 6 the class structure is not planar.

The paper shows, for each dataset, the run of the main benchmark with the
largest accuracy margin of FedTorus over the best baseline among the runs
whose class structure lies on a plane:
    python experiments/decision_boundaries.py --select
which picks moons (d = 8, 8 qubits, Dir(0.3), seed 5) and random (d = 4,
4 qubits, IID, seed 7).  A single run:
    python experiments/decision_boundaries.py --dataset moons --d 2 --alpha 0.3 --seed 5
writes results/raw/boundaries_<dataset>_d<d>_a<alpha>_s<seed>.npz and .json
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from sklearn.datasets import make_classification, make_moons  # noqa: E402

from bfqml.data import _random_orthogonal, make_dataset  # noqa: E402
from bfqml.fl import FLConfig, apply_temperature, run_federated  # noqa: E402
from bfqml.partition import make_clients  # noqa: E402
from bfqml.simulator import QModel  # noqa: E402
from experiments.orchestrate import COMMON, HP  # noqa: E402
from experiments.run_benchmark import make_method  # noqa: E402

METHODS = ["FedAvg", "FedAvgM", "FedProx", "FedPA", "FOLA", "pFedBayes", "FedBE", "FA-LD", "FedTorus"]
RAW = os.path.join(ROOT, "results", "raw")
N_SERVER = 200                                     # default of bfqml.data.make_dataset


def common_args():
    a = dict(zip(COMMON[::2], COMMON[1::2]))
    return int(a["--ntrain"]), int(a["--epochs"]), int(a["--batch"]), int(a["--rounds"])


def alpha_tag(a):
    return "inf" if math.isinf(a) else f"{a:g}"


def records():
    out = defaultdict(dict)
    for line in open(os.path.join(RAW, "main.jsonl")):
        r = json.loads(line)
        a = float(r["alpha"]) if r["alpha"] is not None else math.inf
        out[(r["dataset"], r["d"], r["qubits"], a, r["seed"])][r["method"]] = r["final"]["cal_acc"]
    return out


def planar(ds, d):
    return d == 2 or ds == "moons" or (ds == "random" and max(2, d // 2) == 2)


def select():
    """Run with the largest margin of FedTorus over the best baseline, per dataset."""
    best = {}
    for (ds, d, n, a, seed), m in records().items():
        if not planar(ds, d) or "FedTorus" not in m:
            continue
        margin = m["FedTorus"] - max(v for k, v in m.items() if k != "FedTorus")
        if ds not in best or margin > best[ds][0]:
            best[ds] = (margin, d, n, a, seed)
    return best


def class_plane(ds, d, seed, data, n_train, n_test):
    """Return to_input(U) -> standardised inputs for plane coordinates U (m x 2)
    and coords(X) -> plane coordinates of standardised inputs X."""
    if d == 2:
        return (lambda U: np.asarray(U, np.float32)), (lambda X: np.asarray(X)[:, :2])
    if ds == "moons":                               # replicate the generator of bfqml.data
        rng = np.random.default_rng(seed)
        n_total = n_train + n_test + N_SERVER
        X2, _ = make_moons(n_total, noise=0.2, random_state=seed)
        X2 = X2 - X2.mean(0)
        Z = rng.normal(0.0, 0.5, size=(n_total, d - 2))
        Q = _random_orthogonal(d, rng)
        X = np.concatenate([X2, Z], 1) @ Q.T
        perm = rng.permutation(n_total)
        assert np.allclose((X[perm[:n_train]] - data.mean) / data.std, data.X_train), "generator mismatch"
        to_input = lambda U: (((np.asarray(U) @ Q[:, :2].T) - data.mean) / data.std).astype(np.float32)
        coords = lambda Xs: ((np.asarray(Xs) * data.std + data.mean) @ Q)[:, :2]
        return to_input, coords
    if ds == "random" and max(2, d // 2) == 2:      # columns of the two informative features
        kw = dict(n_samples=n_train + n_test + N_SERVER, n_features=d, n_informative=2, n_redundant=0,
                  n_repeated=0, n_classes=2, n_clusters_per_class=2, class_sep=1.0, flip_y=0.03,
                  random_state=seed)
        Xs, _ = make_classification(**kw)
        Xu, _ = make_classification(shuffle=False, **kw)        # informative features come first
        cols = [next(c for c in range(d) if np.allclose(np.sort(Xs[:, c]), np.sort(Xu[:, j]))) for j in range(2)]

        def to_input(U):
            X = np.zeros((len(U), d), np.float32)                # noise features at their training mean
            X[:, cols] = U
            return X
        return to_input, (lambda Xs_: np.asarray(Xs_)[:, cols])
    raise ValueError(f"{ds} with d = {d} has no 2D class plane")


def main(ds, d, alpha, seed, G=101, methods=METHODS):
    ntrain, epochs, batch, rounds = common_args()
    n = 4 if d <= 4 else d
    data = make_dataset(ds, d, ntrain, 1000, seed)
    model = QModel(n, 4, d, input_scale=0.75 if d <= 4 else 0.5, readout="maj3")
    to_input, coords = class_plane(ds, d, seed, data, ntrain, 1000)
    clients0 = make_clients(data.X_train, data.y_train, 8, alpha, seed)
    Utr = coords(np.concatenate([c.X for c in clients0]))
    lim = float(np.ceil((np.abs(Utr).max() + 0.3) * 10) / 10)
    g = np.linspace(-lim, lim, G)
    UU, VV = np.meshgrid(g, g)
    grid = to_input(np.stack([UU.ravel(), VV.ravel()], 1))
    rec = records().get((ds, d, n, alpha, seed), {})
    out = {"grid": g, "U_train": Utr, "y_train": np.concatenate([c.y for c in clients0])}
    summary = {"_setting": {"dataset": ds, "d": d, "qubits": n, "alpha": alpha_tag(alpha), "seed": seed}}
    for name in methods:
        clients = make_clients(data.X_train, data.y_train, 8, alpha, seed)
        hp = dict(HP)
        hp["_wrap_upload"] = False
        cfg = FLConfig(K=8, rounds=rounds, local_epochs=epochs, batch=batch, lr=0.05, seed=seed, eval_every=5,
                       hp=hp, init_std=0.1, mc_samples=64)
        meth = make_method(name, model, clients, cfg, data)
        Xv = np.concatenate([c.X_val for c in clients])
        yv = np.concatenate([c.y_val for c in clients])
        t0 = time.time()
        fin = run_federated(meth, model, data, cfg, np.random.default_rng(seed + 5), val=(Xv, yv))[-1]
        cands = meth.predictive_candidates() if hasattr(meth, "predictive_candidates") else {"default": meth.predictive()}
        cp = cands[fin["cal_choice"]]
        p_grid = apply_temperature(cp.prob(model, grid, cfg, np.random.default_rng(0)), fin["cal_T"])
        out[f"{name}__p"] = p_grid.reshape(G, G)
        summary[name] = {"choice": fin["cal_choice"], "T": fin["cal_T"], "acc": fin["cal_acc"],
                         "acc_recorded": rec.get(name), "seconds": time.time() - t0}
        print(ds, d, name, json.dumps(summary[name]), flush=True)
    os.makedirs(RAW, exist_ok=True)
    base = os.path.join(RAW, f"boundaries_{ds}_d{d}_a{alpha_tag(alpha)}_s{seed}")
    np.savez_compressed(base + ".npz", **out)
    with open(base + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print("written", base + ".npz")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="the runs shown in the paper (largest FedTorus margin)")
    ap.add_argument("--dataset", default="moons")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--grid", type=int, default=101)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()
    if a.select:
        sel = select()
        with open(os.path.join(RAW, "boundaries_selected.json"), "w") as fh:
            json.dump({ds: {"margin": m, "d": d, "qubits": n, "alpha": alpha_tag(al), "seed": s}
                       for ds, (m, d, n, al, s) in sorted(sel.items())}, fh, indent=1)
        for ds, (m, d, n, al, s) in sorted(sel.items()):
            print(f"selected {ds}: d={d} n={n} alpha={alpha_tag(al)} seed={s} margin={m:+.3f}", flush=True)
            main(ds, d, al, s, G=a.grid, methods=a.methods)
    else:
        main(a.dataset, a.d, a.alpha, a.seed, G=a.grid, methods=a.methods)
