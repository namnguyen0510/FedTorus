"""Run the full experimental campaign as a resumable job queue.

usage: python experiments/orchestrate.py <worker_id> <n_workers> [group ...]
Each job appends JSON lines to results/raw/<group>.jsonl; a job is skipped
when its (group, dataset, d, alpha, method, seed, scenario) key is present.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))   # repository root
RAW = os.path.join(ROOT, "results", "raw")
HP = {"FedProx": {"mu": 0.1}, "FedPA": {"rho": 0.5, "sgd_lr": 0.05}, "FOLA": {"lam": 1.0},
      "pFedBayes": {"zeta": 0.1, "rho0": -2.5}, "FedBE": {"distill_lr": 0.01}, "FA-LD": {"eta": 5e-4},
      "FedTorus": {"temporal": 5, "shrink": 0.5, "select_val": True, "server_mom": 0.5, "mom_scale": "agree"},
      "FedTorus-noMom": {"temporal": 5, "shrink": 0.5, "select_val": True},
      "FedAvgM": {"server_mom": 0.5},
      "FedTorus-G": {"temporal": 5, "shrink": 0.5},
      "FedTorus-noTemporal": {"temporal": 0, "shrink": 0.5},
      "FedTorus-noShrink": {"temporal": 5},
      "FedTorus-point": {"temporal": 5, "shrink": 0.5, "only_point": True},
      "FedTorus-noSelect": {"temporal": 5, "shrink": 0.5},
      "FedTorus-EP": {"damping": 0.5}}
BASE = ["FedAvg", "FedAvgM", "FedProx", "FedPA", "FOLA", "pFedBayes", "FedBE", "FA-LD", "FedTorus"]
COMMON = ["--ntrain", "320", "--epochs", "3", "--batch", "16", "--rounds", "30", "--eval_every", "5"]


def jobs():
    J = []
    # main benchmark: moons / random, 2D-4D-8D, IID and non-IID
    for ds in ["moons", "random"]:
        for d, n in [(2, 4), (4, 4), (8, 8)]:
            for alpha in ["inf", "0.3"]:
                for m in BASE:
                    J.append(("main", ds, d, n, alpha, m, []))
        for m in BASE:
            J.append(("main", ds, 2, 4, "0.1", m, []))
    # ablations
    for ds in ["moons", "random"]:
        for m in ["FedTorus-G", "FedTorus-noTemporal", "FedTorus-noShrink", "FedTorus-point", "FedTorus-EP"]:
            J.append(("ablation", ds, 2, 4, "0.3", m, []))
    # quantum-specific scenarios
    for ds in ["moons", "random"]:
        for m in BASE:
            J.append(("noise", ds, 2, 4, "0.3", m, ["--noisy_frac", "0.5", "--p_dev", "0.03"]))
            J.append(("shots", ds, 2, 4, "0.3", m, ["--shots", "100"]))
            J.append(("wrap", ds, 2, 4, "0.3", m, ["--wrap", "--init", "uniform"]))
    # qubit scaling (d = n), fewer seeds; Monte Carlo predictive for n > 8
    # (16 qubits: the reduced budget R = 15, E = 2; experiments/queue16.py runs the same jobs with
    #  per-round checkpoints, which survive restarts of the machine)
    for n in [12, 16]:
        meths = ["FedAvg", "FedAvgM", "FedProx", "FOLA", "pFedBayes", "FedTorus"]
        for ds in ["random", "moons"]:
            for m in meths:
                extra = (["--ntest", "500", "--mc_samples", "32"] if n == 12 else
                         ["--ntest", "300", "--mc_samples", "16", "--rounds", "15", "--epochs", "2",
                          "--eval_every", "15"])
                J.append(("scaling", ds, n, n, "0.3", m, extra))
    return J


SCALING_HP = {k: dict(v) for k, v in HP.items()}
SCALING_HP["FedTorus"]["scales"] = [1.0]
SCALING_HP["pFedBayes"]["scales"] = [1.0]


def key(j):
    g, ds, d, n, a, m, extra = j
    return f"{g}|{ds}|{d}|{n}|{a}|{m}|{' '.join(extra)}"


def main():
    """Jobs that share (group, data, qubits, alpha, scenario) run in one
    process, so the JAX kernels compile once per configuration."""
    wid, nw = int(sys.argv[1]), int(sys.argv[2])
    groups = sys.argv[3:] or None
    os.makedirs(RAW, exist_ok=True)
    done = set()
    marker = os.path.join(RAW, f"_done_{wid}.txt")
    for f in os.listdir(RAW):
        if f.startswith("_done_"):
            done |= set(open(os.path.join(RAW, f)).read().split("\n"))
    configs = {}
    for j in jobs():
        if key(j) in done or (groups and j[0] not in groups):
            continue
        g, ds, d, n, a, m, extra = j
        configs.setdefault((g, ds, d, n, a, tuple(extra)), []).append(j)
    for i, (cfgkey, js) in enumerate(sorted(configs.items(), key=lambda kv: (kv[0][3], kv[0][0]))):
        if i % nw != wid:
            continue
        g, ds, d, n, a, extra = cfgkey
        methods = [j[5] for j in js]
        out = os.path.join(RAW, f"{g}.jsonl")
        seeds = ["0", "1", "2"] if g == "scaling" else ["0", "1", "2", "3", "4"]
        hp = SCALING_HP if g == "scaling" else HP
        cmd = [sys.executable, os.path.join(HERE, "run_benchmark.py"), "--dataset", ds, "--d", str(d),
               "--qubits", str(n), "--alpha", a, "--methods", *methods, "--seeds", *seeds,
               "--hp", json.dumps(hp), "--tag", g, "--out", out] + COMMON + list(extra)
        r = subprocess.run(cmd, capture_output=True, text=True)
        with open(os.path.join(RAW, f"_log_{wid}.txt"), "a") as fh:
            fh.write(f"== {cfgkey} {methods}\n" + "\n".join(l for l in r.stdout.splitlines() if "Warn" not in l) + "\n")
            if r.returncode != 0:
                fh.write("ERROR\n" + r.stderr[-3000:] + "\n")
        if r.returncode == 0:
            with open(marker, "a") as fh:
                fh.write("\n".join(key(j) for j in js) + "\n")


if __name__ == "__main__":
    main()
