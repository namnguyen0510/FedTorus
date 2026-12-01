"""Hyper-parameter selection on development seeds (1000-1002), never on the
evaluation seeds.  Criterion: pooled client-validation NLL after federated
calibration.  Writes results/tables/tuning.json with the selected values."""
import itertools, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))   # repository root
GRID = {
    "FedProx": [{"mu": m} for m in [0.001, 0.01, 0.1, 1.0]],
    "FedPA": [{"rho": r, "sgd_lr": l} for r in [0.5, 0.9] for l in [0.01, 0.05]],
    "FOLA": [{"lam": l} for l in [1.0, 10.0, 100.0]],
    "pFedBayes": [{"zeta": z, "rho0": r} for z in [0.1, 1.0, 10.0] for r in [-2.5, -4.0]],
    "FedBE": [{"distill_lr": l} for l in [0.01, 0.05]],
    "FA-LD": [{"eta": e} for e in [5e-4, 2e-3, 5e-3]],
    "FedTorus": [{"gamma": g} for g in [1.0, 0.5]],
}
OUT = "/tmp/tune"


def jobs():
    for ds in ["moons", "random"]:
        for m, grid in GRID.items():
            for i, hp in enumerate(grid):
                yield ds, m, i, hp


def run(job):
    ds, m, i, hp = job
    out = f"{OUT}/{ds}_{m}_{i}.jsonl"
    if os.path.exists(out):
        return
    cmd = [sys.executable, f"{HERE}/run_benchmark.py", "--dataset", ds, "--d", "2", "--qubits", "4", "--alpha", "0.3",
           "--ntrain", "320", "--epochs", "3", "--batch", "16", "--eval_every", "30", "--seeds", "1000", "1001", "1002",
           "--methods", m, "--hp", json.dumps({m: hp}), "--tag", f"tune{i}", "--out", out]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    if part >= 0:
        for j, job in enumerate(jobs()):
            if j % nparts == part:
                run(job)
        sys.exit(0)
    # analysis
    sel, table = {}, {}
    for m, grid in GRID.items():
        scores = []
        for i, hp in enumerate(grid):
            v = []
            for ds in ["moons", "random"]:
                f = f"{OUT}/{ds}_{m}_{i}.jsonl"
                if os.path.exists(f):
                    v += [json.loads(l)["final"]["val_cal_nll"] for l in open(f)]
            scores.append(float(np.mean(v)) if v else np.inf)
            table[f"{m}:{json.dumps(hp)}"] = scores[-1]
        sel[m] = grid[int(np.argmin(scores))]
    json.dump({"selected": sel, "val_cal_nll": table}, open(f"{ROOT}/results/tables/tuning.json", "w"), indent=2)
    print(json.dumps(sel, indent=2))
    for k, v in table.items():
        print(f"{k:55s} {v:.4f}")
