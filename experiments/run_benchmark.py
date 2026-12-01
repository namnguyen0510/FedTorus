"""Benchmark runner: one JSON line per (method, seed) in --out.

Example
  python experiments/run_benchmark.py --dataset moons --d 2 --qubits 4 \
      --alpha 0.3 --seeds 0 1 2 3 4 --methods FedAvg FedTorus --out results/raw/x.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bfqml.circuits import default_layers  # noqa: E402
from bfqml.data import make_dataset  # noqa: E402
from bfqml.fl import FLConfig, run_federated  # noqa: E402
from bfqml.methods.baselines import FALD, FOLA, FedAvg, FedBE, FedPA, FedProx, PFedBayes  # noqa: E402
from bfqml.methods.fedtorus import FedTorus, FedTorusEP  # noqa: E402
from bfqml.simulator import ClientView  # noqa: E402
from bfqml.partition import label_skew, make_clients  # noqa: E402
from bfqml.simulator import QModel  # noqa: E402


def make_method(name, model, clients, cfg, data):
    if name.endswith("-E3"):                        # 3-member ensemble of independent federated runs
        import copy
        from bfqml.methods.fedtorus import Ensemble
        base = name[:-3]

        def factory(seed):
            c2 = copy.copy(cfg)
            c2.seed = seed
            c2.hp = dict(cfg.hp)
            if base in cfg.hp:
                c2.hp[base] = cfg.hp[base]
            return make_method(base, model, clients, c2, data)
        return Ensemble(factory, 3, cfg, name)
    if name == "FedAvg":
        return FedAvg(model, clients, cfg, data)
    if name == "FedAvgM":
        from bfqml.methods.baselines import FedAvgM
        return FedAvgM(model, clients, cfg, data)
    if name == "FedProx":
        return FedProx(model, clients, cfg, data)
    if name == "FedPA":
        return FedPA(model, clients, cfg, data)
    if name == "FOLA":
        return FOLA(model, clients, cfg, data)
    if name == "pFedBayes":
        return PFedBayes(model, clients, cfg, data)
    if name == "FedBE":
        return FedBE(model, clients, cfg, data)
    if name == "FA-LD":
        return FALD(model, clients, cfg, data)
    if name == "FedTorus-EP":
        return FedTorusEP(model, clients, cfg, data)
    if name.startswith("FedTorus"):
        fam = "gauss" if "-G" in name else "vm"
        return FedTorus(model, clients, cfg, data, family=fam, name=name)
    if name == "Central":
        return FedAvg(model, clients, cfg, data)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="moons")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--input_scale", type=float, default=0.0, help="0 = 0.75 for d<=4, 0.5 otherwise")
    ap.add_argument("--readout", default="auto", help="auto = z0 for 2 qubits, maj3 otherwise")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--ntrain", type=int, default=960)
    ap.add_argument("--ntest", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=["FedAvg"])
    ap.add_argument("--hp", default="{}", help="JSON dict: method -> hyper-parameters")
    ap.add_argument("--tag", default="")
    ap.add_argument("--noisy_frac", type=float, default=0.0, help="fraction of clients on a noisy device")
    ap.add_argument("--p_dev", type=float, default=0.0, help="dephasing probability per RY on noisy devices")
    ap.add_argument("--shots", type=int, default=0, help="finite-shot gradient estimates during training")
    ap.add_argument("--wrap", action="store_true", help="clients upload angles reduced to [-pi, pi)")
    ap.add_argument("--init", default="small", help="small: N(0,0.1^2); uniform: U(-pi,pi)")
    ap.add_argument("--mc_samples", type=int, default=64, help="Monte Carlo samples when n > 8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ckpt", action="store_true", help="checkpoint every round and resume a killed run")
    args = ap.parse_args()

    L = args.layers or default_layers(args.qubits)
    scale = args.input_scale or (0.75 if args.d <= 4 else 0.5)
    readout = args.readout if args.readout != "auto" else ("z0" if args.qubits < 3 else "maj3")
    model = QModel(args.qubits, L, args.d, input_scale=scale, readout=readout)
    hp = json.loads(args.hp)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for seed in args.seeds:
        data = make_dataset(args.dataset, args.d, args.ntrain, args.ntest, seed)
        for mname in args.methods:
            K = 1 if mname == "Central" else args.K
            alpha = np.inf if mname == "Central" else args.alpha
            clients = make_clients(data.X_train, data.y_train, K, alpha, seed)
            hp2 = dict(hp)
            hp2["_wrap_upload"] = bool(args.wrap)
            cfg = FLConfig(K=K, rounds=args.rounds, local_epochs=args.epochs, batch=args.batch, lr=args.lr,
                           seed=seed, eval_every=args.eval_every, hp=hp2,
                           init_std=0.1 if args.init == "small" else 0.0, mc_samples=args.mc_samples)
            method = make_method(mname, model, clients, cfg, data)
            if args.init == "uniform":
                method.theta = np.random.default_rng(seed).uniform(-np.pi, np.pi, model.P)
            n_noisy = int(round(args.noisy_frac * K))
            if n_noisy > 0 or args.shots > 0:
                method.views = [ClientView(model, p_dev=(args.p_dev if k < n_noisy else 0.0), shots=args.shots,
                                           seed=seed * 100 + k) for k in range(K)]
            Xv = np.concatenate([c.X_val for c in clients])
            yv = np.concatenate([c.y_val for c in clients])
            t0 = time.time()
            ckpt = None
            if args.ckpt:
                import hashlib
                cdir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "_ckpt")
                os.makedirs(cdir, exist_ok=True)
                sig = hashlib.md5(json.dumps([vars(args).get(k) for k in sorted(vars(args)) if k not in
                                              ("seeds", "methods", "out", "verbose", "ckpt")] +
                                             [hp.get(mname, {})], sort_keys=True, default=str).encode()).hexdigest()[:10]
                ckpt = os.path.join(cdir, f"{args.tag}_{args.dataset}_{args.d}_{args.qubits}_{mname}_{seed}_{sig}.pkl")
            hist = run_federated(method, model, data, cfg, np.random.default_rng(seed + 5),
                                 log_prefix=f"[{mname} s{seed}]", verbose=args.verbose, val=(Xv, yv), ckpt=ckpt)
            rec = {"tag": args.tag, "dataset": args.dataset, "d": args.d, "qubits": args.qubits, "layers": L,
                   "P": model.P, "input_scale": scale, "readout": readout, "alpha": args.alpha, "K": K, "ntrain": args.ntrain, "rounds": args.rounds,
                   "epochs": args.epochs, "method": mname, "seed": seed, "label_skew": label_skew(clients),
                   "history": hist, "final": hist[-1],
                   "seconds": time.time() - t0 + getattr(method, "_resumed_elapsed", 0.0),
                   "comm_floats_per_round": int(K * (method.comm_up + method.comm_down)),
                   "hardware_circuits": method.cost.hardware_circuits(model.P),
                   "grad_evals": method.cost.grad, "fwd_evals": method.cost.fwd,
                   "hp": hp.get(mname, {}), "noisy_frac": args.noisy_frac, "p_dev": args.p_dev,
                   "shots": args.shots, "wrap": bool(args.wrap), "init": args.init, "batch": args.batch}
            if hasattr(method, "history_kappa") and method.history_kappa:
                kap = np.array(method.history_kappa[-1])
                rec["kappa_final_median"] = float(np.median(kap))
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if ckpt is not None and os.path.exists(ckpt):
                os.remove(ckpt)
            f = hist[-1]
            print(f"{args.dataset}-{args.d}D n={args.qubits} a={args.alpha} {mname:12s} seed={seed} "
                  f"acc={f['acc']:.3f} nll={f['nll']:.3f} ece={f['ece']:.3f} brier={f['brier']:.3f} "
                  f"| cal nll={f.get('cal_nll', float('nan')):.3f} ece={f.get('cal_ece', float('nan')):.3f} ({f.get('cal_choice','')}) "
                  f"ood={f.get('ood_auroc_entropy', float('nan')):.3f} t={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
