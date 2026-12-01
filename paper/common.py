"""Shared loading and naming for the analysis behind the paper.

Every number in the paper is computed from the raw run records in
results/raw (evaluation seeds 5-9, and 3-9 for the 12- and 16-qubit study).
Outputs go to paper/numbers.json, paper/tables/ and paper/figures/.
Set RAW_DIR to analyse the run records of a re-run campaign (for example
RAW_DIR=runs/raw); RESULTS_DIR moves both raw/ and tables/.
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE                                            # outputs of the paper scripts
REPO = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.environ.get("RESULTS_DIR") or os.path.join(REPO, "results"))
RAW = os.path.abspath(os.environ.get("RAW_DIR") or os.path.join(RES, "raw"))   # run records (*.jsonl)
TAB = os.path.join(RES, "tables")

METHODS = ["FedAvg", "FedAvgM", "FedProx", "FedPA", "FOLA", "pFedBayes", "FedBE", "FA-LD", "FedTorus"]
BASELINES = METHODS[:-1]
SCALING_METHODS = ["FedAvg", "FedAvgM", "FedProx", "FOLA", "pFedBayes", "FedTorus"]
POINT_METHODS = ["FedAvg", "FedAvgM", "FedProx"]           # non-Bayesian
BAYES_METHODS = ["FedPA", "FOLA", "pFedBayes", "FedBE", "FA-LD"]

# Plotly's default qualitative palette (plotly.colors.qualitative.Plotly)
PLOTLY = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
          "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]

# metric key in record["final"], label, sign (+1 = higher is better)
METRICS = {
    "acc": ("cal_acc", "Accuracy", +1),
    "nll": ("cal_nll", "NLL", -1),
    "ece": ("cal_ece", "ECE", -1),
    "brier": ("cal_brier", "Brier score", -1),
    "auroc": ("ood_auroc_entropy", "OOD AUROC", +1),
}


def load(group):
    path = os.path.join(RAW, f"{group}.jsonl")
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def part(alpha):
    if alpha is None or (isinstance(alpha, float) and math.isinf(alpha)):
        return "IID"
    return f"Dir({alpha:g})"


def setting(r):
    return f"{r['dataset']}-{r['d']}D ({r['qubits']}q), {part(r['alpha'])}"


def setting_key(r):
    a = r["alpha"]
    a = 1e9 if (a is None or (isinstance(a, float) and math.isinf(a))) else a
    return (r["dataset"], r["d"], r["qubits"], -a)


def value(r, metric):
    key = METRICS[metric][0]
    v = r["final"].get(key)
    if v is None:
        return None
    v = float(v)
    return v if np.isfinite(v) else None


def by_setting(records, metric, methods):
    """setting -> method -> {seed: value}"""
    S = defaultdict(lambda: defaultdict(dict))
    order = {}
    for r in records:
        if r["method"] not in methods:
            continue
        v = value(r, metric)
        if v is None:
            continue
        s = setting(r)
        S[s][r["method"]][r["seed"]] = v
        order[s] = setting_key(r)
    keys = sorted(S.keys(), key=lambda s: order[s])
    return S, keys
