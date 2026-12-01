"""Statistics for the ICDCS 2027 manuscript.

Reads the raw run records in results/raw and writes numbers.json, the single
source of every number quoted in main.tex, figure captions and tables.

Statistical protocol
- Unit of analysis: one training run, identified by (setting, seed). Runs that share a
  seed share the data draw and the client partition, so comparisons are paired.
- Effect size: mean paired difference, FedTorus minus baseline, with a 95% percentile
  bootstrap interval (10,000 resamples of the pairs).
- Test: two-sided Wilcoxon signed-rank test over the pairs, Holm-Bonferroni adjusted
  over the eight baselines of a metric.
- Ranks: methods ranked by their per-setting mean (ties share the average rank), then
  averaged over settings; Friedman test over settings.
- Spread: sample standard deviation (ddof = 1) over seeds.
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASELINES, METHODS, METRICS, ROOT, SCALING_METHODS, TAB, by_setting,
                    load, setting)

RNG = np.random.default_rng(20261129)
NBOOT = 10000


def boot_ci(x, n=NBOOT):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm(pvals):
    """Holm-Bonferroni step-down adjustment. pvals: dict name -> p."""
    names = [k for k, v in pvals.items() if np.isfinite(v)]
    order = sorted(names, key=lambda k: pvals[k])
    m = len(order)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    for k, v in pvals.items():
        if k not in adj:
            adj[k] = float("nan")
    return adj


def wilcoxon_p(d, alternative="two-sided"):
    d = np.asarray(d, float)
    if len(d) < 6 or np.allclose(d, 0):
        return float("nan")
    try:
        return float(wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)
    except ValueError:
        return float("nan")


def setting_stats(records, methods):
    out = {}
    for metric in METRICS:
        S, keys = by_setting(records, metric, methods)
        sign = METRICS[metric][2]
        rows = []
        for s in keys:
            row = {"setting": s, "methods": {}}
            for m in methods:
                vals = list(S[s][m].values())
                if vals:
                    row["methods"][m] = {"mean": float(np.mean(vals)),
                                         "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                         "n": len(vals)}
            means = {m: v["mean"] for m, v in row["methods"].items()}
            row["best"] = max(means, key=lambda m: sign * means[m])
            rows.append(row)
        out[metric] = rows
    return out


def mean_ranks(records, methods):
    out = {}
    for metric in METRICS:
        S, keys = by_setting(records, metric, methods)
        sign = METRICS[metric][2]
        mat = []
        for s in keys:
            if not all(S[s][m] for m in methods):
                continue
            mat.append([sign * np.mean(list(S[s][m].values())) for m in methods])
        mat = np.array(mat)
        R = np.vstack([rankdata(-row) for row in mat])   # 1 = best
        res = {"ranks": {m: float(R[:, i].mean()) for i, m in enumerate(methods)},
               "n_settings": int(len(mat))}
        if len(mat) >= 3:
            st = friedmanchisquare(*[mat[:, i] for i in range(len(methods))])
            res["friedman_chi2"], res["friedman_p"] = float(st.statistic), float(st.pvalue)
        # wins = number of settings where the method has the best mean
        res["wins"] = {m: int(sum(1 for row in R if row[i] == 1.0)) for i, m in enumerate(methods)}
        out[metric] = res
    return out


def grand_means(records, methods):
    out = {}
    for metric in METRICS:
        S, keys = by_setting(records, metric, methods)
        out[metric] = {m: float(np.mean([np.mean(list(S[s][m].values())) for s in keys if S[s][m]]))
                       for m in methods}
    return out


def paired(records, metric, ours="FedTorus", baselines=BASELINES, filt=None):
    """Paired comparison of `ours` against each baseline over matched (setting, seed)."""
    sign = METRICS[metric][2]
    by = defaultdict(dict)
    for r in records:
        if filt is not None and not filt(r):
            continue
        from common import value
        v = value(r, metric)
        if v is not None:
            by[(setting(r), r["seed"])][r["method"]] = v
    res, p2 = {}, {}
    for b in baselines:
        keys = sorted(k for k, d in by.items() if ours in d and b in d)
        if not keys:
            continue
        raw = np.array([by[k][ours] - by[k][b] for k in keys])      # ours minus baseline
        better = sign * raw                                           # > 0 means ours is better
        res[b] = {"n_pairs": len(keys),
                  "mean_diff": float(raw.mean()), "ci95": boot_ci(raw),
                  "median_diff": float(np.median(raw)),
                  "wins": int((better > 1e-12).sum()), "ties": int((np.abs(better) <= 1e-12).sum()),
                  "losses": int((better < -1e-12).sum()),
                  "p_two_sided": wilcoxon_p(better, "two-sided"),
                  "p_one_sided": wilcoxon_p(better, "greater")}
        p2[b] = res[b]["p_two_sided"]
    adj = holm(p2)
    for b in res:
        res[b]["p_holm"] = adj[b]
    return res


def size_class(r):
    return f"{r['d']}D-{r['qubits']}q"


def main():
    main_runs = load("main")
    scal = load("scaling")
    abl = load("ablation")
    scen = {g: load(g) for g in ("noise", "shots", "wrap")}
    N = {}

    # ------------------------------------------------------------------ inventory
    inv = {"main": len(main_runs), "scaling": len(scal), "ablation": len(abl)}
    inv.update({g: len(v) for g, v in scen.items()})
    inv["total"] = int(sum(inv.values()))
    inv["seeds_main"] = sorted({r["seed"] for r in main_runs})
    inv["seeds_scaling"] = sorted({r["seed"] for r in scal})
    inv["main_settings"] = len({setting(r) for r in main_runs})
    inv["scaling_settings"] = len({setting(r) for r in scal})
    inv["sim_hours"] = float(sum(r["seconds"] for g in (main_runs, scal, abl, *scen.values()) for r in g) / 3600)
    N["inventory"] = inv

    # ------------------------------------------------------------------ main grid
    N["main_stats"] = setting_stats(main_runs, METHODS)
    N["main_ranks"] = mean_ranks(main_runs, METHODS)
    N["main_grand_means"] = grand_means(main_runs, METHODS)
    N["main_paired"] = {m: paired(main_runs, m) for m in METRICS}

    # by circuit size class
    classes = sorted({size_class(r) for r in main_runs}, key=lambda c: int(c.split("D")[0]))
    N["main_by_size"] = {}
    for c in classes:
        sub = [r for r in main_runs if size_class(r) == c]
        N["main_by_size"][c] = {
            "settings": sorted({setting(r) for r in sub}),
            "paired_acc": paired(sub, "acc"),
            "paired_nll": paired(sub, "nll"),
            "grand_acc": grand_means(sub, METHODS)["acc"],
            "ranks_acc": mean_ranks(sub, METHODS)["acc"]["ranks"],
        }

    # calibration choices
    N["main_cal_choice"] = {m: dict(Counter(r["final"]["cal_choice"] for r in main_runs if r["method"] == m))
                            for m in METHODS}
    N["main_cal_T_fedtorus"] = {
        "median": float(np.median([r["final"]["cal_T"] for r in main_runs if r["method"] == "FedTorus"])),
        "min": float(np.min([r["final"]["cal_T"] for r in main_runs if r["method"] == "FedTorus"])),
        "max": float(np.max([r["final"]["cal_T"] for r in main_runs if r["method"] == "FedTorus"]))}
    # raw (uncalibrated) predictive of FedTorus vs deployed
    N["main_raw_vs_deployed"] = {}
    for m in METHODS:
        rr = [r for r in main_runs if r["method"] == m]
        N["main_raw_vs_deployed"][m] = {
            "raw_acc": float(np.mean([r["final"]["acc"] for r in rr])),
            "cal_acc": float(np.mean([r["final"]["cal_acc"] for r in rr])),
            "raw_nll": float(np.mean([r["final"]["nll"] for r in rr])),
            "cal_nll": float(np.mean([r["final"]["cal_nll"] for r in rr])),
            "raw_ece": float(np.mean([r["final"]["ece"] for r in rr])),
            "cal_ece": float(np.mean([r["final"]["cal_ece"] for r in rr]))}
    # OOD confidence
    N["main_ood_conf"] = {m: float(np.mean([r["final"]["mean_conf_ood"] for r in main_runs if r["method"] == m]))
                          for m in METHODS}

    # ------------------------------------------------------------------ scaling
    N["scaling_stats"] = setting_stats(scal, SCALING_METHODS)
    N["scaling_ranks"] = mean_ranks(scal, SCALING_METHODS)
    N["scaling_grand_means"] = grand_means(scal, SCALING_METHODS)
    N["scaling_paired"] = {m: paired(scal, m, baselines=SCALING_METHODS[:-1]) for m in METRICS}
    N["scaling_by_q"] = {q: {"acc": paired([r for r in scal if r["qubits"] == q], "acc", baselines=SCALING_METHODS[:-1]),
                             "nll": paired([r for r in scal if r["qubits"] == q], "nll", baselines=SCALING_METHODS[:-1])}
                         for q in (12, 16)}
    N["scaling_cal_choice"] = dict(Counter(r["final"]["cal_choice"] for r in scal if r["method"] == "FedTorus"))
    # worst-case seed at 16 qubits (near chance for every method?)
    worst = defaultdict(dict)
    for r in scal:
        worst[(setting(r), r["seed"])][r["method"]] = r["final"]["cal_acc"]
    N["scaling_near_chance_runs"] = [
        {"setting": k[0], "seed": k[1], "acc": v} for k, v in worst.items() if max(v.values()) < 0.56]

    # size curve, d = n under Dir(0.3), main (4q, 8q) + scaling (12q, 16q)
    curve = {}
    for ds in ("moons", "random"):
        curve[ds] = {}
        for m in SCALING_METHODS:
            pts = []
            for q, d, recs in ((4, 4, main_runs), (8, 8, main_runs), (12, 12, scal), (16, 16, scal)):
                for metric in ("acc", "nll"):
                    pass
                vals_acc = [r["final"]["cal_acc"] for r in recs
                            if r["dataset"] == ds and r["qubits"] == q and r["d"] == d and r["alpha"] == 0.3 and r["method"] == m]
                vals_nll = [r["final"]["cal_nll"] for r in recs
                            if r["dataset"] == ds and r["qubits"] == q and r["d"] == d and r["alpha"] == 0.3 and r["method"] == m]
                pts.append({"q": q, "n": len(vals_acc), "acc": vals_acc, "nll": vals_nll,
                            "acc_mean": float(np.mean(vals_acc)), "acc_sd": float(np.std(vals_acc, ddof=1)),
                            "nll_mean": float(np.mean(vals_nll)), "nll_sd": float(np.std(vals_nll, ddof=1))})
            curve[ds][m] = pts
    N["size_curve"] = curve
    # best method per (dataset, q) in the size curve
    N["size_curve_best"] = {ds: {str(p["q"]): max(SCALING_METHODS, key=lambda m: [x for x in curve[ds][m] if x["q"] == p["q"]][0]["acc_mean"])
                                 for p in curve[ds]["FedTorus"]} for ds in curve}

    # ------------------------------------------------------------------ scenarios
    benign = [r for r in main_runs if r["d"] == 2 and r["qubits"] == 4 and r["alpha"] == 0.3]
    bidx = {(r["dataset"], r["method"], r["seed"]): r for r in benign}
    N["scenario"] = {}
    for g, recs in scen.items():
        sc = {"stats": setting_stats(recs, METHODS), "paired_vs_baselines": {
            "acc": paired(recs, "acc"), "nll": paired(recs, "nll")}, "drop": {}}
        for m in METHODS:
            d_all, d_ds = [], defaultdict(list)
            for r in recs:
                if r["method"] != m:
                    continue
                b = bidx.get((r["dataset"], m, r["seed"]))
                if b is None:
                    continue
                dlt = r["final"]["cal_acc"] - b["final"]["cal_acc"]
                d_all.append(dlt)
                d_ds[r["dataset"]].append(dlt)
            sc["drop"][m] = {"mean": float(np.mean(d_all)), "ci95": boot_ci(d_all), "n": len(d_all),
                             "values": [float(x) for x in d_all],
                             "by_dataset": {k: float(np.mean(v)) for k, v in d_ds.items()},
                             "worst": float(np.min(d_all))}
        sc["cal_choice_fedtorus"] = dict(Counter(r["final"]["cal_choice"] for r in recs if r["method"] == "FedTorus"))
        N["scenario"][g] = sc
    N["benign_stats"] = setting_stats(benign, METHODS)

    # ------------------------------------------------------------------ ablation
    abl_methods = sorted({r["method"] for r in abl})
    N["ablation_stats"] = setting_stats(abl + benign, abl_methods + ["FedTorus"])

    # ------------------------------------------------------------------ cost
    cost = defaultdict(dict)
    for r in main_runs + scal:
        q = r["qubits"]
        c = cost[r["method"]].setdefault(str(q), {"P": r["P"], "floats_per_round": r["comm_floats_per_round"],
                                                   "circuits": [], "seconds": [], "rounds": r["rounds"]})
        c["circuits"].append(r["hardware_circuits"])
        c["seconds"].append(r["seconds"])
    for m in cost:
        for q in cost[m]:
            cost[m][q]["circuits"] = float(np.mean(cost[m][q]["circuits"]))
            cost[m][q]["seconds"] = float(np.mean(cost[m][q]["seconds"]))
    N["cost"] = cost

    # ------------------------------------------------------------------ diagnostics (copied tables)
    dr = json.load(open(os.path.join(TAB, "drawbacks.json")))
    N["d5_shot_cost"] = dr["D5_shot_cost"]
    N["d2_conflict_keys"] = list(dr["D2_conflict"].keys())
    N["d3_damping"] = dr["D3_damping"]
    N["d1_wrap_keys"] = list(dr["D1_wraparound"].keys())
    N["validation"] = json.load(open(os.path.join(TAB, "validation_qiskit.json")))

    out = os.path.join(ROOT, "numbers.json")
    json.dump(N, open(out, "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    main()
