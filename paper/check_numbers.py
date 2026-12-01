"""Check the numbers quoted in the paper against the experimental records.

usage: python paper/check_numbers.py path/to/main.tex [path/to/manuscript/tables]

Run after paper/analysis.py.  Each check rebuilds a fragment of the text from
the computed value (paper/numbers.json, results/tables/*.json or the raw
records) and looks for it in main.tex, after removing TeX markup such as
\\textsc{} and $...$, so a stale number fails loudly.  With the second
argument, the accuracy table of the manuscript is also compared byte for
byte with paper/tables/tab_accuracy.tex.  Exit code 1 on any failure.
"""
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, TAB, load  # noqa: E402

RAW = os.path.join(os.path.dirname(TAB), "raw")             # shipped diagnostics (boundaries)

N = json.load(open(os.path.join(ROOT, "numbers.json")))
TEX_PATH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PAPER_TEX", "main.tex")
SRC = open(TEX_PATH).read()


def norm(t):
    t = re.sub(r"\\textsc\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\textbf\{([^}]*)\}", r"\1", t)
    t = t.replace("$", "").replace("~", " ").replace("\\%", "%").replace("{,}", ",").replace("\\,", "")
    return re.sub(r"\s+", " ", t)


TEX = norm(SRC[SRC.index(r"\begin{abstract}"):])
FAIL, N_OK = [], [0]


def has(fragment, why):
    frag = norm(fragment)
    if frag in TEX:
        N_OK[0] += 1
    else:
        FAIL.append(f"{why}: expected to find  >>{frag}<<")


def true(cond, why):
    if cond:
        N_OK[0] += 1
    else:
        FAIL.append(f"{why}: condition is false")


f1 = lambda x: f"{x:.1f}"
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
pts = lambda x: 100 * x


def pfmt(p):
    if p < 1e-4:
        return "p<10^{-4}"
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}" if p < 0.01 else (f"p={p:.3f}".rstrip("0") if p < 0.1 else f"p={p:.2f}")


MP, SZ, SC = N["main_paired"], N["main_by_size"], N["scenario"]
RK, SR, SP = N["main_ranks"], N["scaling_ranks"], N["scaling_paired"]
drop = lambda g, m: -pts(SC[g]["drop"][m]["mean"])
BAYES_OTHER = ["FedPA", "pFedBayes", "FedBE", "FA-LD"]
BASE = ["FedAvg", "FedAvgM", "FedProx", "FedPA", "FOLA", "pFedBayes", "FedBE", "FA-LD"]

# ---------------------------------------------------------------- abstract
for key in ("acc", "nll", "brier"):
    r = RK[key]["ranks"]
    true(min(r, key=r.get) == "FedTorus", f"best mean rank in {key} (abstract)")
has("eight state-of-the-art methods using quantum neural networks with 4 to 16 qubits", "abstract scope")

# ---------------------------------------------------------------- introduction, summary of results
a, m = MP["acc"]["FedAvg"], MP["acc"]["FedAvgM"]
has(f"over {a['n_pairs']} paired evaluations it is {f2(pts(a['mean_diff']))} points more accurate than FedAvg "
    f"(95% CI {f2(pts(a['ci95'][0]))} to {f2(pts(a['ci95'][1]))}) and {f2(pts(m['mean_diff']))} points more accurate "
    f"than FedAvgM ({f2(pts(m['ci95'][0]))} to {f2(pts(m['ci95'][1]))})", "intro RQ1")
gm = N["main_grand_means"]["acc"]
true(max(gm, key=gm.get) == "FedTorus", "best mean accuracy")
s2, s8 = SZ["2D-4q"]["paired_acc"]["FedAvg"], SZ["8D-8q"]["paired_acc"]["FedAvg"]
has(f"grows from {f2(pts(s2['mean_diff']))} points with 2 input features to {f2(pts(s8['mean_diff']))} points with 8",
    "intro size trend")
has(f"loses {f2(drop('shots', 'FedTorus'))} percentage points with 100-shot measurements, while FOLA loses "
    f"{f1(drop('shots', 'FOLA'))}", "intro shots")
has(f"with wrapped uploads it loses {f1(drop('wrap', 'FedTorus'))} point and FedAvgM loses {f1(drop('wrap', 'FedAvgM'))}",
    "intro wrap")
has(f"with half of the clients on noisy devices it loses {f1(drop('noise', 'FedTorus'))} points", "intro noise")
true(f1(drop("noise", "FedTorus")) == f1(drop("noise", "FedAvgM")), "noise: as much as FedAvgM")
others = [b for b in BASE if b != "FedAvgM"]
true(sum(drop("noise", "FedTorus") > drop("noise", b) for b in others) == 6, "noise: more than six of the other seven")
# paired Wilcoxon tests on the losses (FedTorus loss minus baseline loss over the 10 pairs)
noise_vals = {mm: np.array(SC["noise"]["drop"][mm]["values"]) for mm in SC["noise"]["drop"]}
p_loss = [wilcoxon(noise_vals["FedTorus"] - noise_vals[b]).pvalue for b in BASE]
has(f"no difference in loss is significant (p\\ge{math.floor(min(p_loss) * 100) / 100:.2f})", "noise: loss tests")
spa = SP["acc"]["FedAvgM"]
has(f"is on par with FedAvgM (+{f2(pts(spa['mean_diff']))} points, {pfmt(spa['p_two_sided'])})", "intro RQ3")
d5 = N["d5_shot_cost"]
i8192 = d5["budgets"].index(8192)
ps, mc = d5["per_shot"][i8192], d5["mc_S128"][i8192]
has(f"error of {ps:.4f} at 8192 shots, {mc / ps:.1f}\\times lower than a Monte Carlo average over 128 posterior draws",
    "intro per-shot")

# ---------------------------------------------------------------- RQ1
r = RK["acc"]
has(f"best mean rank, {f2(r['ranks']['FedTorus'])} on accuracy against {f2(r['ranks']['FedAvgM'])} for FedAvgM and "
    f"{f2(r['ranks']['FedAvg'])} for FedAvg", "RQ1 ranks")
has(f"most accurate protocol in {r['wins']['FedTorus']} of the {r['n_settings']} settings", "RQ1 settings won")
has(f"more accurate than FedAvg in {a['wins']} of {a['n_pairs']} pairs and less accurate in {a['losses']}, by "
    f"{f2(pts(a['mean_diff']))} points on average (95% CI {f2(pts(a['ci95'][0]))} to {f2(pts(a['ci95'][1]))}, Holm "
    f"{pfmt(a['p_holm'])})", "RQ1 vs FedAvg")
has(f"Against FedAvgM, FedTorus wins {m['wins']} pairs and loses {m['losses']}, by {f2(pts(m['mean_diff']))} points "
    f"({f2(pts(m['ci95'][0]))} to {f2(pts(m['ci95'][1]))}, {pfmt(m['p_holm'])})", "RQ1 vs FedAvgM")
has(f"Against FedProx and FOLA, the margins are {f2(pts(MP['acc']['FedProx']['mean_diff']))} and "
    f"{f2(pts(MP['acc']['FOLA']['mean_diff']))} points", "RQ1 FedProx FOLA")
tr = [pts(MP["acc"][b]["mean_diff"]) for b in BAYES_OTHER]
has(f"trail by {f1(min(tr))} to {f1(max(tr))} points", "RQ1 Bayesian trail")
nl = MP["nll"]
has(f"lowers it by {f3(abs(nl['FedAvg']['mean_diff']))} nats relative to FedAvg and by "
    f"{f3(abs(nl['FedAvgM']['mean_diff']))} nats relative to FedAvgM", "RQ1 NLL")
true(all(nl[b]["p_holm"] < 0.01 for b in BASE), "RQ1 every NLL comparison p<0.01")
r2 = SZ["2D-4q"]["ranks_acc"]["ranks"] if "ranks" in SZ["2D-4q"]["ranks_acc"] else SZ["2D-4q"]["ranks_acc"]
has(f"FedProx has the best mean rank there ({f2(r2['FedProx'])}), ahead of FedTorus ({f2(r2['FedTorus'])}) and FOLA "
    f"({f2(r2['FOLA'])})", "RQ1 2D ranks")
true(all(abs(pts(SZ["2D-4q"]["paired_acc"][b]["mean_diff"])) < 0.1 for b in ("FedProx", "FOLA")), "RQ1 2D level")
has(f"the gain of FedTorus over FedAvg, {f2(pts(s2['mean_diff']))} points, is not significant "
    f"({pfmt(s2['p_two_sided'])})", "RQ1 2D vs FedAvg")
s4 = SZ["4D-4q"]["paired_acc"]["FedAvg"]
rows4 = [row for row in N["main_stats"]["acc"] if "-4D" in row["setting"]]
true(len(rows4) == 4 and all(row["best"] == "FedTorus" for row in rows4), "RQ1 4D: best in all four settings")
has(f"in all four settings, {f2(pts(s4['mean_diff']))} points ahead of FedAvg ({pfmt(s4['p_two_sided'])})", "RQ1 4D")
p8 = SZ["8D-8q"]["paired_acc"]
has(f"FedTorus leads FedAvg by {f2(pts(p8['FedAvg']['mean_diff']))} points ({pfmt(p8['FedAvg']['p_two_sided'])}) and "
    f"FOLA by {f2(pts(p8['FOLA']['mean_diff']))} points ({pfmt(p8['FOLA']['p_two_sided'])}), and only FedAvgM keeps up, "
    f"{f2(pts(p8['FedAvgM']['mean_diff']))} points behind ({pfmt(p8['FedAvgM']['p_two_sided'])})", "RQ1 8D")

# ---------------------------------------------------------------- RQ2
has(f"FedTorus loses at most {f1(max(drop(g, 'FedTorus') for g in ('noise', 'shots', 'wrap')))} points on average in "
    f"each scenario", "RQ2 max loss")
true(max(drop(g, "pFedBayes") for g in ("noise", "shots", "wrap")) <= max(drop(g, "FedTorus") for g in ("noise", "shots", "wrap")),
     "RQ2 pFedBayes comparable stability")
true(all(max(drop(g, b) for g in ("noise", "shots", "wrap")) > 2 for b in ("FOLA", "FedBE", "FA-LD")),
     "RQ2 FOLA FedBE FA-LD lose more than 2 points somewhere")
nd = {b: drop("noise", b) for b in BASE + ["FedTorus"]}
lose = [v for b, v in nd.items() if b != "pFedBayes"]
true(nd["pFedBayes"] <= 0 and min(lose) > 0, "RQ2 noise: all but pFedBayes lose accuracy")
has(f"between {f1(min(lose))} and {f1(max(lose))} points on average", "RQ2 noise range")
pn = SC["noise"]["paired_vs_baselines"]["acc"]
true([b for b in BASE if pn[b]["p_two_sided"] < 0.05] == ["FedPA"], "RQ2 noise: significant only against FedPA")
sh = SC["shots"]["drop"]
has(f"FedTorus loses {f2(drop('shots', 'FedTorus'))} points (95% CI {f1(pts(sh['FedTorus']['ci95'][0]))} to "
    f"{f1(pts(sh['FedTorus']['ci95'][1]))})", "RQ2 shots FedTorus")
has(f"FOLA loses {f1(drop('shots', 'FOLA'))} points ({f1(pts(sh['FOLA']['ci95'][0]))} to "
    f"{f1(pts(sh['FOLA']['ci95'][1]))}), and FA-LD loses {f1(drop('shots', 'FA-LD'))}", "RQ2 shots FOLA")
fo = SC["shots"]["paired_vs_baselines"]["acc"]["FOLA"]
has(f"more accurate than FOLA in all {fo['n_pairs']} pairs, by {f1(pts(fo['mean_diff']))} points "
    f"({pfmt(fo['p_holm'])})", "RQ2 shots vs FOLA")
true(fo["wins"] == fo["n_pairs"], "RQ2 FOLA all pairs")
has(f"FedTorus loses {f1(drop('wrap', 'FedTorus'))} point, about as much as FedAvg ({f1(drop('wrap', 'FedAvg'))}) and "
    f"FOLA ({f1(drop('wrap', 'FOLA'))})", "RQ2 wrap")
wv = SC["wrap"]["drop"]["FedAvgM"]
has(f"{f1(drop('wrap', 'FedAvgM'))} points on average and {f1(-pts(wv['worst']))} points in its worst run", "RQ2 wrap FedAvgM")
pw = SC["wrap"]["paired_vs_baselines"]["acc"]["FedAvgM"]
has(f"Under wrapping, FedTorus is {f1(pts(pw['mean_diff']))} points more accurate than FedAvgM, a gap that is not "
    f"significant with {pw['n_pairs']} pairs ({pfmt(pw['p_holm'])})", "RQ2 wrap FedTorus vs FedAvgM")
true(d5.get("n_inputs", 400) == 400 and d5.get("repeats", 20) == 20, "Fig. shots inputs and repeats")
has("with 400 test inputs and 20 independent repeats", "Fig. shots caption")

# ---------------------------------------------------------------- RQ3
true(SR["acc"]["wins"]["FedTorus"] == 3, "RQ3 three of the four settings")
has(f"best mean rank, {f2(SR['acc']['ranks']['FedTorus'])} against {f2(SR['acc']['ranks']['FedAvgM'])} for FedAvgM "
    f"(Friedman {pfmt(SR['acc']['friedman_p'])})", "RQ3 ranks")
has(f"over the {spa['n_pairs']} paired runs its advantage over FedAvgM is only {f2(pts(spa['mean_diff']))} points "
    f"({f2(pts(spa['ci95'][0]))} to {f2(pts(spa['ci95'][1]))}, {pfmt(spa['p_two_sided'])})", "RQ3 vs FedAvgM")
spf = SP["acc"]["FedAvg"]
has(f"Its advantage over FedAvg is {f2(pts(spf['mean_diff']))} points ({f2(pts(spf['ci95'][0]))} to "
    f"{f2(pts(spf['ci95'][1]))}, {pfmt(spf['p_holm'])})", "RQ3 vs FedAvg")
has(f"its NLL is {f3(abs(SP['nll']['FedAvg']['mean_diff']))} nats lower than that of FedAvg "
    f"({pfmt(SP['nll']['FedAvg']['p_holm'])})", "RQ3 NLL")
has(f"an RMSE of {ps:.4f} at 8192 shots", "RQ3 per-shot")
has(f"stalls at {mc:.3f}", "RQ3 Monte Carlo floor")

# ---------------------------------------------------------------- ablation
cc, scc = N["main_cal_choice"]["FedTorus"], N["scaling_cal_choice"]
has(f"posterior mean in {cc['point']} of {sum(cc.values())} runs, the posterior tempered by s=16 in {cc['s=16.0']} runs "
    f"and by s=4 in {cc['s=4.0']}", "calibration choices")
true(cc.get("s=1.0") == 1, "untempered posterior once")
has(f"posterior mean in {scc['point']} of {sum(scc.values())} runs", "scaling calibration choices")


def paired_mean(recs, a_, b_, key="cal_acc", filt=lambda r: True):
    by = defaultdict(dict)
    for r in recs:
        if filt(r):
            by[(r["dataset"], r["d"], r["qubits"], r["alpha"], r["seed"])][r["method"]] = r["final"][key]
    return float(np.mean([v[a_] - v[b_] for v in by.values() if a_ in v and b_ in v]))


main, scal = load("main"), load("scaling")
avgm8 = pts(paired_mean(main, "FedAvgM", "FedAvg", filt=lambda r: r["d"] == 8))
avgm_s = pts(paired_mean(scal, "FedAvgM", "FedAvg"))
has(f"With 8 input features, FedTorus is {f2(pts(s8['mean_diff']))} points more accurate than FedAvg, and FedAvgM is "
    f"{f2(avgm8)} points more accurate; at 12 and 16 qubits the two leads are {f2(pts(spf['mean_diff']))} and "
    f"{f2(avgm_s)} points", "momentum ablation leads")
has(f"The remaining edge of FedTorus over FedAvgM is {f2(pts(m['mean_diff']))} points over the main grid", "edge")
e = [SZ[k]["paired_acc"]["FedAvgM"] for k in ("2D-4q", "4D-4q", "8D-8q")]
p2 = lambda p: f"p={p:.2f}"                                   # two decimals in this sentence
has(f"it is {f2(pts(e[0]['mean_diff']))} points with 2 input features ({p2(e[0]['p_two_sided'])}), "
    f"{f2(pts(e[1]['mean_diff']))} with 4 ({p2(e[1]['p_two_sided'])}), {f2(pts(e[2]['mean_diff']))} with 8 "
    f"({p2(e[2]['p_two_sided'])}) and {f2(pts(spa['mean_diff']))} at 12 and 16 qubits ({p2(spa['p_two_sided'])})",
    "edge by size")
AB = {row["setting"].split("-")[0]: row["methods"] for row in N["ablation_stats"]["acc"]}
ABN = {row["setting"].split("-")[0]: row["methods"] for row in N["ablation_stats"]["nll"]}
four = ["FedTorus-G", "FedTorus-noShrink", "FedTorus-noTemporal", "FedTorus-point"]
acc_spread = max(max(AB[d][v]["mean"] for v in four) - min(AB[d][v]["mean"] for v in four) for d in AB)
nll_spread = max(max(ABN[d][v]["mean"] for v in four) - min(ABN[d][v]["mean"] for v in four) for d in ABN)
has(f"differ by at most {f1(pts(acc_spread) + 0.049)} points of accuracy and {f3(nll_spread + 0.0005)} nats of NLL"
    if False else f"differ by at most {f1(math.ceil(pts(acc_spread) * 10) / 10)} points of accuracy and "
    f"{f3(math.ceil(nll_spread * 1000) / 1000)} nats of NLL", "variants spread")
true(all(AB[d]["FedTorus-point"]["mean"] == AB[d]["FedTorus-noTemporal"]["mean"] for d in AB), "point = noTemporal acc")
true(all(abs(ABN[d]["FedTorus-point"]["mean"] - ABN[d]["FedTorus-noTemporal"]["mean"]) < 0.001 for d in ABN),
     "point vs noTemporal NLL < 0.001")
ep = AB["moons"]["FedTorus-EP"]
has(f"on moons its accuracy averages {f3(ep['mean'])}, with a standard deviation of {f3(ep['sd'])}", "EP")
gaps = [pts(AB["moons"][v]["mean"] - AB["moons"]["FedTorus"]["mean"]) for v in four]
has(f"{f1(min(gaps))} to {f1(max(gaps))} points more accurate than the full protocol on moons, where it reaches "
    f"{f3(AB['moons']['FedTorus']['mean'])}", "ablation gap moons")
has(f"where it reaches {f3(AB['random']['FedTorus']['mean'])}", "ablation random")
true(all(abs(pts(AB["random"][v]["mean"] - AB["random"]["FedTorus"]["mean"])) < 0.6 for v in four), "random level")

# ---------------------------------------------------------------- experimental design
true(all(r["ntrain"] == 320 for r in main), "320 points")
true({r["seed"] for r in main} == {5, 6, 7, 8, 9} and {r["seed"] for r in scal} == set(range(3, 10)), "seed ranges")
true({r["P"] for r in main + scal} == {32, 64, 96, 128}, "P values")
has("32, 64, 96 and 128 angles at 4, 8, 12 and 16 qubits", "P in text")
has("Each client keeps 15% of its 40 points (6) as its validation set V_k and trains on the other 34 (D_k)",
    "client split")

# ---------------------------------------------------------------- appendices
PR = json.load(open(os.path.join(TAB, "propositions.json")))
true(PR["all_symbolic_identities_hold"], "SymPy identities")
b1, b2, b3 = PR["B1_proposition1"], PR["B2_proposition2"], PR["B3_corollary1_mcvar"]
has(f"match Proposition \\ref{{prop:product}} to {b1['max_rel_error_product_vs_vm'] / 1e-14:.1f}\\times10^{{-14}}",
    "Prop. 1 numerical")
true(b2["exact_max_abs_enum_vs_dephased_qiskit"] <= 1e-15, "Prop. 2 exact to 1e-15")
has(f"the exact average over the 3^6={b2['exact_circuits_per_input']} circuits equals the dephased circuit to 10^{{-15}} "
    f"on {b2['exact_inputs']} inputs, whereas the circuit at the circular means differs by up to "
    f"{b2['exact_max_abs_enum_vs_point_at_means']:.2f}", "Prop. 2 exact")
ratios = [x for v in b3["empirical_over_theory_variance"].values() for x in v if x == x]
true(max(abs(x - 1) for x in ratios) < 0.06, "shot variances within 6%")
has(f"within 6% (standard error {100 * math.sqrt(2 / (b3['repetitions'] - 1)):.1f}%)", "variance standard error")
has(f"{b3['repetitions']:,} repetitions", "repetitions")
VQ = json.load(open(os.path.join(TAB, "validation_qiskit.json")))
vq = max(v["max_abs_err"] for k, v in VQ.items() if k.startswith(("statevector", "param_shift", "bma_vs_aer")))
has(f"Statevector and Aer simulators to {vq / 1e-7:.2f}\\times10^{{-7}}", "simulator vs Qiskit")
TU = json.load(open(os.path.join(TAB, "tuning.json")))["selected"]
has(f"FedProx \\mu={TU['FedProx']['mu']:g}, FedPA \\rho={TU['FedPA']['rho']:g}, FOLA \\lambda={TU['FOLA']['lam']:g}, "
    f"pFedBayes \\zeta={TU['pFedBayes']['zeta']:g}, FedBE distillation rate {TU['FedBE']['distill_lr']:g}, "
    f"FA-LD \\eta=5\\times10^{{-4}}", "tuned hyperparameters")
true(TU["FA-LD"]["eta"] == 5e-4, "FA-LD eta")
hours = sum(r["seconds"] for g in ("main", "noise", "shots", "wrap", "ablation", "scaling") for r in load(g)) / 3600
has(f"took {round(hours)} hours of compute", "compute hours")
val_pts = 8 * max(2, round(0.15 * 40))
has(f"pooled validation sets ({val_pts} points)", "validation points")
SEL = json.load(open(os.path.join(RAW, "boundaries_selected.json")))
for ds, sel in SEL.items():
    base = os.path.join(RAW, f"boundaries_{ds}_d{sel['d']}_a{sel['alpha']}_s{sel['seed']}.json")
    S = json.load(open(base))
    accs = {k: v["acc"] for k, v in S.items() if not k.startswith("_")}
    true(max(accs, key=accs.get) == "FedTorus", f"boundaries {ds}: FedTorus most accurate")
    diffs = [abs(v["acc"] - v["acc_recorded"]) for k, v in S.items() if not k.startswith("_")]
    true(max(diffs) <= (0 if sel["qubits"] == 4 else 0.0011), f"boundaries {ds}: retraining reproduces the records")
has("moons, d=8, 8 qubits, \\mathrm{Dir}(0.3), seed 5", "boundaries moons setting")
has("random, d=4, 4 qubits, IID, seed 7", "boundaries random setting")

# ---------------------------------------------------------------- table
if len(sys.argv) > 2:
    mine = open(os.path.join(ROOT, "tables", "tab_accuracy.tex")).read()
    theirs = open(os.path.join(sys.argv[2], "tab_accuracy.tex")).read()
    true(mine == theirs, "Table I equals paper/tables/tab_accuracy.tex")

print(f"{N_OK[0]} checks passed, {len(FAIL)} failed")
for f_ in FAIL:
    print(" -", f_)
sys.exit(1 if FAIL else 0)
