"""LaTeX tables of the paper, generated from numbers.json (tab_accuracy.tex is Table I).

Run after analysis.py:   python paper/tables.py
Do not edit tables/*.tex by hand.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import METHODS, ROOT, SCALING_METHODS

N = json.load(open(os.path.join(ROOT, "numbers.json")))
OUT = os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)

SHORT = {"FedAvg": "FedAvg", "FedAvgM": "FedAvgM", "FedProx": "FedProx", "FedPA": "FedPA", "FOLA": "FOLA",
         "pFedBayes": "pFedBayes", "FedBE": "FedBE", "FA-LD": "FA-LD", "FedTorus": "FedTorus"}


def label(setting):
    # "moons-2D (4q), Dir(0.1)" -> "moons & 2 & 4 & Dir(0.1)"
    ds, rest = setting.split("-", 1)
    d, rest = rest.split("D (", 1)
    q, part = rest.split("q), ", 1)
    part = part.replace("Dir(", "Dir(").replace(")", ")")
    return ds, d, q, part


def cell(mean, sd, best):
    m = f"{mean:.3f}".lstrip("0") if mean < 1 else f"{mean:.3f}"
    s = f"{sd:.3f}".lstrip("0")
    core = f"\\textbf{{{m}}}" if best else m
    return f"{core}\\,{{\\tiny$\\pm${s}}}"


def tab_accuracy():
    rows = N["main_stats"]["acc"]
    srows = N["scaling_stats"]["acc"]
    cols = METHODS
    L = []
    L.append("\\begin{tabular}{@{}llll|" + "c" * (len(cols) - 1) + "|c@{}}")
    L.append("\\toprule")
    L.append("\\textbf{Data} & $d$ & $n$ & \\textbf{Partition} & "
             + " & ".join(f"\\textsc{{{SHORT[m]}}}" + (" \\textbf{(Ours)}" if m == "FedTorus" else "") for m in cols)
             + " \\\\")
    L.append("\\midrule")
    L.append(f"\\multicolumn{{{4 + len(cols)}}}{{@{{}}l}}{{\\emph{{Accuracy under non-IID data (\\S\\ref{{sec:rq1}})}}}} \\\\")
    for r in rows:
        ds, d, q, part = label(r["setting"])
        cells = []
        for m in cols:
            v = r["methods"].get(m)
            cells.append(cell(v["mean"], v["sd"], m == r["best"]) if v else "--")
        L.append(f"{ds} & {d} & {q} & {part} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    gm = N["main_grand_means"]["acc"]
    best = max(gm, key=gm.get)
    L.append("\\multicolumn{4}{@{}l}{Mean accuracy} & " + " & ".join(
        (f"\\textbf{{{gm[m]:.3f}}}" if m == best else f"{gm[m]:.3f}").replace("0.", ".", 1) for m in cols) + " \\\\")
    for key, name in (("acc", "accuracy"), ("nll", "NLL"), ("brier", "Brier score"), ("ece", "ECE")):
        rk = N["main_ranks"][key]["ranks"]
        b = min(rk, key=rk.get)
        L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{Mean rank, {name}}} & " + " & ".join(
            (f"\\textbf{{{rk[m]:.2f}}}" if m == b else f"{rk[m]:.2f}") for m in cols) + " \\\\")
    L.append("\\midrule")
    L.append(f"\\multicolumn{{{4 + len(cols)}}}{{@{{}}l}}{{\\emph{{Scaling study (\\S\\ref{{sec:rq3}})}}}} \\\\")
    for r in srows:
        ds, d, q, part = label(r["setting"])
        cells = []
        for m in cols:
            v = r["methods"].get(m)
            cells.append(cell(v["mean"], v["sd"], m == r["best"]) if v else "--")
        L.append(f"{ds} & {d} & {q} & {part} & " + " & ".join(cells) + " \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    open(os.path.join(OUT, "tab_accuracy.tex"), "w").write("\n".join(L) + "\n")


def tab_cost():
    c = N["cost"]
    fa4 = c["FedAvg"]["4"]
    rows = [
        ("FedAvg, FedAvgM, FedProx", "$P$", "$P$", "none", c["FedAvg"]["4"]),
        ("FedPA", "$2P$", "$P$", "local sampling chain", c["FedPA"]["4"]),
        ("FOLA", "$2P$", "$2P$", "squared per-example gradients", c["FOLA"]["4"]),
        ("pFedBayes", "$2P$", "$2P$", "training through sampled angles", c["pFedBayes"]["4"]),
        ("FedBE", "$P$", "$P$", "none; server distils on its own data", c["FedBE"]["4"]),
        ("FA-LD", "$P$", "$P$", "Langevin noise in local steps", c["FA-LD"]["4"]),
        ("FedTorus", "$2P{+}2$", "$3P$", "one Jacobian pass, two validation passes", c["FedTorus"]["4"]),
    ]
    L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.05cm}cc>{\\raggedright\\arraybackslash}p{3.05cm}r@{}}",
         "\\toprule",
         "Protocol & Up & Down & Extra client work & Circuits \\\\",
         "\\midrule"]
    for name, up, down, work, cc in rows:
        ratio = cc["circuits"] / fa4["circuits"]
        L.append(f"{name} & {up} & {down} & {work} & {ratio:.2f}$\\times$ \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_cost.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    tab_accuracy()
    tab_cost()
    print("tables written")
