"""Figures of the paper, drawn with Plotly in Plotly's default colours.

Run after analysis.py:   python paper/figures.py
Writes figures/<name>.pdf (vector, at printed size), .png (preview) and .html (interactive).

Every method keeps one colour from plotly.colors.qualitative.Plotly in every figure.
Identity never rests on colour alone: box plots carry the method name on the axis, and
line plots add a marker shape per method and a legend.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASELINES, METHODS, PLOTLY, ROOT, SCALING_METHODS, TAB, load, setting

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
N = json.load(open(os.path.join(ROOT, "numbers.json")))

PT = 1 / 0.75            # kaleido writes 1 px as 0.75 pt
COLW, TEXTW = 252 * PT, 516 * PT
FONT = "Liberation Sans, Arial, Helvetica, sans-serif"
FS = 7.5 * PT            # body text of figures, 7.5 pt
FS_S = 6.6 * PT          # annotations, 6.6 pt
INK, INK2 = "#222222", "#555555"
GRID, AXIS = "#E6E6E6", "#9A9A9A"

COL = {"FedAvg": PLOTLY[0], "FedTorus": PLOTLY[1], "FedAvgM": PLOTLY[2], "FedProx": PLOTLY[3],
       "FOLA": PLOTLY[4], "pFedBayes": PLOTLY[5], "FA-LD": PLOTLY[6], "FedPA": PLOTLY[7],
       "FedBE": PLOTLY[8]}
SYM = {"FedAvg": "circle", "FedAvgM": "square", "FedProx": "diamond", "FOLA": "triangle-up",
       "pFedBayes": "triangle-down", "FedTorus": "star", "FA-LD": "cross", "FedPA": "x", "FedBE": "pentagon"}


def rgba(hexc, a):
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style(fig, w, h, l=40, r=8, t=14, b=30):
    fig.update_layout(width=w, height=h, margin=dict(l=l * PT, r=r * PT, t=t * PT, b=b * PT),
                      font=dict(family=FONT, size=FS, color=INK), paper_bgcolor="white",
                      plot_bgcolor="white", showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, gridwidth=0.75, zeroline=False, showline=True,
                     linecolor=AXIS, linewidth=0.75, ticks="outside", ticklen=2.5 * PT, tickcolor=AXIS,
                     tickfont=dict(size=FS, color=INK2), title_font=dict(size=FS, color=INK), title_standoff=3 * PT)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, gridwidth=0.75, zeroline=False, showline=True,
                     linecolor=AXIS, linewidth=0.75, ticks="outside", ticklen=2.5 * PT, tickcolor=AXIS,
                     tickfont=dict(size=FS, color=INK2), title_font=dict(size=FS, color=INK), title_standoff=3 * PT)
    for a in fig.layout.annotations:     # subplot titles
        if a.font is None or a.font.size is None:
            a.font = dict(size=FS, color=INK, family=FONT)
    return fig


def save(fig, name):
    """Write PDF, PNG and HTML.  The PDF goes through SVG and rsvg-convert (librsvg):
    Kaleido's direct PDF export (headless Chrome printing) shifts the figure down by
    about 7 pt and clips its bottom edge."""
    base = os.path.join(FIG, name)
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        fig.write_image(base + ".svg")
        subprocess.run([rsvg, "-f", "pdf", "-o", base + ".pdf", base + ".svg"], check=True)
        os.remove(base + ".svg")
    else:
        print("warning: rsvg-convert (librsvg) not found; the PDF from Kaleido may be clipped at the bottom",
              file=sys.stderr)
        fig.write_image(base + ".pdf")
    fig.write_image(base + ".png", scale=3)
    fig.write_html(base + ".html", include_plotlyjs="cdn")
    print("wrote", name)


def ptext(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "p<10⁻⁴"
    if p < 0.001:
        return f"p={p:.4f}".rstrip("0")
    return f"p={p:.3f}" if p < 0.1 else f"p={p:.2f}"


def panel_label(fig, text, xref, yref, x=0.0, y=1.0, xshift=-2, yshift=8):
    fig.add_annotation(text=f"<b>{text}</b>", xref=xref, yref=yref, x=x, y=y, xanchor="left", yanchor="bottom",
                       showarrow=False, font=dict(size=FS, color=INK), xshift=xshift * PT, yshift=yshift * PT)


# --------------------------------------------------------------------------------------
# Fig. 2: why angles need circular aggregation
# --------------------------------------------------------------------------------------
def fig_geometry():
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58], horizontal_spacing=0.16,
                        specs=[[{"type": "polar"}, {"type": "xy"}]])
    # (a) eight client angles near pi, uploaded after reduction to [-pi, pi)
    true = np.pi + np.array([-0.32, -0.22, -0.13, -0.05, 0.06, 0.15, 0.24, 0.33])
    up = (true + np.pi) % (2 * np.pi) - np.pi
    arith = up.mean()
    circ = np.angle(np.exp(1j * up).mean())
    deg = np.degrees
    fig.add_trace(go.Scatterpolar(r=[1] * 361, theta=list(range(361)), mode="lines",
                                  line=dict(color="#BBBBBB", width=0.75 * PT), hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatterpolar(r=[1] * len(up), theta=deg(up), mode="markers",
                                  marker=dict(size=4.2 * PT, color="#7F7F7F", line=dict(color="white", width=0.6 * PT)),
                                  name="client uploads", hovertemplate="client angle %{theta:.0f}°<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatterpolar(r=[0, 0.84], theta=[0, deg(arith)], mode="lines+markers",
                                  line=dict(color=COL["FedAvg"], width=1.4 * PT),
                                  marker=dict(size=[0, 6.5 * PT], symbol="x", color=COL["FedAvg"]),
                                  name="arithmetic mean", hovertemplate="arithmetic mean %{theta:.0f}°<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatterpolar(r=[0, 0.84], theta=[0, deg(circ)], mode="lines+markers",
                                  line=dict(color=COL["FedTorus"], width=1.4 * PT),
                                  marker=dict(size=[0, 8 * PT], symbol="star", color=COL["FedTorus"]),
                                  name="circular mean", hovertemplate="circular mean %{theta:.0f}°<extra></extra>"), 1, 1)
    fig.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1.08]),
                                 angularaxis=dict(direction="counterclockwise", rotation=0, tickmode="array",
                                                  tickvals=[0, 90, 180, 270], ticktext=["0", "π/2", "±π", "−π/2"],
                                                  tickfont=dict(size=FS_S, color=INK2), linecolor="#BBBBBB",
                                                  linewidth=0.75, gridcolor=GRID, showline=False),
                                 bgcolor="white", domain=dict(x=[0.0, 0.38], y=[0.06, 0.94])))
    fig.add_annotation(text="arithmetic<br>mean", xref="paper", yref="paper", x=0.195, y=0.47, showarrow=False,
                       font=dict(size=FS_S, color=INK), xanchor="left", yanchor="top", align="left")
    fig.add_annotation(text="circular<br>mean", xref="paper", yref="paper", x=0.165, y=0.47, showarrow=False,
                       font=dict(size=FS_S, color=INK), xanchor="right", yanchor="top", align="right")
    # (b) concentration of the aggregate of two clients that disagree by delta
    d2 = json.load(open(os.path.join(TAB, "drawbacks.json")))["D2_conflict"]
    delta = np.array(d2["delta"])
    kvm, kg, k0 = np.array(d2["kappa_vm"]), np.array(d2["kappa_gauss"]), d2["kappa"]
    fig.add_trace(go.Scatter(x=delta, y=kg, mode="lines", line=dict(color=COL["FedAvg"], width=1.5 * PT),
                             name="Gaussian product", hovertemplate="δ=%{x:.2f}, κ=%{y:.1f}<extra>Gaussian</extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=delta, y=kvm, mode="lines", line=dict(color=COL["FedTorus"], width=1.5 * PT),
                             name="von Mises product", hovertemplate="δ=%{x:.2f}, κ=%{y:.1f}<extra>von Mises</extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=[0, np.pi], y=[k0, k0], mode="lines", line=dict(color="#9A9A9A", width=0.9 * PT),
                             hoverinfo="skip"), 1, 2)
    fig.add_annotation(text="Gaussian product", x=0.15, y=40, xref="x", yref="y", showarrow=False, yshift=6 * PT,
                       xanchor="left", font=dict(size=FS_S, color=INK))
    fig.add_annotation(text="von Mises<br>product", x=float(np.interp(-11.0, -kvm, delta)), y=11.0, xref="x", yref="y",
                       showarrow=False, xanchor="right", xshift=-4 * PT, align="right", font=dict(size=FS_S, color=INK))
    fig.add_annotation(text="one client alone", x=0.08, y=k0, xref="x", yref="y", showarrow=False, yshift=6 * PT,
                       xanchor="left", font=dict(size=FS_S, color=INK2))
    fig.update_xaxes(range=[0, np.pi], tickvals=[0, np.pi / 2, np.pi], ticktext=["0", "π/2", "π"],
                     title_text="disagreement δ (rad)", row=1, col=2)
    fig.update_yaxes(range=[0, 48], tickvals=[0, 20, 40], title_text="aggregate confidence κ", row=1, col=2)
    style(fig, COLW, 130 * PT, l=4, r=6, t=12, b=33)
    fig.update_layout(xaxis=dict(domain=[0.53, 1.0]))
    panel_label(fig, "(a)", "paper", "paper", x=0.0, y=0.93, xshift=0, yshift=0)
    panel_label(fig, "(b)", "x domain", "y domain", x=-0.30, y=1.0, xshift=0, yshift=2)
    save(fig, "fig_geometry")


# --------------------------------------------------------------------------------------
# Fig. 3: RQ1, paired improvement of FedTorus over every baseline (main grid, 70 pairs)
# --------------------------------------------------------------------------------------
def paired_values(records, key, scale, ours="FedTorus", sign=+1):
    by = {}
    for r in records:
        by.setdefault((setting(r), r["seed"]), {})[r["method"]] = r["final"][key]
    out = {}
    for b in BASELINES:
        out[b] = np.array([sign * (v[ours] - v[b]) * scale for v in by.values() if ours in v and b in v])
    return out


def hbox(fig, row, col, vals, names, ann, xrange, rng):
    for i, b in enumerate(names):
        v = vals[b]
        y = [b] * len(v)
        fig.add_trace(go.Box(x=v, y=y, orientation="h", name=b, boxpoints="all", jitter=0.55, pointpos=0,
                             marker=dict(size=2.6 * PT, color=rgba(COL[b], 0.65), line=dict(width=0)),
                             line=dict(color=INK2, width=0.8 * PT), fillcolor=rgba(COL[b], 0.38),
                             whiskerwidth=0.5, width=0.62, hoveron="boxes+points",
                             hovertemplate=f"{b}: %{{x:.3f}}<extra></extra>"), row, col)
        fig.add_trace(go.Scatter(x=[v.mean()], y=[b], mode="markers",
                                 marker=dict(symbol="diamond", size=5.5 * PT, color="white",
                                             line=dict(color=INK, width=1.0 * PT)),
                                 hovertemplate=f"{b} mean %{{x:.4f}}<extra></extra>"), row, col)
    fig.add_vline(x=0, line=dict(color="#555555", width=0.8 * PT), row=row, col=col)
    fig.update_xaxes(range=xrange, row=row, col=col)
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], row=row, col=col)


def fig_rq1():
    recs = load("main")
    acc = paired_values(recs, "cal_acc", 100)
    nll = paired_values(recs, "cal_nll", 1, sign=-1)     # positive = FedTorus lower NLL
    PA, PN = N["main_paired"]["acc"], N["main_paired"]["nll"]
    groups = [["FedAvg", "FedAvgM", "FedProx"], ["FOLA", "FedPA", "pFedBayes", "FedBE", "FA-LD"]]
    fig = make_subplots(rows=2, cols=2, shared_yaxes=True, horizontal_spacing=0.17, vertical_spacing=0.20,
                        row_heights=[3, 5], column_widths=[0.5, 0.5])
    rng = None
    hbox(fig, 1, 1, acc, groups[0], None, [-9, 16], rng)
    hbox(fig, 1, 2, nll, groups[0], None, [-0.13, 0.20], rng)
    hbox(fig, 2, 1, acc, groups[1], None, [-9, 43], rng)
    hbox(fig, 2, 2, nll, groups[1], None, [-0.16, 0.47], rng)
    style(fig, TEXTW, 205 * PT, l=50, r=62, t=14, b=26)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(showticklabels=False, row=2, col=2)
    fig.update_xaxes(title_text="accuracy gain of FedTorus (percentage points)", row=2, col=1)
    fig.update_xaxes(title_text="NLL reduction by FedTorus (nats)", row=2, col=2)
    # statistics column at the right edge of every row
    for (r, c, names, P) in [(1, 1, groups[0], PA), (1, 2, groups[0], PN), (2, 1, groups[1], PA), (2, 2, groups[1], PN)]:
        ax = fig.get_subplot(r, c)
        xref = ax.xaxis.plotly_name.replace("axis", "")
        yref = ax.yaxis.plotly_name.replace("axis", "")
        for b in names:
            p = P[b]
            fig.add_annotation(text=f"{p['wins']}–{p['losses']}, {ptext(p['p_holm'])}", x=1.0, y=b,
                               xref=f"{xref} domain", yref=yref, xanchor="left", showarrow=False, xshift=4 * PT,
                               font=dict(size=FS_S, color=INK2))
        fig.add_annotation(text="<i>wins–losses, Holm p</i>", x=1.0, y=1.0, xref=f"{xref} domain",
                           yref=f"{yref} domain", xanchor="left", yanchor="bottom", showarrow=False,
                           xshift=4 * PT, yshift=1 * PT, font=dict(size=FS_S - 0.6 * PT, color=INK2))
    panel_label(fig, "(a) accuracy, point-estimate baselines", "x domain", "y domain", x=0, y=1, xshift=0, yshift=2)
    panel_label(fig, "(b) NLL, point-estimate baselines", "x2 domain", "y2 domain", x=0, y=1, xshift=0, yshift=2)
    panel_label(fig, "(c) accuracy, Bayesian baselines", "x3 domain", "y3 domain", x=0, y=1, xshift=0, yshift=2)
    panel_label(fig, "(d) NLL, Bayesian baselines", "x4 domain", "y4 domain", x=0, y=1, xshift=0, yshift=2)
    save(fig, "fig_rq1_paired")


# --------------------------------------------------------------------------------------
# Fig. 4: accuracy versus circuit size (RQ1 and RQ3)
# --------------------------------------------------------------------------------------
def ci95(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(7)
    m = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def fig_size():
    curve = N["size_curve"]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.085, column_widths=[0.3, 0.3, 0.4])
    qs = [4, 8, 12, 16]
    off = {m: o for m, o in zip(SCALING_METHODS, np.linspace(-0.9, 0.9, len(SCALING_METHODS)))}
    for c, ds in enumerate(["moons", "random"], start=1):
        for m in SCALING_METHODS:
            pts = curve[ds][m]
            x = [p["q"] + off[m] for p in pts]
            y = [p["acc_mean"] for p in pts]
            lo = [p["acc_mean"] - ci95(p["acc"])[0] for p in pts]
            hi = [ci95(p["acc"])[1] - p["acc_mean"] for p in pts]
            big = m == "FedTorus"
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=m, legendgroup=m, showlegend=(c == 1),
                                     line=dict(color=COL[m], width=(1.6 if big else 1.0) * PT),
                                     marker=dict(symbol=SYM[m], size=(6.5 if big else 4.6) * PT, color=COL[m],
                                                 line=dict(color="white", width=0.5 * PT)),
                                     error_y=dict(type="data", array=hi, arrayminus=lo, thickness=0.7 * PT,
                                                  width=1.2 * PT, color=COL[m]),
                                     customdata=[[p["q"], p["n"]] for p in pts],
                                     hovertemplate=f"{m}, %{{customdata[0]}} qubits: %{{y:.3f}} (n=%{{customdata[1]}})<extra></extra>"),
                          1, c)
        fig.update_xaxes(tickvals=qs, range=[2.6, 17.4], title_text="qubits (input dimension d = n)", row=1, col=c)
        fig.update_yaxes(range=[0.5, 0.92], dtick=0.1, row=1, col=c)
    fig.update_yaxes(title_text="test accuracy", row=1, col=1)
    # (c) paired gain over FedAvg and FedAvgM by size class
    classes = [("2D-4q", "2D<br>4 q"), ("4D-4q", "4D<br>4 q"), ("8D-8q", "8D<br>8 q"), ("12D-12q", "12D<br>12 q"), ("16D-16q", "16D<br>16 q")]
    main_runs, scal = load("main"), load("scaling")
    allr = main_runs + scal
    by = {}
    for r in allr:
        cls = f"{r['d']}D-{r['qubits']}q"
        by.setdefault((cls, setting(r), r["seed"]), {})[r["method"]] = r["final"]["cal_acc"]
    for j, ref in enumerate(["FedAvg", "FedAvgM"]):
        xs, ys = [], []
        for cls, lab in classes:
            d = [(v["FedTorus"] - v[ref]) * 100 for k, v in by.items() if k[0] == cls and ref in v and "FedTorus" in v]
            xs += [lab] * len(d)
            ys += d
        fig.add_trace(go.Box(x=xs, y=ys, name=f"over {ref}", legendgroup=f"vs{ref}", showlegend=True, legend="legend2",
                             offsetgroup=str(j), boxpoints="all", jitter=0.5, pointpos=0,
                             marker=dict(size=2.4 * PT, color=rgba(COL[ref], 0.6), line=dict(width=0)),
                             line=dict(color=INK2, width=0.8 * PT), fillcolor=rgba(COL[ref], 0.38),
                             whiskerwidth=0.5, hovertemplate=f"gain over {ref}: %{{y:.1f}} pt<extra></extra>"), 1, 3)
    fig.add_hline(y=0, line=dict(color="#555555", width=0.8 * PT), row=1, col=3)
    fig.update_layout(boxmode="group", boxgroupgap=0.25, boxgap=0.18)
    fig.update_yaxes(title_text="accuracy gain of FedTorus (pt)", range=[-17, 16], dtick=5, row=1, col=3)
    fig.update_xaxes(tickangle=0, row=1, col=3)
    style(fig, TEXTW, 178 * PT, l=34, r=6, t=30, b=36)
    fig.update_xaxes(title_text=None, row=1, col=3)
    fig.update_layout(showlegend=True,
                      legend=dict(orientation="h", x=0.0, y=1.15, xanchor="left", yanchor="bottom",
                                  font=dict(size=FS_S, color=INK), itemwidth=30, tracegroupgap=0,
                                  entrywidth=46, entrywidthmode="pixels", bgcolor="rgba(0,0,0,0)"),
                      legend2=dict(orientation="h", x=0.685, y=0.015, xref="paper", yref="paper", xanchor="left",
                                   yanchor="bottom", font=dict(size=FS_S, color=INK), itemwidth=30,
                                   entrywidth=62, entrywidthmode="pixels",
                                   bgcolor="rgba(255,255,255,0.9)", tracegroupgap=0))
    panel_label(fig, "(a) moons, Dir(0.3)", "x domain", "y domain", x=0, y=1, xshift=0, yshift=1)
    panel_label(fig, "(b) random, Dir(0.3)", "x2 domain", "y2 domain", x=0, y=1, xshift=0, yshift=1)
    panel_label(fig, "(c) paired gain per run, all partitions", "x3 domain", "y3 domain", x=0, y=1, xshift=0, yshift=1)
    save(fig, "fig_size")


# --------------------------------------------------------------------------------------
# Fig. 5: RQ2, change of accuracy under three kinds of system heterogeneity
# --------------------------------------------------------------------------------------
def fig_rq2():
    titles = {"noise": "(a) half of the clients on noisy devices", "shots": "(b) 100 shots per estimate",
              "wrap": "(c) wrapped uploads, random start"}
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.035)
    order = METHODS[::-1]
    XR = [-25, 11]
    for c, g in enumerate(["noise", "shots", "wrap"], start=1):
        D = N["scenario"][g]["drop"]
        for m in METHODS:
            v = np.array(D[m]["values"]) * 100
            vin = np.clip(v, XR[0] + 0.6, XR[1] - 0.6)
            fig.add_trace(go.Box(x=vin, y=[m] * len(v), orientation="h", boxpoints="all", jitter=0.55, pointpos=0,
                                 marker=dict(size=2.9 * PT, color=rgba(COL[m], 0.75), line=dict(width=0)),
                                 line=dict(color=INK2, width=0.8 * PT), fillcolor=rgba(COL[m], 0.38),
                                 whiskerwidth=0.5, width=0.62, name=m,
                                 customdata=v, hovertemplate=f"{m}: %{{customdata:.1f}} pt<extra></extra>"), 1, c)
            fig.add_trace(go.Scatter(x=[float(np.clip(v.mean(), *XR))], y=[m], mode="markers",
                                     marker=dict(symbol="diamond", size=5.5 * PT, color="white",
                                                 line=dict(color=INK, width=1.0 * PT)),
                                     hovertemplate=f"{m} mean {v.mean():.2f} pt<extra></extra>"), 1, c)
            for side, cnt in ((XR[0], int((v < XR[0]).sum())), (XR[1], int((v > XR[1]).sum()))):
                if cnt:
                    fig.add_annotation(text=f"{'◂' if side < 0 else '▸'}{cnt}", x=side, y=m,
                                       xref=f"x{c if c > 1 else ''}", yref="y", showarrow=False,
                                       xanchor="left" if side < 0 else "right", yshift=6 * PT,
                                       font=dict(size=FS_S, color=INK2))
        fig.add_vline(x=0, line=dict(color="#555555", width=0.8 * PT), row=1, col=c)
        fig.update_xaxes(range=XR, dtick=5, row=1, col=c, title_text="change in accuracy (pt)" if c == 2 else None)
        ax = "" if c == 1 else str(c)
        panel_label(fig, titles[g], f"x{ax} domain", f"y{ax} domain", x=0, y=1, xshift=0, yshift=1)
    fig.update_yaxes(categoryorder="array", categoryarray=order)
    style(fig, TEXTW, 178 * PT, l=50, r=6, t=14, b=34)
    save(fig, "fig_rq2_robust")


# --------------------------------------------------------------------------------------
# Fig. 6: RQ3, device-time cost of Bayesian prediction
# --------------------------------------------------------------------------------------
def fig_shots():
    d5 = N["d5_shot_cost"]
    B = d5["budgets"]
    fig = go.Figure()
    ramp = {8: rgba(COL["FedAvg"], 0.40), 32: rgba(COL["FedAvg"], 0.68), 128: rgba(COL["FedAvg"], 1.0)}
    sym = {8: "circle-open", 32: "square-open", 128: "diamond-open"}
    for M in (8, 32, 128):
        y = [v if (v is not None and np.isfinite(v)) else None for v in d5[f"mc_S{M}"]]
        fig.add_trace(go.Scatter(x=B, y=y, mode="lines+markers", name=f"Monte Carlo, M = {M} draws",
                                 line=dict(color=ramp[M], width=1.1 * PT),
                                 marker=dict(symbol=sym[M], size=4.6 * PT, color=ramp[M], line=dict(width=1.0 * PT)),
                                 hovertemplate=f"MC M={M}: %{{y:.4f}} at %{{x}} shots<extra></extra>"))
    fig.add_trace(go.Scatter(x=B, y=d5["per_shot"], mode="lines+markers", name="per-shot posterior sampling",
                             line=dict(color=COL["FedTorus"], width=1.6 * PT),
                             marker=dict(symbol="star", size=6.5 * PT, color=COL["FedTorus"],
                                         line=dict(color="white", width=0.5 * PT)),
                             hovertemplate="per-shot: %{y:.4f} at %{x} shots<extra></extra>"))
    style(fig, COLW, 134 * PT, l=36, r=6, t=6, b=31)
    fig.update_xaxes(type="log", range=[np.log10(50), np.log10(36000)], tickvals=B,
                     ticktext=[str(b) if b in (64, 256, 1024, 4096) else "" for b in B],
                     title_text="shots per test input")
    fig.update_yaxes(type="log", range=[np.log10(0.004), np.log10(0.09)], tickvals=[0.005, 0.01, 0.02, 0.05],
                     ticktext=["0.005", "0.01", "0.02", "0.05"], title_text="RMSE of predictive probability")
    ends = {"M = 8": d5["mc_S8"][-1], "M = 32": d5["mc_S32"][-1], "M = 128": d5["mc_S128"][-1],
            "per-shot": d5["per_shot"][-1]}
    for lab, yv in ends.items():
        fig.add_annotation(text=lab, x=np.log10(B[-1]), y=np.log10(yv), xref="x", yref="y", showarrow=False,
                           xanchor="left", xshift=5 * PT, font=dict(size=FS_S, color=INK))
    fig.add_annotation(text="Monte Carlo average<br>over M posterior draws", x=np.log10(700), y=np.log10(0.062),
                       xref="x", yref="y", showarrow=False, xanchor="left", align="left",
                       font=dict(size=FS_S, color=INK2))
    save(fig, "fig_shots")


# ---------------------------------------------------------------------------
# Appendix figures
# ---------------------------------------------------------------------------
RAWDIR = os.path.join(os.path.dirname(TAB), "raw")


def fig_proofs():
    """Numerical checks of Proposition 1, Proposition 2 and Corollary 1
    (data from experiments/verify_propositions.py)."""
    D = np.load(os.path.join(RAWDIR, "propositions.npz"))
    J = json.load(open(os.path.join(TAB, "propositions.json")))
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.085)
    # (a) Proposition 1(iii): concentration of the product of two clients
    dl, k0 = D["p1_delta"], float(D["p1_kappa0"])
    fig.add_trace(go.Scatter(x=dl, y=D["p1_kappa_gauss"], mode="lines", line=dict(color=COL["FedAvg"], width=1.3 * PT,
                             dash="dash"), hovertemplate="Gaussian product: %{y:.1f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=dl, y=D["p1_kappa_formula"], mode="lines", line=dict(color=COL["FedTorus"],
                             width=1.5 * PT), hovertemplate="2κ₀cos(δ/2): %{y:.2f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=dl[::2], y=D["p1_kappa_num"][::2], mode="markers",
                             marker=dict(symbol="circle-open", size=4.6 * PT, color=INK, line=dict(width=0.9 * PT)),
                             hovertemplate="numerical: %{y:.4f}<extra></extra>"), 1, 1)
    fig.add_annotation(text="Gaussian product", x=0.15, y=2 * k0, xref="x", yref="y", yshift=6 * PT,
                       showarrow=False, xanchor="left", font=dict(size=FS_S, color=COL["FedAvg"]))
    fig.add_annotation(text="von Mises product: 2κ₀cos(δ/2)", x=0.08, y=5.0, xref="x", yref="y",
                       showarrow=False, xanchor="left", font=dict(size=FS_S, color=COL["FedTorus"]))
    fig.add_annotation(text="○ numerical product", x=0.08, y=1.6, xref="x", yref="y", showarrow=False,
                       xanchor="left", font=dict(size=FS_S, color=INK))
    fig.update_xaxes(row=1, col=1, range=[-0.05, np.pi + 0.05], tickvals=[0, np.pi / 2, np.pi],
                     ticktext=["0", "π/2", "π"], title_text="separation δ of the two client means")
    fig.update_yaxes(row=1, col=1, range=[0, 2 * k0 + 3.5], title_text="concentration κ")
    # (b) Proposition 2: Monte Carlo averages converge to the dephased circuit
    M, rms, ref = D["p2_M"], D["p2_rms"], D["p2_ref"]
    fig.add_trace(go.Scatter(x=M, y=ref, mode="lines", line=dict(color=AXIS, width=1.2 * PT, dash="dash"),
                             hovertemplate="√(Var/M): %{y:.2e}<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=M, y=rms, mode="markers", marker=dict(symbol="star", size=6.0 * PT,
                             color=COL["FedTorus"], line=dict(color="white", width=0.4 * PT)),
                             hovertemplate="M=%{x}: RMS %{y:.2e}<extra></extra>"), 1, 2)
    b2 = J["B2_proposition2"]
    fig.add_annotation(text=f"exact sum over {b2['exact_circuits_per_input']} circuits:<br>"
                            f"max |Δ| = {b2['exact_max_abs_enum_vs_dephased_qiskit']:.0e}".replace("e-", "·10<sup>-")
                            .replace("1·10", "10") + "</sup>",
                       x=0.97, y=0.97, xref="x2 domain", yref="y2 domain", showarrow=False, xanchor="right",
                       yanchor="top", align="right", font=dict(size=FS_S, color=INK))
    fig.add_annotation(text="√(Var/M)", x=np.log10(M[3]), y=np.log10(ref[3]), xref="x2", yref="y2",
                       showarrow=False, xanchor="left", yanchor="bottom", xshift=3 * PT, yshift=1 * PT,
                       font=dict(size=FS_S, color=INK2))
    fig.update_xaxes(row=1, col=2, type="log", tickvals=[4, 64, 1024, 16384], ticktext=["4", "64", "1024", "16384"],
                     title_text="posterior draws M")
    fig.update_yaxes(row=1, col=2, type="log", tickvals=[1e-3, 1e-2, 1e-1], ticktext=["0.001", "0.01", "0.1"],
                     range=[np.log10(1.5e-4), np.log10(0.3)], title_text="RMS error")
    # (c) Corollary 1 and the law of total variance at a fixed shot budget N
    Ns = D["c1_N"]
    ramp = {8: rgba(COL["FedAvg"], 0.40), 32: rgba(COL["FedAvg"], 0.68), 128: rgba(COL["FedAvg"], 1.0)}
    sym = {8: "circle-open", 32: "square-open", 128: "diamond-open"}
    for Mv in (8, 32, 128):
        th, em = D[f"c1_th_M{Mv}"] * Ns, D[f"c1_emp_M{Mv}"] * Ns
        fig.add_trace(go.Scatter(x=Ns, y=th, mode="lines", line=dict(color=ramp[Mv], width=1.1 * PT),
                                 hovertemplate=f"theory M={Mv}: %{{y:.3f}}<extra></extra>"), 1, 3)
        fig.add_trace(go.Scatter(x=Ns, y=em, mode="markers", marker=dict(symbol=sym[Mv], size=4.6 * PT,
                                 color=ramp[Mv], line=dict(width=1.0 * PT)),
                                 hovertemplate=f"simulated M={Mv}: %{{y:.3f}}<extra></extra>"), 1, 3)
        last = np.where(np.isfinite(th))[0][-1]
        fig.add_annotation(text=f"M = {Mv}", x=np.log10(Ns[last]), y=np.log10(th[last]), xref="x3", yref="y3",
                           showarrow=False, xanchor="left", xshift=4 * PT, font=dict(size=FS_S, color=INK))
    th, em = D["c1_th_pershot"] * Ns, D["c1_emp_pershot"] * Ns
    fig.add_trace(go.Scatter(x=Ns, y=th, mode="lines", line=dict(color=COL["FedTorus"], width=1.5 * PT),
                             hovertemplate="theory per-shot: %{y:.3f}<extra></extra>"), 1, 3)
    fig.add_trace(go.Scatter(x=Ns, y=em, mode="markers", marker=dict(symbol="star", size=6.0 * PT,
                             color=COL["FedTorus"], line=dict(color="white", width=0.4 * PT)),
                             hovertemplate="simulated per-shot: %{y:.3f}<extra></extra>"), 1, 3)
    fig.add_annotation(text="per-shot", x=np.log10(Ns[-1]), y=np.log10(th[-1]), xref="x3", yref="y3",
                       showarrow=False, xanchor="left", xshift=4 * PT, font=dict(size=FS_S, color=INK))
    fig.add_annotation(text="lines: theory, markers: simulation", x=0.02, y=0.97, xref="x3 domain",
                       yref="y3 domain", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=FS_S, color=INK2))
    fig.update_xaxes(row=1, col=3, type="log", tickvals=[64, 256, 1024, 4096, 16384],
                     ticktext=["64", "256", "1024", "4096", "16384"], range=[np.log10(45), np.log10(60000)],
                     title_text="shots N per test input")
    fig.update_yaxes(row=1, col=3, type="log", tickvals=[0.1, 1, 10, 100], ticktext=["0.1", "1", "10", "100"],
                     range=[np.log10(0.12), np.log10(200)], title_text="N × variance of the estimate")
    style(fig, TEXTW, 124 * PT, l=30, r=30, t=12, b=29)
    for i, lab in enumerate(["(a) Proposition 1(iii)", "(b) Proposition 2", "(c) Corollary 1 vs. Monte Carlo"]):
        panel_label(fig, lab, f"x{i + 1 if i else ''} domain", f"y{i + 1 if i else ''} domain", yshift=2)
    save(fig, "fig_proofs")


def fig_boundaries():
    """Decision regions of the deployed models on the class plane of the runs
    chosen by experiments/decision_boundaries.py --select."""
    sel = json.load(open(os.path.join(RAWDIR, "boundaries_selected.json")))
    rows = ["moons", "random"]
    fig = make_subplots(rows=2, cols=len(METHODS), horizontal_spacing=0.006, vertical_spacing=0.035,
                        column_titles=[m for m in METHODS])
    c0, c1 = COL["FedAvg"], COL["FedTorus"]
    for i, ds in enumerate(rows):
        r = sel[ds]
        base = os.path.join(RAWDIR, f"boundaries_{ds}_d{r['d']}_a{r['alpha']}_s{r['seed']}")
        D, S = np.load(base + ".npz"), json.load(open(base + ".json"))
        g, U, yv = D["grid"], D["U_train"], D["y_train"]
        best = max(S[m]["acc"] for m in METHODS)
        for j, m in enumerate(METHODS):
            p = D[f"{m}__p"]
            fig.add_trace(go.Heatmap(x=g, y=g, z=(p >= 0.5).astype(float), zmin=0, zmax=1, showscale=False,
                                     colorscale=[[0, rgba(c0, 0.20)], [0.5, rgba(c0, 0.20)], [0.5, rgba(c1, 0.20)],
                                                 [1, rgba(c1, 0.20)]], hoverinfo="skip"), i + 1, j + 1)
            fig.add_trace(go.Contour(x=g, y=g, z=p, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
                                     colorscale=[[0, INK], [1, INK]], line=dict(width=0.9 * PT), showscale=False,
                                     hoverinfo="skip"), i + 1, j + 1)
            for cls, col in ((0, c0), (1, c1)):
                sel_pts = yv == cls
                fig.add_trace(go.Scatter(x=U[sel_pts, 0], y=U[sel_pts, 1], mode="markers",
                                         marker=dict(size=2.2 * PT, color=col, line=dict(color="white", width=0.25 * PT)),
                                         hoverinfo="skip"), i + 1, j + 1)
            k = i * len(METHODS) + j + 1
            ax = "" if k == 1 else str(k)
            acc = S[m]["acc"]
            txt = f"{100 * acc:.1f}%"
            fig.add_annotation(text=f"<b>{txt}</b>" if acc == best else txt, x=0.97, y=0.03, xref=f"x{ax} domain",
                               yref=f"y{ax} domain", showarrow=False, xanchor="right", yanchor="bottom",
                               bgcolor="rgba(255,255,255,0.8)", borderpad=0.5 * PT, font=dict(size=FS_S, color=INK))
            fig.update_xaxes(range=[g[0], g[-1]], row=i + 1, col=j + 1)
            fig.update_yaxes(range=[g[0], g[-1]], row=i + 1, col=j + 1)
        fig.add_annotation(text=f"{ds}, d = {r['d']}", x=-0.004, y=1 - (i + 0.5) / 2, xref="paper", yref="paper",
                           textangle=-90, showarrow=False, xanchor="right", yanchor="middle",
                           font=dict(size=FS_S, color=INK))
    style(fig, TEXTW, 128 * PT, l=14, r=2, t=11, b=2)
    fig.update_xaxes(showticklabels=False, ticks="", showgrid=False, mirror=True)
    fig.update_yaxes(showticklabels=False, ticks="", showgrid=False, mirror=True)
    for a in fig.layout.annotations:
        if a.text in METHODS:
            a.font = dict(size=FS_S, color=INK, family=FONT)
            a.yshift = -2 * PT
            if a.text == "FedTorus":
                a.text = "<b>FedTorus</b>"
    save(fig, "fig_boundaries")


def fig_proofs_column():
    """Column-width version of panels (b) and (c) of fig_proofs (used in the paper)."""
    D = np.load(os.path.join(RAWDIR, "propositions.npz"))
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.2)
    M, rms, ref = D["p2_M"], D["p2_rms"], D["p2_ref"]
    fig.add_trace(go.Scatter(x=M, y=ref, mode="lines", line=dict(color=AXIS, width=1.2 * PT, dash="dash"),
                             hovertemplate="√(V/M): %{y:.2e}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=M, y=rms, mode="markers", marker=dict(symbol="star", size=5.2 * PT,
                             color=COL["FedTorus"], line=dict(color="white", width=0.4 * PT)),
                             hovertemplate="M=%{x}: RMS %{y:.2e}<extra></extra>"), 1, 1)
    fig.add_annotation(text="√(V/M)", x=np.log10(M[4]), y=np.log10(ref[4]), xref="x", yref="y", showarrow=False,
                       xanchor="left", yanchor="bottom", xshift=2 * PT, yshift=1 * PT, font=dict(size=FS_S, color=INK2))
    fig.update_xaxes(row=1, col=1, type="log", tickvals=[4, 64, 1024, 16384], ticktext=["4", "64", "1k", "16k"],
                     title_text="posterior draws M")
    fig.update_yaxes(row=1, col=1, type="log", tickvals=[1e-3, 1e-2, 1e-1], ticktext=["0.001", "0.01", "0.1"],
                     range=[np.log10(1.5e-4), np.log10(0.25)], title_text="RMS error")
    Ns = D["c1_N"]
    ramp = {8: rgba(COL["FedAvg"], 0.40), 32: rgba(COL["FedAvg"], 0.68), 128: rgba(COL["FedAvg"], 1.0)}
    sym = {8: "circle-open", 32: "square-open", 128: "diamond-open"}
    for Mv in (8, 32, 128):
        th, em = D[f"c1_th_M{Mv}"] * Ns, D[f"c1_emp_M{Mv}"] * Ns
        fig.add_trace(go.Scatter(x=Ns, y=th, mode="lines", line=dict(color=ramp[Mv], width=1.0 * PT),
                                 hovertemplate=f"theory M={Mv}: %{{y:.3f}}<extra></extra>"), 1, 2)
        fig.add_trace(go.Scatter(x=Ns, y=em, mode="markers", marker=dict(symbol=sym[Mv], size=3.8 * PT,
                                 color=ramp[Mv], line=dict(width=0.9 * PT)),
                                 hovertemplate=f"simulated M={Mv}: %{{y:.3f}}<extra></extra>"), 1, 2)
        last = np.where(np.isfinite(th))[0][-1]
        fig.add_annotation(text=f"M={Mv}", x=np.log10(Ns[last]), y=np.log10(th[last]), xref="x2", yref="y2",
                           showarrow=False, xanchor="left", xshift=2 * PT, font=dict(size=FS_S, color=INK))
    th, em = D["c1_th_pershot"] * Ns, D["c1_emp_pershot"] * Ns
    fig.add_trace(go.Scatter(x=Ns, y=th, mode="lines", line=dict(color=COL["FedTorus"], width=1.4 * PT),
                             hovertemplate="theory per-shot: %{y:.3f}<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=Ns, y=em, mode="markers", marker=dict(symbol="star", size=5.2 * PT,
                             color=COL["FedTorus"], line=dict(color="white", width=0.4 * PT)),
                             hovertemplate="simulated per-shot: %{y:.3f}<extra></extra>"), 1, 2)
    fig.add_annotation(text="per-shot", x=np.log10(Ns[-1]), y=np.log10(th[-1]), xref="x2", yref="y2",
                       showarrow=False, xanchor="left", xshift=2 * PT, font=dict(size=FS_S, color=INK))
    fig.update_xaxes(row=1, col=2, type="log", tickvals=[64, 1024, 16384], ticktext=["64", "1k", "16k"],
                     range=[np.log10(45), np.log10(60000)], title_text="shots N")
    fig.update_yaxes(row=1, col=2, type="log", tickvals=[0.1, 1, 10, 100], ticktext=["0.1", "1", "10", "100"],
                     range=[np.log10(0.12), np.log10(200)], title_text="N × variance")
    style(fig, COLW, 104 * PT, l=30, r=26, t=11, b=27)
    panel_label(fig, "(a) Proposition 2", "x domain", "y domain", yshift=2)
    panel_label(fig, "(b) Corollary 1", "x2 domain", "y2 domain", yshift=2)
    save(fig, "fig_proofs_col")


if __name__ == "__main__":
    which = sys.argv[1:] or ["geometry", "rq1", "size", "rq2", "shots", "proofs", "proofs_col", "boundaries"]
    for w in which:
        {"geometry": fig_geometry, "rq1": fig_rq1, "size": fig_size, "rq2": fig_rq2, "shots": fig_shots,
         "proofs": fig_proofs, "proofs_col": fig_proofs_column, "boundaries": fig_boundaries}[w]()
