"""Draw the quantum neural network of the paper with Qiskit and check the drawing.

The circuit is the one every experiment uses (bfqml.circuits.reuploading_circuit),
here with n = 4 qubits, L = 4 layers and d = 2 input features.  The input scale
is kept as the symbol lambda (0.75 in the experiments), and the parameters carry
the 1-based names of the paper, x_1..x_d and theta_1..theta_P (the code's x[i]
and theta[k] are x_{i+1} and theta_{k+1}).

Outputs (paper/figures/):
  fig_circuit_full.pdf   the figure of the paper: layer 0, a block holding the
                         actual gates of layers 1 and 2, layer 3 (which omits
                         the second CZ ring) and the measurement of qubits 0-2,
                         whose majority vote is the label; invisible barriers
                         keep every sublayer in one column, in program order;
                         feature-encoding rotations R_Y(lambda x + theta) are
                         orange and model-weight rotations R_Y(theta) blue
  fig_circuit_all.pdf    all four layers, folded over two rows
Checks (results/tables/circuit_check.json):
  * the drawn circuit, with the block expanded and the barriers and measurements
    removed, is the experiment circuit instruction by instruction;
  * their unitaries agree for random parameters (qiskit.quantum_info.Operator);
  * the majority readout of the Qiskit circuit (Statevector and Aer shots) matches
    the label probability of the package's simulator.

usage: python experiments/draw_circuit.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile  # noqa: E402
from qiskit.circuit import Gate, Parameter  # noqa: E402
from qiskit.circuit.library import RYGate  # noqa: E402
from qiskit.quantum_info import Operator, Statevector  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

from bfqml.circuits import reuploading_circuit  # noqa: E402
from bfqml.simulator import QModel  # noqa: E402

N_QUBITS, N_LAYERS, N_FEATURES, SCALE = 4, 4, 2, 0.75
# Qiskit's default style; feature-encoding rotations R_Y(lambda x + theta) in Plotly orange,
# rotations by a model weight R_Y(theta) in Plotly blue (gate colours are keyed by gate label)
ENC, WEIGHT = "#FFA15A", "#636EFA"
BLOCK = "#E5ECF6"
STYLE = {"fontsize": 13, "subfontsize": 11,
         "displaytext": {"ry_enc": "R_Y"},
         "displaycolor": {"ry_enc": [ENC, "#000000"], "ry": [WEIGHT, "#FFFFFF"],
                          "layers 1\u20132": [BLOCK, "#000000"]}}
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "results", "tables")


def _sub(k):
    return str(k).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def experiment_circuit(n=N_QUBITS, L=N_LAYERS, d=N_FEATURES):
    """The experiment circuit with lambda symbolic and the paper's parameter names."""
    lam = Parameter("λ")
    qc, x, theta = reuploading_circuit(n, L, d, lam)
    xs = [Parameter("x" + _sub(i + 1)) for i in range(d)]
    ths = [Parameter("θ" + _sub(k + 1)) for k in range(len(theta))]
    names = dict(zip(x, xs))
    names.update(dict(zip(theta, ths)))
    return qc.assign_parameters(names), lam, xs, ths


def sublayers(qc, n=N_QUBITS, L=N_LAYERS):
    """Split the instruction list into sublayers: RY column, CZ ring, RY column, CZ ring (none after the last layer)."""
    ring = n if n > 2 else n - 1
    out, i = [], 0
    for layer in range(L):
        sizes = [n, ring, n] + ([ring] if layer < L - 1 else [])
        for s in sizes:
            out.append((layer, qc.data[i:i + s]))
            i += s
    assert i == len(qc.data)
    return out


def drawing_circuit(qc, n=N_QUBITS, L=N_LAYERS, show_all=False):
    """Circuit for the figure: every sublayer in its own column (barriers, not drawn),
    layers 1..L-2 inside one block unless show_all, then the measurement of qubits 0-2.
    Rotations that carry an input feature get the label 'ry_enc' (colour only; the gate
    and its angle are unchanged)."""
    q, c = QuantumRegister(n, "q"), ClassicalRegister(3, "c")
    out = QuantumCircuit(q, c)
    xnames = {p.name for p in qc.parameters if p.name.startswith("x")}

    def put(inst):
        op = inst.operation
        if op.name == "ry" and any(p.name in xnames for p in op.params[0].parameters):
            op = RYGate(op.params[0], label="ry_enc")
        out.append(op, [q[qc.find_bit(b).index] for b in inst.qubits])

    groups = sublayers(qc, n, L)
    middle = QuantumCircuit(n, name=f"layers 1\u2013{L - 2}")
    for layer, insts in groups:
        if show_all or layer in (0, L - 1):
            if layer == L - 1 and not show_all and len(middle.data):
                block = Gate(f"layers 1\u2013{L - 2}", n, [])
                block.definition = middle
                out.append(block, q[:])
                out.barrier()
                middle = QuantumCircuit(n)
            for inst in insts:
                put(inst)
            out.barrier()
        else:
            for inst in insts:
                middle.append(inst.operation, [qc.find_bit(b).index for b in inst.qubits])
    out.measure(q[:3], c)
    return out


def strip(circ):
    """Drop barriers and measurements and expand the layer block."""
    expanded = circ.decompose(gates_to_decompose=[g for g in circ.count_ops() if g.startswith("layers")])
    plain = QuantumCircuit(circ.num_qubits)
    for inst in expanded.data:
        if inst.operation.name not in ("barrier", "measure"):
            plain.append(inst.operation, [expanded.find_bit(b).index for b in inst.qubits])
    return plain


def same_instructions(plain, qc):
    """Same circuit DAG: every qubit sees the same sequence of gates (name, qubits, angle).
    Decomposing the layer block can reorder gates on disjoint qubits, which is the same circuit."""
    def wires(circ):
        seq = {k: [] for k in range(circ.num_qubits)}
        for inst in circ.data:
            qs = tuple(circ.find_bit(u).index for u in inst.qubits)
            key = (inst.operation.name, qs, tuple(str(p) for p in inst.operation.params))
            for k in qs:
                seq[k].append(key)
        return seq
    return len(plain.data) == len(qc.data) and wires(plain) == wires(qc)


def check(qc, drawn, lam, xs, ths, rng):
    res = {}
    plain = strip(drawn)
    res["drawn_equals_experiment_instructions"] = bool(same_instructions(plain, qc))
    res["encoding_gates_coloured"] = sum(1 for i in drawn.data if getattr(i.operation, "label", None) == "ry_enc")
    res["n_instructions"] = len(qc.data)
    res["gate_counts"] = {k: int(v) for k, v in qc.count_ops().items()}
    errs = []
    model = QModel(N_QUBITS, N_LAYERS, N_FEATURES, input_scale=SCALE, readout="maj3")
    idx = np.arange(2 ** N_QUBITS)
    maj = ((idx[:, None] >> np.arange(3)[None, :]) & 1).sum(1) >= 2       # Qiskit little-endian bit order
    sv_err, shots_z = [], []
    sim = AerSimulator()
    for _ in range(5):
        th = rng.uniform(-np.pi, np.pi, len(ths))
        x = rng.normal(0, 1, len(xs))
        vals = {lam: SCALE, **dict(zip(xs, x)), **dict(zip(ths, th))}
        U1 = Operator(qc.assign_parameters(vals))
        U2 = Operator(plain.assign_parameters(vals))
        errs.append(float(np.max(np.abs(U1.data - U2.data))))
        p_sv = float(Statevector(qc.assign_parameters(vals)).probabilities()[maj].sum())
        p_jax = float(model.prob(th, x[None, :])[0])
        sv_err.append(abs(p_sv - p_jax))
        meas = drawn.decompose(gates_to_decompose=[g for g in drawn.count_ops() if g.startswith("layers")])
        meas = meas.assign_parameters(vals)
        shots = 200_000
        counts = sim.run(transpile(meas, sim), shots=shots, seed_simulator=7).result().get_counts()
        p_aer = sum(v for k, v in counts.items() if k.count("1") >= 2) / shots
        shots_z.append(abs(p_aer - p_jax) / np.sqrt(max(p_jax * (1 - p_jax), 1e-12) / shots))
    res["max_abs_unitary_difference"] = max(errs)
    res["max_abs_prob_statevector_vs_package"] = max(sv_err)
    res["max_z_aer_shots_vs_package"] = float(max(shots_z))
    return res


def crop(path, margin_px=6):
    """Trim the white border that Qiskit's figure keeps around the circuit (PNG and PDF)."""
    from PIL import Image
    img = Image.open(path + ".png")
    A = np.asarray(img.convert("L"))
    rows, cols = np.where((A < 250).any(1))[0], np.where((A < 250).any(0))[0]
    r0, r1 = max(rows[0] - margin_px, 0), min(rows[-1] + margin_px, A.shape[0])
    c0, c1 = max(cols[0] - margin_px, 0), min(cols[-1] + margin_px, A.shape[1])
    img.crop((c0, r0, c1, r1)).save(path + ".png")
    try:
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import RectangleObject
    except ImportError:                                  # optional: keep the border in the PDF
        return
    page = PdfReader(path + ".pdf").pages[0]
    W, H = float(page.mediabox.width), float(page.mediabox.height)
    sx, sy = W / A.shape[1], H / A.shape[0]
    box = RectangleObject((c0 * sx, H - r1 * sy, c1 * sx, H - r0 * sy))
    page.mediabox, page.cropbox = box, box
    writer = PdfWriter()
    writer.add_page(page)
    with open(path + ".pdf", "wb") as fh:
        writer.write(fh)


def draw(circ, path, fold=-1):
    fig = circ.draw("mpl", style=STYLE, fold=fold, plot_barriers=False, cregbundle=True, scale=0.8)
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    crop(path)


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    qc, lam, xs, ths = experiment_circuit()
    drawn = drawing_circuit(qc)
    drawn_all = drawing_circuit(qc, show_all=True)
    res = check(qc, drawn, lam, xs, ths, np.random.default_rng(2027))
    res["all_layers_drawing_equals_experiment"] = bool(same_instructions(strip(drawn_all), qc))
    draw(drawn, os.path.join(FIG, "fig_circuit_full"))
    draw(drawn_all, os.path.join(FIG, "fig_circuit_all"), fold=46)
    with open(os.path.join(TAB, "circuit_check.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    ok = (res["drawn_equals_experiment_instructions"] and res["all_layers_drawing_equals_experiment"]
          and res["max_abs_unitary_difference"] < 1e-12
          and res["max_abs_prob_statevector_vs_package"] < 1e-5 and res["max_z_aer_shots_vs_package"] < 4)
    print("CIRCUIT CHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
