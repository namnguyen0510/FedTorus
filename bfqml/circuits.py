"""Qiskit circuit definitions and a compiler to a lightweight gate programme.

The quantum model is defined once in Qiskit (``QuantumCircuit`` with
``ParameterVector`` objects for the data ``x`` and the trainable angles
``theta``).  ``compile_circuit`` turns the Qiskit circuit into a static list
of operations that the JAX simulators in :mod:`bfqml.simulator` execute.
Every compiled programme is checked against Qiskit's own ``Statevector``
and Aer simulators in ``experiments/validate_qiskit.py``.

Conventions
-----------
* Qubit ``q`` is bit ``q`` of the computational-basis index (Qiskit
  little-endian ordering), so flattened state vectors coincide with
  ``qiskit.quantum_info.Statevector.data``.
* Every trainable parameter enters exactly one Pauli-Y rotation
  ``RY(phi) = exp(-i phi Y / 2)`` whose angle is affine in the parameter,
  ``phi = c_x * x_j + theta_k + c_0``.  This is the property that the
  dephasing identity of the proposed method relies on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def _ring_pairs(n: int) -> List[Tuple[int, int]]:
    if n == 1:
        return []
    pairs = [(q, q + 1) for q in range(n - 1)]
    if n > 2:
        pairs.append((n - 1, 0))
    return pairs


def reuploading_circuit(n_qubits: int, n_layers: int, n_features: int,
                        input_scale: float = 1.0) -> Tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """Real-amplitude data re-uploading classifier.

    Layer ``l`` applies ``RY(s*x_{q mod d} + theta[l,0,q])`` on every qubit,
    a CZ ring, ``RY(theta[l,1,q])`` on every qubit and, except after the last
    layer, a second CZ ring.  The readout (label decoding of the measured
    bitstring) is chosen in :class:`bfqml.simulator.QModel`.  The circuit only
    contains RY and CZ gates, so all amplitudes stay real.
    """
    x = ParameterVector("x", n_features)
    theta = ParameterVector("theta", 2 * n_qubits * n_layers)
    qc = QuantumCircuit(n_qubits, name=f"reupload_n{n_qubits}_L{n_layers}")
    ring = _ring_pairs(n_qubits)

    def t_index(layer: int, sub: int, q: int) -> int:
        return (2 * layer + sub) * n_qubits + q

    for layer in range(n_layers):
        for q in range(n_qubits):
            qc.ry(input_scale * x[q % n_features] + theta[t_index(layer, 0, q)], q)
        for (a, b) in ring:
            qc.cz(a, b)
        for q in range(n_qubits):
            qc.ry(theta[t_index(layer, 1, q)], q)
        if layer < n_layers - 1:
            for (a, b) in ring:
                qc.cz(a, b)
    return qc, x, theta


@dataclass
class RYOp:
    qubit: int
    x_index: int          # -1 if no data dependence
    x_coef: float
    theta_index: int      # -1 if no trainable parameter
    theta_coef: float
    const: float


@dataclass
class DiagOp:
    pairs: List[Tuple[int, int]] = field(default_factory=list)   # CZ pairs


@dataclass
class Program:
    n_qubits: int
    n_features: int
    n_params: int
    ops: list
    readout_qubit: int = 0

    @property
    def n_ry(self) -> int:
        return sum(isinstance(o, RYOp) for o in self.ops)


def _linear_decomposition(expr, x_params, theta_params):
    """Return (x_index, x_coef, theta_index, theta_coef, const) for an affine
    ParameterExpression with at most one data and one trainable symbol."""
    if isinstance(expr, (float, int, np.floating)):
        return -1, 0.0, -1, 0.0, float(expr)
    params = list(expr.parameters)
    x_index, x_coef, t_index, t_coef = -1, 0.0, -1, 0.0
    x_names = {p.name: i for i, p in enumerate(x_params)}
    t_names = {p.name: i for i, p in enumerate(theta_params)}
    for p in params:
        coef = float(expr.gradient(p))
        if p.name in x_names:
            if x_index >= 0:
                raise ValueError("at most one data symbol per rotation")
            x_index, x_coef = x_names[p.name], coef
        elif p.name in t_names:
            if t_index >= 0:
                raise ValueError("at most one trainable symbol per rotation")
            t_index, t_coef = t_names[p.name], coef
        else:
            raise ValueError(f"unknown parameter {p}")
    const = float(expr.bind({p: 0.0 for p in params}, allow_unknown_parameters=True))
    return x_index, x_coef, t_index, t_coef, const


def compile_circuit(qc: QuantumCircuit, x_params, theta_params, readout_qubit: int = 0) -> Program:
    """Compile an RY/CZ Qiskit circuit into a :class:`Program`.

    Consecutive CZ gates are merged into a single diagonal operation.
    """
    ops: list = []
    pending: Optional[DiagOp] = None
    for inst in qc.data:
        name = inst.operation.name
        qubits = [qc.find_bit(b).index for b in inst.qubits]
        if name == "cz":
            if pending is None:
                pending = DiagOp()
            pending.pairs.append((qubits[0], qubits[1]))
            continue
        if pending is not None:
            ops.append(pending)
            pending = None
        if name == "ry":
            xi, xc, ti, tc, c0 = _linear_decomposition(inst.operation.params[0], x_params, theta_params)
            ops.append(RYOp(qubits[0], xi, xc, ti, tc, c0))
        elif name == "barrier":
            continue
        else:
            raise NotImplementedError(f"gate {name} is not supported by the fast simulator")
    if pending is not None:
        ops.append(pending)
    used = sorted({o.theta_index for o in ops if isinstance(o, RYOp) and o.theta_index >= 0})
    if used != list(range(len(theta_params))):
        raise ValueError("every trainable parameter must appear exactly once")
    counts = {}
    for o in ops:
        if isinstance(o, RYOp) and o.theta_index >= 0:
            counts[o.theta_index] = counts.get(o.theta_index, 0) + 1
    if any(v != 1 for v in counts.values()):
        raise ValueError("each trainable parameter must enter a single rotation")
    return Program(qc.num_qubits, len(x_params), len(theta_params), ops, readout_qubit)


def default_layers(n_qubits: int) -> int:
    """Depth so that the readout light cone covers every qubit (two CZ rings
    per layer spread information by two sites on each side)."""
    return max(3, int(np.ceil(n_qubits / 4)))
