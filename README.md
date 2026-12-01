# FedTorus: Geometry-Aware Bayesian Federated Learning for Quantum Neural Networks (IEEE ICDCS 2027).

Anonymous artifact for the double-blind submission *FedTorus: Geometry-Aware Bayesian Federated Learning
for Quantum Neural Networks* (IEEE ICDCS 2027).

This repository holds:

- the simulator and the nine federated protocols (`bfqml/`);
- the scripts that ran every experiment (`experiments/`);
- the record of every run reported in the paper (`results/`);
- the scripts that turn those records into the paper's tables, figures and numbers (`paper/`).

Everything runs on a CPU; no GPU or quantum hardware is needed.

## Layout

```
bfqml/
  circuits.py            QNN defined in Qiskit (data re-uploading, RY + CZ rings) and compiled to a gate program
  simulator.py           JAX statevector and density-matrix simulators; shot noise and noisy devices (ClientView)
  fl.py                  local Adam, predictive distributions, federated calibration, evaluation, training loop
  vonmises.py            von Mises utilities (A(kappa), sampling, natural parameters)
  data.py, partition.py  moons / random data, IID and Dirichlet label-skew partitions with validation splits
  metrics.py             accuracy, NLL, ECE, Brier score, OOD AUROC
  methods/fedtorus.py    FedTorus and its ablation variants
  methods/baselines.py   FedAvg, FedAvgM, FedProx, FedPA, FOLA, pFedBayes, FedBE, FA-LD
experiments/
  orchestrate.py         the experimental grid: settings, hyperparameters (HP, SCALING_HP), shared arguments
  run_benchmark.py       one setting with any methods and seeds; appends one JSON line per run
  run_more_seeds.py      resumable, parallel scheduler that ran the reported campaign
  queue16.py, rerun_method.py   helpers for long 16-qubit runs and for re-running one method
  tune_baselines.py      baseline hyperparameter search on development seeds 1000-1002
  validate_qiskit.py     the JAX simulator against Qiskit Statevector and Aer
  drawbacks.py           diagnostics; D5 is the shot cost of Bayesian prediction (Fig. 6)
  verify_propositions.py symbolic (SymPy) and numerical checks of Propositions 1, 2 and Corollary 1 (App. A)
  draw_circuit.py        Qiskit drawing of the QNN (Fig. 7)
  decision_boundaries.py retrains runs and maps their decision regions (Fig. 8)
paper/
  analysis.py            every statistic of the paper -> paper/numbers.json
  tables.py              Table II -> paper/tables/tab_accuracy.tex
  figures.py             Figs. 1, 3-6, 8, 9 (Plotly) -> paper/figures/*.pdf
  check_numbers.py       checks every number quoted in main.tex against the records (88 checks)
results/
  raw/*.jsonl            one record per run: main (RQ1), noise, shots, wrap (RQ2), scaling (RQ3), ablation
  raw/boundaries_*, raw/propositions.npz   data behind Figs. 8 and 9
  tables/*.json          simulator validation, shot cost (D5), tuning, proof checks
```

## Installation

You need Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5, JAX 0.12, Qiskit 2.6, Qiskit Aer 0.18, scikit-learn 1.9, Plotly 7.2 and
Kaleido 1.5. Kaleido 1.x needs a local Chrome or Chromium.

`paper/figures.py` writes each PDF figure as SVG and converts it with `rsvg-convert` from librsvg
(macOS: `brew install librsvg`; Debian/Ubuntu: `apt install librsvg2-bin`). Without `rsvg-convert`, it falls
back to Kaleido's direct PDF export, which shifts each figure down by about 7 pt and clips its bottom edge.

Run every command from the repository root. Scripts write their outputs into `results/` and `paper/`.

## Quick check (about 2 minutes)

```bash
python experiments/validate_qiskit.py      # simulator vs Qiskit Statevector/Aer, max error ~1e-7 (45 s)
python experiments/decision_boundaries.py --dataset moons --d 2 --alpha 0.3 --seed 5 --methods FedAvg FedTorus
```

The second command retrains two runs of the main benchmark. It prints each run's test accuracy (`acc`)
next to the recorded value (`acc_recorded`); at 4 qubits the two are identical.

## Reproducing the paper

### From the shipped records (about 1 minute)

```bash
python paper/analysis.py                      # paper/numbers.json
python paper/tables.py                        # paper/tables/tab_accuracy.tex (Table II)
python paper/figures.py                       # paper/figures/*.pdf
python paper/check_numbers.py path/to/main.tex [path/to/manuscript/tables]
```

### Each item of the paper

| Paper item | Command | Output | Time |
|---|---|---|---|
| Table II, Figs. 3-5, every statistic in Sec. IV | `python paper/analysis.py && python paper/tables.py && python paper/figures.py rq1 size rq2` | `paper/tables/tab_accuracy.tex`, `paper/figures/fig_rq1_paired.pdf`, `fig_size.pdf`, `fig_rq2_robust.pdf` | 1 min |
| Fig. 1 (wrap-around and disagreement) | `python paper/figures.py geometry` | `paper/figures/fig_geometry.pdf` | seconds |
| Fig. 6 (shot cost of Bayesian prediction) | `python experiments/drawbacks.py && python paper/figures.py shots` | `results/tables/drawbacks.json`, `paper/figures/fig_shots.pdf` | 3 min |
| Fig. 7 (Qiskit circuit) | `python experiments/draw_circuit.py` | `paper/figures/fig_circuit_full.pdf` (and `fig_circuit.pdf`, one layer) | 10 s |
| Fig. 8 (decision regions) | `python experiments/decision_boundaries.py --select && python paper/figures.py boundaries` | `results/raw/boundaries_*`, `paper/figures/fig_boundaries.pdf` | 5 min |
| Fig. 9 and the validation in App. A | `python experiments/verify_propositions.py && python paper/figures.py proofs_col` | `results/tables/propositions.json`, `paper/figures/fig_proofs_col.pdf` (`fig_proofs.pdf` adds a Proposition 1 panel) | 1 min |
| App. B, simulator against Qiskit | `python experiments/validate_qiskit.py` | `results/tables/validation_qiskit.json` | 45 s |
| App. B, baseline hyperparameters | `python experiments/tune_baselines.py 0 1 && python experiments/tune_baselines.py -1 1` | `results/tables/tuning.json` | about 15 min (144 runs at 4 qubits, estimated) |
| Every number in the text | `python paper/check_numbers.py main.tex` | list of failed checks (none) | seconds |

Notes on Fig. 8:

- `--select` picks, for each dataset, the run of the main benchmark in which FedTorus leads the best baseline
  by the widest margin. Only runs whose classes lie on a 2D plane of the input space are eligible: moons with
  any number of inputs d, and random data with d <= 4. The selection is moons (d = 8, Dir(0.3), seed 5) and
  random (d = 4, IID, seed 7), as stated in the caption.
- Each selected run is retrained and checked against its record.

### Re-running the experimental campaign

`results/raw` was produced by `experiments/run_more_seeds.py`, which runs the grid of `experiments/orchestrate.py`
with the hyperparameters `HP` (and `SCALING_HP` at 12 and 16 qubits):

- evaluation seeds 5 to 9;
- seeds 3 to 9 for the 12- and 16-qubit study;
- 320 labelled points, R = 30 rounds of E = 3 local epochs, batch 16 (15 rounds of 2 epochs at 16 qubits).

To re-run it into a fresh directory without touching the shipped records:

```bash
python experiments/run_more_seeds.py --raw-dir runs/raw --dry-run        # jobs and time estimate
python experiments/run_more_seeds.py --raw-dir runs/raw --workers 8      # all groups; resumable (Ctrl-C, run again)
python experiments/run_more_seeds.py --raw-dir runs/raw --merge          # runs/raw/<group>.jsonl
RAW_DIR=runs/raw python paper/analysis.py && python paper/tables.py && python paper/figures.py
```

`--groups main noise shots wrap ablation scaling`, `--datasets`, `--qubits`, `--methods` and `--seeds 5-9`
restrict the campaign. The recorded run times sum to 15 hours on one CPU core, 12 of them for the 12- and
16-qubit study (a 4-qubit run takes seconds, a 16-qubit run about 8 minutes).

Runs are deterministic given their seed. At 4 qubits, re-runs on another machine reproduce the recorded
accuracies and calibration choices exactly, and NLL, Brier score and ECE to about 1e-6. At 8 or more qubits,
single-precision reductions can differ between CPUs and JAX versions, so a test accuracy can change by one
test point.

A single setting can also be run directly:

```bash
python experiments/run_benchmark.py --dataset moons --d 2 --qubits 4 --alpha 0.3 --seeds 5 \
  --methods FedAvg FedTorus --ntrain 320 --epochs 3 --batch 16 --rounds 30 --out runs/demo.jsonl \
  --hp "$(python -c 'import json; from experiments.orchestrate import HP; print(json.dumps(HP))')"
```

## Notation in the paper and in the code

| Paper | Code |
|---|---|
| angles Θ = (θ_1, ..., θ_P), P = 2nL | `theta` (0-based: θ_j is `theta[j-1]`) |
| layer ℓ: R_Y(λ x_{1+(q mod d)} + θ_{2ℓn+q+1}), CZ ring, R_Y(θ_{(2ℓ+1)n+q+1}), CZ ring | `bfqml/circuits.py: reuploading_circuit` |
| input scale λ (0.75 if d <= 4, else 0.5) | `input_scale`, `--input_scale` |
| Π: label 1 iff at least two of qubits 0, 1, 2 measure 1; f = Tr[O U ρ0 U†], O = I - 2Π | `readout="maj3"`, `QModel.expval` |
| p_Θ = (1 - f)/2 | `QModel.prob` |
| training set D_k and validation set V_k (15% of the 40 points of client k) | `Client.X`, `Client.X_val` (`bfqml/partition.py`) |
| w_k = abs(D_k) / Σ_l abs(D_l) | `FLMethod.w` |
| Born-Fisher information F_{k,j}, shot corrections | `born_fisher` (`bfqml/methods/fedtorus.py`) |
| κ_{k,j} = F_{k,j} + κ_min, κ_min = 10^-3 | `Fs`, `kappa_min` |
| shrinkage β = 0.5 | `HP["FedTorus"]["shrink"]` |
| information-weighted, plain and validated circular means μ̂, μ̄, μ̃ | `eta_mean`, `mean_eq`, `_validated` |
| mean resultant length R̄_j | `np.linalg.norm(z, axis=-1)` |
| circular momentum, γ = 0.5, damping by R̄ | `server_mom`, `mom_scale="agree"`, `mom_v` |
| global mean and concentration μ^(r), κ^(r) | `FedTorus.theta`, `FedTorus.kappa`, `FedTorus.states` |
| mixture of the last W = 5 posteriors, scale s ∈ {1, 4, 16} or the mean | `temporal`, `scales`, candidates `"s=..."` and `"point"` |
| dephased circuit of Proposition 2 | `QModel.prob_bma_exact` |
| temperature T ∈ [0.1, 10], prior log T ~ N(0, 0.5^2) | `fit_temperature` (`bfqml/fl.py`) |
| shots S, dephasing probability of noisy devices (0.03) | `--shots`, `--p_dev`, `ClientView` |

## Seeds

- The protocols and their hyperparameters were developed on seeds 0 to 4 and 1000 and above. Baseline tuning
  used seeds 1000 to 1002.
- Every reported result uses seeds 5 to 9 (3 to 9 at 12 and 16 qubits). These seeds were run after the
  protocols were fixed.

## Simulation choices to be aware of

- **Shot noise.** Gaussian noise with binomial variance (1 - f^2)/S is added to expectations, and 1/(2S) to
  parameter-shift derivatives.
- **Device noise.** Y-dephasing with probability `p_dev` follows every rotation gate of a noisy client.
- **Evaluation.** The global model is evaluated on an ideal device.
- **Pooled steps.** Two steps that a deployment would aggregate from client scalars are computed on pooled
  data in the simulation:
  - input standardisation (mean and standard deviation of the pooled training data);
  - federated calibration (NLL on the pooled validation sets).
- **Prediction above 8 qubits.** The predictive is a Monte Carlo average over `--mc_samples` posterior draws
  (32 at 12 qubits, 16 at 16 qubits), shared across the mixture components.

## License

To be added before public release.
