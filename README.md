# immune_chrono

[![CI](https://github.com/chxhstatis/immune_chrono/actions/workflows/ci.yml/badge.svg)](https://github.com/chxhstatis/immune_chrono/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

**Deterministic, offline CPU FP64 reference operators for identifiability auditing of dynamic single-cell virtual cell models.**

Companion software to:
> *Identifiability boundaries of dynamic single-cell virtual cell models* (submitted for peer review).

`immune_chrono` implements zero-network, zero-GPU, dependency-minimal (NumPy + SciPy only) reference operators for auditing independent biological/chemical unit splits, stabilized linear and nonlinear dynamical baselines, unbalanced Wasserstein–Fisher–Rao (WFR) transport fields, exact tie-averaged virtual-screening retrieval metrics, cross-cohort geometric support (OOD) calibration, and symlink-safe SHA-256 artifact seal verification.

---

## Five Empirical Identifiability Guardrails Implemented

| Identifiability Law | Operational Guardrail in `immune_chrono` | Module |
| :--- | :--- | :--- |
| **1. Convergence–Extrapolation Paradox** | Benchmark neural flows against `Hold-Last-Shift`, `LogTime-Mean-Shift`, `Quadratic-Shift`, and real-Schur-stabilized `Damped-Stable-ODE` ($\max \operatorname{Re}(\lambda_i) \le -10^{-3}$). | `baselines.py` |
| **2. Uncalibrated-Snapshot Sign Inversion** | Normalize WFR weights strictly within units (`relative_weights`) and inspect HK velocity/mass-rate targets (`matching_targets`) without conflating relative fraction turnover with net mitosis. | `flow.py` |
| **3. Static vs. Dynamic Dissociation** | Audit explicit control-conditioned (`Controlled-WFR-FM-set`) and dissipative autonomous (`Damped-WFR-FM-auto`) flows with step-zero identity and Lyapunov-box boundedness checks. | `flow.py`, `selftest.py` |
| **4. Basal-Tone & 2D-Chemistry Shortcuts** | Enforce zero-overlap clone, donor, and Bemis–Murcko scaffold splits (`crossed_split`, `murcko_split`), paired unit-level inference (`paired_inference`), and exact tie-averaged retrieval (`identity_ties`, `class_ties`). | `splits.py`, `audit.py` |
| **5. Cross-Cohort OOD & Scale Wall** | Calibrate leave-self-out 10-NN, ridge Mahalanobis, and marginal-box support strictly on reference principal components (`Support`, `fit_pca`) before cross-cohort transfer. | `audit.py` |

---

## Quickstart

### Zero-install deterministic self-test (recommended)

Requires only Python >= 3.9, NumPy >= 1.22, and SciPy >= 1.8 (seal verification uses only the Python standard library):

```bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python3 -B -m immune_chrono selftest
```

### Editable installation

```bash
pip install -e .
python3 -m immune_chrono selftest
```

### Expected output

`selftest` runs completely offline on synthetic FP64 test fixtures without writing any files and emits a single JSON summary to `stdout` (`"passed": true`, exit code `0`) verifying:
- Zero-overlap single- and crossed-axis independent unit partitions;
- Real-Schur eigenvalue stabilization ($\max \operatorname{Re}(\lambda_i) \le -10^{-3}$) and closed-form ODE/polynomial baselines;
- Control-branch step-zero identity, self-excluded set attention, HK cone derivatives, and dissipative Lyapunov-box invariance;
- Weighted Energy distance, feasible entropic Sinkhorn $W_2$, unit-level sign-flip/bootstrap paired inference, and exact permutation-verified tie-averaged DTR/MOA metrics;
- Leave-self-out 10-NN, ridge Mahalanobis, and inclusive quantile marginal-box OOD thresholds.

### Artifact SHA-256 seal verification

```bash
python3 -B -m immune_chrono verify-seals --root /path/to/sealed_artifacts
```

Uses directory-FD (`dir_fd`) traversal with `O_NOFOLLOW` to verify SHA-256 manifests without following symbolic links or allowing path traversal.

---

## Module Overview

- `immune_chrono.splits`: `group_folds`, `donor_split`, `clone_split`, `murcko_split`, `crossed_split`, `validate`
- `immune_chrono.baselines`: `Zero-Drift`, `Train-Mean-Shift`, `Hold-Last-Shift`, `LogTime-Mean-Shift`, `Quadratic-Shift`, `Linear-ODE`, `Damped-Stable-ODE` (`damped_schur`, `predict`)
- `immune_chrono.flow`: `Balanced-FM`, `WFR-FM-cell`, `WFR-FM-set`, `WFR-FM-set-auto`, `Damped-WFR-FM-auto`, `Controlled-WFR-FM-set` (`Field`, `rollout`, `matching_targets`, `relative_weights`, `attention`)
- `immune_chrono.audit`: `distribution_metrics`, `paired_inference`, `identity_ties`, `class_ties`, `Support`, `fit_pca`
- `immune_chrono.seals`: `verify_seals` (read-only symlink-safe SHA-256 verification)
- `immune_chrono.selftest`: `run` (data-free deterministic analytic test suite)

---

## Scope & Scientific Boundaries

`immune_chrono` provides pure FP64 reference operators on anonymous numerical arrays and frozen group keys. It intentionally ships **without** raw biological matrices, trained neural weights, patient identifiers, or uncalibrated cross-cohort therapeutic ranking endpoints. Exact bitwise equality across distinct BLAS implementations is not assumed; tolerances are explicitly audited in `selftest.py`.

## License

Released under the [MIT License](LICENSE).
