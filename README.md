# immune_chrono

[![CI](https://github.com/chxhstatis/immune_chrono/actions/workflows/ci.yml/badge.svg)](https://github.com/chxhstatis/immune_chrono/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Offline CPU (FP64) reference implementations of the splitting, dynamical baseline, optimal-transport flow, retrieval, out-of-distribution support, and SHA-256 verification routines used in *Identifiability boundaries of dynamic single-cell virtual cell models*.

The package depends only on NumPy (`>=1.22`) and SciPy (`>=1.8`), requires no GPU or network access, and runs on Python `>=3.9` (tested in CI on Python 3.10–3.12). SHA-256 manifest verification uses only the Python standard library.

## Installation

Install in editable mode from a local clone:

```bash
pip install -e .
```

Alternatively, run directly from the repository root without installing:

```bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python3 -B -m immune_chrono selftest
```

## Command-line usage

### Analytic self-test

Runs synthetic FP64 verification checks (unit-level splits, Schur eigenvalue stabilization, flow operators, HK cone derivatives, dissipative Lyapunov bounds, Energy/Sinkhorn distances, exact tie-averaged retrieval, and kNN/Mahalanobis/box support thresholds) without reading or writing disk:

```bash
python3 -B -m immune_chrono selftest
```

Prints a single JSON summary to `stdout` and exits with code `0` when `"passed": true`.

### SHA-256 manifest audit

Recursively verifies `WP*_SHA256SUMS.txt` manifests under a directory tree using directory file descriptors (`dir_fd`) and `O_NOFOLLOW` to prevent symlink traversal:

```bash
python3 -B -m immune_chrono verify-seals --root /path/to/archive
```

Known manifest paths can be enforced with repeatable `--expect` flags.

## Modules

- `immune_chrono.splits` — zero-overlap group k-fold and held-out partitions (`group_folds`, `donor_split`, `clone_split`, `murcko_split`, `crossed_split`, `validate`).
- `immune_chrono.baselines` — fold-visible trajectory baselines (`Zero-Drift`, `Train-Mean-Shift`, `Hold-Last-Shift`, `LogTime-Mean-Shift`, `Quadratic-Shift`, `Linear-ODE`, and real-Schur-stabilized `Damped-Stable-ODE` via `damped_schur` and `predict`).
- `immune_chrono.flow` — FP64 forward operators (`Balanced-FM`, `WFR-FM-cell`, `WFR-FM-set`, `WFR-FM-set-auto`, `Damped-WFR-FM-auto`, `Controlled-WFR-FM-set`), midpoint RK2 `rollout`, single-unit OT/HK `matching_targets`, within-unit `relative_weights`, and self-excluded set `attention`.
- `immune_chrono.audit` — weighted Energy distance and feasible entropic Sinkhorn $W_2$ (`distribution_metrics`), unit-level bootstrap and sign-flip `paired_inference`, exact tie-averaged identity/class retrieval (`identity_ties`, `class_ties`), reference SVD (`fit_pca`), and leave-self-out geometric `Support` diagnostics (`box_first10`, `box_all`, `mahalanobis`, `knn`).
- `immune_chrono.seals` — read-only SHA-256 verification (`verify_seals`).
- `immune_chrono.selftest` — data-free analytic test suite (`run`).

## Scope

`immune_chrono` operates on anonymous numerical arrays and precomputed grouping keys. It does not bundle raw sequencing matrices, trained checkpoints, or cross-cohort drug-ranking routines. Bitwise identity across different BLAS backends is not assumed; numerical tolerances are checked explicitly in `selftest.py`.

## License

MIT License. See [LICENSE](LICENSE).
