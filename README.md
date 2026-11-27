# TRD-MOEA

Reference Python implementation of **TRD-MOEA** (*Tail-Risk Decomposition Multi-Objective Evolutionary Algorithm*) together with the **19 synthetic robust multi-objective benchmark functions** (`TP1`–`TP9`, `ZDT1`–`ZDT4`, `ZDT6`, `DTLZ1`–`DTLZ4`, `DTLZ7`) under bounded decision-variable uncertainty.

## Overview

Under decision-variable perturbations $\tilde{x} = \mathrm{clip}(x + \delta, l, u)$ with $\delta_d \sim \mathcal{U}([-\rho(u_d - l_d), +\rho(u_d - l_d)])$ and a strict function-evaluation budget $E_{\max}$, TRD-MOEA integrates four coordinated mechanisms:

1. **Rolling Mean–CVaR Screening**: Maintains a bounded FIFO rolling perturbation buffer $\mathcal{H}_i$ per solution and optimizes a composite mean–$\mathrm{CVaR}_\alpha$ objective vector via $1{+}1$ generational resampling ($2N$ FEs/generation).
2. **Online-Recalibrated Variable Subspaces**: Partitions decision variables into high-risk ($\mathcal{V}_{\mathrm{h}}$) and low-risk ($\mathcal{V}_{\mathrm{l}}$) subsets via lightweight single-variable symmetric probing, recalibrating mid-search on the elite front $\mathcal{F}_1$ while preserving variable coupling probabilistically.
3. **Symmetric Paired Archive Refinement**: Concentrates the Stage-2 evaluation budget on verified elite candidates using antithetic perturbation pairs ($x \pm \delta^{(p)}$) for variance-reduced mean–CVaR estimation.
4. **Two-Pass Normalized TR-PBI Selection**: Combines scale-normalized TR-PBI one-per-ray niching (Pass 1) with farthest-point manifold completion (Pass 2) across curved, density-biased, and disconnected Pareto fronts.

## Repository Structure

```text
TRD-MOEA/
├── benchmarks/             # 19 synthetic RMOO benchmark functions + strict budget wrapper
│   ├── base.py             # BaseProblem and BudgetedProblem (enforcing E_max)
│   ├── tp_suite.py         # TP1 - TP9
│   ├── zdt_suite.py        # ZDT1 - ZDT4, ZDT6
│   └── dtlz_suite.py       # DTLZ1 - DTLZ4, DTLZ7 (3-objective)
├── trd_moea/               # Core TRD-MOEA implementation and evaluation metrics
│   ├── algorithm.py        # TRD_MOEA solver class
│   ├── operators.py        # Non-dominated sorting, Das-Dennis vectors, perturbation helper
│   └── metrics.py          # Out-of-sample CRN Monte Carlo evaluation (R-HV, R-IGD, SP, Tail-Shift)
├── run_benchmark.py        # Command-line runner for single problems or full benchmark suites
├── requirements.txt        # Minimal Python dependencies (numpy, matplotlib)
└── LICENSE
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run on a single benchmark function

```bash
python run_benchmark.py --problem TP8 --rho 0.05 --max-evals 50000 --seed 42
```

Save the final decision/objective CSV and plot the robust Pareto front:

```bash
python run_benchmark.py --problem TP8 --rho 0.05 --save-dir outputs --plot
```

### 2. Run across an entire benchmark suite (`TP`, `ZDT`, `DTLZ`, or `ALL`)

```bash
python run_benchmark.py --suite TP --rho 0.05
python run_benchmark.py --suite ALL --rho 0.05
```

### 3. Python API Usage

```python
import numpy as np
from benchmarks import BudgetedProblem, get_benchmark
from trd_moea import TRD_MOEA, evaluate_robust_set

np.random.seed(42)
base_problem = get_benchmark("TP9")
problem = BudgetedProblem(base_problem, max_evals=50000)

solver = TRD_MOEA(
    problem=problem,
    pop_size=100,
    max_evals=50000,
    noise_ratio=0.05,
)
decisions, composite_objs = solver.run()

# Out-of-sample evaluation with 500 Common Random Numbers (CRN) perturbations
mc_stats = evaluate_robust_set(base_problem, decisions, noise_ratio=0.05, n_mc=500)
print("Evaluations used:", problem.evals_used)
print("Mean effective objectives shape:", mc_stats["mean"].shape)
print("90%-CVaR objectives shape:", mc_stats["cvar90"].shape)
```

## Included Benchmark Suite (19 Problems)

| Suite | Problems | Objectives ($M$) | Variables ($D$) | Key Characteristics |
| :--- | :--- | :---: | :---: | :--- |
| **TP** | `TP1`–`TP5` | 2 | 10 | Smooth and oscillatory Type-I robust fronts |
| **TP** | `TP6`, `TP7` | 2 | 10 | Multimodal Rastrigin barriers with $x_1$-coupled sensitivity |
| **TP** | `TP8`, `TP9` | 2 | 10 | Deceptive narrow peak ($0.03$) vs. wide robust plateau ($0.25$); $x_1+x_2$ linkage in `TP9` |
| **ZDT** | `ZDT1`–`ZDT4`, `ZDT6` | 2 | 10 | Convex, concave, five-arc disconnected, $21^9$-barrier multimodal, and density-biased fronts |
| **DTLZ** | `DTLZ1`–`DTLZ4`, `DTLZ7` | 3 | 7, 12, 22 | 3D linear/spherical multimodal barriers, coordinate density bias, and four disconnected 3D patches |

## Default Hyperparameters

| Parameter | Argument in `TRD_MOEA` | Default | Meaning |
| :--- | :--- | :---: | :--- |
| $\alpha$ | `cvar_alpha` | `0.80` | Upper-tail CVaR confidence level (worst $20\%$ perturbations) |
| $\lambda$ | `cvar_weight` | `0.20` | Weight on $\widehat{\mathrm{CVaR}}_\alpha(x)$ in composite objective $\tilde{F}(x)$ |
| $\gamma$ | `tail_penalty` | `0.04` | Normalized tail-dispersion tie-breaker weight in TR-PBI |
| $\beta_1$ | `stage1_ratio` | `0.84` | Fraction of budget $E_{\max}$ allocated to Stage-1 search |
| $\beta_{\mathrm{c}}$ | `recal_ratio` | `0.35` | Budget fraction triggering online DVC recalibration on $\mathcal{F}_1$ |
| $L$ | `history_len` | `12` | FIFO rolling perturbation buffer capacity |
| $p_{\mathrm{s}}$ | `dvc_prob` | `0.55` | Probability of subspace-isolated variation vs. full-vector variation |
| $F_{\mathrm{h}}, F_{\mathrm{l}}$ | `f_high_risk`, `f_low_risk` | `0.50`, `0.70` | DE step scales for high-risk ($\mathcal{V}_{\mathrm{h}}$) and low-risk ($\mathcal{V}_{\mathrm{l}}$) phases |
| $\theta_1, \theta_2$ | `theta_stage1`, `theta_stage2` | `1.50`, `3.00` | TR-PBI angular penalties in Stage 1 and Stage 2 |
