# IIoT Cloud Data Lake Tiering & Parquet Compression Optimizer

Mathematical optimization engine (nonlinear biconvex programming, **KKT** optimality certification, **AL-PGD**, and **MILP** discrete codec refinement) minimizing monthly storage and read/CPU costs across **Hot / Warm / Cold** cloud tiers and **Apache Parquet** compression levels for a **10.0 TB/month** industrial telemetry lake.

## 1. Problem Statement & Formulation

Predictive maintenance platforms ingesting telemetry from thousands of industrial turbines face a sharp **FinOps vs. SLA** trade-off:

- Keeping raw telemetry uncompressed in fast **Hot** storage (NVMe / S3 Standard) blows up storage bills and breaches physical tier quotas.
- Archiving everything into **Cold** storage (Glacier-class) with aggressive compression reduces disk footprint but inflates decompression CPU and retrieval latency past operational SLAs.

Using the public **NASA CMAPSS** (`FD001`, 21 physical sensors) dataset scaled to **10.0 TB/month** across $N = 5$ temporal partitions and 3 storage tiers (*Hot*, *Warm*, *Cold*), we solve the joint biconvex optimization problem over placement fractions $x_{ij} \in [0, 1]$ and compression ratios $r_{ij} \in [1, r_{\max}]$:

$$\min_{x, r} \; C(x, r) = \sum_{i=1}^{N} \sum_{j=1}^{3} \left[ c_j^{\text{stor}} \frac{D_i x_{ij}}{r_{ij}} + f_i c_j^{\text{acc}} D_i x_{ij} \left(1 + \alpha (r_{ij} - 1)^2\right) \right]$$

subject to:
- **Partition coverage:** $\sum_{j=1}^{3} x_{ij} = 1 \quad \forall i$
- **Tier capacity quotas:** $\sum_{i=1}^{N} \frac{D_i x_{ij}}{r_{ij}} \le S_j \quad \forall j$
- **Per-partition read SLAs:** $\sum_{j=1}^{3} x_{ij} \left[L_j + \frac{D_i}{B_j}\left(1 + \beta(r_{ij} - 1)^2\right)\right] \le T_i \quad \forall i$

## 2. Pipeline & Architecture

```mermaid
flowchart LR
    A[NASA CMAPSS FD001<br/>10.0 TB/mo Telemetry] --> B[Empirical Parquet<br/>Calibration]
    B --> C[Multi-Start NLP Solvers<br/>SLSQP · trust-constr · AL-PGD]
    C --> D[KKT Verification &<br/>Lagrangian Dual Bound]
    D --> E[SLA-Safe MILP<br/>Codec Discretization]
    E --> F[FinOps Shadow-Price<br/>Sensitivity Analysis]
```

- **Empirical Parquet calibration (`src/calibration.py`):** Benchmarks 22 configurations (`NONE`, `LZ4`, `SNAPPY`, `ZSTD` levels 1–19) in `pyarrow` and fits the Pareto compression-vs-compute curves for $\alpha$ and $\beta$.
- **Analytical derivatives (`src/model.py`):** Exact gradients and constraint Jacobians for coverage, capacity, and SLA constraints with scaling to stabilize solvers.
- **Global optimality & first-order validation (`src/solvers.py`, `src/kkt.py`, `src/pgd.py`):** Compares multi-start `SLSQP`, `trust-constr`, and Augmented Lagrangian Projected Gradient Descent (`AL-PGD`) with full 4-condition KKT verification.
- **Production codec selection (`src/experiments.py`):** Converts continuous $r_{ij}^*$ ratios into feasible discrete Apache Parquet codecs via an SLA-safe MILP refinement.

## 3. Key Results

### Empirical Parquet Codec Calibration
`LZ4` ($r = 2.71$) strictly dominates `SNAPPY` on both compression ratio and read latency, while higher ZSTD levels such as `ZSTD_11` decompress faster (`10.7 ms`) than `ZSTD_1` (`14.0 ms`). Pareto curve fitting yields:

- $\alpha = 0.1666 \pm 0.0142$ ($R^2 = 0.7364$)
- $\beta = 0.0923 \pm 0.0013$ ($R^2 = 0.9976$)
- $r_{\max} = 5.5648$

![Empirical Parquet codec calibration](results/figures/fig2_parquet_calibration.png)

### Cost Reduction vs. Cloud Storage Baselines (`results/baselines_comparison.csv`)

| Strategy | Storage (€/mo) | Access / CPU (€/mo) | Total (€/mo) | Feasible | vs. Optimum |
| :--- | ---: | ---: | ---: | :---: | ---: |
| 100% Hot (`NONE`) | 230.00 | 45.20 | 275.20 | No (`+8.8 TB`) | +50.0% |
| 100% Hot (`ZSTD_19`) | 41.33 | 202.11 | 243.44 | No (cap + SLA) | +32.7% |
| 100% Warm (`NONE`) | 125.00 | 904.00 | 1,029.00 | No (cap + SLA) | +461.0% |
| 100% Cold (`NONE`) | 36.00 | 2,712.00 | 2,748.00 | No (`+355 s` SLA) | +1,398.3% |
| Static Tiering (`NONE`) | 78.45 | 582.00 | 660.45 | No (cap + SLA) | +260.1% |
| LP Single-Codec `SNAPPY` | 50.15 | 246.79 | 296.94 | Yes | **−38.23%** saved by OPT |
| LP Single-Codec `LZ4` | 45.62 | 240.00 | 285.62 | Yes | **−35.79%** saved by OPT |
| **OPT-Cont (Global Optimum)** | **37.04** | **146.36** | **183.41** | **Yes** | **Baseline** |

- **35.79% monthly bill reduction** (€102.21/month saved) over the best feasible single-codec baseline (`LZ4`).
- **KKT & global certificate:** `trust-constr` and `AL-PGD` converge to **$C^* = 183.41$ €/month** in 10/10 starts with a Lagrangian duality gap of **$5.78 \times 10^{-7}$ €**. `SLSQP` (~10.1 ms/run) hits a local minimum (€184.59) in 2/10 starts, confirming biconvexity.
- **SLA-safe MILP discretization:** Naive rounding of $r_{ij}^*$ violates `P2` SLA by `+5.35 s`; the MILP refinement selects real Parquet codecs at **€189.50/month** (€193.04/month evaluated directly on empirical `pyarrow` timings) with zero violations.
- **FinOps shadow prices:** Saturated **Hot** tier carries $\lambda_1^* = 205.31$ €/TB·month vs. active `P2` SLA pressure $\mu_2^* = 0.1159$ €/s·month. Expanding Hot quota from `1.20 TB` to `1.40 TB` drops operational cost to **€153.18/month** (€30.23/month gross reduction).

![Optimal tier allocation and KKT multipliers](results/figures/fig4_optimal_allocation_kkt.png)
![Monthly cloud bill comparison against baselines](results/figures/fig5_baselines_monthly_bill.png)
![FinOps SLA and Hot-tier sensitivity](results/figures/fig8_sensitivity_sla_finops.png)

## 4. Repository Structure

```text
iiot-datalake-tiering-optimizer/
├── main.py                      # CLI runner (--step calibration | optimization | experiments)
├── config_params.py             # Python loader for calibrated system & codec parameters
├── config_params.json           # System tiers, partitions, Parquet calibration constants
├── CMAPSSData/
│   └── train_FD001.txt          # NASA CMAPSS FD001 telemetry dataset
├── src/
│   ├── calibration.py           # Telemetry scaling, pyarrow benchmark & Pareto curve fitting
│   ├── model.py                 # Biconvex formulation, exact gradients & Jacobians
│   ├── solvers.py               # Multi-start SLSQP and trust-constr solvers
│   ├── kkt.py                   # 4-condition KKT optimality verifier
│   ├── pgd.py                   # First-order AL-PGD solver with simplex projection
│   ├── run_optimization.py      # Numerical optimization runner & figures 3–4
│   └── experiments.py           # Baselines, MILP discrete refinement & sensitivity analysis
├── results/
│   ├── *.csv / *.json           # Reproducible solver, KKT & FinOps result tables
│   └── figures/                 # Generated plots (fig1–fig8)
├── tests/
│   └── test_optimizer.py        # Unit tests for model, analytical gradients & KKT certification
├── requirements.txt
├── LICENSE
└── README.md
```

## 5. Quickstart

```bash
git clone https://github.com/dcarrillomaillo/iiot-datalake-tiering-optimizer.git
cd iiot-datalake-tiering-optimizer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests (model feasibility, finite-difference gradient check, KKT verification)
python -m unittest discover -s tests -v

# Re-run numerical optimization & KKT validation
python main.py --step optimization

# Re-run baselines, MILP refinement & FinOps sensitivity plots
python main.py --step experiments
```

*(Install `pyarrow` only if re-running live disk benchmarks with `python main.py --step calibration --live-benchmark`.)*

## Authors & Acknowledgments

Originally developed as a collaborative Data Engineering optimization project (UAB):

- Blai Bofill Butinyà ([@bbofill](https://github.com/bbofill))
- Carlos Farres Lozano
- David Carrillo Maíllo ([@dcarrillomaillo](https://github.com/dcarrillomaillo))
- Aiman El Yahyaoui Lazaar
