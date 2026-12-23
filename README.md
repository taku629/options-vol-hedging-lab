# options-vol-hedging-lab

Reproducible quantitative research on **implied volatility surface calibration (SVI & Hagan SABR)**, **static no-arbitrage diagnostics (Gatheral-Jacquier butterfly, calendar spread, Breeden-Litzenberger RND)**, and **dynamic delta hedging PnL attribution** under GBM, Heston stochastic volatility, and Bates jump-diffusion.

## Highlights

- **Complete Analytical Greeks**: vectorized Black-Scholes-Merton pricing plus exact 1st- and 2nd-order Greeks (`delta`, `gamma`, `vega`, `theta`, `rho`, **`vanna`**, **`volga`**, **`charm`**), verified against central finite differences (`< 1e-5`), with a safeguarded Newton-Brent implied volatility solver (`< 1e-11` round-trip accuracy and static bound validation).
- **Semi-Analytical Heston Ground Truth**: Little-Heston-Trap characteristic function (Albrecher et al., 2007) + Lewis (2001) single Fourier integral for arbitrage-free multi-expiry option chains, verified against antithetic Monte Carlo.
- **Arbitrage-Aware Surface Calibration**: Raw SVI with Gatheral-Jacquier butterfly penalty ($g(k) \ge 0$) and Roger Lee wing bounds compared directly against Hagan (2002) SABR, plus Breeden-Litzenberger risk-neutral density extraction.
- **Dynamic Hedging & Exact Greeks PnL Attribution**: self-financing mark-to-market accounting decomposing PnL into Gamma-Theta (RV vs IV), Vega, Vanna/Volga, Transaction Costs, and Higher-Order Residual across **time-based**, **fixed delta-band**, **Whalley-Wilmott optimal band**, and **Minimum-Variance Skew-Adjusted Delta** strategies.

---

## Empirical Results

All numbers below are produced deterministically by `python scripts/run_study.py` and stored in `docs/results/study_results.json`.

### 1. SVI vs Hagan SABR Calibration & Static Arbitrage Diagnostics

Ground truth: arbitrage-free Heston surface ($S_0=100, r=3\%, v_0=0.04, \kappa=2.0, \theta=0.05, \xi=0.50, \rho=-0.70$) across 19 strikes ($k \in [-0.25, +0.20]$) and 3 maturities.

| Maturity | Constrained SVI RMSE (vol bps) | Hagan SABR ($\beta=0.5$) RMSE (vol bps) |
|---:|---:|---:|
| 30d | **4.83** | 31.62 |
| 90d | **3.39** | 25.28 |
| 180d | **1.19** | 14.60 |

- **Calibrated surface diagnostics**: `butterfly_ok = True` ($\min g(k) = +0.3732$), `calendar_ok = True` ($\min \Delta_T w = +0.00364$), Breeden-Litzenberger 180d RND integral $= 0.9954$.
- **Arbitrage detector verification**: on the canonical Gatheral-Jacquier (2014) butterfly-violating parameter set, the detector flags $\min g(k) = -0.0329 < 0$ and negative Breeden-Litzenberger probability density.

![SVI vs SABR 30d Smile](docs/results/svi_vs_sabr_smile.svg)

---

### 2. Regime Stress Test & Greeks PnL Attribution (Short 30d ATM Call, 0 bps TC, 4×/day, 1,500 paths)

| Market Regime | Mean PnL | PnL Std Dev | CVaR 95% (worst 5%) | Gamma-Theta | Vega | Vanna+Volga | Mean \|Residual\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBM (constant 20% vol) | -0.0084 | **0.1702** | -0.4142 | -0.0076 | +0.0000 | +0.0000 | 0.0143 |
| Heston ($\xi=0.50, \rho=-0.70$) | +0.0385 | 0.4115 | -0.8523 | -0.0075 | +0.0713 | -0.0230 | 0.0166 |
| Bates (Heston + $\lambda=2$, $\mu_J=-4\%$) | -0.1200 | **0.7643** | **-2.4650** | -0.1602 | +0.0672 | -0.0281 | **0.0907** |

> Under smooth diffusion (GBM & Heston), the 2nd-order Greeks attribution closes tightly (`|residual| ≈ $0.014–$0.017`). Adding Poisson jumps (Bates) blows up short-gamma tail risk (`CVaR95` worsens 6× vs GBM) and increases the non-local Taylor residual 5.5×.

---

### 3. Rebalancing Frontier: Time-Based vs Delta Band vs Whalley-Wilmott (Heston, 5 bps half-spread TC)

| Strategy | Mean Rebalances | Mean TC ($) | PnL Std Dev ($) | CVaR 95% ($) | Mean PnL ($) |
|---|---:|---:|---:|---:|---:|
| Time: 4×/day | 117.3 | 0.2243 | 0.4122 | -1.0791 | -0.1858 |
| Time: 2×/day | 59.0 | 0.1741 | 0.4497 | -1.1449 | -0.1434 |
| Time: 1×/day | 29.7 | 0.1382 | 0.5107 | -1.2864 | -0.1029 |
| Time: every 2d | 14.9 | 0.1117 | 0.6053 | -1.4677 | -0.0577 |
| Band: $\|\Delta_{\text{net}}\| > 0.03$ | 47.1 | 0.1936 | 0.4206 | -1.0844 | -0.1577 |
| Band: $\|\Delta_{\text{net}}\| > 0.05$ | 29.3 | 0.1683 | 0.4381 | -1.1099 | -0.1319 |
| Band: $\|\Delta_{\text{net}}\| > 0.08$ | 16.7 | 0.1414 | 0.4716 | -1.1588 | -0.1017 |
| **Whalley-Wilmott ($\gamma=2.0$)** | **26.0** | **0.1534** | **0.4499** | **-1.1084** | **-0.1119** |
| **Whalley-Wilmott ($\gamma=0.5$)** | **15.2** | **0.1268** | **0.4835** | **-1.1378** | **-0.0823** |

![Hedging Cost-Risk Frontier](docs/results/hedging_frontier.svg)

> At identical hedging variance (`std ≈ $0.45`), **Whalley-Wilmott ($\gamma=2.0$)** executes **56% fewer trades** than fixed 2×/day rebalancing (`26.0` vs `59.0`), cuts transaction costs (`$0.153` vs `$0.174`), and improves `CVaR95` (`-$1.108` vs `-$1.145`). At ~15 trades, Whalley-Wilmott cuts risk by **20%** (`$0.484` vs `$0.605`) vs 2-day time hedging.

---

### 4. Black-Scholes Delta vs Minimum-Variance Skew-Adjusted Delta (Heston, $\rho = -0.70$)

Under negative spot-vol correlation, pure Black-Scholes delta under-hedges spot-vol co-movement. Adjusting delta via $\Delta_{\text{MV}} = \Delta_{\text{BS}} + \mathcal{V}\,\frac{\beta_{\text{skew}}}{S}$ produces a clean U-shaped variance curve:

| `skew_beta` ($\partial \sigma / \partial \ln S$) | PnL Std Dev ($) | Variance vs BS | CVaR 95% ($) | Mean PnL ($) |
|---:|---:|---:|---:|---:|
| `0.000` (Pure BS Delta) | 0.4115 | 1.000× | -0.8523 | +0.0385 |
| `-0.250` | 0.3755 | 0.833× | -0.7826 | +0.0384 |
| **`-0.500` (Empirical Optimum)** | **0.3640** | **0.782× (-21.8%)** | **-0.7714** | **+0.0382** |
| `-0.750` | 0.3791 | 0.849× | -0.8095 | +0.0380 |
| `-0.875` (Naïve instantaneous slope) | 0.3959 | 0.926× | -0.8431 | +0.0379 |
| `-1.100` (Over-adjusted) | 0.4389 | 1.138× | -0.9177 | +0.0378 |

![Minimum-Variance Skew Delta](docs/results/skew_delta_var.svg)

> **Honest caveat**: In Experiment 4, options are marked using instantaneous local vol $\sqrt{v_t}$ rather than re-integrating full Heston implied vol at every path-step; under full term-structure Heston marking, the optimal empirical `skew_beta` attenuates further with time-to-maturity due to variance mean reversion $\kappa$.

---

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python scripts/run_study.py
python scripts/plot_study.py
```

## Project Layout

```text
src/optvol/
  bs.py          # Vectorized Black-Scholes, 8 analytical Greeks (incl. vanna/volga/charm), IV solver
  heston.py      # Little-Heston-Trap Lewis Fourier pricer, surface generator, Heston/Bates MC simulator
  surface.py     # Constrained Raw SVI, Hagan SABR, Gatheral-Jacquier g(k), calendar check, B-L RND
  hedging.py     # Self-financing delta hedger (time / band / Whalley-Wilmott / MV skew-delta) & attribution
tests/
  test_bs_greeks.py
  test_surface_arbitrage.py
  test_hedging_pnl.py
scripts/
  run_study.py   # Runs all 4 empirical studies -> docs/results/study_results.json
  plot_study.py  # Generates zero-dependency SVG figures -> docs/results/*.svg
```

## License

MIT
