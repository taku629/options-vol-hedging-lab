# options-vol-hedging-lab

[![CI](https://github.com/taku629/options-vol-hedging-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/taku629/options-vol-hedging-lab/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible quantitative research on **implied volatility surface calibration (Raw SVI, Global SSVI, Hagan SABR)**, **static no-arbitrage & Dupire local volatility**, **dynamic single- and multi-instrument (Delta / Delta-Gamma / Delta-Gamma-Vega) hedging**, and **options market-maker 2D Spot × Vol risk management**.

## Highlights

- **Complete Analytical Greeks**: vectorized Black-Scholes-Merton pricing plus exact 1st- and 2nd-order Greeks (`delta`, `gamma`, `vega`, `theta`, `rho`, **`vanna`**, **`volga`**, **`charm`**), verified against central finite differences (`< 1e-5`), with a safeguarded Newton-Brent implied volatility solver (`< 1e-11` round-trip accuracy and static bound checks).
- **Semi-Analytical Heston Ground Truth & Bates Jumps**: Little-Heston-Trap characteristic function (Albrecher et al., 2007) + Lewis (2001) single Fourier integral for arbitrage-free option chains, verified against antithetic Monte Carlo.
- **Slice SVI vs Global SSVI vs Hagan SABR + Dupire Local Volatility**:
  - Constrained Raw SVI enforcing Gatheral-Jacquier butterfly density $g(k) \ge 0$ and calendar monotonicity.
  - **Global SSVI (Gatheral & Jacquier, 2014)** enforcing Theorem 4.2 ($\eta(1+|\rho|) \le 2, \gamma \in (0, 0.5]$) across 5 maturities simultaneously, coupled directly to **Dupire (1994) local volatility** $\sigma_{\text{loc}}^2(k, T) = \partial_T w / g(k, T)$.
  - **Breeden-Litzenberger Risk-Neutral Density (RND)** extraction and live/offline **Deribit public options chain adapter** (`src/optvol/deribit.py`).
- **Dynamic Hedging, American Options & Desk Risk**:
  - Exact self-financing MTM accounting & Taylor/Greeks PnL attribution across **time-based**, **delta-band**, **Whalley-Wilmott optimal band**, and **Minimum-Variance Skew-Adjusted Delta** strategies, plus a **3D Heston-Lewis term-structure repricer** (`heston_reprice.py`) verifying variance mean-reversion attenuation.
  - **Multi-instrument Delta-Gamma / Delta-Gamma-Vega hedging** using well-conditioned short-dated (Gamma) + longer-dated (Vega) hedge legs with underlying & option bid-ask spreads.
  - **American Option Pricing (`american.py`)**: CRR Binomial Tree with Richardson extrapolation and early-exercise boundary $S^*(t)$ cross-checked against **Longstaff-Schwartz Monte Carlo (LSMC)** with Laguerre polynomial basis.
  - **Options MM 2D Spot × Vol Risk Stress Ladder** computing MTM PnL and live Greeks across a sticky-delta shocked grid.
- **Research summary**: see [docs/RESEARCH_NOTE.md](docs/RESEARCH_NOTE.md) for a concise 2-page overview of methods and empirical findings.

---

## Empirical Results

All numbers below are produced deterministically by `python scripts/run_study.py` and stored in `docs/results/study_results.json`.

### 1. Slice SVI vs Hagan SABR Calibration & Static Arbitrage Diagnostics

Ground truth: arbitrage-free Heston surface ($S_0=100, r=3\%, v_0=0.04, \kappa=2.0, \theta=0.05, \xi=0.50, \rho=-0.70$) across 19 strikes ($k \in [-0.25, +0.20]$) and 3 maturities.

| Maturity | Constrained SVI RMSE (vol bps) | Hagan SABR ($\beta=0.5$) RMSE (vol bps) |
|---:|---:|---:|
| 30d | **4.83** | 31.62 |
| 90d | **3.39** | 25.28 |
| 180d | **1.19** | 14.60 |

- **Calibrated surface diagnostics**: `butterfly_ok = True` ($\min g(k) = +0.3732$), `calendar_ok = True` ($\min \Delta_T w = +0.00364$), Breeden-Litzenberger 180d RND integral $= 0.9954$.
- **Arbitrage detector verification**: on the canonical Gatheral-Jacquier (2014) butterfly-violating parameter set, the detector flags $\min g(k) = -0.0329 < 0$ and negative Breeden-Litzenberger density.

![SVI vs SABR 30d Smile](docs/results/svi_vs_sabr_smile.svg)

---

### 2. Global SSVI (5 Maturities) & Dupire (1994) Local Volatility

Jointly calibrating 3 global shape parameters $(\rho=-0.738, \eta=1.128, \gamma=0.273)$ + strictly increasing ATM variances $\theta_t$ across 5 standardized $\sqrt{T}$-scaled maturities (`7d, 14d, 30d, 90d, 180d`):

- **Theorem 4.2 No-Arbitrage Bound**: $\eta(1+|\rho|) = 1.960 \le 2.0$, $\gamma = 0.273 \le 0.5$ → **globally free of both butterfly and calendar arbitrage**.
- **Slice RMSE (vol bps)**: `7d: 54.8`, `14d: 31.6`, `30d: 9.0`, `90d: 54.3`, `180d: 62.6` (highlighting the parsimony vs accuracy trade-off relative to per-slice 5-parameter Raw SVI).
- **Dupire Local Volatility**: $\sigma_{\text{loc}}^2(k, T) = \partial_T w / g(k, T)$ is **strictly positive across the entire $(k, T)$ surface**, exhibiting a **90d ATM local-to-implied skew ratio of `1.81×`** (matching Gatheral's classic ~2× skew rule).

![SSVI vs Dupire Local Volatility](docs/results/dupire_local_vol.svg)

---

### 3. Regime Stress Test & Greeks PnL Attribution (Short 30d ATM Call, 0 bps TC, 4×/day, 1,500 paths)

| Market Regime | Mean PnL | PnL Std Dev | CVaR 95% (worst 5%) | Gamma-Theta | Vega | Vanna+Volga | Mean \|Residual\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBM (constant 20% vol) | -0.0084 | **0.1702** | -0.4142 | -0.0076 | +0.0000 | +0.0000 | 0.0143 |
| Heston ($\xi=0.50, \rho=-0.70$) | +0.0385 | 0.4115 | -0.8523 | -0.0075 | +0.0713 | -0.0230 | 0.0166 |
| Bates (Heston + $\lambda=2$, $\mu_J=-4\%$) | -0.1200 | **0.7643** | **-2.4650** | -0.1602 | +0.0672 | -0.0281 | **0.0907** |

---

### 4. Rebalancing Frontier: Time-Based vs Delta Band vs Whalley-Wilmott (Heston, 5 bps TC)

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

---

### 5. Black-Scholes Delta vs Minimum-Variance Skew-Adjusted Delta (Heston, $\rho = -0.70$)

| `skew_beta` ($\partial \sigma / \partial \ln S$) | PnL Std Dev ($) | Variance vs BS | CVaR 95% ($) | Mean PnL ($) |
|---:|---:|---:|---:|---:|
| `0.000` (Pure BS Delta) | 0.4115 | 1.000× | -0.8523 | +0.0385 |
| `-0.250` | 0.3755 | 0.833× | -0.7826 | +0.0384 |
| **`-0.500` (Empirical Optimum)** | **0.3640** | **0.782× (-21.8%)** | **-0.7714** | **+0.0382** |
| `-0.750` | 0.3791 | 0.849× | -0.8095 | +0.0380 |
| `-0.875` (Naïve instantaneous slope) | 0.3959 | 0.926× | -0.8431 | +0.0379 |
| `-1.100` (Over-adjusted) | 0.4389 | 1.138× | -0.9177 | +0.0378 |

![Minimum-Variance Skew Delta](docs/results/skew_delta_var.svg)

---

### 6. Multi-Instrument Hedging under Bates Jumps (Short 30d ATM Call, 5 bps Spot TC, 1×/day, 1,500 paths)

Comparing underlying-only hedging against a well-conditioned desk hedge pair (**short-dated `+7d 105C` for Gamma** and **longer-dated `+60d 100C` for Vega**):

| Option Half-Spread | Strategy | PnL Std Dev ($) | Variance vs Delta | CVaR 95% ($) | Spot TC ($) | Option TC ($) |
|---:|---|---:|---:|---:|---:|---:|
| 0.0% | `delta` | 0.8232 | 1.000× | -2.7695 | 0.1381 | 0.0000 |
| 0.0% | `delta_vega` | 0.6826 | 0.688× | -2.3482 | 0.1176 | 0.0000 |
| 0.0% | `delta_gamma` | 0.5974 | 0.527× | **-2.0850** | 0.1160 | 0.0000 |
| 0.0% | **`delta_gamma_vega`** | **0.5660** | **0.473× (-52.7%)** | -2.1011 | 0.1251 | 0.0000 |
| 0.5% | `delta_gamma` | 0.6001 | 0.531× | -2.1106 | 0.1160 | 0.0227 |
| 0.5% | **`delta_gamma_vega`** | **0.5704** | **0.480× (-52.0%)** | -2.1534 | 0.1251 | 0.0486 |

> Adding Gamma & Vega hedge legs cuts Bates jump-diffusion hedging variance in half (`-52.0%`) and trims left-tail `CVaR95` by `22–25%`, at an explicit option bid-ask spread cost of `$0.023–$0.049` per unit.

---

### 7. Options Market-Maker 2D Spot × Vol Risk Stress Matrix

Delta-neutralized dealer book (**Short 10× 30d 95P/105C Strangle + Long 10× 60d 85P/115C Wings** with sticky-delta skew coupling; base Greeks: `Delta=0.000, Gamma=-0.712, Vega=-76.15, Vanna=-1.862, Volga=+449.75, Theta/day=+$0.400`):

![Options MM 2D Spot x Vol Risk Heatmap](docs/results/spot_vol_heatmap.svg)

---

## Reproduce & Live Deribit Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python scripts/run_study.py
python scripts/plot_study.py
```

Optional live public Deribit chain ingestion (no API key required):

```python
from optvol.deribit import fetch_deribit_chain
from optvol.ssvi import calibrate_ssvi

slices = fetch_deribit_chain("BTC")
ssvi, rmses = calibrate_ssvi(slices)
```

## Project Layout

```text
src/optvol/
  bs.py          # Vectorized Black-Scholes, 8 analytical Greeks (incl. vanna/volga/charm), IV solver
  heston.py      # Little-Heston-Trap Lewis Fourier pricer, surface generator, Heston/Bates MC simulator
  surface.py     # Constrained Raw SVI, Hagan SABR, Gatheral-Jacquier g(k), calendar check, B-L RND
  ssvi.py        # Global SSVI (Theorem 4.2 no-arbitrage bounds) & Dupire (1994) local volatility
  hedging.py     # Self-financing delta hedger (time / band / Whalley-Wilmott / MV skew-delta) & attribution
  multi_hedge.py # Multi-instrument Delta / Delta-Gamma / Delta-Vega / Delta-Gamma-Vega hedging
  risk_book.py   # Multi-leg options MM book & 2D Spot x Vol stress risk ladder
  deribit.py     # Unauthenticated Deribit public option-chain ingestion & quote-quality filter
tests/
  test_bs_greeks.py
  test_surface_arbitrage.py
  test_hedging_pnl.py
  test_advanced_surface_and_risk.py
scripts/
  run_study.py   # Runs all 7 empirical studies -> docs/results/study_results.json
  plot_study.py  # Generates 5 zero-dependency SVG figures -> docs/results/*.svg
```

## License

MIT
