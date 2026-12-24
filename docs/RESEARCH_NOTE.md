# Research Note: Implied Volatility Surfaces, Dupire Local Volatility, and Dynamic Option Hedging

**Author**: taku629  
**Repository**: `options-vol-hedging-lab`

---

## 1. Scope & Motivation

Options market making and derivatives research require internal consistency across three layers:
1. **Static no-arbitrage surface modeling**: parameterizing implied volatility across strikes and maturities without producing negative risk-neutral densities or calendar violations.
2. **Dynamic replication under realistic frictions**: quantifying how stochastic volatility, jumps, and proportional transaction costs alter hedging variance, left-tail risk (`CVaR95`), and optimal rebalancing rules.
3. **Portfolio risk aggregation**: translating single-option Greeks into multi-instrument hedges (Delta-Gamma-Vega) and 2D Spot × Vol stress matrices.

---

## 2. Volatility Surface Calibration & Dupire Local Volatility

### 2.1 Slice SVI vs Hagan SABR vs Global SSVI
Calibrating against an exact arbitrage-free Heston ground-truth surface (Little-Heston-Trap characteristic function + Lewis single Fourier integral; $v_0=0.04, \kappa=2.0, \theta=0.05, \xi=0.50, \rho=-0.70$):
- **Constrained Raw SVI** achieves **4.8 / 3.4 / 1.2 vol bps** RMSE across 30d / 90d / 180d while maintaining positive Gatheral-Jacquier butterfly density ($\min g(k) = +0.373$), positive calendar variance growth ($\min \Delta_T w = +0.00364$), and a Breeden-Litzenberger risk-neutral density integrating to `0.9954`.
- **Hagan (2002) SABR ($\beta=0.5$)** exhibits larger wing error (**31.6 / 25.3 / 14.6 vol bps**) due to its small-maturity asymptotic expansion under steep short-dated Heston skew.
- **Global SSVI (Gatheral & Jacquier, 2014)** fits 5 standardized maturities (`7d..180d`) jointly with only 3 global shape parameters $(\rho=-0.738, \eta=1.128, \gamma=0.273)$ plus strictly increasing ATM variances $\theta_t$. By Theorem 4.2, $\eta(1+|\rho|)=1.960 \le 2.0$ and $\gamma \le 0.5$ guarantee global absence of both butterfly and calendar arbitrage.

### 2.2 Direct Coupling to Dupire Local Volatility
In total-variance coordinates $w(k, T)$, Dupire's formula simplifies directly to:
$$\sigma_{\text{loc}}^2(k, T) = \frac{\partial_T w(k, T)}{g(k, T)}$$
where the numerator is calendar monotonicity and the denominator is the Gatheral-Jacquier butterfly density. Extracting $\sigma_{\text{loc}}(k, T)$ from our calibrated Global SSVI confirms strict positivity everywhere on $(k, T)$ and reproduces the classic **~2× local-to-implied ATM skew ratio** (`1.81×` at 90d).

---

## 3. Dynamic Hedging & Transaction-Cost Frontiers

### 3.1 Diffusion vs Jumps & Greeks PnL Attribution
Across 1,500 simulated 30-day paths for a short ATM call (4×/day rebalancing, 0 bps TC):
- **GBM**: `std = $0.170`, `CVaR95 = -$0.414`, mean `|residual| = $0.014` (2nd-order Greeks PnL attribution closes cleanly).
- **Heston ($\rho=-0.70$)**: `std = $0.412` (2.4×), `CVaR95 = -$0.852`, explicit Vega (`+$0.071`) and Vanna/Volga (`-$0.023`) attribution, `|residual| = $0.017`.
- **Bates (Heston + Poisson Jumps, $\lambda=2, \mu_J=-4\%$)**: `std = $0.764` (4.5×), `CVaR95 = -$2.465` (6.0×), and local Taylor residual jumps 5.5× (`$0.091`) because discontinuous moves violate local 2nd-order expansion.

### 3.2 Time-Based vs Whalley-Wilmott Optimal Delta Bands
Under 5 bps underlying half-spread on Heston paths, move-based **Whalley-Wilmott asymptotic bands** strictly dominate fixed-schedule rebalancing:
- At matched risk (`std ≈ $0.450`), Whalley-Wilmott ($\gamma=2.0$) cuts trade count by **56%** (`26.0` vs `59.0`), lowers transaction costs (`$0.153` vs `$0.174`), and improves `CVaR95` (`-$1.108` vs `-$1.145`).

### 3.3 Minimum-Variance Skew-Adjusted Delta & Mean-Reversion Attenuation
Under negative spot-vol correlation, adjusting delta via $\Delta_{\text{MV}} = \Delta_{\text{BS}} + \mathcal{V}\,\beta_{\text{skew}} / S$ reduces Heston hedging variance by **21.8%** at empirical $\beta_{\text{skew}} = -0.50$ (`std $0.412 → $0.364`), while over-adjusting ($\beta_{\text{skew}} = -1.10$) degrades risk (`$0.439`). Repricing along paths with a precomputed 3D Heston-Lewis term-structure IV surface confirms that variance mean reversion $\kappa$ dampens cross-path IV dispersion relative to instantaneous $\sqrt{v_t}$, attenuating the optimal shadow-delta slope.

### 3.4 Multi-Instrument Delta-Gamma-Vega Hedging & American Early Exercise
- Pairing a short-dated Gamma leg (`+7d 105C`) with a longer-dated Vega leg (`+60d 100C`) yields a well-conditioned 2×2 Jacobian and cuts Bates jump-diffusion hedging variance by **52.0%** (`std $0.823 → $0.570`, `CVaR95 -$2.77 → -$2.15`) even after 0.5% option half-spread costs (`$0.049`/unit).
- `american.py` pairs a CRR Binomial Tree (with Richardson extrapolation and early-exercise boundary $S^*(t)$) against Longstaff-Schwartz Monte Carlo (Laguerre basis), verifying zero early-exercise premium for non-dividend calls and tight CRR–LSMC agreement for positive-rate American puts.
