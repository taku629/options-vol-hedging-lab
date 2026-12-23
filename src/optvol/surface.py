"""SVI and Hagan SABR volatility surface calibration + static arbitrage diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from optvol.bs import bs_price


@dataclass(frozen=True)
class SVIParams:
    """Gatheral Raw SVI parameters for total implied variance w(k) = sigma^2 * T."""
    a: float      # Vertical shift
    b: float      # Slope >= 0
    rho: float    # Orientation in (-1, 1)
    m: float      # Horizontal translation
    sigma: float  # ATM curvature > 0

    def total_variance(self, k: np.ndarray | float) -> np.ndarray:
        kk = np.asarray(k, dtype=np.float64)
        dk = kk - self.m
        return self.a + self.b * (self.rho * dk + np.sqrt(dk * dk + self.sigma * self.sigma))

    def implied_vol(self, k: np.ndarray | float, tau: float) -> np.ndarray:
        w = np.maximum(self.total_variance(k), 1e-12)
        return np.sqrt(w / tau)

    def derivatives(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Analytical w(k), w'(k), w''(k)."""
        kk = np.asarray(k, dtype=np.float64)
        dk = kk - self.m
        r = np.sqrt(dk * dk + self.sigma * self.sigma)
        w = self.a + self.b * (self.rho * dk + r)
        wp = self.b * (self.rho + dk / r)
        wpp = self.b * (self.sigma * self.sigma) / (r * r * r)
        return w, wp, wpp

    def butterfly_g(self, k: np.ndarray) -> np.ndarray:
        """Gatheral-Jacquier (2014) density function g(k).

        The slice is free of butterfly arbitrage iff g(k) >= 0 for all k in R.
        """
        w, wp, wpp = self.derivatives(k)
        w_safe = np.maximum(w, 1e-12)
        term1 = (1.0 - (k * wp) / (2.0 * w_safe)) ** 2
        term2 = 0.25 * (wp * wp) * (1.0 / w_safe + 0.25)
        term3 = 0.5 * wpp
        return term1 - term2 + term3


@dataclass(frozen=True)
class SABRParams:
    """Hagan (2002) SABR parameters."""
    alpha: float  # Initial vol level > 0
    beta: float   # CEV exponent in [0, 1]
    rho: float    # Correlation in (-1, 1)
    nu: float     # Vol-of-vol >= 0


def sabr_implied_vol(
    fwd: float,
    strikes: np.ndarray | float,
    tau: float,
    params: SABRParams,
) -> np.ndarray:
    """Hagan et al. (2002) closed-form SABR lognormal implied volatility approximation."""
    K = np.asarray(strikes, dtype=np.float64)
    alpha, beta, rho, nu = params.alpha, params.beta, params.rho, params.nu
    one_m_b = 1.0 - beta

    # Exact ATM formula
    fk_atm = fwd ** one_m_b
    atm_corr = (
        1.0
        + (
            (one_m_b * one_m_b / 24.0) * (alpha * alpha) / (fk_atm * fk_atm)
            + 0.25 * (rho * beta * nu * alpha) / fk_atm
            + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
        )
        * tau
    )
    vol_atm = (alpha / fk_atm) * atm_corr

    is_atm = np.abs(K - fwd) < 1e-10 * fwd
    K_safe = np.where(is_atm, fwd * (1.0 + 1e-6), K)

    log_fk = np.log(fwd / K_safe)
    fk_mid = (fwd * K_safe) ** (0.5 * one_m_b)

    z = (nu / alpha) * fk_mid * log_fk
    sqrt_term = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z * z, 1e-14))
    x_z = np.log((sqrt_term + z - rho) / (1.0 - rho))
    z_over_x = np.where(np.abs(z) < 1e-8, 1.0, z / x_z)

    denom = fk_mid * (
        1.0
        + (one_m_b * one_m_b / 24.0) * (log_fk ** 2)
        + ((one_m_b ** 4) / 1920.0) * (log_fk ** 4)
    )
    time_corr = (
        1.0
        + (
            (one_m_b * one_m_b / 24.0) * (alpha * alpha) / (fk_mid * fk_mid)
            + 0.25 * (rho * beta * nu * alpha) / fk_mid
            + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
        )
        * tau
    )
    vol_non_atm = (alpha / denom) * z_over_x * time_corr
    return np.where(is_atm, vol_atm, vol_non_atm)


def calibrate_svi(
    log_moneyness: np.ndarray,
    market_ivs: np.ndarray,
    tau: float,
    enforce_butterfly: bool = True,
    butterfly_weight: float = 50.0,
) -> tuple[SVIParams, float]:
    """Calibrate Raw SVI to a maturity slice with optional Gatheral-Jacquier butterfly penalty.

    Returns (SVIParams, iv_rmse_in_vol_units).
    """
    k = np.asarray(log_moneyness, dtype=np.float64)
    w_mkt = (np.asarray(market_ivs, dtype=np.float64) ** 2) * tau
    k_dense = np.linspace(min(float(k.min()) - 0.3, -1.0), max(float(k.max()) + 0.3, 1.0), 121)

    w_atm = float(np.interp(0.0, k, w_mkt))
    x0 = np.array([0.5 * w_atm, 0.1 * tau + 0.02, -0.5, 0.0, 0.15], dtype=np.float64)
    lb = np.array([-0.5, 1e-5, -0.995, -1.5, 1e-3], dtype=np.float64)
    ub = np.array([2.0, 5.0, 0.995, 1.5, 3.0], dtype=np.float64)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = SVIParams(a=float(x[0]), b=float(x[1]), rho=float(x[2]), m=float(x[3]), sigma=float(x[4]))
        w_fit = p.total_variance(k)
        # Fit in implied vol space (matches market quoting conventions)
        iv_fit = np.sqrt(np.maximum(w_fit, 1e-12) / tau)
        res = iv_fit - market_ivs

        # Ensure positive total variance everywhere on dense grid
        w_dense = p.total_variance(k_dense)
        neg_w = np.maximum(1e-8 - w_dense, 0.0) * 100.0
        parts = [res, neg_w]

        if enforce_butterfly:
            g_vals = p.butterfly_g(k_dense)
            bfly_viol = np.maximum(-g_vals, 0.0) * butterfly_weight
            parts.append(bfly_viol)
            # Roger Lee wing-slope bound: b * (1 + |rho|) <= 2
            wing_excess = max(p.b * (1.0 + abs(p.rho)) - 1.98, 0.0) * butterfly_weight
            parts.append(np.array([wing_excess]))
        return np.concatenate(parts)

    best_sol = None
    starts = [
        x0,
        np.array([0.2 * w_atm, 0.05, -0.7, 0.05, 0.1], dtype=np.float64),
        np.array([0.8 * w_atm, 0.15, -0.3, -0.05, 0.25], dtype=np.float64),
    ]
    for s0 in starts:
        s0_clipped = np.clip(s0, lb + 1e-6, ub - 1e-6)
        sol = least_squares(residuals, s0_clipped, bounds=(lb, ub), max_nfev=1500)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    x = best_sol.x
    params = SVIParams(a=float(x[0]), b=float(x[1]), rho=float(x[2]), m=float(x[3]), sigma=float(x[4]))
    iv_pred = params.implied_vol(k, tau)
    rmse = float(np.sqrt(np.mean((iv_pred - market_ivs) ** 2)))
    return params, rmse


def calibrate_sabr(
    fwd: float,
    strikes: np.ndarray,
    market_ivs: np.ndarray,
    tau: float,
    beta: float = 0.5,
) -> tuple[SABRParams, float]:
    """Calibrate Hagan SABR (alpha, rho, nu) for fixed beta via nonlinear least squares."""
    K = np.asarray(strikes, dtype=np.float64)
    atm_iv = float(np.interp(fwd, K, market_ivs))
    alpha0 = atm_iv * (fwd ** (1.0 - beta))

    x0 = np.array([alpha0, -0.5, 0.6], dtype=np.float64)
    lb = np.array([1e-5, -0.995, 1e-4], dtype=np.float64)
    ub = np.array([10.0 * max(alpha0, 1.0), 0.995, 5.0], dtype=np.float64)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = SABRParams(alpha=float(x[0]), beta=beta, rho=float(x[1]), nu=float(x[2]))
        return sabr_implied_vol(fwd, K, tau, p) - market_ivs

    sol = least_squares(residuals, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), max_nfev=1500)
    params = SABRParams(alpha=float(sol.x[0]), beta=beta, rho=float(sol.x[1]), nu=float(sol.x[2]))
    iv_pred = sabr_implied_vol(fwd, K, tau, params)
    rmse = float(np.sqrt(np.mean((iv_pred - market_ivs) ** 2)))
    return params, rmse


@dataclass(frozen=True)
class ArbitrageReport:
    butterfly_ok: bool
    min_butterfly_g: float
    calendar_ok: bool
    min_calendar_dw: float
    rnd_min_density: float
    rnd_integral: float
    rnd_implied_forward: float


def check_surface_arbitrage(
    svi_slices: list[tuple[float, SVIParams]],
    spot: float,
    r: float = 0.0,
    q: float = 0.0,
    k_grid: np.ndarray | None = None,
) -> ArbitrageReport:
    """Run Gatheral-Jacquier butterfly, calendar spread, and Breeden-Litzenberger RND checks."""
    if k_grid is None:
        k_grid = np.linspace(-0.8, 0.8, 161)

    ordered = sorted(svi_slices, key=lambda x: x[0])
    min_g = float("inf")
    w_matrix = []
    for _, params in ordered:
        g = params.butterfly_g(k_grid)
        min_g = min(min_g, float(np.min(g)))
        w_matrix.append(params.total_variance(k_grid))

    min_dw = float("inf")
    if len(w_matrix) >= 2:
        for i in range(len(w_matrix) - 1):
            dw = w_matrix[i + 1] - w_matrix[i]
            min_dw = min(min_dw, float(np.min(dw)))
    else:
        min_dw = 0.0

    # Breeden-Litzenberger Risk-Neutral Density on the longest slice
    tau_ref, p_ref = ordered[-1]
    rnd_strikes, rnd_pdf = breeden_litzenberger_rnd(spot, tau_ref, p_ref, r=r, q=q)
    integral = float(np.trapezoid(rnd_pdf, rnd_strikes))
    implied_fwd = float(np.trapezoid(rnd_strikes * rnd_pdf, rnd_strikes))

    return ArbitrageReport(
        butterfly_ok=min_g >= -1e-6,
        min_butterfly_g=min_g,
        calendar_ok=min_dw >= -1e-7,
        min_calendar_dw=min_dw,
        rnd_min_density=float(np.min(rnd_pdf)),
        rnd_integral=integral,
        rnd_implied_forward=implied_fwd,
    )


def breeden_litzenberger_rnd(
    spot: float,
    tau: float,
    svi: SVIParams,
    r: float = 0.0,
    q: float = 0.0,
    n_points: int = 401,
    k_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Risk-Neutral Density p(K) = exp(rT) * d^2C / dK^2 via central differences."""
    fwd = spot * math.exp((r - q) * tau)
    if k_bounds is None:
        vol_atm = float(svi.implied_vol(0.0, tau))
        std = vol_atm * math.sqrt(tau)
        k_lo = max(-4.5 * std, -1.5)
        k_hi = min(4.5 * std, 1.5)
    else:
        k_lo, k_hi = k_bounds
    strikes = np.linspace(fwd * math.exp(k_lo), fwd * math.exp(k_hi), n_points)
    dK = strikes[1] - strikes[0]

    def call_at(K_arr: np.ndarray) -> np.ndarray:
        k_arr = np.log(K_arr / fwd)
        ivs = svi.implied_vol(k_arr, tau)
        return np.asarray(bs_price(spot, K_arr, tau, ivs, r=r, q=q, is_call=True), dtype=np.float64)

    c_mid = call_at(strikes)
    c_up = call_at(strikes + dK)
    c_dn = call_at(np.maximum(strikes - dK, 1e-6))
    pdf = math.exp(r * tau) * (c_up - 2.0 * c_mid + c_dn) / (dK * dK)
    return strikes, pdf
