"""Heston stochastic-volatility semi-analytical pricing (Lewis formula) & Bates path simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from optvol.bs import implied_vol


@dataclass(frozen=True)
class HestonParams:
    v0: float      # Initial variance (e.g. 0.04 => 20% vol)
    kappa: float   # Mean-reversion speed
    theta: float   # Long-run variance
    xi: float      # Vol-of-vol
    rho: float     # Spot-vol correlation (typically negative, e.g. -0.7)

    @property
    def feller_ratio(self) -> float:
        """2 * kappa * theta / xi^2 (>= 1 satisfies Feller condition)."""
        return 2.0 * self.kappa * self.theta / (self.xi * self.xi)


def heston_char_fn(u: complex, tau: float, params: HestonParams) -> complex:
    """Characteristic function of log(S_T / F_T) using the Little Heston Trap formulation.

    Using d with Re(d) >= 0 and g = (b - d) / (b + d) avoids branch-cut discontinuities
    for all maturities and parameters (Albrecher et al., 2007).
    """
    v0, kappa, theta, xi, rho = params.v0, params.kappa, params.theta, params.xi, params.rho
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + (xi * xi) * (iu + u * u))
    if d.real < 0.0:
        d = -d
    g = (b - d) / (b + d)
    exp_dt = np.exp(-d * tau)

    one_minus_g_exp = 1.0 - g * exp_dt
    one_minus_g = 1.0 - g

    C = (kappa * theta / (xi * xi)) * (
        (b - d) * tau - 2.0 * np.log(one_minus_g_exp / one_minus_g)
    )
    D = ((b - d) / (xi * xi)) * ((1.0 - exp_dt) / one_minus_g_exp)
    return complex(np.exp(C + D * v0))


def heston_call_price(
    spot: float,
    strike: float,
    tau: float,
    params: HestonParams,
    r: float = 0.0,
    q: float = 0.0,
    u_max: float = 150.0,
) -> float:
    """European call price under Heston via Lewis (2001) single Fourier integral."""
    if tau <= 0.0:
        return max(spot - strike, 0.0)

    df_r = math.exp(-r * tau)
    df_q = math.exp(-q * tau)
    fwd = spot * df_q / df_r
    k = math.log(fwd / strike)

    def integrand(u: float) -> float:
        phi = heston_char_fn(u - 0.5j, tau, params)
        val = np.exp(1j * u * k) * phi / (u * u + 0.25)
        return float(val.real)

    integral, _ = quad(integrand, 0.0, u_max, limit=200, epsabs=1e-11, epsrel=1e-10)
    price = df_r * (fwd - math.sqrt(fwd * strike) * integral / math.pi)
    lower = max(spot * df_q - strike * df_r, 0.0)
    return float(max(price, lower))


def heston_put_price(
    spot: float,
    strike: float,
    tau: float,
    params: HestonParams,
    r: float = 0.0,
    q: float = 0.0,
) -> float:
    """European put price via put-call parity."""
    c = heston_call_price(spot, strike, tau, params, r=r, q=q)
    return float(max(c - spot * math.exp(-q * tau) + strike * math.exp(-r * tau), 0.0))


def generate_heston_surface(
    spot: float,
    maturities: list[float],
    log_moneyness_grid: np.ndarray,
    params: HestonParams,
    r: float = 0.0,
    q: float = 0.0,
    iv_noise_bps: float = 0.0,
    seed: int = 42,
) -> list[dict]:
    """Generate a multi-expiry arbitrage-free Heston option surface (optionally with bid/ask noise)."""
    rng = np.random.default_rng(seed)
    slices = []
    for tau in maturities:
        fwd = spot * math.exp((r - q) * tau)
        strikes = fwd * np.exp(log_moneyness_grid)
        ivs = []
        prices = []
        for K in strikes:
            c = heston_call_price(spot, float(K), tau, params, r=r, q=q)
            iv = implied_vol(c, spot, float(K), tau, r=r, q=q, is_call=True)
            if iv_noise_bps > 0.0:
                iv = max(0.01, iv + rng.normal(0.0, iv_noise_bps * 1e-4))
            ivs.append(iv)
            prices.append(c)
        slices.append(
            {
                "tau": float(tau),
                "forward": float(fwd),
                "strikes": strikes,
                "log_moneyness": log_moneyness_grid.copy(),
                "ivs": np.asarray(ivs, dtype=np.float64),
                "call_prices": np.asarray(prices, dtype=np.float64),
            }
        )
    return slices


@dataclass(frozen=True)
class PathSimulation:
    times: np.ndarray        # shape (n_steps + 1,)
    spots: np.ndarray        # shape (n_paths, n_steps + 1)
    variances: np.ndarray    # shape (n_paths, n_steps + 1)


def simulate_heston_bates_paths(
    spot0: float,
    tau: float,
    n_steps: int,
    n_paths: int,
    params: HestonParams,
    r: float = 0.0,
    q: float = 0.0,
    jump_lambda: float = 0.0,
    jump_mu: float = -0.04,
    jump_sigma: float = 0.05,
    seed: int = 42,
) -> PathSimulation:
    """Full-truncation Euler Heston (+ optional Merton jumps) with antithetic variates."""
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    sqrt_dt = math.sqrt(dt)
    times = np.linspace(0.0, tau, n_steps + 1)

    half = (n_paths + 1) // 2
    z1_half = rng.standard_normal((half, n_steps))
    z2_half = rng.standard_normal((half, n_steps))
    z1 = np.concatenate([z1_half, -z1_half], axis=0)[:n_paths]
    z2 = np.concatenate([z2_half, -z2_half], axis=0)[:n_paths]

    w_s = z1
    w_v = params.rho * z1 + math.sqrt(max(1.0 - params.rho * params.rho, 0.0)) * z2

    spots = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    variances = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    spots[:, 0] = spot0
    variances[:, 0] = params.v0

    # Compensator so discounted spot remains a martingale under jumps
    jump_comp = (
        jump_lambda * (math.exp(jump_mu + 0.5 * jump_sigma * jump_sigma) - 1.0)
        if jump_lambda > 0.0
        else 0.0
    )

    for i in range(n_steps):
        v_pos = np.maximum(variances[:, i], 0.0)
        sqrt_v = np.sqrt(v_pos)

        log_ret = (r - q - jump_comp - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * w_s[:, i]
        if jump_lambda > 0.0:
            n_jumps = rng.poisson(jump_lambda * dt, size=n_paths)
            has_jump = n_jumps > 0
            if np.any(has_jump):
                j_mean = n_jumps[has_jump] * jump_mu
                j_std = np.sqrt(n_jumps[has_jump]) * jump_sigma
                log_ret[has_jump] += rng.normal(j_mean, j_std)

        spots[:, i + 1] = spots[:, i] * np.exp(log_ret)
        v_next = (
            variances[:, i]
            + params.kappa * (params.theta - v_pos) * dt
            + params.xi * sqrt_v * sqrt_dt * w_v[:, i]
        )
        variances[:, i + 1] = np.maximum(v_next, 1e-8)

    return PathSimulation(times=times, spots=spots, variances=variances)
