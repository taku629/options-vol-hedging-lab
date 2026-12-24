"""American option pricing: CRR Binomial Tree (with Richardson extrapolation & exercise boundary) + Longstaff-Schwartz MC."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from optvol.bs import bs_price


@dataclass(frozen=True)
class AmericanResult:
    price: float
    european_price: float
    early_exercise_premium: float
    delta: float
    gamma: float
    theta: float
    boundary_times: np.ndarray   # Time points from 0 to T
    exercise_boundary: np.ndarray  # Critical spot S*(t) below which American Put is exercised (NaN if never)


def _crr_tree_core(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    r: float,
    q: float,
    n_steps: int,
    is_call: bool,
    american: bool,
    record_boundary: bool = False,
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    dt = tau / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(f"CRR risk-neutral probability out of (0,1): p={p:.6f}; increase n_steps")

    # Terminal asset prices S_T(j) = S0 * u^(n - 2j) for j = 0..n
    j = np.arange(n_steps + 1, dtype=np.float64)
    ST = spot * (u ** (n_steps - 2.0 * j))
    V = np.maximum(ST - strike, 0.0) if is_call else np.maximum(strike - ST, 0.0)

    b_times = np.linspace(0.0, tau, n_steps + 1) if record_boundary else np.empty(0)
    b_vals = np.full(n_steps + 1, np.nan, dtype=np.float64) if record_boundary else np.empty(0)
    if record_boundary:
        b_vals[-1] = strike

    v_t1 = np.zeros(2)
    v_t2 = np.zeros(3)

    for step in range(n_steps - 1, -1, -1):
        cont = disc * (p * V[:-1] + (1.0 - p) * V[1:])
        if american:
            js = np.arange(step + 1, dtype=np.float64)
            S_step = spot * (u ** (step - 2.0 * js))
            intr = np.maximum(S_step - strike, 0.0) if is_call else np.maximum(strike - S_step, 0.0)
            ex = intr > cont + 1e-12
            V = np.where(ex, intr, cont)
            if record_boundary and np.any(ex):
                # For a put, S_step decreases with js; critical boundary is the highest exercised spot
                b_vals[step] = float(np.max(S_step[ex])) if not is_call else float(np.min(S_step[ex]))
        else:
            V = cont

        if step == 2:
            v_t2 = V.copy()
        elif step == 1:
            v_t1 = V.copy()

    price = float(V[0])
    s_u = spot * u
    s_d = spot * d
    delta = float((v_t1[0] - v_t1[1]) / (s_u - s_d))

    s_uu = spot * u * u
    s_dd = spot * d * d
    delta_u = (v_t2[0] - v_t2[1]) / (s_uu - spot)
    delta_d = (v_t2[1] - v_t2[2]) / (spot - s_dd)
    gamma = float((delta_u - delta_d) / (0.5 * (s_uu - s_dd)))
    theta = float((v_t2[1] - price) / (2.0 * dt))
    return price, delta, gamma, theta, b_times, b_vals


def crr_american_option(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    r: float = 0.05,
    q: float = 0.0,
    is_call: bool = False,
    n_steps: int = 400,
    richardson: bool = True,
) -> AmericanResult:
    """Price an American option via CRR Binomial Tree with optional Richardson extrapolation."""
    eu = float(bs_price(spot, strike, tau, sigma, r=r, q=q, is_call=is_call))
    p_n, delta, gamma, theta, b_t, b_s = _crr_tree_core(
        spot, strike, tau, sigma, r, q, n_steps, is_call, american=True, record_boundary=True
    )
    if richardson and n_steps >= 4 and (n_steps % 2 == 0):
        p_half, *_ = _crr_tree_core(
            spot, strike, tau, sigma, r, q, n_steps // 2, is_call, american=True, record_boundary=False
        )
        # First-order O(1/N) error cancellation: 2*V(N) - V(N/2)
        price = max(2.0 * p_n - p_half, eu)
    else:
        price = max(p_n, eu)

    return AmericanResult(
        price=price,
        european_price=eu,
        early_exercise_premium=max(price - eu, 0.0),
        delta=delta,
        gamma=gamma,
        theta=theta,
        boundary_times=b_t,
        exercise_boundary=b_s,
    )


def lsmc_american_put(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    r: float = 0.05,
    q: float = 0.0,
    n_steps: int = 50,
    n_paths: int = 20_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Longstaff-Schwartz (2001) Monte Carlo pricer for American Put using Laguerre basis.

    Returns (price_estimate, standard_error).
    """
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    disc = math.exp(-r * dt)
    drift = (r - q - 0.5 * sigma * sigma) * dt
    vol_dt = sigma * math.sqrt(dt)

    half = (n_paths + 1) // 2
    z_half = rng.standard_normal((half, n_steps))
    z = np.concatenate([z_half, -z_half], axis=0)[:n_paths]

    log_paths = np.cumsum(drift + vol_dt * z, axis=1)
    S = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    S[:, 0] = spot
    S[:, 1:] = spot * np.exp(log_paths)

    cashflow = np.maximum(strike - S[:, -1], 0.0)

    for t in range(n_steps - 1, 0, -1):
        cashflow *= disc
        S_t = S[:, t]
        intr = np.maximum(strike - S_t, 0.0)
        itm = intr > 0.0
        if np.sum(itm) < 5:
            continue

        x = S_t[itm] / strike
        w = np.exp(-0.5 * x)
        # Weighted Laguerre basis: L0, L1, L2, L3
        X = np.column_stack(
            [
                np.ones_like(x),
                w,
                w * (1.0 - x),
                w * (1.0 - 2.0 * x + 0.5 * x * x),
            ]
        )
        y = cashflow[itm]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        cont_est = X @ coef

        exercise_now = intr[itm] > cont_est
        idx_itm = np.flatnonzero(itm)
        cashflow[idx_itm[exercise_now]] = intr[idx_itm[exercise_now]]

    pv = cashflow * disc
    # Also check immediate exercise at t=0
    imm = max(strike - spot, 0.0)
    price = max(float(np.mean(pv)), imm)
    se = float(np.std(pv, ddof=1) / math.sqrt(n_paths))
    return price, se
