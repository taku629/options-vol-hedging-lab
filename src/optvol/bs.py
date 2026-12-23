"""Black-Scholes-Merton pricing, complete 1st/2nd-order Greeks, and robust implied volatility."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: np.ndarray | float) -> np.ndarray | float:
    return INV_SQRT_2PI * np.exp(-0.5 * np.square(x))


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float   # per 1.00 change in vol (multiply by 0.01 for per-1-vol-point)
    theta: float  # per year (divide by 365 for calendar day)
    rho: float
    vanna: float  # d(delta)/d(sigma) = d(vega)/d(S)
    volga: float  # d(vega)/d(sigma) = d^2V/d(sigma)^2
    charm: float  # -d(delta)/d(T) = d(delta)/dt (calendar time decay of delta)


def bs_price(
    spot: np.ndarray | float,
    strike: np.ndarray | float,
    tau: np.ndarray | float,
    sigma: np.ndarray | float,
    r: float = 0.0,
    q: float = 0.0,
    is_call: bool = True,
) -> np.ndarray | float:
    """Vectorized Black-Scholes-Merton European option price."""
    scalar = (
        np.ndim(spot) == 0
        and np.ndim(strike) == 0
        and np.ndim(tau) == 0
        and np.ndim(sigma) == 0
    )
    S = np.asarray(spot, dtype=np.float64)
    K = np.asarray(strike, dtype=np.float64)
    T = np.asarray(tau, dtype=np.float64)
    vol = np.asarray(sigma, dtype=np.float64)

    df_r = np.exp(-r * T)
    df_q = np.exp(-q * T)
    intrinsic = np.maximum(S * df_q - K * df_r, 0.0) if is_call else np.maximum(K * df_r - S * df_q, 0.0)

    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    std = vol * sqrt_T
    valid = (T > 0.0) & (vol > 0.0) & (S > 0.0) & (K > 0.0)

    safe_std = np.where(valid, std, 1.0)
    safe_S = np.where(valid, S, 1.0)
    safe_K = np.where(valid, K, 1.0)
    safe_T = np.where(valid, T, 1.0)

    d1 = (np.log(safe_S / safe_K) + (r - q + 0.5 * vol * vol) * safe_T) / safe_std
    d2 = d1 - safe_std

    if is_call:
        val = safe_S * df_q * ndtr(d1) - safe_K * df_r * ndtr(d2)
    else:
        val = safe_K * df_r * ndtr(-d2) - safe_S * df_q * ndtr(-d1)

    out = np.where(valid, val, intrinsic)
    return float(out) if scalar else out


def bs_greeks(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    r: float = 0.0,
    q: float = 0.0,
    is_call: bool = True,
) -> Greeks:
    """Exact analytical 1st- and 2nd-order Black-Scholes-Merton Greeks."""
    if tau <= 0.0 or sigma <= 0.0:
        intrinsic = max(spot - strike, 0.0) if is_call else max(strike - spot, 0.0)
        if is_call:
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return Greeks(
            price=intrinsic,
            delta=delta,
            gamma=0.0,
            vega=0.0,
            theta=0.0,
            rho=0.0,
            vanna=0.0,
            volga=0.0,
            charm=0.0,
        )

    sqrt_T = math.sqrt(tau)
    std = sigma * sqrt_T
    df_r = math.exp(-r * tau)
    df_q = math.exp(-q * tau)

    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * tau) / std
    d2 = d1 - std

    pdf_d1 = float(_norm_pdf(d1))
    nd1 = float(ndtr(d1))
    nd2 = float(ndtr(d2))

    if is_call:
        price = spot * df_q * nd1 - strike * df_r * nd2
        delta = df_q * nd1
        theta = (
            -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * strike * df_r * nd2
            + q * spot * df_q * nd1
        )
        rho = strike * tau * df_r * nd2
        charm = q * df_q * nd1 - df_q * pdf_d1 * (
            2.0 * (r - q) * tau - d2 * std
        ) / (2.0 * tau * std)
    else:
        n_md1 = float(ndtr(-d1))
        n_md2 = float(ndtr(-d2))
        price = strike * df_r * n_md2 - spot * df_q * n_md1
        delta = -df_q * n_md1
        theta = (
            -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * strike * df_r * n_md2
            - q * spot * df_q * n_md1
        )
        rho = -strike * tau * df_r * n_md2
        charm = -q * df_q * n_md1 - df_q * pdf_d1 * (
            2.0 * (r - q) * tau - d2 * std
        ) / (2.0 * tau * std)

    gamma = df_q * pdf_d1 / (spot * std)
    vega = spot * df_q * pdf_d1 * sqrt_T
    vanna = -df_q * pdf_d1 * d2 / sigma
    volga = vega * d1 * d2 / sigma

    return Greeks(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
        vanna=vanna,
        volga=volga,
        charm=charm,
    )


def implied_vol(
    price: float,
    spot: float,
    strike: float,
    tau: float,
    r: float = 0.0,
    q: float = 0.0,
    is_call: bool = True,
    tol: float = 1e-12,
    vol_lo: float = 1e-6,
    vol_hi: float = 5.0,
) -> float:
    """Invert Black-Scholes price for implied volatility using safeguarded Newton + Brent."""
    if tau <= 0.0 or spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot, strike, and tau must be positive")

    df_r = math.exp(-r * tau)
    df_q = math.exp(-q * tau)
    lower = max(spot * df_q - strike * df_r, 0.0) if is_call else max(strike * df_r - spot * df_q, 0.0)
    upper = spot * df_q if is_call else strike * df_r

    if price <= lower + 1e-14 or price >= upper - 1e-14:
        raise ValueError(
            f"Option price {price:.6g} violates static no-arbitrage bounds ({lower:.6g}, {upper:.6g})"
        )

    # Initial guess via Manaster-Koehler asymptotic approximation
    fwd = spot * df_q / df_r
    sigma = math.sqrt(2.0 * abs(math.log(fwd / strike)) / tau)
    sigma = min(max(sigma, 0.15), 1.5)

    lo, hi = vol_lo, vol_hi
    for _ in range(12):
        g = bs_greeks(spot, strike, tau, sigma, r=r, q=q, is_call=is_call)
        diff = g.price - price
        if abs(diff) < tol:
            return sigma
        if diff < 0.0:
            lo = max(lo, sigma)
        else:
            hi = min(hi, sigma)
        if g.vega > 1e-12:
            cand = sigma - diff / g.vega
            if lo < cand < hi:
                sigma = cand
                continue
        break

    # Guaranteed convergence fallback via Brent's method
    def obj(v: float) -> float:
        return float(bs_price(spot, strike, tau, v, r=r, q=q, is_call=is_call)) - price

    if obj(lo) * obj(hi) > 0.0:
        lo, hi = 1e-8, 10.0
    return float(brentq(obj, lo, hi, xtol=tol, rtol=tol, maxiter=100))
