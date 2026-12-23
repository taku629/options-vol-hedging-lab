"""Verify analytical Black-Scholes 1st/2nd-order Greeks against finite differences & IV inversion."""

import math

import pytest

from optvol.bs import bs_greeks, bs_price, implied_vol


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_put_call_parity_and_iv_roundtrip(is_call: bool, strike: float) -> None:
    S, T, sigma, r, q = 100.0, 0.5, 0.28, 0.04, 0.015
    c = float(bs_price(S, strike, T, sigma, r=r, q=q, is_call=True))
    p = float(bs_price(S, strike, T, sigma, r=r, q=q, is_call=False))
    lhs = c - p
    rhs = S * math.exp(-q * T) - strike * math.exp(-r * T)
    assert abs(lhs - rhs) < 1e-12

    px = c if is_call else p
    iv = implied_vol(px, S, strike, T, r=r, q=q, is_call=is_call)
    assert abs(iv - sigma) < 1e-11


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("strike", [85.0, 100.0, 115.0])
def test_analytical_greeks_match_finite_differences(is_call: bool, strike: float) -> None:
    S, T, sigma, r, q = 100.0, 0.75, 0.25, 0.03, 0.01
    g = bs_greeks(S, strike, T, sigma, r=r, q=q, is_call=is_call)

    eps_s = 1e-4 * S
    eps_v = 1e-5
    eps_t = 1e-5
    eps_r = 1e-5

    p_su = float(bs_price(S + eps_s, strike, T, sigma, r=r, q=q, is_call=is_call))
    p_sd = float(bs_price(S - eps_s, strike, T, sigma, r=r, q=q, is_call=is_call))
    fd_delta = (p_su - p_sd) / (2.0 * eps_s)
    fd_gamma = (p_su - 2.0 * g.price + p_sd) / (eps_s * eps_s)

    p_vu = float(bs_price(S, strike, T, sigma + eps_v, r=r, q=q, is_call=is_call))
    p_vd = float(bs_price(S, strike, T, sigma - eps_v, r=r, q=q, is_call=is_call))
    fd_vega = (p_vu - p_vd) / (2.0 * eps_v)
    fd_volga = (p_vu - 2.0 * g.price + p_vd) / (eps_v * eps_v)

    p_tu = float(bs_price(S, strike, T + eps_t, sigma, r=r, q=q, is_call=is_call))
    p_td = float(bs_price(S, strike, T - eps_t, sigma, r=r, q=q, is_call=is_call))
    # theta = -dV/dT
    fd_theta = -(p_tu - p_td) / (2.0 * eps_t)

    p_ru = float(bs_price(S, strike, T, sigma, r=r + eps_r, q=q, is_call=is_call))
    p_rd = float(bs_price(S, strike, T, sigma, r=r - eps_r, q=q, is_call=is_call))
    fd_rho = (p_ru - p_rd) / (2.0 * eps_r)

    # Vanna = d(delta)/d(sigma)
    d_vu = bs_greeks(S, strike, T, sigma + eps_v, r=r, q=q, is_call=is_call).delta
    d_vd = bs_greeks(S, strike, T, sigma - eps_v, r=r, q=q, is_call=is_call).delta
    fd_vanna = (d_vu - d_vd) / (2.0 * eps_v)

    # Charm = -d(delta)/dT
    d_tu = bs_greeks(S, strike, T + eps_t, sigma, r=r, q=q, is_call=is_call).delta
    d_td = bs_greeks(S, strike, T - eps_t, sigma, r=r, q=q, is_call=is_call).delta
    fd_charm = -(d_tu - d_td) / (2.0 * eps_t)

    assert abs(g.delta - fd_delta) < 1e-6
    assert abs(g.gamma - fd_gamma) < 1e-5
    assert abs(g.vega - fd_vega) < 1e-5
    assert abs(g.theta - fd_theta) < 1e-4
    assert abs(g.rho - fd_rho) < 1e-5
    assert abs(g.vanna - fd_vanna) < 1e-5
    assert abs(g.volga - fd_volga) < 1e-3
    assert abs(g.charm - fd_charm) < 1e-4


def test_implied_vol_rejects_arbitrage_prices() -> None:
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(0.0, 100.0, 100.0, 0.5)
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(5.0, 100.0, 90.0, 0.5, is_call=True)  # below intrinsic 10
