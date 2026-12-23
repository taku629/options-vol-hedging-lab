"""Verify Heston Lewis pricing, SVI/SABR calibration, static arbitrage checks, and RND."""

import math

import numpy as np

from optvol.heston import (
    HestonParams,
    generate_heston_surface,
    heston_call_price,
    simulate_heston_bates_paths,
)
from optvol.surface import (
    SVIParams,
    breeden_litzenberger_rnd,
    calibrate_sabr,
    calibrate_svi,
    check_surface_arbitrage,
)


def test_heston_lewis_matches_monte_carlo() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.65)
    S0, K, T, r = 100.0, 95.0, 0.5, 0.02
    analytic = heston_call_price(S0, K, T, params, r=r)

    sim = simulate_heston_bates_paths(S0, T, n_steps=120, n_paths=30_000, params=params, r=r, seed=7)
    payoffs = np.maximum(sim.spots[:, -1] - K, 0.0)
    mc = math.exp(-r * T) * float(np.mean(payoffs))
    se = math.exp(-r * T) * float(np.std(payoffs) / math.sqrt(len(payoffs)))
    assert abs(analytic - mc) < 3.5 * se + 0.05


def test_svi_and_sabr_calibration_and_arbitrage_free() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.05, xi=0.45, rho=-0.70)
    k_grid = np.linspace(-0.25, 0.20, 19)
    slices = generate_heston_surface(
        spot=100.0,
        maturities=[30.0 / 365.0, 90.0 / 365.0, 180.0 / 365.0],
        log_moneyness_grid=k_grid,
        params=params,
        r=0.03,
    )

    svi_fitted = []
    for sl in slices:
        svi_p, svi_rmse = calibrate_svi(sl["log_moneyness"], sl["ivs"], sl["tau"], enforce_butterfly=True)
        sabr_p, sabr_rmse = calibrate_sabr(sl["forward"], sl["strikes"], sl["ivs"], sl["tau"], beta=0.5)
        assert svi_rmse < 5e-4, f"SVI RMSE too high: {svi_rmse}"
        assert sabr_rmse < 5e-3, f"SABR RMSE too high: {sabr_rmse}"
        assert sabr_p.rho < 0.0  # Leverage effect captured
        svi_fitted.append((sl["tau"], svi_p))

    rep = check_surface_arbitrage(svi_fitted, spot=100.0, r=0.03)
    assert rep.butterfly_ok
    assert rep.calendar_ok
    assert rep.rnd_min_density >= -1e-6
    assert abs(rep.rnd_integral - 1.0) < 0.01
    expected_fwd = 100.0 * math.exp(0.03 * 180.0 / 365.0)
    assert abs(rep.rnd_implied_forward - expected_fwd) < 0.5


def test_butterfly_arbitrage_detector_catches_bad_svi_slice() -> None:
    # Canonical butterfly-violating Gatheral-Jacquier (2014) example
    bad_svi = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    k = np.linspace(-1.0, 1.5, 251)
    g = bad_svi.butterfly_g(k)
    assert float(np.min(g)) < -0.01  # Must detect negative butterfly density (min ~ -0.033)

    _, pdf = breeden_litzenberger_rnd(100.0, 1.0, bad_svi, k_bounds=(-0.5, 1.2))
    assert float(np.min(pdf)) < 0.0  # Negative implied probability density
