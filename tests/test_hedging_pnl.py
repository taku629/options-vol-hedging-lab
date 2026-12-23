"""Verify dynamic delta hedging cash accounting, GBM convergence, and band cost reduction."""

import numpy as np

from optvol.hedging import HedgeConfig, run_dynamic_hedge
from optvol.heston import HestonParams, simulate_heston_bates_paths


def test_gbm_delta_hedge_converges_and_attribution_closes() -> None:
    # Pure GBM: xi=0, v0=theta=0.04 (20% constant vol)
    gbm = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=1e-6, rho=0.0)
    sim_coarse = simulate_heston_bates_paths(100.0, 30.0 / 365.0, n_steps=15, n_paths=400, params=gbm, seed=11)
    sim_fine = simulate_heston_bates_paths(100.0, 30.0 / 365.0, n_steps=120, n_paths=400, params=gbm, seed=11)

    cfg = HedgeConfig(strike=100.0, is_call=True, position=-1.0, entry_iv=0.20, tc_bps=0.0)
    sum_coarse, _ = run_dynamic_hedge(sim_coarse, cfg)
    sum_fine, _ = run_dynamic_hedge(sim_fine, cfg)

    # Zero-edge fair vol -> mean PnL near 0, and hedging std shrinks as dt -> 0
    assert abs(sum_fine.mean_pnl) < 0.08
    assert sum_fine.std_pnl < sum_coarse.std_pnl * 0.55
    # Greeks attribution residual should be tiny on fine GBM grid
    assert sum_fine.mean_abs_residual < 0.08


def test_delta_band_cuts_transaction_costs_versus_every_step() -> None:
    gbm = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=1e-6, rho=0.0)
    sim = simulate_heston_bates_paths(100.0, 30.0 / 365.0, n_steps=120, n_paths=300, params=gbm, seed=21)

    cfg_dense = HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, rebalance_every=1)
    cfg_band = HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, delta_band=0.06)

    s_dense, _ = run_dynamic_hedge(sim, cfg_dense)
    s_band, _ = run_dynamic_hedge(sim, cfg_band)

    assert s_band.mean_rebalances < s_dense.mean_rebalances * 0.4
    assert s_band.mean_tc_cost < s_dense.mean_tc_cost * 0.75
    # Less cost bleed -> higher mean PnL for short option hedger
    assert s_band.mean_pnl > s_dense.mean_pnl


def test_minimum_variance_skew_delta_reduces_variance_under_negative_rho() -> None:
    # Strong leverage effect rho = -0.75
    heston = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.50, rho=-0.75)
    sim = simulate_heston_bates_paths(100.0, 30.0 / 365.0, n_steps=60, n_paths=600, params=heston, seed=31)
    # Mark implied vol as local instantaneous vol sqrt(v_t)
    mark_vols = np.sqrt(sim.variances)

    cfg_bs = HedgeConfig(strike=100.0, entry_iv=0.20, skew_beta=0.0)
    # Approximate d(sigma)/d(ln S) = (rho * xi) / (2 * sqrt(v)) ~ -0.75 * 0.5 / 0.4 = -0.9375;
    # conservative empirical slope around -0.45 reduces variance cleanly (~25% variance reduction).
    cfg_mv = HedgeConfig(strike=100.0, entry_iv=0.20, skew_beta=-0.45)

    s_bs, _ = run_dynamic_hedge(sim, cfg_bs, mark_vol_paths=mark_vols)
    s_mv, _ = run_dynamic_hedge(sim, cfg_mv, mark_vol_paths=mark_vols)

    assert s_mv.std_pnl < s_bs.std_pnl * 0.90
