"""Verify American option pricing (CRR vs LSMC, early exercise premium) and Heston term-structure repricing."""

import numpy as np

from optvol.american import crr_american_option, lsmc_american_put
from optvol.hedging import HedgeConfig, run_dynamic_hedge
from optvol.heston import HestonParams, simulate_heston_bates_paths
from optvol.heston_reprice import HestonTermStructureSurface


def test_american_call_no_div_equals_european() -> None:
    # Textbook theorem: American call on non-dividend-paying stock is never exercised early
    res = crr_american_option(spot=100.0, strike=100.0, tau=1.0, sigma=0.25, r=0.05, q=0.0, is_call=True, n_steps=300)
    assert res.early_exercise_premium < 1e-3
    assert abs(res.price - res.european_price) < 1e-3


def test_american_put_crr_matches_lsmc_and_has_positive_eep() -> None:
    crr = crr_american_option(spot=100.0, strike=100.0, tau=1.0, sigma=0.25, r=0.05, q=0.0, is_call=False, n_steps=400)
    lsmc_px, lsmc_se = lsmc_american_put(
        spot=100.0, strike=100.0, tau=1.0, sigma=0.25, r=0.05, q=0.0, n_steps=60, n_paths=25_000, seed=42
    )
    assert crr.early_exercise_premium > 0.40  # Material early exercise premium when r = 5%
    assert abs(crr.price - lsmc_px) < max(4.0 * lsmc_se, 0.08)
    # Critical exercise boundary S*(t) must stay below strike K=100 and rise toward K near expiry
    valid_b = crr.exercise_boundary[~np.isnan(crr.exercise_boundary)]
    assert valid_b[0] < valid_b[-1] <= 100.0


def test_heston_term_structure_repricing_attenuates_skew_sensitivity() -> None:
    # Strong mean reversion kappa = 4.0 dampens term-structure IV response vs instantaneous sqrt(v_t)
    heston_p = HestonParams(v0=0.04, kappa=4.0, theta=0.04, xi=0.50, rho=-0.70)
    sim = simulate_heston_bates_paths(100.0, 30.0 / 365.0, n_steps=40, n_paths=300, params=heston_p, seed=99)

    surf = HestonTermStructureSurface(heston_p, r=0.0)
    ts_vols = surf.mark_paths(sim.spots, sim.variances, sim.times, strike=100.0)
    inst_vols = np.sqrt(sim.variances)

    # Term-structure IVs should have lower cross-path variance than instantaneous sqrt(v_t)
    assert float(np.std(ts_vols[:, 20])) < float(np.std(inst_vols[:, 20]))

    s_bs, _ = run_dynamic_hedge(sim, HedgeConfig(strike=100.0, entry_iv=0.20, skew_beta=0.0), mark_vol_paths=ts_vols)
    s_mv, _ = run_dynamic_hedge(sim, HedgeConfig(strike=100.0, entry_iv=0.20, skew_beta=-0.35), mark_vol_paths=ts_vols)
    assert s_mv.std_pnl < s_bs.std_pnl
