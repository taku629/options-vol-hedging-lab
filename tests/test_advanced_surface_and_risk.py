"""Verify Global SSVI, Dupire Local Volatility, Multi-Instrument Hedging, Risk Ladder, and Deribit parser."""

import datetime as dt

import numpy as np

from optvol.deribit import parse_deribit_instrument, parse_deribit_summaries
from optvol.heston import HestonParams, generate_heston_surface, simulate_heston_bates_paths
from optvol.multi_hedge import MultiHedgeConfig, run_multi_instrument_hedge
from optvol.risk_book import OptionLeg, PortfolioBook, compute_spot_vol_ladder
from optvol.ssvi import calibrate_ssvi, extract_dupire_local_vol


def test_global_ssvi_and_dupire_local_vol_positivity() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.05, xi=0.45, rho=-0.70)
    maturities = [14.0 / 365.0, 30.0 / 365.0, 90.0 / 365.0, 180.0 / 365.0]
    slices = []
    for tau in maturities:
        std_t = 0.21 * np.sqrt(tau)
        k_t = np.linspace(-2.2 * std_t, 1.8 * std_t, 15)
        slices.extend(generate_heston_surface(100.0, [tau], k_t, params, r=0.02))

    ssvi, rmses = calibrate_ssvi(slices)
    assert ssvi.is_theoretically_arbitrage_free
    assert ssvi.gj_butterfly_bound <= 2.0 + 1e-9
    assert max(rmses.values()) < 6e-3  # Global 3-param + Theorem 4.2 bounds fits all 4 slices cleanly

    lv = extract_dupire_local_vol(ssvi, np.array(maturities), np.linspace(-0.18, 0.14, 33))
    assert lv.is_strictly_positive
    # Classic quantitative finance check: ATM local vol skew is steeper than implied vol skew (~2x)
    mid_idx = len(lv.k_grid) // 2
    dk = lv.k_grid[mid_idx + 1] - lv.k_grid[mid_idx - 1]
    iv_skew = (lv.implied_vol[2, mid_idx + 1] - lv.implied_vol[2, mid_idx - 1]) / dk
    lv_skew = (lv.local_vol[2, mid_idx + 1] - lv.local_vol[2, mid_idx - 1]) / dk
    assert iv_skew < 0.0 and lv_skew < iv_skew * 1.4


def test_multi_instrument_gamma_vega_hedge_reduces_bates_risk() -> None:
    heston_p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.50, rho=-0.70)
    sim = simulate_heston_bates_paths(
        100.0, 30.0 / 365.0, n_steps=60, n_paths=400, params=heston_p,
        jump_lambda=2.0, jump_mu=-0.04, jump_sigma=0.05, seed=77,
    )
    mark_v = np.sqrt(sim.variances)

    s_delta, _ = run_multi_instrument_hedge(
        sim, MultiHedgeConfig(mode="delta", spot_tc_bps=0.0, option_tc_pct=0.0, rebalance_every=2), mark_v
    )
    s_dg, _ = run_multi_instrument_hedge(
        sim, MultiHedgeConfig(mode="delta_gamma", spot_tc_bps=0.0, option_tc_pct=0.0, rebalance_every=2), mark_v
    )
    s_dgv, _ = run_multi_instrument_hedge(
        sim, MultiHedgeConfig(mode="delta_gamma_vega", spot_tc_bps=0.0, option_tc_pct=0.0, rebalance_every=2), mark_v
    )

    assert s_dg.std_pnl < s_delta.std_pnl * 0.75
    assert s_dgv.std_pnl < s_delta.std_pnl * 0.65
    assert s_dgv.cvar95_pnl > s_delta.cvar95_pnl  # Substantially less severe left-tail loss


def test_spot_vol_risk_ladder_and_delta_neutralization() -> None:
    book = PortfolioBook(
        legs=(
            OptionLeg(strike=95.0, tau=30.0 / 365.0, is_call=False, qty=-10.0, base_iv=0.23),
            OptionLeg(strike=105.0, tau=30.0 / 365.0, is_call=True, qty=-10.0, base_iv=0.19),
            OptionLeg(strike=85.0, tau=60.0 / 365.0, is_call=False, qty=+10.0, base_iv=0.26),
            OptionLeg(strike=115.0, tau=60.0 / 365.0, is_call=True, qty=+10.0, base_iv=0.20),
        )
    ).delta_neutralized(spot=100.0)

    ladder = compute_spot_vol_ladder(book, ref_spot=100.0)
    assert abs(ladder.base_greeks.delta) < 1e-10
    # Center cell (0% spot shock, 0v vol shock) has exactly 0 PnL
    mid_v = len(ladder.vol_shocks_pts) // 2
    mid_s = len(ladder.spot_shocks_pct) // 2
    assert abs(ladder.pnl_grid[mid_v, mid_s]) < 1e-12
    assert ladder.pnl_grid.shape == (5, 7)


def test_deribit_parser_and_quote_filter() -> None:
    parsed = parse_deribit_instrument("BTC-28MAR26-90000-C")
    assert parsed is not None
    ccy, exp, strike, is_call = parsed
    assert ccy == "BTC" and strike == 90000.0 and is_call and exp.year == 2026

    as_of = dt.datetime(2026, 2, 26, 8, 0, tzinfo=dt.timezone.utc)
    fake_rows = []
    for k_px, iv_pct in [(80000, 62), (85000, 58), (90000, 55), (95000, 56), (100000, 59), (105000, 63)]:
        opt = "P" if k_px < 90000 else "C"
        fake_rows.append(
            {
                "instrument_name": f"BTC-28MAR26-{k_px}-{opt}",
                "bid_price": 0.048,
                "ask_price": 0.052,
                "mark_iv": iv_pct,
                "underlying_price": 90000.0,
            }
        )
    # Add an illiquid wide-spread quote that must be filtered out
    fake_rows.append(
        {
            "instrument_name": "BTC-28MAR26-120000-C",
            "bid_price": 0.001,
            "ask_price": 0.010,
            "mark_iv": 85.0,
            "underlying_price": 90000.0,
        }
    )
    slices = parse_deribit_summaries(fake_rows, as_of=as_of, min_strikes_per_slice=5)
    assert len(slices) == 1
    assert len(slices[0]["strikes"]) == 6  # Illiquid 120k quote filtered out
