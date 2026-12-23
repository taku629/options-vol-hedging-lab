#!/usr/bin/env python3
"""Run 4 reproducible derivatives & hedging studies and export JSON + SVG figures."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from optvol.hedging import HedgeConfig, run_dynamic_hedge
from optvol.heston import HestonParams, generate_heston_surface, simulate_heston_bates_paths
from optvol.surface import (
    SVIParams,
    breeden_litzenberger_rnd,
    calibrate_sabr,
    calibrate_svi,
    check_surface_arbitrage,
    sabr_implied_vol,
)


def main() -> None:
    out_dir = Path("docs/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Experiment 1: SVI vs Hagan SABR calibration on Heston surface
    # ------------------------------------------------------------------
    heston_surf = HestonParams(v0=0.04, kappa=2.0, theta=0.05, xi=0.50, rho=-0.70)
    k_grid = np.linspace(-0.25, 0.20, 19)
    maturities = [30.0 / 365.0, 90.0 / 365.0, 180.0 / 365.0]
    slices = generate_heston_surface(
        spot=100.0, maturities=maturities, log_moneyness_grid=k_grid, params=heston_surf, r=0.03
    )

    exp1_slices = []
    svi_fitted = []
    for sl in slices:
        svi_p, svi_rmse = calibrate_svi(sl["log_moneyness"], sl["ivs"], sl["tau"], enforce_butterfly=True)
        sabr_p, sabr_rmse = calibrate_sabr(sl["forward"], sl["strikes"], sl["ivs"], sl["tau"], beta=0.5)
        svi_fitted.append((sl["tau"], svi_p))

        svi_curve = svi_p.implied_vol(sl["log_moneyness"], sl["tau"])
        sabr_curve = sabr_implied_vol(sl["forward"], sl["strikes"], sl["tau"], sabr_p)
        exp1_slices.append(
            {
                "days": int(round(sl["tau"] * 365)),
                "tau": sl["tau"],
                "svi_rmse_bps": svi_rmse * 1e4,
                "sabr_rmse_bps": sabr_rmse * 1e4,
                "svi_params": asdict(svi_p),
                "sabr_params": asdict(sabr_p),
                "k": sl["log_moneyness"].tolist(),
                "mkt_iv": sl["ivs"].tolist(),
                "svi_iv": svi_curve.tolist(),
                "sabr_iv": sabr_curve.tolist(),
            }
        )

    arb_clean = check_surface_arbitrage(svi_fitted, spot=100.0, r=0.03)
    # Demonstrate detection of a known Gatheral-Jacquier butterfly-violating slice
    bad_svi = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    bad_min_g = float(np.min(bad_svi.butterfly_g(np.linspace(-1.0, 1.5, 251))))
    rnd_k, rnd_pdf = breeden_litzenberger_rnd(100.0, maturities[-1], svi_fitted[-1][1], r=0.03)

    print("=== Experiment 1: SVI vs Hagan SABR Calibration on Heston Surface ===")
    for s in exp1_slices:
        print(
            f"  {s['days']:>3d}d | SVI RMSE: {s['svi_rmse_bps']:5.2f} vol bps | "
            f"SABR RMSE: {s['sabr_rmse_bps']:5.2f} vol bps"
        )
    print(
        f"  Arbitrage check: butterfly_ok={arb_clean.butterfly_ok} (min g={arb_clean.min_butterfly_g:.4f}), "
        f"calendar_ok={arb_clean.calendar_ok} (min dw={arb_clean.min_calendar_dw:.5f}), "
        f"RND integral={arb_clean.rnd_integral:.4f}, bad_slice min g={bad_min_g:.4f}"
    )

    # ------------------------------------------------------------------
    # Experiment 2: Regime Stress Test (GBM vs Heston vs Bates Jumps)
    # ------------------------------------------------------------------
    tau_30d = 30.0 / 365.0
    n_paths = 1500
    n_steps = 120  # 4 rebalances/day over 30 days

    gbm_p = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=1e-6, rho=0.0)
    heston_p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.50, rho=-0.70)

    sim_gbm = simulate_heston_bates_paths(100.0, tau_30d, n_steps, n_paths, gbm_p, seed=101)
    sim_heston = simulate_heston_bates_paths(100.0, tau_30d, n_steps, n_paths, heston_p, seed=101)
    sim_bates = simulate_heston_bates_paths(
        100.0, tau_30d, n_steps, n_paths, heston_p,
        jump_lambda=2.0, jump_mu=-0.04, jump_sigma=0.05, seed=101,
    )

    exp2 = {}
    print("\n=== Experiment 2: Short ATM Call Delta-Hedge (0 bps TC, 4x/day, 1500 paths) ===")
    for label, sim_obj, mark_v in [
        ("GBM (const vol)", sim_gbm, None),
        ("Heston (stoch vol, rho=-0.7)", sim_heston, np.sqrt(sim_heston.variances)),
        ("Bates (Heston + Jumps)", sim_bates, np.sqrt(sim_bates.variances)),
    ]:
        cfg = HedgeConfig(strike=100.0, is_call=True, position=-1.0, entry_iv=0.20, tc_bps=0.0)
        summary, _ = run_dynamic_hedge(sim_obj, cfg, mark_vol_paths=mark_v)
        exp2[label] = asdict(summary)
        print(
            f"  {label:<30s} | mean={summary.mean_pnl:+.4f} | std={summary.std_pnl:.4f} | "
            f"CVaR95={summary.cvar95_pnl:+.4f} | GT={summary.mean_gamma_theta:+.4f} | "
            f"Vega={summary.mean_vega:+.4f} | VanVol={summary.mean_vanna_volga:+.4f} | "
            f"|res|={summary.mean_abs_residual:.4f}"
        )

    # ------------------------------------------------------------------
    # Experiment 3: Rebalancing Frontier under 5 bps TC (Time vs Band vs WW)
    # ------------------------------------------------------------------
    exp3 = []
    print("\n=== Experiment 3: Rebalancing Frontier (Heston, 5 bps half-spread TC) ===")
    strategies = [
        ("Time: 4x/day (every step)", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, rebalance_every=1)),
        ("Time: 2x/day (every 2)", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, rebalance_every=2)),
        ("Time: 1x/day (every 4)", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, rebalance_every=4)),
        ("Time: 2d (every 8)", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, rebalance_every=8)),
        ("Band: |dDelta| > 0.03", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, delta_band=0.03)),
        ("Band: |dDelta| > 0.05", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, delta_band=0.05)),
        ("Band: |dDelta| > 0.08", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, delta_band=0.08)),
        ("Whalley-Wilmott (gamma=0.5)", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, whalley_wilmott_gamma=0.5)),
        ("Whalley-Wilmott (gamma=2.0)", HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=5.0, whalley_wilmott_gamma=2.0)),
    ]
    heston_mark = np.sqrt(sim_heston.variances)
    for name, cfg in strategies:
        s, _ = run_dynamic_hedge(sim_heston, cfg, mark_vol_paths=heston_mark)
        row = {"strategy": name, **asdict(s)}
        exp3.append(row)
        print(
            f"  {name:<28s} | rebal={s.mean_rebalances:5.1f} | TC={s.mean_tc_cost:.4f} | "
            f"std={s.std_pnl:.4f} | CVaR95={s.cvar95_pnl:+.4f} | mean={s.mean_pnl:+.4f}"
        )

    # ------------------------------------------------------------------
    # Experiment 4: BS Delta vs Minimum-Variance Skew-Adjusted Delta
    # ------------------------------------------------------------------
    # Theoretical instantaneous slope d(sigma)/d(ln S) under Heston: (rho * xi) / (2 * sqrt(v0))
    # For v0=0.04, xi=0.50, rho=-0.70 => -0.875 instantaneous; sweep empirical beta values
    exp4 = []
    print("\n=== Experiment 4: Minimum-Variance Skew Delta Sweep (Heston, rho=-0.70) ===")
    for beta_slope in [0.0, -0.25, -0.50, -0.75, -0.875, -1.10]:
        cfg = HedgeConfig(strike=100.0, entry_iv=0.20, tc_bps=0.0, skew_beta=beta_slope)
        s, _ = run_dynamic_hedge(sim_heston, cfg, mark_vol_paths=heston_mark)
        exp4.append({"skew_beta": beta_slope, **asdict(s)})
        print(
            f"  skew_beta={beta_slope:+6.3f} | std={s.std_pnl:.4f} | "
            f"CVaR95={s.cvar95_pnl:+.4f} | mean={s.mean_pnl:+.4f}"
        )

    payload = {
        "exp1_surface": {
            "slices": exp1_slices,
            "arbitrage_clean": asdict(arb_clean),
            "bad_svi_min_g": bad_min_g,
            "rnd_180d": {
                "strikes": rnd_k[::4].tolist(),
                "pdf": rnd_pdf[::4].tolist(),
                "forward": 100.0 * math.exp(0.03 * 180.0 / 365.0),
            },
        },
        "exp2_regimes": exp2,
        "exp3_frontier": exp3,
        "exp4_skew_delta": exp4,
    }
    json_path = out_dir / "study_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full study output to {json_path}")


if __name__ == "__main__":
    main()
