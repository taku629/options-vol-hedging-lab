"""Multi-instrument Delta-Gamma & Delta-Gamma-Vega hedging simulator under Heston/Bates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from optvol.bs import bs_greeks
from optvol.heston import PathSimulation


@dataclass(frozen=True)
class MultiHedgeConfig:
    target_strike: float = 100.0
    target_is_call: bool = True
    target_position: float = -1.0          # Short 1 30d ATM Call
    mode: str = "delta"                    # "delta" | "delta_gamma" | "delta_vega" | "delta_gamma_vega"
    hedge1_strike: float = 105.0           # Short-dated Gamma hedge leg (+7d OTM/near-ATM Call)
    hedge1_extra_tau: float = 7.0 / 365.0
    hedge2_strike: float = 100.0           # Longer-dated Vega hedge leg (+60d ATM Call)
    hedge2_extra_tau: float = 60.0 / 365.0
    spot_tc_bps: float = 5.0               # Underlying half-spread in bps
    option_tc_pct: float = 0.005           # Option half-spread as fraction of option price (0.5%)
    rebalance_every: int = 2               # Rebalance cadence in path steps
    r: float = 0.0
    q: float = 0.0


@dataclass(frozen=True)
class MultiHedgeSummary:
    mode: str
    option_tc_pct: float
    mean_pnl: float
    std_pnl: float
    cvar95_pnl: float
    mean_spot_tc: float
    mean_option_tc: float
    mean_total_tc: float


def run_multi_instrument_hedge(
    sim: PathSimulation,
    cfg: MultiHedgeConfig,
    mark_vol_paths: np.ndarray,
) -> tuple[MultiHedgeSummary, np.ndarray]:
    """Self-financing multi-instrument hedging comparing Delta, Delta-Gamma, Delta-Vega, and DGV.

    Hedge options have extra maturity (e.g. +30d / +60d) so they remain liquid and non-singular
    through the target option's expiry and are closed out at mark-to-market on T_target.
    """
    n_paths, n_cols = sim.spots.shape
    n_steps = n_cols - 1
    T_target = float(sim.times[-1])
    dt = T_target / n_steps
    spot_tc = cfg.spot_tc_bps * 1e-4
    opt_tc = cfg.option_tc_pct

    final_pnls = np.empty(n_paths, dtype=np.float64)
    spot_tcs = np.empty(n_paths, dtype=np.float64)
    opt_tcs = np.empty(n_paths, dtype=np.float64)

    def solve_hedge_weights(S: float, tau: float, vol: float) -> tuple[float, float, float]:
        g0 = bs_greeks(S, cfg.target_strike, tau, vol, r=cfg.r, q=cfg.q, is_call=cfg.target_is_call)
        g1 = bs_greeks(S, cfg.hedge1_strike, tau + cfg.hedge1_extra_tau, vol, r=cfg.r, q=cfg.q, is_call=True)
        g2 = bs_greeks(S, cfg.hedge2_strike, tau + cfg.hedge2_extra_tau, vol, r=cfg.r, q=cfg.q, is_call=True)

        w1, w2 = 0.0, 0.0
        if cfg.mode == "delta_gamma" and g1.gamma > 1e-8:
            w1 = float(np.clip(-(cfg.target_position * g0.gamma) / g1.gamma, -4.0, 4.0))
        elif cfg.mode == "delta_vega" and g2.vega > 1e-8:
            w2 = float(np.clip(-(cfg.target_position * g0.vega) / g2.vega, -4.0, 4.0))
        elif cfg.mode == "delta_gamma_vega":
            det = g1.gamma * g2.vega - g2.gamma * g1.vega
            if abs(det) > 1e-10:
                rhs_g = -cfg.target_position * g0.gamma
                rhs_v = -cfg.target_position * g0.vega
                w1 = (rhs_g * g2.vega - g2.gamma * rhs_v) / det
                w2 = (g1.gamma * rhs_v - rhs_g * g1.vega) / det
                w1 = float(np.clip(w1, -4.0, 4.0))
                w2 = float(np.clip(w2, -4.0, 4.0))

        net_delta = cfg.target_position * g0.delta + w1 * g1.delta + w2 * g2.delta
        shares = -net_delta
        return shares, w1, w2

    for p in range(n_paths):
        S0 = float(sim.spots[p, 0])
        v0 = float(mark_vol_paths[p, 0])
        g0 = bs_greeks(S0, cfg.target_strike, T_target, v0, r=cfg.r, q=cfg.q, is_call=cfg.target_is_call)
        g1 = bs_greeks(S0, cfg.hedge1_strike, T_target + cfg.hedge1_extra_tau, v0, r=cfg.r, q=cfg.q, is_call=True)
        g2 = bs_greeks(S0, cfg.hedge2_strike, T_target + cfg.hedge2_extra_tau, v0, r=cfg.r, q=cfg.q, is_call=True)

        shares, w1, w2 = solve_hedge_weights(S0, T_target, v0)
        c_spot = abs(shares) * S0 * spot_tc
        c_opt = (abs(w1) * g1.price + abs(w2) * g2.price) * opt_tc
        cash = -cfg.target_position * g0.price - shares * S0 - w1 * g1.price - w2 * g2.price - c_spot - c_opt

        cum_spot_tc = c_spot
        cum_opt_tc = c_opt

        for i in range(1, n_steps):
            cash *= math.exp(cfg.r * dt)
            if (i % cfg.rebalance_every) != 0:
                continue

            S_t = float(sim.spots[p, i])
            v_t = float(mark_vol_paths[p, i])
            tau_t = max(T_target - float(sim.times[i]), 1e-6)

            new_s, new_w1, new_w2 = solve_hedge_weights(S_t, tau_t, v_t)
            g1_t = bs_greeks(S_t, cfg.hedge1_strike, tau_t + cfg.hedge1_extra_tau, v_t, r=cfg.r, q=cfg.q, is_call=True)
            g2_t = bs_greeks(S_t, cfg.hedge2_strike, tau_t + cfg.hedge2_extra_tau, v_t, r=cfg.r, q=cfg.q, is_call=True)

            ds = new_s - shares
            dw1 = new_w1 - w1
            dw2 = new_w2 - w2

            step_spot_tc = abs(ds) * S_t * spot_tc
            step_opt_tc = (abs(dw1) * g1_t.price + abs(dw2) * g2_t.price) * opt_tc
            cash -= ds * S_t + dw1 * g1_t.price + dw2 * g2_t.price + step_spot_tc + step_opt_tc

            shares, w1, w2 = new_s, new_w1, new_w2
            cum_spot_tc += step_spot_tc
            cum_opt_tc += step_opt_tc

        # Final settlement at T_target
        cash *= math.exp(cfg.r * dt)
        S_end = float(sim.spots[p, -1])
        v_end = float(mark_vol_paths[p, -1])
        g1_end = bs_greeks(S_end, cfg.hedge1_strike, cfg.hedge1_extra_tau, v_end, r=cfg.r, q=cfg.q, is_call=True)
        g2_end = bs_greeks(S_end, cfg.hedge2_strike, cfg.hedge2_extra_tau, v_end, r=cfg.r, q=cfg.q, is_call=True)

        end_spot_tc = abs(shares) * S_end * spot_tc
        end_opt_tc = (abs(w1) * g1_end.price + abs(w2) * g2_end.price) * opt_tc
        cash += shares * S_end + w1 * g1_end.price + w2 * g2_end.price - end_spot_tc - end_opt_tc
        cum_spot_tc += end_spot_tc
        cum_opt_tc += end_opt_tc

        payoff = max(S_end - cfg.target_strike, 0.0) if cfg.target_is_call else max(cfg.target_strike - S_end, 0.0)
        final_pnls[p] = cash + cfg.target_position * payoff
        spot_tcs[p] = cum_spot_tc
        opt_tcs[p] = cum_opt_tc

    sorted_pnls = np.sort(final_pnls)
    tail_n = max(1, int(0.05 * n_paths))
    summary = MultiHedgeSummary(
        mode=cfg.mode,
        option_tc_pct=cfg.option_tc_pct,
        mean_pnl=float(np.mean(final_pnls)),
        std_pnl=float(np.std(final_pnls, ddof=1)),
        cvar95_pnl=float(np.mean(sorted_pnls[:tail_n])),
        mean_spot_tc=float(np.mean(spot_tcs)),
        mean_option_tc=float(np.mean(opt_tcs)),
        mean_total_tc=float(np.mean(spot_tcs + opt_tcs)),
    )
    return summary, final_pnls
