"""Dynamic delta / skew-adjusted delta hedging simulator with exact Greeks PnL attribution."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from optvol.bs import bs_greeks
from optvol.heston import PathSimulation


@dataclass(frozen=True)
class HedgeConfig:
    strike: float
    is_call: bool = True
    position: float = -1.0           # -1.0 = short 1 option (market maker), +1.0 = long 1 option
    entry_iv: float = 0.20           # Implied vol quoted at entry
    r: float = 0.0
    q: float = 0.0
    tc_bps: float = 0.0              # Proportional half-spread cost in bps on underlying shares
    rebalance_every: int = 1         # Time-based interval (used when delta_band is None)
    delta_band: float | None = None  # Move-based fixed delta band |delta_net| > band
    whalley_wilmott_gamma: float | None = None  # Risk-aversion gamma for WW optimal band
    skew_beta: float = 0.0           # d(sigma_imp)/d(ln S) for Minimum-Variance skew delta


@dataclass(frozen=True)
class HedgeSummary:
    n_paths: int
    mean_pnl: float
    std_pnl: float
    cvar95_pnl: float                # Expected shortfall of worst 5% paths
    mean_tc_cost: float
    mean_rebalances: float
    mean_gamma_theta: float
    mean_vega: float
    mean_vanna_volga: float
    mean_residual: float
    mean_abs_residual: float
    sharpe_like: float               # mean_pnl / std_pnl (edge-to-risk ratio)


def run_dynamic_hedge(
    sim: PathSimulation,
    cfg: HedgeConfig,
    mark_vol_paths: np.ndarray | None = None,
) -> tuple[HedgeSummary, np.ndarray]:
    """Simulate self-financing dynamic delta hedging across Monte Carlo paths.

    Tracks exact mark-to-market cash accounting AND decomposes step-by-step PnL into:
      Gamma-Theta (RV vs IV) + Vega + Vanna/Volga + Transaction Costs + Higher-Order Residual.

    Args:
        sim: PathSimulation containing times, spots (N, T+1), and variances (N, T+1).
        cfg: HedgeConfig specifying position, costs, rebalancing rule, and skew-delta adjustment.
        mark_vol_paths: Optional (N, T+1) implied vol paths used to mark the option. If None,
            uses constant cfg.entry_iv (sticky-vol Black-Scholes mark) or instantaneous sqrt(v)
            when stochastic vol is present if caller supplies it.
    """
    n_paths, n_cols = sim.spots.shape
    n_steps = n_cols - 1
    T_total = float(sim.times[-1])
    dt = T_total / n_steps
    tc_rate = cfg.tc_bps * 1e-4

    if mark_vol_paths is None:
        mark_vols = np.full_like(sim.spots, cfg.entry_iv)
    else:
        mark_vols = np.asarray(mark_vol_paths, dtype=np.float64)

    final_pnls = np.empty(n_paths, dtype=np.float64)
    tc_costs = np.empty(n_paths, dtype=np.float64)
    rebalance_counts = np.empty(n_paths, dtype=np.float64)
    attr_gamma_theta = np.empty(n_paths, dtype=np.float64)
    attr_vega = np.empty(n_paths, dtype=np.float64)
    attr_vanna_volga = np.empty(n_paths, dtype=np.float64)
    attr_residual = np.empty(n_paths, dtype=np.float64)

    for p in range(n_paths):
        S0 = float(sim.spots[p, 0])
        vol0 = float(mark_vols[p, 0])
        g0 = bs_greeks(S0, cfg.strike, T_total, vol0, r=cfg.r, q=cfg.q, is_call=cfg.is_call)

        # Target underlying hedge shares to neutralize portfolio delta:
        # Portfolio = cfg.position * Option + shares * Spot
        def target_shares(g_cur, spot_cur: float) -> float:
            # Minimum-variance skew-adjusted delta: Delta_MV = Delta_BS + Vega * d(sigma)/dS
            # where d(sigma)/dS = skew_beta / S.
            eff_delta = g_cur.delta + (g_cur.vega * cfg.skew_beta / spot_cur if cfg.skew_beta != 0.0 else 0.0)
            return -cfg.position * eff_delta

        shares = target_shares(g0, S0)
        init_tc = abs(shares) * S0 * tc_rate
        # Self-financing cash account: receive option proceeds (-pos * V0), buy `shares` of spot, pay TC
        cash = -cfg.position * g0.price - shares * S0 - init_tc
        cum_tc = init_tc
        n_rebal = 1

        sum_gt = 0.0
        sum_vega = 0.0
        sum_vv = 0.0
        sum_res = 0.0

        prev_S = S0
        prev_vol = vol0
        prev_g = g0
        prev_mtm = cfg.position * g0.price + shares * S0 + cash  # == -init_tc

        for i in range(1, n_steps + 1):
            S_t = float(sim.spots[p, i])
            vol_t = float(mark_vols[p, i])
            tau_t = max(T_total - float(sim.times[i]), 0.0)

            # Accrue risk-free interest on cash and dividend yield on shares
            cash *= math.exp(cfg.r * dt)
            if cfg.q != 0.0:
                cash += shares * prev_S * (math.exp(cfg.q * dt) - 1.0)

            g_t = bs_greeks(S_t, cfg.strike, tau_t, vol_t, r=cfg.r, q=cfg.q, is_call=cfg.is_call)

            # Exact MTM step PnL BEFORE rebalancing costs at time t
            mtm_before_tc = cfg.position * g_t.price + shares * S_t + cash
            step_pnl_gross = mtm_before_tc - prev_mtm

            # Taylor / Greeks PnL attribution for the step
            dS = S_t - prev_S
            dvol = vol_t - prev_vol
            # Include any unhedged delta mismatch (from discrete bands or skew-delta)
            net_delta = cfg.position * prev_g.delta + shares
            delta_pnl = net_delta * dS
            gamma_theta_pnl = cfg.position * (0.5 * prev_g.gamma * dS * dS + prev_g.theta * dt)
            vega_pnl = cfg.position * (prev_g.vega * dvol)
            vanna_volga_pnl = cfg.position * (
                prev_g.vanna * dS * dvol + 0.5 * prev_g.volga * dvol * dvol
            )
            step_res = step_pnl_gross - (delta_pnl + gamma_theta_pnl + vega_pnl + vanna_volga_pnl)

            sum_gt += gamma_theta_pnl + delta_pnl
            sum_vega += vega_pnl
            sum_vv += vanna_volga_pnl
            sum_res += step_res

            # Rebalancing decision (do not rebalance at final expiry step; settle instead)
            step_tc = 0.0
            if i < n_steps:
                desired = target_shares(g_t, S_t)
                delta_diff = abs(desired - shares)

                should_rebal = False
                if cfg.whalley_wilmott_gamma is not None and tc_rate > 0.0:
                    # Whalley-Wilmott (1997) asymptotic optimal half-band:
                    # H_t = (3/2 * exp(-r*tau) * tc_rate * S * Gamma^2 / risk_aversion)^(1/3)
                    # Scaled by |position|
                    eff_gamma = abs(cfg.position * g_t.gamma)
                    band = (
                        1.5
                        * math.exp(-cfg.r * tau_t)
                        * tc_rate
                        * S_t
                        * (eff_gamma * eff_gamma)
                        / max(cfg.whalley_wilmott_gamma, 1e-12)
                    ) ** (1.0 / 3.0)
                    should_rebal = delta_diff > band
                elif cfg.delta_band is not None:
                    should_rebal = delta_diff > cfg.delta_band
                else:
                    should_rebal = (i % cfg.rebalance_every) == 0

                if should_rebal and delta_diff > 1e-12:
                    d_shares = desired - shares
                    step_tc = abs(d_shares) * S_t * tc_rate
                    cash -= d_shares * S_t + step_tc
                    shares = desired
                    cum_tc += step_tc
                    n_rebal += 1

            prev_mtm = mtm_before_tc - step_tc
            prev_S = S_t
            prev_vol = vol_t
            prev_g = g_t

        # Terminal settlement at expiry: liquidate remaining stock hedge (with TC) and settle option
        final_tc = abs(shares) * prev_S * tc_rate
        cash += shares * prev_S - final_tc
        cum_tc += final_tc
        payoff = max(prev_S - cfg.strike, 0.0) if cfg.is_call else max(cfg.strike - prev_S, 0.0)
        final_pnl = cash + cfg.position * payoff

        final_pnls[p] = final_pnl
        tc_costs[p] = cum_tc
        rebalance_counts[p] = float(n_rebal)
        attr_gamma_theta[p] = sum_gt
        attr_vega[p] = sum_vega
        attr_vanna_volga[p] = sum_vv
        attr_residual[p] = sum_res

    sorted_pnls = np.sort(final_pnls)
    tail_n = max(1, int(0.05 * n_paths))
    cvar95 = float(np.mean(sorted_pnls[:tail_n]))
    mean_pnl = float(np.mean(final_pnls))
    std_pnl = float(np.std(final_pnls, ddof=1)) if n_paths > 1 else 0.0

    summary = HedgeSummary(
        n_paths=n_paths,
        mean_pnl=mean_pnl,
        std_pnl=std_pnl,
        cvar95_pnl=cvar95,
        mean_tc_cost=float(np.mean(tc_costs)),
        mean_rebalances=float(np.mean(rebalance_counts)),
        mean_gamma_theta=float(np.mean(attr_gamma_theta)),
        mean_vega=float(np.mean(attr_vega)),
        mean_vanna_volga=float(np.mean(attr_vanna_volga)),
        mean_residual=float(np.mean(attr_residual)),
        mean_abs_residual=float(np.mean(np.abs(attr_residual))),
        sharpe_like=(mean_pnl / std_pnl) if std_pnl > 1e-12 else 0.0,
    )
    return summary, final_pnls
