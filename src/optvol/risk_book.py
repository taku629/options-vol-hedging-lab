"""Options Market-Maker portfolio book & 2D Spot x Vol stress risk ladder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optvol.bs import Greeks, bs_greeks


@dataclass(frozen=True)
class OptionLeg:
    strike: float
    tau: float
    is_call: bool
    qty: float          # +long, -short
    base_iv: float      # Base implied vol at reference spot/vol
    skew_beta: float = -0.35  # Sticky-delta spot-vol coupling d(iv)/d(ln S)


@dataclass(frozen=True)
class PortfolioBook:
    legs: tuple[OptionLeg, ...]
    underlying_shares: float = 0.0
    r: float = 0.0
    q: float = 0.0

    def evaluate(self, spot: float, ref_spot: float, vol_shift: float = 0.0) -> Greeks:
        """Compute exact portfolio value and aggregated 1st/2nd-order Greeks."""
        log_move = np.log(spot / ref_spot)
        total_price = self.underlying_shares * spot
        total_delta = self.underlying_shares
        total_gamma = 0.0
        total_vega = 0.0
        total_theta = 0.0
        total_rho = 0.0
        total_vanna = 0.0
        total_volga = 0.0
        total_charm = 0.0

        for leg in self.legs:
            iv = max(0.02, leg.base_iv + vol_shift + leg.skew_beta * float(log_move))
            g = bs_greeks(spot, leg.strike, leg.tau, iv, r=self.r, q=self.q, is_call=leg.is_call)
            total_price += leg.qty * g.price
            total_delta += leg.qty * g.delta
            total_gamma += leg.qty * g.gamma
            total_vega += leg.qty * g.vega
            total_theta += leg.qty * g.theta
            total_rho += leg.qty * g.rho
            total_vanna += leg.qty * g.vanna
            total_volga += leg.qty * g.volga
            total_charm += leg.qty * g.charm

        return Greeks(
            price=total_price,
            delta=total_delta,
            gamma=total_gamma,
            vega=total_vega,
            theta=total_theta,
            rho=total_rho,
            vanna=total_vanna,
            volga=total_volga,
            charm=total_charm,
        )

    def delta_neutralized(self, spot: float) -> PortfolioBook:
        """Return a copy with underlying shares adjusted so portfolio is delta-neutral at spot."""
        g = self.evaluate(spot, ref_spot=spot, vol_shift=0.0)
        return PortfolioBook(
            legs=self.legs,
            underlying_shares=self.underlying_shares - g.delta,
            r=self.r,
            q=self.q,
        )


@dataclass(frozen=True)
class SpotVolLadder:
    spot_shocks_pct: np.ndarray  # e.g. [-15, -10, -5, 0, +5, +10, +15]
    vol_shocks_pts: np.ndarray   # e.g. [-8, -4, 0, +4, +8] (in vol points)
    pnl_grid: np.ndarray         # shape (len(vol_shocks), len(spot_shocks))
    delta_grid: np.ndarray
    gamma_grid: np.ndarray
    vega_grid: np.ndarray
    base_greeks: Greeks


def compute_spot_vol_ladder(
    book: PortfolioBook,
    ref_spot: float,
    spot_shocks_pct: list[float] | None = None,
    vol_shocks_pts: list[float] | None = None,
) -> SpotVolLadder:
    """Compute desk-standard 2D Spot x Vol stress matrix for an options inventory book."""
    s_shocks = np.asarray(
        spot_shocks_pct if spot_shocks_pct is not None else [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0],
        dtype=np.float64,
    )
    v_shocks = np.asarray(
        vol_shocks_pts if vol_shocks_pts is not None else [-8.0, -4.0, 0.0, 4.0, 8.0],
        dtype=np.float64,
    )

    base = book.evaluate(ref_spot, ref_spot=ref_spot, vol_shift=0.0)
    nv, ns = len(v_shocks), len(s_shocks)
    pnl = np.empty((nv, ns), dtype=np.float64)
    delta = np.empty((nv, ns), dtype=np.float64)
    gamma = np.empty((nv, ns), dtype=np.float64)
    vega = np.empty((nv, ns), dtype=np.float64)

    for iv_idx, dv_pts in enumerate(v_shocks):
        for is_idx, ds_pct in enumerate(s_shocks):
            s_cur = ref_spot * (1.0 + ds_pct * 0.01)
            g = book.evaluate(s_cur, ref_spot=ref_spot, vol_shift=dv_pts * 0.01)
            pnl[iv_idx, is_idx] = g.price - base.price
            delta[iv_idx, is_idx] = g.delta
            gamma[iv_idx, is_idx] = g.gamma
            vega[iv_idx, is_idx] = g.vega

    return SpotVolLadder(
        spot_shocks_pct=s_shocks,
        vol_shocks_pts=v_shocks,
        pnl_grid=pnl,
        delta_grid=delta,
        gamma_grid=gamma,
        vega_grid=vega,
        base_greeks=base,
    )
