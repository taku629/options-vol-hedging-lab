"""Fast 3D Heston-Lewis implied volatility interpolator for true term-structure path repricing."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from optvol.bs import implied_vol
from optvol.heston import HestonParams, heston_call_price


class HestonTermStructureSurface:
    """Precomputed (tau, v_t, log_moneyness) -> exact Heston implied volatility lookup table.

    Allows dynamic hedging simulators to mark options using true Heston term-structure IVs
    (incorporating variance mean reversion kappa toward theta) instead of naive instantaneous sqrt(v_t).
    """

    def __init__(
        self,
        base_params: HestonParams,
        r: float = 0.0,
        q: float = 0.0,
        tau_grid: np.ndarray | None = None,
        var_grid: np.ndarray | None = None,
        k_grid: np.ndarray | None = None,
    ) -> None:
        self.base_params = base_params
        self.r = r
        self.q = q
        self.tau_grid = (
            np.asarray(tau_grid, dtype=np.float64)
            if tau_grid is not None
            else np.array([2.0 / 365.0, 7.0 / 365.0, 15.0 / 365.0, 30.0 / 365.0], dtype=np.float64)
        )
        self.var_grid = (
            np.asarray(var_grid, dtype=np.float64)
            if var_grid is not None
            else np.array([0.008, 0.020, 0.040, 0.070, 0.120, 0.200], dtype=np.float64)
        )
        self.k_grid = (
            np.asarray(k_grid, dtype=np.float64)
            if k_grid is not None
            else np.linspace(-0.18, 0.18, 13)
        )

        nt, nv, nk = len(self.tau_grid), len(self.var_grid), len(self.k_grid)
        iv_cube = np.empty((nt, nv, nk), dtype=np.float64)
        spot_ref = 100.0

        for it, tau in enumerate(self.tau_grid):
            fwd = spot_ref * math.exp((r - q) * float(tau))
            for iv_i, v_cur in enumerate(self.var_grid):
                p_cur = HestonParams(
                    v0=float(v_cur),
                    kappa=base_params.kappa,
                    theta=base_params.theta,
                    xi=base_params.xi,
                    rho=base_params.rho,
                )
                for ik, k_val in enumerate(self.k_grid):
                    K = fwd * math.exp(float(k_val))
                    c = heston_call_price(spot_ref, K, float(tau), p_cur, r=r, q=q)
                    try:
                        iv_cube[it, iv_i, ik] = implied_vol(c, spot_ref, K, float(tau), r=r, q=q, is_call=True)
                    except ValueError:
                        # Deep wing fallback: instantaneous vol adjusted by mean reversion
                        v_avg = base_params.theta + (float(v_cur) - base_params.theta) * (
                            (1.0 - math.exp(-base_params.kappa * float(tau)))
                            / max(base_params.kappa * float(tau), 1e-8)
                        )
                        iv_cube[it, iv_i, ik] = math.sqrt(max(v_avg, 1e-6))

        self._interp = RegularGridInterpolator(
            (self.tau_grid, self.var_grid, self.k_grid),
            iv_cube,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

    def mark_paths(
        self,
        spots: np.ndarray,
        variances: np.ndarray,
        times: np.ndarray,
        strike: float,
    ) -> np.ndarray:
        """Evaluate true Heston implied volatility matrix (n_paths, n_steps+1) along simulated paths."""
        T_total = float(times[-1])
        n_paths, n_cols = spots.shape
        out = np.empty((n_paths, n_cols), dtype=np.float64)

        for i in range(n_cols):
            tau = max(T_total - float(times[i]), float(self.tau_grid[0]))
            fwd = spots[:, i] * math.exp((self.r - self.q) * tau)
            k = np.clip(np.log(strike / fwd), float(self.k_grid[0]), float(self.k_grid[-1]))
            v = np.clip(variances[:, i], float(self.var_grid[0]), float(self.var_grid[-1]))
            pts = np.column_stack([np.full(n_paths, tau), v, k])
            out[:, i] = np.clip(self._interp(pts), 0.02, 2.0)

        return out
