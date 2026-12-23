"""Gatheral-Jacquier (2014) Global SSVI surface calibration & Dupire (1994) Local Volatility."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SSVIParams:
    """Global Surface SVI (power-law mixing phi(theta) = eta / (theta^gamma * (1 + theta)^(1-gamma))).

    Theorem 4.2 (Gatheral & Jacquier, 2014):
      If 0 < gamma <= 0.5, eta * (1 + |rho|) <= 2, and theta(T) is strictly increasing,
      the entire (k, T) surface is guaranteed free of BOTH butterfly and calendar arbitrage.
    """

    rho: float
    eta: float
    gamma: float
    taus: tuple[float, ...]
    thetas: tuple[float, ...]

    @property
    def gj_butterfly_bound(self) -> float:
        """Sufficient Gatheral-Jacquier condition: eta * (1 + |rho|) <= 2."""
        return self.eta * (1.0 + abs(self.rho))

    @property
    def is_theoretically_arbitrage_free(self) -> bool:
        thetas_inc = all(self.thetas[i + 1] > self.thetas[i] for i in range(len(self.thetas) - 1))
        return (
            thetas_inc
            and 0.0 < self.gamma <= 0.5
            and -1.0 < self.rho < 1.0
            and self.eta > 0.0
            and self.gj_butterfly_bound <= 2.0 + 1e-9
        )

    def phi(self, theta: np.ndarray | float) -> np.ndarray | float:
        t = np.maximum(theta, 1e-12)
        return self.eta / ((t ** self.gamma) * ((1.0 + t) ** (1.0 - self.gamma)))

    def total_variance_at_theta(self, k: np.ndarray, theta: float) -> np.ndarray:
        kk = np.asarray(k, dtype=np.float64)
        ph = float(self.phi(theta))
        x = ph * kk
        return 0.5 * theta * (1.0 + self.rho * x + np.sqrt((x + self.rho) ** 2 + (1.0 - self.rho * self.rho)))

    def butterfly_g_at_theta(self, k: np.ndarray, theta: float) -> np.ndarray:
        """Exact analytical Gatheral-Jacquier butterfly density g(k) at ATM total variance theta."""
        kk = np.asarray(k, dtype=np.float64)
        ph = float(self.phi(theta))
        x = ph * kk
        rad = np.sqrt((x + self.rho) ** 2 + (1.0 - self.rho * self.rho))
        w = 0.5 * theta * (1.0 + self.rho * x + rad)
        wp = 0.5 * theta * ph * (self.rho + (x + self.rho) / rad)
        wpp = 0.5 * theta * ph * ph * (1.0 - self.rho * self.rho) / (rad ** 3)

        w_safe = np.maximum(w, 1e-12)
        return (1.0 - (kk * wp) / (2.0 * w_safe)) ** 2 - 0.25 * (wp * wp) * (1.0 / w_safe + 0.25) + 0.5 * wpp

    def theta_of_tau(self, tau: np.ndarray | float) -> np.ndarray:
        """Monotone PCHIP interpolation of ATM total variance theta(T) with theta(0)=0."""
        t_knots = np.array([0.0, *self.taus], dtype=np.float64)
        th_knots = np.array([0.0, *self.thetas], dtype=np.float64)
        interp = PchipInterpolator(t_knots, th_knots, extrapolate=True)
        return np.maximum(interp(tau), 1e-10)

    def implied_vol(self, k: np.ndarray, tau: float) -> np.ndarray:
        th = float(self.theta_of_tau(tau))
        w = np.maximum(self.total_variance_at_theta(k, th), 1e-12)
        return np.sqrt(w / tau)


def calibrate_ssvi(slices: list[dict]) -> tuple[SSVIParams, dict[int, float]]:
    """Jointly calibrate Global SSVI across all maturities while enforcing Theorem 4.2 bounds.

    Returns (SSVIParams, {days: iv_rmse_vol_units}).
    """
    ordered = sorted(slices, key=lambda s: float(s["tau"]))
    taus = [float(s["tau"]) for s in ordered]
    m = len(ordered)

    # Initial ATM total variances from market slices
    init_thetas = []
    for s in ordered:
        k_arr = np.asarray(s["log_moneyness"], dtype=np.float64)
        iv_arr = np.asarray(s["ivs"], dtype=np.float64)
        iv_atm = float(np.interp(0.0, k_arr, iv_arr))
        init_thetas.append(max(iv_atm * iv_atm * float(s["tau"]), 1e-5))

    # Parameterize thetas via positive increments d_theta_0, d_theta_1, ... so theta_t is strictly increasing
    init_dth = [init_thetas[0]] + [
        max(init_thetas[i] - init_thetas[i - 1], 1e-5) for i in range(1, m)
    ]

    # Optimization vector: [rho, eta_frac, gamma, dth_0, ..., dth_{m-1}]
    # where eta = eta_frac * (2.0 / (1 + |rho|)), guaranteeing eta*(1+|rho|) <= 1.98!
    x0 = np.array([-0.6, 0.55, 0.45, *init_dth], dtype=np.float64)
    lb = np.array([-0.98, 0.02, 0.05, *([1e-6] * m)], dtype=np.float64)
    ub = np.array([0.98, 0.99, 0.50, *([2.0] * m)], dtype=np.float64)

    def unpack(x: np.ndarray) -> SSVIParams:
        rho = float(x[0])
        eta_frac = float(x[1])
        gamma = float(x[2])
        eta = eta_frac * (1.98 / (1.0 + abs(rho)))
        thetas = tuple(float(v) for v in np.cumsum(x[3:]))
        return SSVIParams(rho=rho, eta=eta, gamma=gamma, taus=tuple(taus), thetas=thetas)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = unpack(x)
        res_list = []
        for idx, s in enumerate(ordered):
            k_arr = np.asarray(s["log_moneyness"], dtype=np.float64)
            mkt_iv = np.asarray(s["ivs"], dtype=np.float64)
            w_fit = p.total_variance_at_theta(k_arr, p.thetas[idx])
            iv_fit = np.sqrt(np.maximum(w_fit, 1e-12) / p.taus[idx])
            res_list.append(iv_fit - mkt_iv)
        return np.concatenate(res_list)

    sol = least_squares(residuals, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), max_nfev=2500)
    params = unpack(sol.x)

    rmses: dict[int, float] = {}
    for idx, s in enumerate(ordered):
        k_arr = np.asarray(s["log_moneyness"], dtype=np.float64)
        mkt_iv = np.asarray(s["ivs"], dtype=np.float64)
        w_fit = params.total_variance_at_theta(k_arr, params.thetas[idx])
        iv_fit = np.sqrt(np.maximum(w_fit, 1e-12) / params.taus[idx])
        rmses[int(round(params.taus[idx] * 365))] = float(np.sqrt(np.mean((iv_fit - mkt_iv) ** 2)))

    return params, rmses


@dataclass(frozen=True)
class LocalVolSurface:
    taus: np.ndarray          # shape (M,)
    k_grid: np.ndarray        # shape (N,)
    implied_vol: np.ndarray   # shape (M, N)
    local_vol: np.ndarray     # shape (M, N)
    dw_dt: np.ndarray         # shape (M, N)
    butterfly_g: np.ndarray   # shape (M, N)

    @property
    def is_strictly_positive(self) -> bool:
        return bool(np.all(self.dw_dt > 0.0) and np.all(self.butterfly_g > 0.0) and np.all(np.isfinite(self.local_vol)))


def extract_dupire_local_vol(
    ssvi: SSVIParams,
    taus: np.ndarray,
    k_grid: np.ndarray,
    eps_t: float = 1e-4,
) -> LocalVolSurface:
    """Extract Dupire (1994) local volatility surface from calibrated SSVI:

        sigma_loc^2(k, T) = (dw/dT) / g(k, T)

    where dw/dT >= 0 is calendar-arbitrage-free total variance growth and
    g(k, T) >= 0 is the Gatheral-Jacquier butterfly density.
    """
    tau_arr = np.asarray(taus, dtype=np.float64)
    k_arr = np.asarray(k_grid, dtype=np.float64)
    M, N = len(tau_arr), len(k_arr)

    iv_mat = np.empty((M, N), dtype=np.float64)
    lv_mat = np.empty((M, N), dtype=np.float64)
    dw_mat = np.empty((M, N), dtype=np.float64)
    g_mat = np.empty((M, N), dtype=np.float64)

    for i, tau in enumerate(tau_arr):
        dt = min(eps_t, 0.25 * tau)
        th_mid = float(ssvi.theta_of_tau(tau))
        th_up = float(ssvi.theta_of_tau(tau + dt))
        th_dn = float(ssvi.theta_of_tau(max(tau - dt, 1e-6)))

        w_mid = ssvi.total_variance_at_theta(k_arr, th_mid)
        w_up = ssvi.total_variance_at_theta(k_arr, th_up)
        w_dn = ssvi.total_variance_at_theta(k_arr, th_dn)
        dw_dt = (w_up - w_dn) / (2.0 * dt)
        g = ssvi.butterfly_g_at_theta(k_arr, th_mid)

        local_var = np.where((dw_dt > 0.0) & (g > 1e-10), dw_dt / np.maximum(g, 1e-10), np.nan)
        iv_mat[i, :] = np.sqrt(np.maximum(w_mid, 1e-12) / tau)
        lv_mat[i, :] = np.sqrt(local_var)
        dw_mat[i, :] = dw_dt
        g_mat[i, :] = g

    return LocalVolSurface(
        taus=tau_arr,
        k_grid=k_arr,
        implied_vol=iv_mat,
        local_vol=lv_mat,
        dw_dt=dw_mat,
        butterfly_g=g_mat,
    )
