#!/usr/bin/env python3
"""Generate 5 crisp SVG figures from docs/results/study_results.json (zero dependencies)."""

from __future__ import annotations

import json
from pathlib import Path


def plot_smile_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 400
    ml, mr, mt, mb = 72, 30, 68, 56
    pw, ph = width - ml - mr, height - mt - mb

    sl = data["exp1_surface"]["slices"][0]
    ks = sl["k"]
    mkt = [v * 100.0 for v in sl["mkt_iv"]]
    svi = [v * 100.0 for v in sl["svi_iv"]]
    sabr = [v * 100.0 for v in sl["sabr_iv"]]

    x_min, x_max = min(ks), max(ks)
    y_min = min(min(mkt), min(svi), min(sabr)) - 0.6
    y_max = max(max(mkt), max(svi), max(sabr)) + 0.6

    def sx(x: float) -> float:
        return ml + pw * (x - x_min) / (x_max - x_min)

    def sy(y: float) -> float:
        return mt + ph * (1.0 - (y - y_min) / (y_max - y_min))

    def polyline(xs: list[float], ys: list[float], color: str, dash: str = "") -> str:
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{da} points="{pts}"/>'

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#1f2937}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.a{font-size:11px;fill:#4b5563}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="28" class="t">30-Day Heston Implied Volatility Smile: SVI vs Hagan SABR</text>',
        f'<text x="{ml}" y="47" class="s">SVI RMSE = {sl["svi_rmse_bps"]:.2f} vol bps | SABR RMSE = {sl["sabr_rmse_bps"]:.2f} vol bps | Butterfly &amp; Calendar Arbitrage Free</text>',
    ]
    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5.0
        y = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="a">{yv:.1f}%</text>')
    for xv in [-0.25, -0.15, -0.05, 0.0, 0.05, 0.15, 0.20]:
        x = sx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#f3f4f6"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="a">{xv:+.2f}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="a">Log-Moneyness k = ln(K / F)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" transform="rotate(-90 18 {mt + ph / 2:.1f})" text-anchor="middle" class="a">Implied Volatility (%)</text>')
    lines.append(polyline(ks, sabr, "#f97316", "6,4"))
    lines.append(polyline(ks, svi, "#2563eb"))
    for x, y in zip(ks, mkt):
        lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.6" fill="#111827"/>')

    lx = width - 265
    lines.append(f'<circle cx="{lx}" cy="24" r="4" fill="#111827"/><text x="{lx + 10}" y="28" class="a">Heston Exact (Lewis)</text>')
    lines.append(f'<line x1="{lx - 6}" y1="42" x2="{lx + 8}" y2="42" stroke="#2563eb" stroke-width="2.5"/><text x="{lx + 14}" y="46" class="a">Constrained SVI</text>')
    lines.append(f'<line x1="{lx + 115}" y1="42" x2="{lx + 131}" y2="42" stroke="#f97316" stroke-width="2.5" stroke-dasharray="5,3"/><text x="{lx + 137}" y="46" class="a">Hagan SABR</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_dupire_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 400
    ml, mr, mt, mb = 72, 30, 68, 56
    pw, ph = width - ml - mr, height - mt - mb

    e5 = data["exp5_ssvi_local_vol"]
    ks = e5["k_grid"]
    iv90 = [v * 100.0 for v in e5["iv_90d"]]
    lv90 = [v * 100.0 for v in e5["lv_90d"]]
    iv30 = [v * 100.0 for v in e5["iv_30d"]]
    lv30 = [v * 100.0 for v in e5["lv_30d"]]

    x_min, x_max = min(ks), max(ks)
    y_min = min(min(iv90), min(lv90), min(iv30), min(lv30)) - 1.0
    y_max = max(max(iv90), max(lv90), max(iv30), max(lv30)) + 1.0

    def sx(x: float) -> float:
        return ml + pw * (x - x_min) / (x_max - x_min)

    def sy(y: float) -> float:
        return mt + ph * (1.0 - (y - y_min) / (y_max - y_min))

    def polyline(xs: list[float], ys: list[float], color: str, dash: str = "") -> str:
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{da} points="{pts}"/>'

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#1f2937}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.a{font-size:11px;fill:#4b5563}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="28" class="t">Global SSVI Implied Vol vs Dupire Local Volatility (sigma_loc^2 = dw/dT / g(k))</text>',
        f'<text x="{ml}" y="47" class="s">90d ATM Local/Implied Skew Ratio = {e5["skew_ratio_90d"]:.2f}x | Strictly Positive Across Entire (k, T) Grid</text>',
    ]
    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5.0
        y = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="a">{yv:.1f}%</text>')
    for xv in [-0.20, -0.10, 0.0, 0.10, 0.16]:
        x = sx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#f3f4f6"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="a">{xv:+.2f}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="a">Log-Moneyness k = ln(K / F)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" transform="rotate(-90 18 {mt + ph / 2:.1f})" text-anchor="middle" class="a">Annualized Volatility (%)</text>')

    lines.append(polyline(ks, iv90, "#2563eb"))
    lines.append(polyline(ks, lv90, "#dc2626"))
    lines.append(polyline(ks, iv30, "#93c5fd", "5,4"))
    lines.append(polyline(ks, lv30, "#fca5a5", "5,4"))

    lx = width - 290
    lines.append(f'<line x1="{lx}" y1="24" x2="{lx + 18}" y2="24" stroke="#2563eb" stroke-width="2.5"/><text x="{lx + 24}" y="28" class="a">90d Implied Vol</text>')
    lines.append(f'<line x1="{lx + 135}" y1="24" x2="{lx + 153}" y2="24" stroke="#dc2626" stroke-width="2.5"/><text x="{lx + 159}" y="28" class="a">90d Dupire Local Vol</text>')
    lines.append(f'<line x1="{lx}" y1="42" x2="{lx + 18}" y2="42" stroke="#93c5fd" stroke-width="2.5" stroke-dasharray="5,3"/><text x="{lx + 24}" y="46" class="a">30d Implied Vol</text>')
    lines.append(f'<line x1="{lx + 135}" y1="42" x2="{lx + 153}" y2="42" stroke="#fca5a5" stroke-width="2.5" stroke-dasharray="5,3"/><text x="{lx + 159}" y="46" class="a">30d Dupire Local Vol</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_frontier_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 420
    ml, mr, mt, mb = 78, 36, 70, 58
    pw, ph = width - ml - mr, height - mt - mb

    rows = data["exp3_frontier"]
    xs = [r["mean_tc_cost"] for r in rows]
    ys = [r["std_pnl"] for r in rows]
    x_min, x_max = 0.0, max(xs) * 1.15
    y_min, y_max = min(ys) * 0.90, max(ys) * 1.08

    def sx(x: float) -> float:
        return ml + pw * (x - x_min) / (x_max - x_min)

    def sy(y: float) -> float:
        return mt + ph * (1.0 - (y - y_min) / (y_max - y_min))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#1f2937}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.a{font-size:11px;fill:#4b5563}.lbl{font-size:10.5px;font-weight:600}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="28" class="t">Hedging Cost vs Risk Frontier (Heston, 5 bps Transaction Cost)</text>',
        f'<text x="{ml}" y="47" class="s">Move-based Delta Bands &amp; Whalley-Wilmott dominate fixed time-based rebalancing (lower-left is better)</text>',
    ]
    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5.0
        y = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="a">${yv:.2f}</text>')
    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5.0
        x = sx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#f3f4f6"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="a">${xv:.2f}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="a">Mean Transaction Cost ($ per 1 option)</text>')
    lines.append(f'<text x="20" y="{mt + ph / 2:.1f}" transform="rotate(-90 20 {mt + ph / 2:.1f})" text-anchor="middle" class="a">Hedging PnL Std Dev ($)</text>')

    color_map = {"Time": "#94a3b8", "Band": "#2563eb", "Whalley": "#059669"}
    for r in rows:
        name = r["strategy"]
        key = "Time" if name.startswith("Time") else ("Band" if name.startswith("Band") else "Whalley")
        col = color_map[key]
        x, y = sx(r["mean_tc_cost"]), sy(r["std_pnl"])
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        short = name.replace("Time: ", "").replace("Band: ", "").replace("Whalley-Wilmott ", "WW ")
        dx = 8 if x < width - 190 else -8
        anchor = "start" if dx > 0 else "end"
        lines.append(f'<text x="{x + dx:.1f}" y="{y + 3:.1f}" text-anchor="{anchor}" class="lbl" fill="{col}">{short}</text>')

    lx = width - 295
    lines.append(f'<circle cx="{lx}" cy="24" r="4.5" fill="#94a3b8"/><text x="{lx + 9}" y="28" class="a">Time-based</text>')
    lines.append(f'<circle cx="{lx + 85}" cy="24" r="4.5" fill="#2563eb"/><text x="{lx + 94}" y="28" class="a">Delta Band</text>')
    lines.append(f'<circle cx="{lx + 170}" cy="24" r="4.5" fill="#059669"/><text x="{lx + 179}" y="28" class="a">Whalley-Wilmott</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_skew_delta_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 390
    ml, mr, mt, mb = 78, 36, 70, 62
    pw, ph = width - ml - mr, height - mt - mb

    rows = data["exp4_skew_delta"]
    labels = [f"{r['skew_beta']:+.2f}" for r in rows]
    stds = [r["std_pnl"] for r in rows]
    max_v = max(stds) * 1.18
    n = len(rows)
    gw = pw / n
    bw = min(56.0, gw * 0.52)

    def sy(v: float) -> float:
        return mt + ph * (1.0 - v / max_v)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#1f2937}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.a{font-size:11px;fill:#4b5563}.v{font-size:11.5px;font-weight:700}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="28" class="t">Black-Scholes Delta vs Minimum-Variance Skew Delta (Heston, rho = -0.70)</text>',
        f'<text x="{ml}" y="47" class="s">Delta_MV = Delta_BS + Vega * (skew_beta / S) | Lower Hedging PnL Std Dev is better</text>',
    ]
    for i in range(6):
        yv = max_v * i / 5.0
        y = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="a">${yv:.2f}</text>')

    best_idx = min(range(n), key=lambda i: stds[i])
    for i, (lbl, val) in enumerate(zip(labels, stds)):
        cx = ml + gw * (i + 0.5)
        y = sy(val)
        col = "#059669" if i == best_idx else ("#94a3b8" if i == 0 else "#2563eb")
        lines.append(f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{mt + ph - y:.1f}" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle" class="v" fill="{col}">${val:.3f}</text>')
        tag = "BS (0.00)" if i == 0 else lbl
        lines.append(f'<text x="{cx:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="a">{tag}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="a">Skew-Delta Adjustment Slope: skew_beta = d(sigma)/d(ln S)</text>')
    lines.append(f'<text x="20" y="{mt + ph / 2:.1f}" transform="rotate(-90 20 {mt + ph / 2:.1f})" text-anchor="middle" class="a">Hedging PnL Std Dev ($)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_spot_vol_heatmap_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 380
    ml, mr, mt, mb = 105, 30, 82, 48
    e7 = data["exp7_risk_ladder"]
    s_shocks = e7["spot_shocks_pct"]
    v_shocks = e7["vol_shocks_pts"]
    pnl = e7["pnl_grid"]
    delta = e7["delta_grid"]

    nv, ns = len(v_shocks), len(s_shocks)
    cw = (width - ml - mr) / ns
    ch = (height - mt - mb) / nv
    max_abs = max(abs(x) for row in pnl for x in row) or 1.0

    def cell_color(val: float) -> str:
        t = min(abs(val) / max_abs, 1.0)
        if val >= 0:
            r = int(245 - 165 * t)
            g = int(252 - 55 * t)
            b = int(245 - 155 * t)
        else:
            r = int(254 - 20 * t)
            g = int(242 - 150 * t)
            b = int(242 - 150 * t)
        return f"rgb({r},{g},{b})"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#111827}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.h{font-size:11.5px;font-weight:700;fill:#374151}.v{font-size:11.5px;font-weight:700}.d{font-size:9.5px;fill:#374151}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="24" y="28" class="t">Options MM 2D Spot x Vol Risk Stress Matrix (MTM PnL &amp; Net Delta)</text>',
        f'<text x="24" y="47" class="s">Delta-Neutral Book: Short 10x 30d 95P/105C Strangle + Long 10x 60d 85P/115C Wings (sticky-delta skew)</text>',
    ]

    for j, ds in enumerate(s_shocks):
        cx = ml + (j + 0.5) * cw
        lines.append(f'<text x="{cx:.1f}" y="{mt - 10}" text-anchor="middle" class="h">Spot {ds:+.0f}%</text>')

    for i, dv in enumerate(v_shocks):
        cy = mt + (i + 0.5) * ch
        lines.append(f'<text x="{ml - 10}" y="{cy + 4:.1f}" text-anchor="end" class="h">Vol {dv:+.0f}v</text>')
        for j in range(ns):
            x = ml + j * cw
            y = mt + i * ch
            v = pnl[i][j]
            d = delta[i][j]
            lines.append(f'<rect x="{x + 1.5:.1f}" y="{y + 1.5:.1f}" width="{cw - 3:.1f}" height="{ch - 3:.1f}" fill="{cell_color(v)}" rx="4" stroke="#e5e7eb"/>')
            lines.append(f'<text x="{x + cw / 2:.1f}" y="{y + ch / 2 - 2:.1f}" text-anchor="middle" class="v">{v:+.1f}</text>')
            lines.append(f'<text x="{x + cw / 2:.1f}" y="{y + ch / 2 + 13:.1f}" text-anchor="middle" class="d">d={d:+.1f}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    res_path = Path("docs/results/study_results.json")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    out_dir = res_path.parent
    plot_smile_svg(data, out_dir / "svi_vs_sabr_smile.svg")
    plot_dupire_svg(data, out_dir / "dupire_local_vol.svg")
    plot_frontier_svg(data, out_dir / "hedging_frontier.svg")
    plot_skew_delta_svg(data, out_dir / "skew_delta_var.svg")
    plot_spot_vol_heatmap_svg(data, out_dir / "spot_vol_heatmap.svg")
    print("Generated 5 SVG charts in", out_dir)


if __name__ == "__main__":
    main()
