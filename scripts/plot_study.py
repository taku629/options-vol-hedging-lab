#!/usr/bin/env python3
"""Generate crisp SVG figures from docs/results/study_results.json (zero dependencies)."""

from __future__ import annotations

import json
from pathlib import Path


def plot_smile_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 400
    ml, mr, mt, mb = 72, 30, 68, 56
    pw, ph = width - ml - mr, height - mt - mb

    sl = data["exp1_surface"]["slices"][0]  # 30-day steepest skew slice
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

    # Legend
    lx = width - 265
    lines.append(f'<circle cx="{lx}" cy="24" r="4" fill="#111827"/><text x="{lx + 10}" y="28" class="a">Heston Exact (Lewis)</text>')
    lines.append(f'<line x1="{lx - 6}" y1="42" x2="{lx + 8}" y2="42" stroke="#2563eb" stroke-width="2.5"/><text x="{lx + 14}" y="46" class="a">Constrained SVI</text>')
    lines.append(f'<line x1="{lx + 115}" y1="42" x2="{lx + 131}" y2="42" stroke="#f97316" stroke-width="2.5" stroke-dasharray="5,3"/><text x="{lx + 137}" y="46" class="a">Hagan SABR</text>')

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

    # Legend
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


def main() -> None:
    res_path = Path("docs/results/study_results.json")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    out_dir = res_path.parent
    plot_smile_svg(data, out_dir / "svi_vs_sabr_smile.svg")
    plot_frontier_svg(data, out_dir / "hedging_frontier.svg")
    plot_skew_delta_svg(data, out_dir / "skew_delta_var.svg")
    print("Generated 3 SVG charts in", out_dir)


if __name__ == "__main__":
    main()
