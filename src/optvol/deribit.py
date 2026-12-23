"""Deribit public options chain ingestion adapter (no API key required) with offline JSON loader."""

from __future__ import annotations

import datetime as dt
import json
import math
import urllib.request
from pathlib import Path

import numpy as np


DERIBIT_PUBLIC_URL = (
    "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
    "?currency={currency}&kind=option"
)


def parse_deribit_instrument(name: str) -> tuple[str, dt.datetime, float, bool] | None:
    """Parse Deribit instrument name like 'BTC-28MAR26-90000-C'."""
    parts = name.split("-")
    if len(parts) != 4:
        return None
    ccy, exp_str, strike_str, opt_type = parts
    try:
        expiry = dt.datetime.strptime(exp_str, "%d%b%y").replace(
            hour=8, minute=0, tzinfo=dt.timezone.utc
        )
        strike = float(strike_str)
    except ValueError:
        return None
    is_call = opt_type.upper() == "C"
    return ccy, expiry, strike, is_call


def parse_deribit_summaries(
    summaries: list[dict],
    as_of: dt.datetime,
    min_tau_days: float = 3.0,
    max_rel_spread: float = 0.25,
    min_strikes_per_slice: int = 5,
) -> list[dict]:
    """Clean raw Deribit book summary records into maturity slices ready for SVI/SSVI calibration."""
    grouped: dict[int, list[dict]] = {}
    for row in summaries:
        parsed = parse_deribit_instrument(str(row.get("instrument_name", "")))
        if parsed is None:
            continue
        _, expiry, strike, is_call = parsed
        tau_days = (expiry - as_of).total_seconds() / 86400.0
        if tau_days < min_tau_days:
            continue

        bid = row.get("bid_price")
        ask = row.get("ask_price")
        mark_iv = row.get("mark_iv")
        fwd = row.get("underlying_price")
        if not bid or not ask or not mark_iv or not fwd or bid <= 0 or ask <= 0:
            continue

        mid = 0.5 * (float(bid) + float(ask))
        if (float(ask) - float(bid)) / mid > max_rel_spread:
            continue

        # Use OTM options for cleanest liquidity (puts for K < F, calls for K >= F)
        if (strike < float(fwd) and is_call) or (strike >= float(fwd) and not is_call):
            continue

        day_bucket = int(round(tau_days))
        grouped.setdefault(day_bucket, []).append(
            {
                "tau": tau_days / 365.0,
                "forward": float(fwd),
                "strike": strike,
                "iv": float(mark_iv) / 100.0,
                "k": math.log(strike / float(fwd)),
            }
        )

    slices = []
    for day_bucket in sorted(grouped):
        pts = sorted(grouped[day_bucket], key=lambda x: x["strike"])
        if len(pts) < min_strikes_per_slice:
            continue
        slices.append(
            {
                "days": day_bucket,
                "tau": float(np.mean([p["tau"] for p in pts])),
                "forward": float(np.median([p["forward"] for p in pts])),
                "strikes": np.asarray([p["strike"] for p in pts], dtype=np.float64),
                "log_moneyness": np.asarray([p["k"] for p in pts], dtype=np.float64),
                "ivs": np.asarray([p["iv"] for p in pts], dtype=np.float64),
            }
        )
    return slices


def fetch_deribit_chain(
    currency: str = "BTC",
    timeout_sec: float = 10.0,
    save_raw_path: Path | None = None,
) -> list[dict]:
    """Fetch a live public Deribit options chain snapshot (no credentials needed)."""
    url = DERIBIT_PUBLIC_URL.format(currency=currency.upper())
    req = urllib.request.Request(url, headers={"User-Agent": "options-vol-hedging-lab/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    summaries = payload.get("result", [])
    if save_raw_path is not None:
        save_raw_path.parent.mkdir(parents=True, exist_ok=True)
        save_raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return parse_deribit_summaries(summaries, as_of=dt.datetime.now(dt.timezone.utc))


def load_deribit_snapshot(path: Path, as_of: dt.datetime) -> list[dict]:
    """Load and clean an offline saved Deribit JSON snapshot."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    summaries = payload.get("result", payload if isinstance(payload, list) else [])
    return parse_deribit_summaries(summaries, as_of=as_of)
