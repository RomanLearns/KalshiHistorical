"""
Smoke test for kalshi_btc_plot.py: generates a synthetic long-format DataFrame
that's realistic enough to exercise all four plot types, then runs each.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from kalshi_btc_plot import (
    split_long,
    build_market_meta,
    plot_per_market,
    plot_calibration,
    plot_drift,
    plot_resolution_over_time,
)


def make_synthetic_long_df(n_markets: int = 80, seed: int = 7) -> pd.DataFrame:
    """One market every 15 min. Trades drift toward the eventual outcome."""
    rng = np.random.default_rng(seed)
    rows = []
    base_open = 1_770_000_000  # arbitrary epoch in late 2025
    for i in range(n_markets):
        open_ts = base_open + i * 900
        close_ts = open_ts + 900
        ticker = f"KXBTC15M-FAKE{i:03d}"
        event = f"KXBTC15M-EVT{i:03d}"
        # Pick a "true" probability and resolve accordingly
        true_p = float(rng.beta(2, 2))  # roughly bell-shaped on (0,1)
        resolved_up = rng.random() < true_p

        # market_symbol
        rows.append({
            "order_book_type": "market_symbol",
            "market_ticker": ticker, "event_ticker": event,
            "series_ticker": "KXBTC15M",
            "timestamp": open_ts, "mid_price": np.nan, "resolution": None,
            "open_ts": open_ts, "close_ts": close_ts,
        })

        # Trades: random walk toward the eventual outcome
        n_trades = int(rng.integers(60, 600))
        ts = np.sort(rng.integers(open_ts + 1, close_ts, size=n_trades))
        # Linear interpolation from initial mid to outcome with noise
        target = 1.0 if resolved_up else 0.0
        frac = (ts - open_ts) / 900.0
        mid = (1 - frac) * true_p + frac * target
        mid = np.clip(mid + rng.normal(0, 0.04, size=n_trades), 0.01, 0.99)
        for t, p in zip(ts, mid):
            rows.append({
                "order_book_type": "market_update",
                "market_ticker": ticker, "event_ticker": event,
                "series_ticker": "KXBTC15M",
                "timestamp": int(t), "mid_price": float(p),
                "resolution": None, "open_ts": np.nan, "close_ts": np.nan,
            })

        # resolution
        rows.append({
            "order_book_type": "resolution",
            "market_ticker": ticker, "event_ticker": event,
            "series_ticker": "KXBTC15M",
            "timestamp": close_ts, "mid_price": np.nan,
            "resolution": "up" if resolved_up else "down",
            "open_ts": np.nan, "close_ts": np.nan,
        })

    return pd.DataFrame(rows)


def main():
    df = make_synthetic_long_df()
    markets, updates, resolutions = split_long(df)
    meta = build_market_meta(markets, resolutions)
    print(
        f"Synthetic dataset: {len(meta)} markets, "
        f"{len(updates)} trade updates, "
        f"{len(resolutions)} resolutions."
    )

    with tempfile.TemporaryDirectory() as tmp:
        outdir = Path(tmp)
        # 1. per-market for first 3 markets
        for t in meta["market_ticker"].head(3):
            p = plot_per_market(meta, updates, t, outdir / f"{t}.png")
            assert p and p.exists() and p.stat().st_size > 1000, p

        # 2. calibration
        p = plot_calibration(meta, updates, outdir / "cal.png",
                             n_bins=10, window_seconds=60)
        assert p and p.exists() and p.stat().st_size > 1000

        # 3. drift
        p = plot_drift(meta, updates, outdir / "drift.png")
        assert p and p.exists() and p.stat().st_size > 1000

        # 4. resolution over time
        p = plot_resolution_over_time(meta, outdir / "rot.png")
        assert p and p.exists() and p.stat().st_size > 1000

    print("OK -- all four plot types ran without errors.")


if __name__ == "__main__":
    main()
