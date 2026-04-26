"""
Plotting for Kalshi BTC up/down market history.

Reads the long-format parquet/csv produced by kalshi_btc_history.py and
emits PNG plots.

Plot types:
  per-market           One plot per market (trade price over time + resolution).
  calibration          Final mid-price bucket vs actual fraction resolved UP.
                       The textbook test of market efficiency.
  drift                Mean price trajectory aligned to market lifespan,
                       separated by resolution outcome.
  resolution-over-time Daily UP rate + market count over wall-clock time.
  all                  Run all of the above.

CLI:
  python kalshi_btc_plot.py INPUT.parquet --plot all --outdir plots/
  python kalshi_btc_plot.py INPUT.parquet --plot per-market --limit 24
  python kalshi_btc_plot.py INPUT.parquet --plot per-market \\
      --market-ticker KXBTC15M-26JAN211130-30
  python kalshi_btc_plot.py INPUT.parquet --plot calibration \\
      --window-seconds 120
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("kalshi_btc_plot")


# ---------------------------------------------------------------------------
# Lazy matplotlib import (so non-plot operations don't fail without it)
# ---------------------------------------------------------------------------


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless: write PNGs without a display
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        return plt, mdates
    except ImportError as e:
        raise SystemExit(
            "matplotlib not installed. Install with: "
            "pip install matplotlib"
        ) from e


# ---------------------------------------------------------------------------
# Long-format -> per-row-type splits
# ---------------------------------------------------------------------------


def split_long(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the long-format DataFrame by `order_book_type`."""
    markets = df[df.order_book_type == "market_symbol"].copy()
    updates = df[df.order_book_type == "market_update"].copy()
    resolutions = df[df.order_book_type == "resolution"].copy()
    return markets, updates, resolutions


def build_market_meta(
    markets: pd.DataFrame, resolutions: pd.DataFrame
) -> pd.DataFrame:
    """Per-market metadata: open_ts, close_ts, resolution, duration."""
    meta = markets[[
        "market_ticker", "event_ticker", "series_ticker",
        "open_ts", "close_ts",
    ]].copy()
    res = resolutions[["market_ticker", "resolution"]]
    meta = meta.merge(res, on="market_ticker", how="left")
    meta["duration_sec"] = meta["close_ts"] - meta["open_ts"]
    return meta


def _duration_label(seconds: float | int | None) -> str:
    if seconds is None or pd.isna(seconds):
        return "?"
    s = int(seconds)
    if s == 900:
        return "15 min"
    if s == 3600:
        return "1 hour"
    if s == 86400:
        return "1 day"
    if s % 60 == 0:
        return f"{s // 60} min"
    return f"{s} sec"


# ---------------------------------------------------------------------------
# Per-market plot
# ---------------------------------------------------------------------------


def plot_per_market(
    meta: pd.DataFrame,
    updates: pd.DataFrame,
    market_ticker: str,
    outpath: Path,
) -> Path | None:
    plt, mdates = _plt()

    m_rows = meta[meta.market_ticker == market_ticker]
    if m_rows.empty:
        logger.warning("No metadata for %s, skipping.", market_ticker)
        return None
    m = m_rows.iloc[0]

    u = (
        updates[updates.market_ticker == market_ticker]
        .sort_values("timestamp")
    )
    if u.empty:
        logger.warning("No trade updates for %s, skipping.", market_ticker)
        return None

    times = pd.to_datetime(u["timestamp"], unit="s", utc=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Color by resolution
    res = m.get("resolution")
    if res == "up":
        line_color = "#2e7d32"
    elif res == "down":
        line_color = "#c62828"
    else:
        line_color = "#1976d2"

    ax.step(times, u["mid_price"], where="post",
            linewidth=1.4, color=line_color)
    # Final-trade marker
    ax.scatter(
        times.iloc[-1], u["mid_price"].iloc[-1],
        s=40, color=line_color, zorder=3,
    )
    # 50% reference
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)

    # Vertical lines at open and close
    if pd.notna(m["open_ts"]):
        ax.axvline(
            pd.to_datetime(m["open_ts"], unit="s", utc=True),
            color="gray", linestyle=":", alpha=0.5, linewidth=0.8,
        )
    if pd.notna(m["close_ts"]):
        ax.axvline(
            pd.to_datetime(m["close_ts"], unit="s", utc=True),
            color="gray", linestyle=":", alpha=0.5, linewidth=0.8,
        )

    # Title with date/time/duration/resolution
    close_label = (
        pd.to_datetime(m["close_ts"], unit="s", utc=True).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        if pd.notna(m["close_ts"]) else "?"
    )
    duration_str = _duration_label(m.get("duration_sec"))
    res_str = (
        f"resolved {res.upper()}" if isinstance(res, str)
        else "(unresolved)"
    )
    ax.set_title(
        f"{market_ticker}\n"
        f"closes {close_label}  ·  {duration_str}  ·  {res_str}"
    )
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Mid price (YES)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    # Nice time axis
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=timezone.utc))
    fig.autofmt_xdate()

    fig.tight_layout()
    fig.savefig(outpath, dpi=120)
    plt.close(fig)
    return outpath


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def plot_calibration(
    meta: pd.DataFrame,
    updates: pd.DataFrame,
    outpath: Path,
    n_bins: int = 10,
    window_seconds: int = 60,
) -> Path | None:
    """
    For each settled market:
      1. Compute the mean mid-price during the last `window_seconds` of trading.
      2. Bin markets by predicted probability.
      3. Plot bin midpoint vs actual fraction that resolved UP.

    A perfectly calibrated market sits on the diagonal.
    """
    plt, _ = _plt()

    settled = meta.dropna(subset=["close_ts", "resolution"]).copy()
    if settled.empty:
        logger.warning("No settled markets to calibrate.")
        return None

    rows = []
    for _, m in settled.iterrows():
        u = updates[updates.market_ticker == m["market_ticker"]]
        if u.empty:
            continue
        cutoff = m["close_ts"] - window_seconds
        recent = u[u.timestamp >= cutoff]
        if recent.empty:
            recent = u  # fallback to all trades
        rows.append({
            "ticker": m["market_ticker"],
            "predicted": float(recent["mid_price"].mean()),
            "resolved_up": 1 if m["resolution"] == "up" else 0,
        })

    if not rows:
        logger.warning("No markets had usable trades for calibration.")
        return None

    df = pd.DataFrame(rows)
    bins = np.linspace(0, 1, n_bins + 1)
    df["bin"] = pd.cut(df.predicted, bins=bins, include_lowest=True)
    cal = (
        df.groupby("bin", observed=True)
          .agg(
              predicted=("predicted", "mean"),
              actual=("resolved_up", "mean"),
              count=("resolved_up", "count"),
          )
          .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "--", color="gray",
            label="perfect calibration", linewidth=1)
    sc = ax.scatter(
        cal["predicted"], cal["actual"],
        s=cal["count"] * 4, alpha=0.7,
        edgecolors="black", linewidth=0.5,
    )
    for _, row in cal.iterrows():
        ax.annotate(
            f"n={int(row['count'])}",
            (row["predicted"], row["actual"]),
            fontsize=8, ha="center", va="bottom",
            xytext=(0, 6), textcoords="offset points",
        )

    ax.set_xlabel(
        f"Predicted P(UP)  ·  mean mid-price in last {window_seconds}s"
    )
    ax.set_ylabel("Actual fraction resolved UP")
    ax.set_title(f"Calibration  ·  {len(df)} markets, {n_bins} bins")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(outpath, dpi=120)
    plt.close(fig)
    return outpath


# ---------------------------------------------------------------------------
# Drift to close
# ---------------------------------------------------------------------------


def plot_drift(
    meta: pd.DataFrame,
    updates: pd.DataFrame,
    outpath: Path,
    n_buckets: int = 30,
) -> Path | None:
    """
    Align all settled markets by fraction-of-lifespan-elapsed and plot the
    mean mid-price per bucket, separated by final resolution.
    """
    plt, _ = _plt()

    df = updates.drop(
        columns=["open_ts", "close_ts", "resolution"], errors="ignore",
    ).merge(
        meta[["market_ticker", "open_ts", "close_ts", "resolution"]],
        on="market_ticker", how="left",
    )
    df = df.dropna(subset=["open_ts", "close_ts", "resolution"])
    df = df[df.close_ts > df.open_ts]
    if df.empty:
        logger.warning("No usable markets for drift plot.")
        return None

    df["frac_elapsed"] = (
        (df["timestamp"] - df["open_ts"])
        / (df["close_ts"] - df["open_ts"])
    )
    df = df[(df.frac_elapsed >= 0) & (df.frac_elapsed <= 1)]

    bins = np.linspace(0, 1, n_buckets + 1)
    df["bucket"] = pd.cut(df.frac_elapsed, bins=bins, include_lowest=True)
    grouped = (
        df.groupby(["bucket", "resolution"], observed=True)["mid_price"]
          .agg(["mean", "count"])
          .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    for res, color in [("up", "#2e7d32"), ("down", "#c62828")]:
        sub = grouped[grouped.resolution == res]
        if sub.empty:
            continue
        x = sub["bucket"].apply(lambda b: b.mid).astype(float).to_numpy()
        ax.plot(
            x, sub["mean"], "-o",
            label=f"resolved {res.upper()} (n={int(sub['count'].sum())})",
            color=color, markersize=4,
        )

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    ax.set_xlabel("Fraction of market lifespan elapsed (0 = open, 1 = close)")
    ax.set_ylabel("Mean YES mid-price")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, 1)
    ax.legend()
    ax.set_title("Average price trajectory by resolution outcome")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath, dpi=120)
    plt.close(fig)
    return outpath


# ---------------------------------------------------------------------------
# Resolution rate over wall-clock time
# ---------------------------------------------------------------------------


def plot_resolution_over_time(
    meta: pd.DataFrame, outpath: Path,
) -> Path | None:
    plt, _ = _plt()

    df = meta.dropna(subset=["close_ts", "resolution"]).copy()
    if df.empty:
        logger.warning("No settled markets for resolution-over-time.")
        return None

    df["close_dt"] = pd.to_datetime(df["close_ts"], unit="s", utc=True)
    df["resolved_up"] = (df["resolution"] == "up").astype(int)
    df["date"] = df["close_dt"].dt.date

    daily = (
        df.groupby("date")
          .agg(up_rate=("resolved_up", "mean"),
               count=("resolved_up", "count"))
          .reset_index()
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    ax1.plot(daily["date"], daily["up_rate"], "-o", markersize=3,
             color="#1976d2")
    ax1.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax1.set_ylabel("Fraction resolving UP")
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_title("Daily UP-resolution rate and market count")
    ax1.grid(True, alpha=0.3)

    ax2.bar(daily["date"], daily["count"], color="#90a4ae")
    ax2.set_ylabel("# markets")
    ax2.set_xlabel("Close date (UTC)")
    ax2.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(outpath, dpi=120)
    plt.close(fig)
    return outpath


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_input(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet" or p.suffix == ".pq":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".feather":
        return pd.read_feather(p)
    raise SystemExit(
        f"Unknown input extension {p.suffix!r}. "
        "Use .parquet, .pq, .csv, or .feather."
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plot Kalshi BTC up/down market history "
                    "from the long-format dataset.",
    )
    p.add_argument("input", help="Long-format parquet/csv from "
                                 "kalshi_btc_history.py")
    p.add_argument(
        "--plot",
        choices=["per-market", "calibration", "drift",
                 "resolution-over-time", "all"],
        default="all",
        help="Which plot(s) to produce.",
    )
    p.add_argument("--outdir", default="plots",
                   help="Directory for output PNGs (default: ./plots).")
    p.add_argument("--market-ticker",
                   help="Plot only this market (per-market only).")
    p.add_argument("--limit", type=int, default=12,
                   help="Max per-market plots when no --market-ticker is "
                        "given. 0 = all (warning: spammy). Default: 12.")
    p.add_argument("--window-seconds", type=int, default=60,
                   help="Calibration: average mid-price over the last N "
                        "seconds before close. Default: 60.")
    p.add_argument("--bins", type=int, default=10,
                   help="Calibration: number of probability bins. "
                        "Default: 10.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    df = _read_input(args.input)
    if df.empty:
        raise SystemExit("Input is empty.")

    markets, updates, resolutions = split_long(df)
    meta = build_market_meta(markets, resolutions)
    n_settled = meta["resolution"].notna().sum()
    logger.info(
        "Loaded %d markets (%d settled), %d trade updates.",
        len(meta), n_settled, len(updates),
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    plots = (
        ["per-market", "calibration", "drift", "resolution-over-time"]
        if args.plot == "all" else [args.plot]
    )

    if "per-market" in plots:
        if args.market_ticker:
            tickers = [args.market_ticker]
        else:
            sorted_meta = meta.sort_values("close_ts")
            tickers = sorted_meta["market_ticker"].tolist()
            if args.limit > 0:
                tickers = tickers[:args.limit]
        per_dir = outdir / "per-market"
        per_dir.mkdir(exist_ok=True)
        n_written = 0
        for t in tickers:
            outpath = per_dir / f"{t}.png"
            if plot_per_market(meta, updates, t, outpath):
                n_written += 1
        logger.info("Wrote %d per-market plots to %s", n_written, per_dir)

    if "calibration" in plots:
        out = outdir / "calibration.png"
        if plot_calibration(
            meta, updates, out,
            n_bins=args.bins, window_seconds=args.window_seconds,
        ):
            logger.info("Wrote %s", out)

    if "drift" in plots:
        out = outdir / "drift_to_close.png"
        if plot_drift(meta, updates, out):
            logger.info("Wrote %s", out)

    if "resolution-over-time" in plots:
        out = outdir / "resolution_over_time.png"
        if plot_resolution_over_time(meta, out):
            logger.info("Wrote %s", out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
