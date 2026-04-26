# Kalshi Bitcoin Up/Down Historical Data (trades-based)

Pulls historical Kalshi Bitcoin up/down market data into a long-format CSV or
Parquet for plotting and analysis. Uses the **trades endpoint** as the source
of truth for mid-price snapshots — finer time resolution than 1-min candles
during active trading.

## Output schema

One row per "event" with `order_book_type` distinguishing what the row is:

| `order_book_type` | meaning | `timestamp` | `mid_price` | `resolution` |
|---|---|---|---|---|
| `market_symbol` | identifies a market | market open time | — | — |
| `market_update` | a single executed trade | trade time | float (0.0–1.0) | — |
| `resolution` | how the market settled | market close time | — | `up` or `down` |

`mid_price` for `market_update` rows is the YES trade price
(`yes_price_dollars`), used as a reasonable mid proxy under the assumption of
decent liquidity. Other columns: `market_ticker`, `event_ticker`,
`series_ticker`, `open_ts`, `close_ts`.

Rows are sorted by `(market_ticker, timestamp, order_book_type)` with a stable
sort, so iterating within a single market gives you a clean replay sequence:
`market_symbol → market_update × N → resolution`.

## Data resolution

Trade timestamps are **second-resolution**. If multiple trades happen in the
same second, all are kept and their arrival order is preserved. For active BTC
up/down markets this typically gives you many data points per minute during
the live window — no fixed cadence, just whenever someone hit the book.

Quiet periods (overnight, low volume) will have sparse rows. If you want to
plot a continuous price line, forward-fill `mid_price` between updates.

## Install

```bash
pip install pandas requests pyarrow
```

(`pyarrow` only needed for `.parquet` output. Add `cryptography` only if you
want authenticated mode — see below.)

## Authentication (optional)

**You do not need an API key.** All endpoints used by this script are public:

- `/markets`, `/historical/markets`
- `/markets/trades`, `/historical/trades`
- `/historical/cutoff`

Just run it. The script defaults to unauthenticated mode.

If you do want signed requests (for higher rate-limit tiers if you've been
upgraded past Basic), install `cryptography` and set:

```bash
export KALSHI_API_KEY_ID="your-key-id"
export KALSHI_PRIVATE_KEY_PATH="/path/to/your/private-key.pem"
```

## CLI

### Step 1: Discover the right series ticker

I previously had `1h → KXBTC` baked in; that was wrong — `KXBTC` is a Bitcoin
*range* market with ~75 sub-markets per event, not a binary up/down. Only
`KXBTC15M` (15-minute) is confirmed as a binary up/down series.

Before fetching, run discover to see what BTC-related series Kalshi
currently offers:

```bash
python kalshi_btc_history.py --discover
```

This prints (a) the parsed historical cutoff timestamps, (b) every series
whose ticker or title contains "BTC", (c) sample markets and trades from
the first match, and (d) whether the series is single-market-per-event
(i.e. truly binary up/down) or multi-strike. Use `--keyword ETH` to look
at a different asset, or `--series-ticker KXBTC15M --discover` to probe a
specific series.

### Step 2: Fetch

```bash
# 15-minute up/down via convenience flag
python kalshi_btc_history.py \
  --start 2025-04-01T00:00:00Z \
  --end   2025-04-08T00:00:00Z \
  --duration 15m \
  --output btc_15m_apr_w1.parquet

# Any series, by explicit ticker
python kalshi_btc_history.py \
  --start 2025-04-01T00:00:00Z \
  --end   2025-04-08T00:00:00Z \
  --series-ticker KXBTC15M \
  --output out.parquet
```

## Plotting

Once you have a parquet/csv from `kalshi_btc_history.py`, use
`kalshi_btc_plot.py` to visualize it.

```bash
pip install matplotlib
```

### Quickstart

```bash
# All four plot types -> ./plots/
python kalshi_btc_plot.py btc_15m_jan2026_w3.parquet --plot all

# Just per-market plots, first 24 markets by close time
python kalshi_btc_plot.py btc_15m_jan2026_w3.parquet \
  --plot per-market --limit 24

# A specific market
python kalshi_btc_plot.py btc_15m_jan2026_w3.parquet \
  --plot per-market --market-ticker KXBTC15M-26JAN211130-30
```

### Plot types

| `--plot` | Output file(s) | What it shows |
|---|---|---|
| `per-market` | `plots/per-market/<ticker>.png` | Step plot of trade price over time. Title labels the market by date/time/duration/resolution. Line color: green = UP, red = DOWN, blue = unresolved. |
| `calibration` | `plots/calibration.png` | Final mid-price (mean of last `--window-seconds`) binned vs actual fraction resolved UP. The textbook test of market efficiency — a perfectly calibrated market sits on the diagonal. Bubble size = sample count. |
| `drift` | `plots/drift_to_close.png` | Mean YES mid-price aligned by fraction-of-lifespan-elapsed, separated by resolution. Shows how cleanly markets converge to the truth as close approaches. |
| `resolution-over-time` | `plots/resolution_over_time.png` | Daily UP-rate (top) and market count (bottom). Sanity check; should hover near 50% over enough days if BTC moves randomly. |
| `all` | All of the above | |

### Useful flags

- `--limit N` — cap on per-market plots when no `--market-ticker` is given. Default 12. Pass `0` for all (warning: 600+ PNGs for a typical week of 15-min data).
- `--window-seconds 60` — for calibration, how many seconds of trade data before close to average over. Lower = noisier but more market-time-of-truth.
- `--bins 10` — number of probability bins in the calibration plot.
- `-v` — verbose logging.

### Notes

- Per-market plots are sorted by close time (chronological by filename).
- Vertical dotted lines on per-market plots mark open and close times.
- The horizontal dashed line at 0.5 is a reference for the "no information" prior.
- Markets with no trades produce no plot (logged as warning).

## Library usage

```python
from kalshi_btc_history import fetch_btc_history

df = fetch_btc_history(
    start="2026-01-15T00:00:00Z",
    end="2026-01-22T00:00:00Z",
    duration="15m",
)

# Plot one market's trade-price trajectory
import matplotlib.pyplot as plt
import pandas as pd

ticker = df["market_ticker"].iloc[0]
m = df[(df.market_ticker == ticker) & (df.order_book_type == "market_update")]
ts = pd.to_datetime(m["timestamp"], unit="s", utc=True)
plt.step(ts, m["mid_price"], where="post")
plt.title(ticker)
plt.show()
```

## Rate limits

Default throttle: 15 req/s with exponential backoff on 429.

| Tier | Read budget/sec | ~req/s for 10-token reads |
|---|---|---|
| Basic (signup) | 200 tokens | ~20 |
| Advanced (free, application) | 300 tokens | ~30 |

Per-market trade fetching with cursor pagination (1000 trades/page). Most
hourly BTC markets fit in 1–2 pages. Rough fetch times at 15 req/s:

- 1 week of hourly markets (~168 markets, ~1–2 pages each): ~25 seconds
- 1 week of 15-min markets (~672 markets): ~1.5 minutes
- 1 month of 15-min markets (~2,880 markets): ~6–8 minutes

If you hit limits often, lower `--rate-limit-rps` or apply for the Advanced
tier (free form on Kalshi's site).

## Historical cutoff

Kalshi splits its API into "live" and "historical" tiers — markets/trades
older than the cutoff are only available via `/historical/...` endpoints.
This script queries `GET /historical/cutoff` once at the start and routes
each request to the right endpoint automatically.

## Up/down convention

For `KXBTC` and `KXBTC15M`, the YES side resolves when BTC's reference price
closes at or above the strike (the "up" leg). The script labels:

- `result == "yes"` → `"up"`
- `result == "no"` → `"down"`

Override with `--up-side` / `--down-side` if Kalshi changes the convention.

## Tests

```bash
python test_kalshi_btc_history.py
```

Runs entirely offline against fabricated Kalshi-shaped data. Verifies:
- Row counts and types per market
- Trade prices flowing through to `mid_price`
- Same-second trades preserved in arrival order (stable sort)
- Resolution mapping (yes→up, no→down)
- Unsettled markets produce no resolution row
- Live (`yes_price_dollars`) and historical (`yes_price`) trade shapes both
  parsed correctly

## Known sharp edges

- **`mid_price` is trade price, not orderbook mid.** It's a proxy that's
  accurate when spreads are tight. For an exact mid you'd need orderbook
  snapshots, which Kalshi doesn't archive — only available via live websocket.
- **Quiet markets have sparse rows.** Forward-fill if you need a continuous
  series.
- **Same-second trades share a timestamp.** Stable sort preserves arrival
  order; if you need finer ordering, add `trade_id` as a tiebreaker (it's
  available in `_normalize_trade` output but not currently exposed in the
  long-format DataFrame — easy to wire up if needed).
- **Unsettled markets in your range produce no `resolution` row** — by design.

## If you want true mid going forward

The trades endpoint is the best source for *historical* mid-price proxies.
For *true* orderbook mid going forward, run a websocket collector subscribed
to the `orderbook_delta` channel — that's a separate program shape. Ask if
you want one drafted.
