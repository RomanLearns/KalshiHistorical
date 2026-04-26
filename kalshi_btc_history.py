"""
Kalshi historical Bitcoin up/down market data fetcher (trades-based).

Pulls all Bitcoin up/down markets within a time range for a chosen market
duration (hourly or 15-min) and emits a long-format CSV/Parquet with three
row types per market:

    - market_symbol  : one row per market (the unique ID + open/close times)
    - market_update  : one row per trade (mid-price proxy = yes trade price)
    - resolution     : one row per settled market ("up" or "down")

mid_price for market_update rows is the executed YES trade price
(yes_price_dollars). For BTC up/down markets this is treated as a reasonable
mid proxy under the assumption of decent liquidity. Trade timestamps are
second-resolution; multiple trades in the same second keep their original
arrival order (stable sort).

Output schema (all rows share the same columns; non-applicable fields are NaN):

    order_book_type  : str  ("market_symbol" | "market_update" | "resolution")
    market_ticker    : str  (unique market ID, e.g. "KXBTC-25NOV0418-T...")
    event_ticker     : str  (parent event)
    series_ticker    : str  (e.g. "KXBTC" or "KXBTC15M")
    timestamp        : int  (Unix seconds; meaning depends on row type)
    mid_price        : float (only for market_update rows; in dollars 0.0-1.0)
    resolution       : str  ("up" | "down" | NaN)
    open_ts          : int  (only for market_symbol rows)
    close_ts         : int  (only for market_symbol rows)

Up/down convention for KXBTC and KXBTC15M:
    YES side resolves when BTC closes >= the strike (the "up" leg)
    NO  side resolves when BTC closes <  the strike (the "down" leg)
This script labels resolution as "up" when result == "yes" and "down" when
result == "no". Override with --up-side / --down-side if Kalshi changes this.

Authentication:
    NOT REQUIRED for any of the endpoints this script uses. Kalshi's market
    data endpoints (/markets, /markets/trades, /historical/trades,
    /historical/markets, /historical/cutoff) are publicly accessible.
    Optionally set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH (or pass
    --api-key-id and --private-key-path) if you want signed requests for
    higher rate-limit tiers.

CLI usage:
    python kalshi_btc_history.py \\
        --start 2025-04-01T00:00:00Z \\
        --end   2025-04-08T00:00:00Z \\
        --duration 1h \\
        --output btc_hourly_april_week1.parquet

Library usage:
    from kalshi_btc_history import fetch_btc_history
    df = fetch_btc_history(start, end, duration="1h")
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

API_BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Series tickers for Bitcoin up/down markets.
#
# IMPORTANT: At the time of writing, only KXBTC15M is confirmed as a
# pure binary "up/down" series (one market per event, YES = up, NO = down).
# The series ticker `KXBTC` is a price-RANGE market with ~75 sub-markets
# per event (different price buckets) -- NOT up/down. KXBTCD is "above/below"
# with multiple strikes. There may not be an hourly equivalent of KXBTC15M.
#
# Run `python kalshi_btc_history.py --discover` to list all BTC-related
# series the API knows about, then pass --series-ticker explicitly.
DURATION_TO_SERIES = {
    "15m": "KXBTC15M",
}

# Default polite read rate. Unauthenticated /historical/* endpoints throttle
# aggressively (Kalshi tracks public traffic by IP, not per key). 5 req/s gives
# a comfortable margin. Bump higher with --rate-limit-rps if authenticated.
DEFAULT_RATE_LIMIT_RPS = 5.0

# Trades endpoint allows up to 1000 records per page.
TRADES_PAGE_SIZE = 1000

logger = logging.getLogger("kalshi_btc")


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


@dataclass
class KalshiAuth:
    """Holds API key id + RSA private key for signing requests."""

    api_key_id: str
    private_key: object  # cryptography RSAPrivateKey

    @classmethod
    def from_env_or_args(
        cls,
        api_key_id: str | None = None,
        private_key_path: str | None = None,
    ) -> "KalshiAuth | None":
        api_key_id = api_key_id or os.environ.get("KALSHI_API_KEY_ID")
        private_key_path = private_key_path or os.environ.get(
            "KALSHI_PRIVATE_KEY_PATH"
        )
        if not api_key_id or not private_key_path:
            return None

        try:
            from cryptography.hazmat.primitives import serialization
        except ImportError as e:
            raise RuntimeError(
                "Authenticated mode requires the `cryptography` package. "
                "Install with: pip install cryptography"
            ) from e

        with open(private_key_path, "rb") as f:
            private_key = serialization.load_pem_private_key(
                f.read(), password=None
            )
        return cls(api_key_id=api_key_id, private_key=private_key)

    def sign_headers(self, method: str, path: str) -> dict[str, str]:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        # Kalshi requires millisecond timestamp in headers.
        timestamp_ms = str(int(time.time() * 1000))
        signed_path = path if path.startswith("/trade-api") else f"/trade-api/v2{path}"
        message = f"{timestamp_ms}{method.upper()}{signed_path}".encode()
        signature = self.private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.api_key_id,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
            "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
        }


# ---------------------------------------------------------------------------
# Rate-limited HTTP client
# ---------------------------------------------------------------------------


class KalshiClient:
    """Thin Kalshi REST client: optional auth, throttle, retries, pagination."""

    def __init__(
        self,
        auth: KalshiAuth | None = None,
        rate_limit_rps: float = DEFAULT_RATE_LIMIT_RPS,
        session: requests.Session | None = None,
        max_retries: int = 6,
    ):
        self.auth = auth
        self.session = session or requests.Session()
        self.min_interval = 1.0 / rate_limit_rps if rate_limit_rps > 0 else 0.0
        self._last_request_at = 0.0
        self.max_retries = max_retries

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_at = time.monotonic()

    def get(self, path: str, params: dict | None = None) -> dict:
        url = f"{API_BASE}{path}"
        for attempt in range(self.max_retries):
            self._throttle()
            headers = {"Accept": "application/json"}
            if self.auth is not None:
                headers.update(self.auth.sign_headers("GET", path))
            try:
                resp = self.session.get(
                    url, params=params, headers=headers, timeout=30
                )
            except requests.RequestException as e:
                wait = min(60, 2**attempt)
                logger.warning(
                    "Network error on %s (attempt %d): %s. Sleeping %ds.",
                    path, attempt + 1, e, wait,
                )
                time.sleep(wait)
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                # 429s have no Retry-After header on Kalshi. Start at 2s and
                # grow aggressively because unauthenticated /historical/*
                # throttles for several seconds at a time.
                wait = min(60, 2 * (2**attempt))
                logger.warning(
                    "HTTP %d on %s (attempt %d). Sleeping %ds.",
                    resp.status_code, path, attempt + 1, wait,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(
            f"Exceeded {self.max_retries} retries for GET {path}"
        )

    def paginate(
        self,
        path: str,
        params: dict,
        list_key: str,
        page_size: int = 200,
    ) -> Iterator[dict]:
        params = dict(params)
        params.setdefault("limit", page_size)
        cursor = None
        while True:
            if cursor:
                params["cursor"] = cursor
            data = self.get(path, params=params)
            yield from data.get(list_key, [])
            cursor = data.get("cursor") or None
            if not cursor:
                return


# ---------------------------------------------------------------------------
# Domain helpers
# ---------------------------------------------------------------------------


def parse_dt(value: str) -> int:
    """Accepts ISO-8601 (Z or offset) or Unix seconds; returns Unix seconds."""
    if value.isdigit():
        return int(value)
    cleaned = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def get_historical_cutoff(client: KalshiClient) -> dict[str, int]:
    """
    Returns a dict of cutoff timestamps as Unix seconds. The Kalshi response
    uses ISO-8601 strings under keys like `market_settled_ts` and
    `trades_created_ts`; we normalize to ints here.
    """
    try:
        raw = client.get("/historical/cutoff")
    except Exception as e:
        logger.warning("Could not fetch /historical/cutoff: %s. Assuming 0.", e)
        return {}

    out: dict[str, int] = {}
    for key in ("market_settled_ts", "trades_created_ts", "orders_updated_ts"):
        v = raw.get(key)
        ts = _to_unix(v)
        if ts is not None:
            out[key] = ts
    if out:
        logger.debug("Cutoffs: %s", out)
    return out


def list_markets_in_range(
    client: KalshiClient,
    series_ticker: str,
    start_ts: int,
    end_ts: int,
    cutoff_markets: int = 0,
) -> list[dict]:
    """
    Return all markets in `series_ticker` whose close time falls in
    [start_ts, end_ts]. Routes between live and historical endpoints based
    on the cutoff.

    NOTE: /historical/markets does NOT accept min_close_ts/max_close_ts
    filters; we fetch the full archived history of the series and filter
    client-side. /markets does accept those filters, so we use them there.
    """
    raw_markets: list[dict] = []
    seen_tickers: set[str] = set()

    def _add(m: dict) -> None:
        t = m.get("ticker")
        if t and t not in seen_tickers:
            seen_tickers.add(t)
            raw_markets.append(m)

    # Historical first if any part of the window is before the cutoff.
    if cutoff_markets and start_ts < cutoff_markets:
        try:
            n_before = len(raw_markets)
            for m in client.paginate(
                "/historical/markets",
                {"series_ticker": series_ticker},
                list_key="markets",
                page_size=1000,
            ):
                _add(m)
            logger.info(
                "/historical/markets returned %d markets in series %s "
                "(unfiltered by time -- archive endpoint ignores close_ts).",
                len(raw_markets) - n_before, series_ticker,
            )
        except Exception as e:
            logger.warning("Could not query /historical/markets: %s", e)

    # Live endpoint -- supports time filters, only useful past the cutoff.
    if not cutoff_markets or end_ts >= cutoff_markets:
        for status in ("settled", "open", "closed"):
            try:
                params = {
                    "series_ticker": series_ticker,
                    "min_close_ts": start_ts,
                    "max_close_ts": end_ts,
                    "status": status,
                }
                for m in client.paginate(
                    "/markets", params, list_key="markets", page_size=200,
                ):
                    _add(m)
            except Exception as e:
                logger.warning("Could not query /markets (status=%s): %s",
                               status, e)

    # Client-side filter by close time.
    in_window: list[dict] = []
    earliest = latest = None
    for m in raw_markets:
        close_ts = _to_unix(_market_field(
            m, "close_ts", "close_time", "expected_expiration_ts",
            "expiration_time", "settlement_ts",
        ))
        if close_ts is None:
            continue
        if earliest is None or close_ts < earliest:
            earliest = close_ts
        if latest is None or close_ts > latest:
            latest = close_ts
        if start_ts <= close_ts <= end_ts:
            in_window.append(m)

    logger.info(
        "Filtered %d total markets -> %d in window [%s .. %s].",
        len(raw_markets), len(in_window),
        datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat(),
        datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat(),
    )
    if raw_markets and earliest is not None and latest is not None:
        logger.info(
            "Series %s has data from %s to %s.",
            series_ticker,
            datetime.fromtimestamp(earliest, tz=timezone.utc).isoformat(),
            datetime.fromtimestamp(latest, tz=timezone.utc).isoformat(),
        )
        if not in_window:
            logger.warning(
                "0 markets in your requested window. The series exists but "
                "does not cover %s..%s. Try a date range within the series's "
                "actual data range above.",
                datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat(),
                datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat(),
            )

    return in_window


def _normalize_trade(t: dict) -> dict:
    """
    Normalize a trade returned from /markets/trades or /historical/trades.

    Live response uses `yes_price_dollars` / `no_price_dollars` (post fixed-point
    migration); historical may use plain `yes_price` / `no_price`. We accept
    either. count_fp is fixed-point contracts.
    """
    created_time = t.get("created_time")
    if isinstance(created_time, str):
        try:
            ts = int(
                datetime.fromisoformat(
                    created_time.replace("Z", "+00:00")
                ).timestamp()
            )
        except ValueError:
            ts = None
    elif isinstance(created_time, (int, float)):
        ts = int(created_time)
    else:
        ts = None

    yes_price = t.get("yes_price_dollars")
    if yes_price is None:
        yes_price = t.get("yes_price")
    if yes_price is not None:
        try:
            yes_price = float(yes_price)
        except (TypeError, ValueError):
            yes_price = None

    return {
        "trade_id": t.get("trade_id"),
        "timestamp": ts,
        "yes_price": yes_price,
        "taker_side": t.get("taker_side"),
        "count": t.get("count_fp", t.get("count")),
    }


def fetch_trades(
    client: KalshiClient,
    market_ticker: str,
    start_ts: int,
    end_ts: int,
    cutoff_trades: int = 0,
) -> list[dict]:
    """
    Fetch all trades for a market within [start_ts, end_ts]. Queries
    /historical/trades for the portion of the window before the cutoff and
    /markets/trades for the portion after, then merges and dedupes by trade_id.
    """
    paths_to_try: list[tuple[str, int, int]] = []
    if cutoff_trades and start_ts < cutoff_trades:
        paths_to_try.append((
            "/historical/trades",
            start_ts,
            min(end_ts, cutoff_trades),
        ))
    if not cutoff_trades or end_ts >= cutoff_trades:
        paths_to_try.append((
            "/markets/trades",
            max(start_ts, cutoff_trades) if cutoff_trades else start_ts,
            end_ts,
        ))

    seen: set[str] = set()
    out: list[dict] = []
    for path, p_start, p_end in paths_to_try:
        if p_end <= p_start:
            continue
        params = {"ticker": market_ticker, "min_ts": p_start, "max_ts": p_end}
        try:
            for raw in client.paginate(
                path, params, list_key="trades", page_size=TRADES_PAGE_SIZE
            ):
                tid = raw.get("trade_id") or ""
                if tid and tid in seen:
                    continue
                if tid:
                    seen.add(tid)
                out.append(_normalize_trade(raw))
        except requests.HTTPError as e:
            logger.warning(
                "Trades fetch failed for %s on %s: %s", market_ticker, path, e,
            )
    return out


# ---------------------------------------------------------------------------
# Long-format row builders
# ---------------------------------------------------------------------------


COLUMNS = [
    "order_book_type",
    "market_ticker",
    "event_ticker",
    "series_ticker",
    "timestamp",
    "mid_price",
    "resolution",
    "open_ts",
    "close_ts",
]


def _market_field(market: dict, *names: str):
    for n in names:
        if n in market and market[n] is not None:
            return market[n]
    return None


def _resolution_label(
    market: dict, up_side: str = "yes", down_side: str = "no"
) -> str | None:
    result = market.get("result")
    if not result:
        return None
    result = str(result).lower()
    if result == up_side.lower():
        return "up"
    if result == down_side.lower():
        return "down"
    return result


def _to_unix(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
        try:
            cleaned = value.replace("Z", "+00:00")
            return int(datetime.fromisoformat(cleaned).timestamp())
        except ValueError:
            return None
    return None


def build_rows(
    markets: list[dict],
    trades_by_ticker: dict[str, list[dict]],
    series_ticker: str,
    up_side: str = "yes",
    down_side: str = "no",
) -> pd.DataFrame:
    rows = []
    for m in markets:
        ticker = m["ticker"]
        event_ticker = m.get("event_ticker")
        open_ts = _to_unix(_market_field(m, "open_ts", "open_time"))
        close_ts = _to_unix(_market_field(
            m, "close_ts", "close_time", "expected_expiration_ts"
        ))

        # 1) market_symbol row -- the ID + when the market existed
        rows.append({
            "order_book_type": "market_symbol",
            "market_ticker": ticker,
            "event_ticker": event_ticker,
            "series_ticker": series_ticker,
            "timestamp": open_ts,
            "mid_price": None,
            "resolution": None,
            "open_ts": open_ts,
            "close_ts": close_ts,
        })

        # 2) market_update rows -- one per executed trade
        for t in trades_by_ticker.get(ticker, []):
            if t["timestamp"] is None or t["yes_price"] is None:
                continue
            rows.append({
                "order_book_type": "market_update",
                "market_ticker": ticker,
                "event_ticker": event_ticker,
                "series_ticker": series_ticker,
                "timestamp": t["timestamp"],
                "mid_price": t["yes_price"],
                "resolution": None,
                "open_ts": None,
                "close_ts": None,
            })

        # 3) resolution row (only if settled)
        res_label = _resolution_label(m, up_side, down_side)
        if res_label is not None:
            rows.append({
                "order_book_type": "resolution",
                "market_ticker": ticker,
                "event_ticker": event_ticker,
                "series_ticker": series_ticker,
                "timestamp": close_ts,
                "mid_price": None,
                "resolution": res_label,
                "open_ts": None,
                "close_ts": None,
            })

    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty:
        # Stable sort: market_symbol < market_update < resolution alphabetically,
        # which matches the natural replay order within each market.
        df = df.sort_values(
            ["market_ticker", "timestamp", "order_book_type"],
            kind="stable",
        ).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------


def fetch_btc_history(
    start: str | int | datetime,
    end: str | int | datetime,
    duration: str = "1h",
    series_ticker: str | None = None,
    auth: KalshiAuth | None = None,
    rate_limit_rps: float = DEFAULT_RATE_LIMIT_RPS,
    up_side: str = "yes",
    down_side: str = "no",
    progress: bool = True,
) -> pd.DataFrame:
    """
    Fetch Bitcoin up/down market history into a long-format DataFrame.

    Args:
        start, end: Time range (ISO-8601 string, Unix seconds, or datetime).
                    Filters by market CLOSE time.
        duration:   '1h' or '15m' (ignored if `series_ticker` is given).
        series_ticker: Override; pass any Kalshi series ticker directly.
        auth:       Optional KalshiAuth. If None, attempts env-var auth.
        rate_limit_rps: Polite request ceiling.
        up_side, down_side: Map Kalshi yes/no result -> "up"/"down" labels.
        progress:   Log per-market progress.
    """
    start_ts = _coerce_ts(start)
    end_ts = _coerce_ts(end)

    if series_ticker is None:
        if duration not in DURATION_TO_SERIES:
            raise ValueError(
                f"Unknown duration {duration!r}. "
                f"Valid: {sorted(DURATION_TO_SERIES)}, "
                f"or pass series_ticker= directly."
            )
        series_ticker = DURATION_TO_SERIES[duration]

    if auth is None:
        auth = KalshiAuth.from_env_or_args()

    client = KalshiClient(auth=auth, rate_limit_rps=rate_limit_rps)

    cutoff = get_historical_cutoff(client)
    cutoff_markets = cutoff.get("market_settled_ts", 0)
    cutoff_trades = cutoff.get("trades_created_ts", 0)
    if cutoff_markets:
        logger.info(
            "Historical cutoffs: markets settled before %d (%s), "
            "trades created before %d (%s) require /historical/* endpoints.",
            cutoff_markets,
            datetime.fromtimestamp(cutoff_markets, tz=timezone.utc).isoformat(),
            cutoff_trades,
            datetime.fromtimestamp(cutoff_trades, tz=timezone.utc).isoformat()
            if cutoff_trades else "?",
        )

    logger.info(
        "Listing %s markets closing in [%d, %d] (cutoff_markets=%d) ...",
        series_ticker, start_ts, end_ts, cutoff_markets,
    )
    markets = list_markets_in_range(
        client, series_ticker, start_ts, end_ts, cutoff_markets
    )
    logger.info("Found %d markets.", len(markets))

    trades_by_ticker: dict[str, list[dict]] = {}
    total_trades = 0
    for i, m in enumerate(markets, 1):
        ticker = m["ticker"]
        m_open = _to_unix(_market_field(m, "open_ts", "open_time")) or start_ts
        m_close = _to_unix(_market_field(m, "close_ts", "close_time")) or end_ts
        c_start = max(start_ts, m_open)
        c_end = min(end_ts, m_close)
        if c_end <= c_start:
            continue
        trades = fetch_trades(
            client,
            market_ticker=ticker,
            start_ts=c_start,
            end_ts=c_end,
            cutoff_trades=cutoff_trades,
        )
        trades_by_ticker[ticker] = trades
        total_trades += len(trades)
        if progress:
            logger.info(
                "[%d/%d] %s: %d trades", i, len(markets), ticker, len(trades),
            )

    logger.info("Pulled %d trades across %d markets.", total_trades, len(markets))

    return build_rows(
        markets, trades_by_ticker, series_ticker,
        up_side=up_side, down_side=down_side,
    )


def _coerce_ts(value) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return int(value.timestamp())
    return parse_dt(str(value))


# ---------------------------------------------------------------------------
# Discovery / diagnostics
# ---------------------------------------------------------------------------


def discover(
    client: KalshiClient,
    keyword: str = "BTC",
    sample_series: str | None = None,
) -> None:
    """
    Print a diagnostic to help identify the correct series ticker and
    verify the API is returning what we expect.

    Steps:
      1. Print parsed historical cutoffs.
      2. List series whose ticker or title contains `keyword`.
      3. If `sample_series` is given (or first match), pull a few sample
         markets and a few sample trades and print their schema.
    """
    print("=" * 72)
    print("STEP 1 -- /historical/cutoff")
    print("=" * 72)
    cutoff = get_historical_cutoff(client)
    if not cutoff:
        print("  (no cutoff returned)")
    else:
        for k, v in cutoff.items():
            iso = datetime.fromtimestamp(v, tz=timezone.utc).isoformat()
            print(f"  {k}: {v}  ({iso})")
    cutoff_markets = cutoff.get("market_settled_ts", 0)
    cutoff_trades = cutoff.get("trades_created_ts", 0)

    print()
    print("=" * 72)
    print(f"STEP 2 -- series whose ticker or title contains {keyword!r}")
    print("=" * 72)
    matches: list[dict] = []
    try:
        # /series accepts no filters in some deployments; we paginate and filter.
        for s in client.paginate("/series", {}, list_key="series", page_size=200):
            ticker = (s.get("ticker") or "").upper()
            title = (s.get("title") or "")
            if keyword.upper() in ticker or keyword.upper() in title.upper():
                matches.append(s)
    except Exception as e:
        print(f"  (could not list /series: {e})")

    if not matches:
        print(f"  (no series matched {keyword!r})")
    for s in matches:
        print(
            f"  {s.get('ticker'):<20} freq={s.get('frequency','?'):<10} "
            f"title={s.get('title','')!r}"
        )

    pick = sample_series or (matches[0]["ticker"] if matches else None)
    if not pick:
        print("\nNo series to sample.")
        return

    print()
    print("=" * 72)
    print(f"STEP 3 -- sample markets in series {pick!r}")
    print("=" * 72)
    sample_markets: list[dict] = []
    for path in ("/markets", "/historical/markets"):
        try:
            for m in client.paginate(
                path, {"series_ticker": pick}, list_key="markets", page_size=5,
            ):
                sample_markets.append(m)
                if len(sample_markets) >= 5:
                    break
        except Exception as e:
            print(f"  ({path} failed: {e})")
        if sample_markets:
            print(f"  source: {path}")
            break

    if not sample_markets:
        print("  (no markets returned)")
        return

    for m in sample_markets[:3]:
        print(
            f"  ticker={m.get('ticker')!r}  "
            f"event_ticker={m.get('event_ticker')!r}  "
            f"status={m.get('status')!r}  "
            f"result={m.get('result')!r}  "
            f"close={m.get('close_ts') or m.get('close_time')!r}"
        )
    print(f"  ... ({len(sample_markets)} markets sampled)")

    # How many markets per event? Up/down series have 1; range/strike have many.
    events = {m.get("event_ticker") for m in sample_markets if m.get("event_ticker")}
    if events:
        try:
            ev = next(iter(events))
            ev_markets = list(client.paginate(
                "/markets", {"event_ticker": ev}, list_key="markets",
                page_size=200,
            ))
            print(
                f"\n  event {ev!r} has {len(ev_markets)} market(s). "
                f"{'Likely UP/DOWN (single market per event).' if len(ev_markets) == 1 else 'NOT a binary up/down series -- multi-strike or range.'}"
            )
        except Exception as e:
            print(f"  (could not inspect event {ev!r}: {e})")

    print()
    print("=" * 72)
    print(f"STEP 4 -- sample trades for {sample_markets[0]['ticker']!r}")
    print("=" * 72)
    sample_ticker = sample_markets[0]["ticker"]
    m_close = _to_unix(_market_field(
        sample_markets[0], "close_ts", "close_time", "expected_expiration_ts"
    )) or int(time.time())
    m_open = _to_unix(_market_field(
        sample_markets[0], "open_ts", "open_time"
    )) or (m_close - 86400)

    trades = fetch_trades(
        client, sample_ticker, m_open, m_close, cutoff_trades=cutoff_trades,
    )
    print(f"  pulled {len(trades)} trades for {sample_ticker}")
    for t in trades[:3]:
        print(f"  {t}")

    print()
    print("Done. If a series in STEP 2 matches what you want and STEP 3 says "
          "'Likely UP/DOWN', use that ticker via --series-ticker.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch historical Kalshi Bitcoin up/down market data "
                    "(trades-based mid-price proxy).",
    )
    p.add_argument("--discover", action="store_true",
                   help="Diagnostic: list series matching --keyword and probe "
                        "schema. Doesn't fetch data; ignores --start/--end.")
    p.add_argument("--keyword", default="BTC",
                   help="Substring to filter series by (used with --discover).")
    p.add_argument("--start",
                   help="Start of range (ISO-8601 or Unix seconds). "
                        "Required unless --discover.")
    p.add_argument("--end",
                   help="End of range (ISO-8601 or Unix seconds). "
                        "Required unless --discover.")
    p.add_argument("--duration", choices=sorted(DURATION_TO_SERIES),
                   help="Convenience mapping to a known series ticker. "
                        "Currently only '15m' (KXBTC15M) is mapped. "
                        "For anything else, use --series-ticker.")
    p.add_argument("--series-ticker",
                   help="Pass any Kalshi series ticker directly.")
    p.add_argument("--output", "-o",
                   help="Output path. Extension chooses format: "
                        ".csv, .parquet, .pq, .feather. "
                        "Required unless --discover.")
    p.add_argument("--api-key-id",
                   help="Kalshi API key ID (or set KALSHI_API_KEY_ID).")
    p.add_argument("--private-key-path",
                   help="Path to RSA private key PEM "
                        "(or set KALSHI_PRIVATE_KEY_PATH).")
    p.add_argument("--rate-limit-rps", type=float,
                   default=DEFAULT_RATE_LIMIT_RPS,
                   help=f"Request ceiling (default {DEFAULT_RATE_LIMIT_RPS}).")
    p.add_argument("--up-side", default="yes",
                   help="Which Kalshi result value means 'up' (default yes).")
    p.add_argument("--down-side", default="no",
                   help="Which Kalshi result value means 'down' (default no).")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _write(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    elif suffix == ".feather":
        df.to_feather(path)
    else:
        raise SystemExit(
            f"Unsupported output extension {suffix!r}. "
            f"Use .csv, .parquet, .pq, or .feather."
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    auth = KalshiAuth.from_env_or_args(
        api_key_id=args.api_key_id,
        private_key_path=args.private_key_path,
    )
    if auth is None:
        logger.info(
            "Running unauthenticated. Public market-data endpoints "
            "(/markets, /markets/trades, /historical/trades, "
            "/historical/markets, /historical/cutoff) do not require an "
            "API key. Set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH "
            "if you want signed requests for higher rate-limit tiers."
        )

    client = KalshiClient(auth=auth, rate_limit_rps=args.rate_limit_rps)

    if args.discover:
        discover(client, keyword=args.keyword, sample_series=args.series_ticker)
        return 0

    if not (args.start and args.end and args.output):
        raise SystemExit(
            "--start, --end, and --output are required (unless --discover)."
        )
    if not (args.series_ticker or args.duration):
        raise SystemExit(
            "Must pass either --series-ticker or --duration. "
            "Run with --discover to find available series."
        )

    df = fetch_btc_history(
        start=args.start,
        end=args.end,
        duration=args.duration or "15m",
        series_ticker=args.series_ticker,
        auth=auth,
        rate_limit_rps=args.rate_limit_rps,
        up_side=args.up_side,
        down_side=args.down_side,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(df, out)

    n_markets = (df["order_book_type"] == "market_symbol").sum()
    n_updates = (df["order_book_type"] == "market_update").sum()
    n_resolved = (df["order_book_type"] == "resolution").sum()
    logger.info(
        "Wrote %s: %d rows (%d markets, %d trade updates, %d resolutions).",
        out, len(df), n_markets, n_updates, n_resolved,
    )
    if n_markets == 0:
        logger.warning(
            "No markets found. Run with --discover to verify the series "
            "ticker exists and inspect its schema."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
