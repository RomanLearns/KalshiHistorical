"""
Offline test for the trades-based row-building logic.

Uses fabricated market + trade data shaped like Kalshi's responses
to verify the long-format output is correct without hitting the network.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from kalshi_btc_history import build_rows, _normalize_trade


def test_three_markets_one_unsettled():
    # Three sequential hourly Bitcoin up/down markets:
    #   - market A: closed and went UP (yes), 5 trades incl. 2 in same second
    #   - market B: closed and went DOWN (no), 3 trades
    #   - market C: not yet settled (no `result`), 1 trade
    markets = [
        {
            "ticker": "KXBTC-25APR0118-UP",
            "event_ticker": "KXBTC-25APR0118",
            "open_ts": 1_711_000_000,
            "close_ts": 1_711_003_600,
            "result": "yes",
        },
        {
            "ticker": "KXBTC-25APR0119-UP",
            "event_ticker": "KXBTC-25APR0119",
            "open_ts": 1_711_003_600,
            "close_ts": 1_711_007_200,
            "result": "no",
        },
        {
            "ticker": "KXBTC-25APR0120-UP",
            "event_ticker": "KXBTC-25APR0120",
            "open_ts": 1_711_007_200,
            "close_ts": 1_711_010_800,
            "result": None,
        },
    ]

    def t(ts, yes, side="yes", trade_id="x"):
        return {"trade_id": trade_id, "timestamp": ts, "yes_price": yes,
                "taker_side": side, "count": 1.0}

    trades = {
        "KXBTC-25APR0118-UP": [
            t(1_711_000_010, 0.51, "yes", "a1"),
            t(1_711_000_400, 0.55, "yes", "a2"),
            t(1_711_001_000, 0.62, "no",  "a3"),
            # Same-second trades — both kept, order preserved
            t(1_711_002_000, 0.70, "yes", "a4"),
            t(1_711_002_000, 0.71, "yes", "a5"),
        ],
        "KXBTC-25APR0119-UP": [
            t(1_711_003_700, 0.42, "yes", "b1"),
            t(1_711_005_000, 0.30, "no",  "b2"),
            t(1_711_006_500, 0.18, "no",  "b3"),
        ],
        "KXBTC-25APR0120-UP": [
            t(1_711_007_500, 0.50, "yes", "c1"),
        ],
    }

    df = build_rows(markets, trades, series_ticker="KXBTC")

    # Expected: 3 market_symbol + (5 + 3 + 1) market_update + 2 resolution = 14
    assert len(df) == 14, f"expected 14 rows, got {len(df)}\n{df}"

    counts = df["order_book_type"].value_counts().to_dict()
    assert counts["market_symbol"] == 3
    assert counts["market_update"] == 9
    assert counts["resolution"] == 2

    # Resolution mapping
    res = df[df["order_book_type"] == "resolution"]
    assert set(res["resolution"]) == {"up", "down"}
    a = res[res["market_ticker"] == "KXBTC-25APR0118-UP"]["resolution"].iloc[0]
    b = res[res["market_ticker"] == "KXBTC-25APR0119-UP"]["resolution"].iloc[0]
    assert a == "up" and b == "down"

    # Mid price = trade yes_price
    a_updates = df[
        (df["order_book_type"] == "market_update")
        & (df["market_ticker"] == "KXBTC-25APR0118-UP")
    ]
    assert list(a_updates["mid_price"]) == [0.51, 0.55, 0.62, 0.70, 0.71]

    # Same-second trades preserved in arrival order (stable sort)
    same_sec = a_updates[a_updates["timestamp"] == 1_711_002_000]
    assert list(same_sec["mid_price"]) == [0.70, 0.71]

    # Unsettled market has no resolution row
    c_res = res[res["market_ticker"] == "KXBTC-25APR0120-UP"]
    assert len(c_res) == 0

    # Replay-order check: market_symbol first within each market
    for ticker, group in df.groupby("market_ticker"):
        types = group["order_book_type"].tolist()
        assert types[0] == "market_symbol", \
            f"first row for {ticker} should be market_symbol, got {types}"
        if "resolution" in types:
            assert types[-1] == "resolution", \
                f"last row for {ticker} should be resolution, got {types}"

    # Schema sanity
    expected_cols = {
        "order_book_type", "market_ticker", "event_ticker", "series_ticker",
        "timestamp", "mid_price", "resolution", "open_ts", "close_ts",
    }
    assert set(df.columns) == expected_cols

    print("OK -- 14 rows, schema and trade values look correct.\n")
    print(df.to_string(index=False))


def test_normalize_trade_handles_both_field_names():
    # Live response shape (post-fixed-point migration)
    live = {
        "trade_id": "abc",
        "ticker": "KXBTC-x",
        "yes_price_dollars": "0.5600",
        "no_price_dollars": "0.4400",
        "count_fp": "10.00",
        "taker_side": "yes",
        "created_time": "2025-04-01T12:34:56Z",
    }
    n = _normalize_trade(live)
    assert n["yes_price"] == 0.56
    assert n["taker_side"] == "yes"
    assert n["timestamp"] == 1_743_510_896

    # Older / historical shape
    hist = {
        "trade_id": "def",
        "ticker": "KXBTC-x",
        "yes_price": "0.7200",
        "no_price": "0.2800",
        "count": "5",
        "taker_side": "no",
        "created_time": "2024-01-15T08:00:00Z",
    }
    n2 = _normalize_trade(hist)
    assert n2["yes_price"] == 0.72
    assert n2["taker_side"] == "no"
    assert n2["timestamp"] == 1_705_305_600

    print("OK -- _normalize_trade handles both live and historical shapes.")


if __name__ == "__main__":
    test_normalize_trade_handles_both_field_names()
    print()
    test_three_markets_one_unsettled()
