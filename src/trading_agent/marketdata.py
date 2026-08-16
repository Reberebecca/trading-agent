from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import httpx
import pandas as pd

from trading_agent.features import bars_to_snapshots
from trading_agent.schemas import MarketSnapshot
from trading_agent.settings import ROOT


class MarketData(ABC):
    @abstractmethod
    def history(self, symbol: str) -> pd.DataFrame: ...

    @abstractmethod
    def latest(self, symbols: list[str]) -> list[MarketSnapshot]: ...


class ReplayMarketData(MarketData):
    def __init__(self, frames: dict[str, pd.DataFrame], cursor: int = 0) -> None:
        self.frames = frames
        self.cursor = cursor

    def history(self, symbol: str) -> pd.DataFrame:
        frame = self.frames[symbol]
        return frame.iloc[: self.cursor + 1]

    def latest(self, symbols: list[str]) -> list[MarketSnapshot]:
        snaps = []
        for symbol in symbols:
            hist = self.history(symbol)
            snaps.extend(bars_to_snapshots(symbol, hist.iloc[[-1]], source="replay"))
            for snap in snaps[-1:]:
                snap.data_freshness_seconds = 0.0
        return snaps

    def step(self) -> None:
        self.cursor += 1


class MockMarketData(ReplayMarketData):
    pass


def _normalize_bars(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    out.index = idx.normalize()
    cols = ["open", "high", "low", "close", "volume"]
    out = out[cols].astype(float).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out.dropna()


def _yahoo_chart(symbol: str, start: str, end: str) -> pd.DataFrame:
    start_ts = int(pd.Timestamp(start, tz="UTC").timestamp())
    end_ts = int(pd.Timestamp(end, tz="UTC").timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"period1": start_ts, "period2": end_ts, "interval": "1d", "events": "div,splits"}
    headers = {"User-Agent": "Mozilla/5.0 Trading-Agent/0.1"}
    with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
    payload = resp.json()["chart"]["result"][0]
    ts = payload["timestamp"]
    quote = payload["indicators"]["quote"][0]
    adj = payload["indicators"].get("adjclose", [{}])[0].get("adjclose")
    close = adj if adj else quote["close"]
    frame = pd.DataFrame(
        {
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": close,
            "volume": quote["volume"],
        },
        index=pd.to_datetime(ts, unit="s", utc=True),
    )
    return _normalize_bars(frame)


def _stooq_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
    headers = {"User-Agent": "Mozilla/5.0 Trading-Agent/0.1"}
    with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
    from io import StringIO

    frame = pd.read_csv(StringIO(resp.text), parse_dates=["Date"])
    frame = frame.rename(columns=str.lower).set_index("date")
    frame = _normalize_bars(frame)
    return frame.loc[start:end]


def fetch_daily_bars(
    symbols: list[str],
    start: str = "2019-01-02",
    end: str = "2026-08-15",
    cache_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Adjusted daily OHLCV. Yahoo first, Stooq fallback. Intersection-aligned."""
    cache_dir = cache_dir or (ROOT / "data" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        cache = cache_dir / f"{symbol}_{start}_{end}.csv"
        if cache.exists():
            frame = pd.read_csv(cache, parse_dates=["date"], index_col="date")
            out[symbol] = _normalize_bars(frame)
            continue
        try:
            frame = _yahoo_chart(symbol, start, end)
        except Exception:
            frame = _stooq_daily(symbol, start, end)
        if frame.empty:
            raise RuntimeError(f"no daily bars for {symbol}")
        frame.to_csv(cache, index_label="date")
        out[symbol] = frame
    idx = None
    for frame in out.values():
        idx = frame.index if idx is None else idx.intersection(frame.index)
    return {symbol: frame.loc[idx] for symbol, frame in out.items()}
