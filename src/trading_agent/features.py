from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trading_agent.schemas import FeatureSnapshot, MarketSnapshot, utcnow


def bars_to_snapshots(symbol: str, frame: pd.DataFrame, source: str = "history") -> list[MarketSnapshot]:
    out: list[MarketSnapshot] = []
    for ts, row in frame.iterrows():
        close = float(row["close"])
        spread = close * 0.0004
        out.append(
            MarketSnapshot(
                symbol=symbol,
                timestamp=pd.Timestamp(ts).to_pydatetime(),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=close,
                volume=float(row.get("volume", 0.0)),
                bid=close - spread / 2,
                ask=close + spread / 2,
                vwap=float(row.get("vwap", close)),
                source=source,
                data_freshness_seconds=0.0,
            )
        )
    return out


def compute_features(symbol: str, closes: pd.Series, volumes: pd.Series | None, lookback: int) -> FeatureSnapshot:
    if volumes is None:
        volumes = pd.Series(np.nan, index=closes.index)
    window = closes.iloc[-lookback:] if len(closes) >= lookback else closes
    std = float(window.std(ddof=0)) if len(window) else 0.0
    z = None
    if std > 0:
        z = float((window.iloc[-1] - window.mean()) / std)
    sma_fast = float(closes.iloc[-min(10, len(closes)) :].mean())
    sma_slow = float(closes.iloc[-min(30, len(closes)) :].mean())
    rets = closes.pct_change().dropna()
    vol = float(rets.iloc[-lookback:].std(ddof=0) * np.sqrt(252)) if len(rets) else None
    overnight = None
    if len(closes) >= 2:
        overnight = float(closes.iloc[-1] / closes.iloc[-2] - 1)
    lookback_return = None
    if len(window) >= 2 and float(window.iloc[0]) > 0:
        lookback_return = float(window.iloc[-1] / window.iloc[0] - 1)
    vol_ratio = None
    if volumes.notna().sum() >= lookback:
        vol_ratio = float(volumes.iloc[-1] / max(volumes.iloc[-lookback:].mean(), 1e-9))
    rsi = _rsi(closes, 14)
    idx = closes.index[-1]
    if isinstance(idx, pd.Timestamp):
        ts = idx.to_pydatetime()
    else:
        ts = utcnow()
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=ts,
        lookback=lookback,
        zscore=z,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        rsi=rsi,
        realized_vol=vol,
        overnight_return=overnight,
        lookback_return=lookback_return,
        volume_ratio=vol_ratio,
    )


def _rsi(closes: pd.Series, period: int) -> float | None:
    if len(closes) < period + 1:
        return None
    delta = closes.diff()
    up = delta.clip(lower=0).rolling(period).mean()
    down = (-delta.clip(upper=0)).rolling(period).mean()
    rs = up / down.replace(0, np.nan)
    value = 100 - (100 / (1 + rs.iloc[-1]))
    if np.isnan(value):
        return None
    return float(value)


@dataclass
class PointInTimeStore:
    """Bars are only visible at or before as_of. Used to block look-ahead."""

    frames: dict[str, pd.DataFrame]

    def slice_until(self, symbol: str, as_of) -> pd.DataFrame:
        frame = self.frames[symbol]
        return frame.loc[frame.index <= pd.Timestamp(as_of)]
