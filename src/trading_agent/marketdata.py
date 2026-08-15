from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from trading_agent.features import bars_to_snapshots
from trading_agent.schemas import MarketSnapshot, utcnow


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
