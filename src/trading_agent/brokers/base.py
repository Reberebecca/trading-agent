from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

from trading_agent.schemas import (
    AccountSnapshot,
    BrokerCapabilities,
    BrokerOrderResponse,
    ExecutableOrder,
    FillEvent,
    OrderStatus,
    PositionSnapshot,
)


class BrokerError(RuntimeError):
    pass


class BrokerNotConnectedError(BrokerError):
    pass


class UnsupportedBrokerFeature(BrokerError):
    pass


class Broker(ABC):
    name: str = "broker"

    @abstractmethod
    def capabilities(self) -> BrokerCapabilities: ...

    @abstractmethod
    def health(self) -> bool: ...

    @abstractmethod
    def account(self) -> AccountSnapshot: ...

    @abstractmethod
    def positions(self) -> list[PositionSnapshot]: ...

    @abstractmethod
    def submit(self, order: ExecutableOrder) -> BrokerOrderResponse: ...

    @abstractmethod
    def cancel(self, broker_order_id: str) -> BrokerOrderResponse: ...

    @abstractmethod
    def status(self, broker_order_id: str) -> BrokerOrderResponse: ...

    def replace(self, broker_order_id: str, order: ExecutableOrder) -> BrokerOrderResponse:
        raise UnsupportedBrokerFeature(f"{self.name} does not support replace")

    def sync(self) -> AccountSnapshot:
        return self.account()


def empty_account(account_id: str, cash: float, source: str) -> AccountSnapshot:
    now = datetime.utcnow()
    return AccountSnapshot(
        timestamp=now,
        account_id=account_id,
        cash=cash,
        buying_power=cash,
        equity=cash,
        gross_exposure=0.0,
        net_exposure=0.0,
        positions=[],
        source=source,
        healthy=True,
    )


def mark_account(
    account_id: str,
    cash: float,
    lots: dict[str, tuple[float, float]],
    prices: dict[str, float],
    source: str,
) -> AccountSnapshot:
    now = datetime.utcnow()
    positions: list[PositionSnapshot] = []
    gross = 0.0
    net = 0.0
    for symbol, (qty, avg) in lots.items():
        if abs(qty) < 1e-12:
            continue
        px = prices.get(symbol, avg)
        mv = qty * px
        positions.append(
            PositionSnapshot(
                timestamp=now,
                symbol=symbol,
                quantity=qty,
                avg_price=avg,
                market_price=px,
                market_value=mv,
                unrealized_pnl=(px - avg) * qty,
            )
        )
        gross += abs(mv)
        net += mv
    equity = cash + net
    return AccountSnapshot(
        timestamp=now,
        account_id=account_id,
        cash=cash,
        buying_power=max(cash, 0.0),
        equity=equity,
        gross_exposure=gross,
        net_exposure=net,
        positions=positions,
        source=source,
        healthy=True,
    )
