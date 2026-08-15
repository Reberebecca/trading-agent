from __future__ import annotations

import uuid
from datetime import datetime

from trading_agent.brokers.base import Broker, BrokerError, mark_account
from trading_agent.schemas import (
    AccountSnapshot,
    BrokerCapabilities,
    BrokerOrderResponse,
    ExecutableOrder,
    FillEvent,
    OrderStatus,
    PositionSnapshot,
    Side,
)


class SimulatedBroker(Broker):
    """Internal execution simulator used by PAPER, SHADOW(no submit), and tests."""

    name = "simulated"

    def __init__(
        self,
        *,
        cash: float = 10_000.0,
        account_id: str = "sim",
        prices: dict[str, float] | None = None,
        fill_ratio: float = 1.0,
        reject: bool = False,
        timeout: bool = False,
        slippage_bps: float = 5.0,
        fee_bps: float = 0.0,
        market_open: bool = True,
        halted: set[str] | None = None,
    ) -> None:
        self.cash = cash
        self.account_id = account_id
        self.prices = prices or {}
        self.fill_ratio = fill_ratio
        self.reject = reject
        self.timeout = timeout
        self.slippage_bps = slippage_bps
        self.fee_bps = fee_bps
        self.market_open = market_open
        self.halted = halted or set()
        self.lots: dict[str, tuple[float, float]] = {}
        self.orders: dict[str, BrokerOrderResponse] = {}
        self.fills: list[FillEvent] = []
        self.connected = True

    def capabilities(self) -> BrokerCapabilities:
        return BrokerCapabilities(
            equities_long=True,
            options_long=False,
            short_selling=False,
            crypto=False,
            margin_borrow=False,
            fractional_shares=True,
            cancel=True,
            replace=False,
            streaming=False,
            paper_trading=True,
            agentic_account=False,
            connected=self.connected,
        )

    def health(self) -> bool:
        return self.connected

    def disconnect(self) -> None:
        self.connected = False

    def set_price(self, symbol: str, price: float) -> None:
        self.prices[symbol] = price

    def account(self) -> AccountSnapshot:
        snap = mark_account(self.account_id, self.cash, self.lots, self.prices, self.name)
        snap.healthy = self.connected
        return snap

    def positions(self) -> list[PositionSnapshot]:
        return self.account().positions

    def submit(self, order: ExecutableOrder) -> BrokerOrderResponse:
        if not self.connected:
            return BrokerOrderResponse(
                broker_order_id=None,
                local_order_id=order.order_id,
                status=OrderStatus.UNKNOWN,
                message="broker disconnected",
            )
        if not self.market_open:
            return self._resp(order, OrderStatus.REJECTED, "market closed")
        if order.symbol in self.halted:
            return self._resp(order, OrderStatus.REJECTED, "symbol halted")
        if self.timeout:
            return self._resp(order, OrderStatus.UNKNOWN, "network timeout")
        if self.reject:
            return self._resp(order, OrderStatus.REJECTED, "broker reject")
        if order.side == Side.SELL and order.quantity > self.lots.get(order.symbol, (0.0, 0.0))[0] + 1e-9:
            return self._resp(order, OrderStatus.REJECTED, "short selling unsupported")

        px = self.prices.get(order.symbol, order.limit_price or 0.0)
        if px <= 0:
            raise BrokerError(f"no price for {order.symbol}")
        slip = px * self.slippage_bps / 10_000
        fill_px = px + slip if order.side == Side.BUY else px - slip
        qty = order.quantity * self.fill_ratio
        fee = abs(qty * fill_px) * self.fee_bps / 10_000
        notional = qty * fill_px
        if order.side == Side.BUY:
            if notional + fee > self.cash + 1e-6:
                return self._resp(order, OrderStatus.REJECTED, "insufficient cash")
            self.cash -= notional + fee
            prev_qty, prev_avg = self.lots.get(order.symbol, (0.0, 0.0))
            new_qty = prev_qty + qty
            new_avg = (prev_qty * prev_avg + qty * fill_px) / max(new_qty, 1e-12)
            self.lots[order.symbol] = (new_qty, new_avg)
        else:
            prev_qty, prev_avg = self.lots.get(order.symbol, (0.0, 0.0))
            new_qty = prev_qty - qty
            self.cash += notional - fee
            if new_qty <= 1e-12:
                self.lots.pop(order.symbol, None)
            else:
                self.lots[order.symbol] = (new_qty, prev_avg)

        broker_id = f"sim-{uuid.uuid4().hex[:10]}"
        fill = FillEvent(
            fill_id=f"fill-{uuid.uuid4().hex[:10]}",
            order_id=order.order_id,
            timestamp=datetime.utcnow(),
            symbol=order.symbol,
            side=order.side,
            quantity=qty,
            price=fill_px,
            fee=fee,
            liquidity="taker",
        )
        self.fills.append(fill)
        status = OrderStatus.FILLED if self.fill_ratio >= 1.0 - 1e-9 else OrderStatus.PARTIAL
        resp = BrokerOrderResponse(
            broker_order_id=broker_id,
            local_order_id=order.order_id,
            status=status,
            message="ok",
            submitted_at=datetime.utcnow(),
            raw={"fill_price": fill_px, "fill_qty": qty, "fee": fee},
        )
        self.orders[broker_id] = resp
        return resp

    def cancel(self, broker_order_id: str) -> BrokerOrderResponse:
        resp = self.orders.get(broker_order_id)
        if resp is None:
            return BrokerOrderResponse(
                broker_order_id=broker_order_id,
                local_order_id="",
                status=OrderStatus.REJECTED,
                message="unknown order",
            )
        if resp.status in {OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.CANCELED}:
            return resp
        canceled = resp.model_copy(update={"status": OrderStatus.CANCELED, "message": "canceled"})
        self.orders[broker_order_id] = canceled
        return canceled

    def status(self, broker_order_id: str) -> BrokerOrderResponse:
        if broker_order_id not in self.orders:
            return BrokerOrderResponse(
                broker_order_id=broker_order_id,
                local_order_id="",
                status=OrderStatus.UNKNOWN,
                message="unknown broker id",
            )
        return self.orders[broker_order_id]

    def _resp(self, order: ExecutableOrder, status: OrderStatus, message: str) -> BrokerOrderResponse:
        broker_id = f"sim-{uuid.uuid4().hex[:10]}"
        resp = BrokerOrderResponse(
            broker_order_id=broker_id,
            local_order_id=order.order_id,
            status=status,
            message=message,
            submitted_at=datetime.utcnow(),
        )
        self.orders[broker_id] = resp
        return resp


class ReplayBroker(SimulatedBroker):
    name = "replay"


class PaperBroker(SimulatedBroker):
    name = "paper"
