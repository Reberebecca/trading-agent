from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy.orm import Session, sessionmaker

from trading_agent.brokers.base import Broker
from trading_agent.db import FillRow, OrderRow, PositionRow
from trading_agent.events import EventBus
from trading_agent.risk import HardRiskGateway
from trading_agent.schemas import (
    AccountSnapshot,
    ExecutableOrder,
    FillEvent,
    Mode,
    OrderStatus,
    RiskDecision,
    Side,
    TradeIntent,
    utcnow,
)
from trading_agent.util import new_id


class ExecutionService:
    """Only this service may talk to a broker. Agents never submit orders."""

    def __init__(
        self,
        broker: Broker,
        risk: HardRiskGateway,
        sessions: sessionmaker,
        bus: EventBus,
        mode: Mode,
    ) -> None:
        self.broker = broker
        self.risk = risk
        self.sessions = sessions
        self.bus = bus
        self.mode = mode
        self.seen_keys: set[str] = set()
        self.last_account: AccountSnapshot | None = None

    def startup_sync(self) -> AccountSnapshot:
        if not self.broker.health():
            self.risk.broker_ok = False
            self.risk.engage_kill("broker unhealthy at startup")
            raise RuntimeError("refusing to trade: broker unhealthy")
        account = self.broker.sync()
        self.last_account = account
        self.risk.broker_ok = True
        self.risk.mark_equity(account.equity)
        with self.sessions() as session:
            self._persist_positions(session, account)
        self.bus.publish("account_sync", {"equity": account.equity, "cash": account.cash})
        return account

    def reconcile(self) -> bool:
        remote = self.broker.account()
        with self.sessions() as session:
            local = {row.symbol: row.quantity for row in session.query(PositionRow).all()}
        remote_map = {p.symbol: p.quantity for p in remote.positions}
        symbols = set(local) | set(remote_map)
        ok = True
        for symbol in symbols:
            if abs(local.get(symbol, 0.0) - remote_map.get(symbol, 0.0)) > 1e-6:
                ok = False
        cash_ok = True
        if self.last_account is not None and abs(self.last_account.cash - remote.cash) > 1.0:
            # Allow small drift from fees; large gap is a cash break.
            if abs(self.last_account.cash - remote.cash) > max(25.0, 0.02 * remote.equity):
                cash_ok = False
        self.risk.reconcile_ok = ok
        self.risk.cash_ok = cash_ok
        if not ok:
            self.risk.halted = True
            self.risk.halt_reason = "position mismatch"
        if not cash_ok:
            self.risk.halted = True
            self.risk.halt_reason = "cash mismatch"
        self.last_account = remote
        return ok and cash_ok

    def handle_intent(
        self,
        intent: TradeIntent,
        account: AccountSnapshot,
        last_price: float,
        spread_bps: float,
        adv_notional: float,
        data_age_seconds: float,
        uncertainty: float,
        shadow: bool = False,
        now: datetime | None = None,
    ) -> tuple[RiskDecision, ExecutableOrder | None]:
        now = now or utcnow()
        if intent.idempotency_key in self.seen_keys:
            decision = RiskDecision(
                allowed=False,
                reasons=["duplicate idempotency key"],
                intent_id=intent.intent_id,
                timestamp=utcnow(),
            )
            self.bus.publish("duplicate_order", {"intent_id": intent.intent_id})
            return decision, None
        with self.sessions() as session:
            existing = session.query(OrderRow).filter_by(idempotency_key=intent.idempotency_key).first()
            if existing is not None:
                decision = RiskDecision(
                    allowed=False,
                    reasons=["duplicate idempotency key"],
                    intent_id=intent.intent_id,
                    timestamp=utcnow(),
                )
                return decision, None

        qty = intent.quantity if intent.quantity is not None else intent.notional / max(last_price, 1e-9)
        intent.quantity = qty
        decision = self.risk.evaluate(
            intent,
            account,
            last_price=last_price,
            spread_bps=spread_bps,
            adv_notional=adv_notional,
            data_age_seconds=data_age_seconds,
            forecast_age_seconds=0.0,
            uncertainty=uncertainty,
            now=now,
        )
        self.bus.publish("risk_decision", decision.model_dump(mode="json"))
        order = ExecutableOrder(
            order_id=new_id("ord"),
            intent_id=intent.intent_id,
            idempotency_key=intent.idempotency_key,
            timestamp=utcnow(),
            symbol=intent.symbol,
            side=intent.side,
            quantity=qty,
            notional=intent.notional,
            mode=self.mode,
            strategy_id=intent.strategy_id,
        )
        if not decision.allowed:
            self._store_order(intent, qty, OrderStatus.RISK_REJECTED, order.order_id)
            return decision, None

        self.seen_keys.add(intent.idempotency_key)
        self._store_order(intent, qty, OrderStatus.SUBMITTING, order.order_id)

        if shadow or self.mode.value == "shadow":
            self._update_order(order.order_id, OrderStatus.FILLED, "shadow-no-submit")
            self.bus.publish("shadow_order", order.model_dump(mode="json"))
            return decision, order

        resp = self.broker.submit(order)
        status = resp.status
        if status == OrderStatus.UNKNOWN:
            self.risk.halted = True
            self.risk.halt_reason = "unknown broker status; no blind retry"
            self._update_order(order.order_id, OrderStatus.UNKNOWN, resp.broker_order_id)
            self.bus.publish("incident", {"code": "unknown_order_status", "halt": True})
            return decision, order

        self._update_order(order.order_id, status, resp.broker_order_id)
        if status in {OrderStatus.FILLED, OrderStatus.PARTIAL} and resp.raw:
            fill_qty = float(resp.raw.get("fill_qty", qty))
            fill_px = float(resp.raw.get("fill_price", last_price))
            fee = float(resp.raw.get("fee", 0.0))
            fill = FillEvent(
                fill_id=new_id("fill"),
                order_id=order.order_id,
                timestamp=utcnow(),
                symbol=order.symbol,
                side=order.side,
                quantity=fill_qty,
                price=fill_px,
                fee=fee,
            )
            self._store_fill(fill)
            self.risk.note_fill(fill_qty * fill_px, account.equity)
            self.bus.publish("fill", fill.model_dump(mode="json"))
            synced = self.broker.account()
            self.last_account = synced
            with self.sessions() as session:
                self._persist_positions(session, synced)
        return decision, order

    def _store_order(self, intent: TradeIntent, qty: float, status: OrderStatus, order_id: str | None) -> None:
        oid = order_id or new_id("ord")
        now = utcnow()
        with self.sessions() as session:
            session.add(
                OrderRow(
                    id=oid,
                    intent_id=intent.intent_id,
                    idempotency_key=intent.idempotency_key,
                    symbol=intent.symbol,
                    side=intent.side.value,
                    quantity=qty,
                    status=status.value,
                    broker_order_id=None,
                    created_at=now,
                    updated_at=now,
                    json=intent.model_dump_json(),
                )
            )
            session.commit()

    def _update_order(self, order_id: str, status: OrderStatus, broker_id: str | None) -> None:
        with self.sessions() as session:
            row = session.get(OrderRow, order_id)
            if row is None:
                return
            row.status = status.value
            row.broker_order_id = broker_id
            row.updated_at = utcnow()
            session.commit()

    def _store_fill(self, fill: FillEvent) -> None:
        with self.sessions() as session:
            session.add(
                FillRow(
                    id=fill.fill_id,
                    order_id=fill.order_id,
                    symbol=fill.symbol,
                    quantity=fill.quantity,
                    price=fill.price,
                    fee=fill.fee,
                    ts=fill.timestamp,
                )
            )
            session.commit()

    def _persist_positions(self, session: Session, account: AccountSnapshot) -> None:
        session.query(PositionRow).delete()
        for pos in account.positions:
            session.add(
                PositionRow(
                    symbol=pos.symbol,
                    quantity=pos.quantity,
                    avg_price=pos.avg_price,
                    updated_at=pos.timestamp,
                )
            )
        session.commit()
