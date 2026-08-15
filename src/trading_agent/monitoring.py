from __future__ import annotations

from dataclasses import dataclass, field

from trading_agent.events import EventBus
from trading_agent.schemas import KillSwitchEvent, utcnow


@dataclass
class Monitor:
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    fill_count: int = 0
    reject_count: int = 0
    risk_rejects: int = 0
    duplicate_count: int = 0
    kill: bool = False
    incidents: list[dict] = field(default_factory=list)
    last_equity: float = 0.0
    peak_equity: float = 0.0

    def on_fill(self, notional_pnl: float, fee: float) -> None:
        self.realized_pnl += notional_pnl - fee
        self.fill_count += 1

    def on_reject(self) -> None:
        self.reject_count += 1

    def snapshot(self) -> dict:
        dd = 0.0
        if self.peak_equity > 0:
            dd = max(0.0, (self.peak_equity - self.last_equity) / self.peak_equity)
        return {
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "net_pnl": self.realized_pnl + self.unrealized_pnl,
            "fill_count": self.fill_count,
            "reject_count": self.reject_count,
            "risk_rejects": self.risk_rejects,
            "duplicate_count": self.duplicate_count,
            "drawdown": dd,
            "kill": self.kill,
            "fill_rate": self.fill_count / max(self.fill_count + self.reject_count, 1),
        }


def bind_monitor(monitor: Monitor, bus: EventBus) -> None:
    def on_fill(payload: dict) -> None:
        monitor.on_fill(0.0, float(payload.get("fee", 0.0)))

    def on_dup(payload: dict) -> None:
        monitor.duplicate_count += 1

    def on_risk(payload: dict) -> None:
        if not payload.get("allowed", True):
            monitor.risk_rejects += 1
            monitor.on_reject()

    def on_kill(payload: dict) -> None:
        monitor.kill = bool(payload.get("engaged", True))

    bus.subscribe("fill", on_fill)
    bus.subscribe("duplicate_order", on_dup)
    bus.subscribe("risk_decision", on_risk)
    bus.subscribe("kill_switch", on_kill)
