from __future__ import annotations

from pathlib import Path

from trading_agent.agents import Orchestrator
from trading_agent.backtest import Backtester, generate_synthetic_bars
from trading_agent.brokers import PaperBroker, ReplayBroker, RobinhoodBroker, SimulatedBroker
from trading_agent.db import KillSwitchRow, make_session_factory
from trading_agent.events import EventBus
from trading_agent.execution import ExecutionService
from trading_agent.features import compute_features
from trading_agent.monitoring import Monitor, bind_monitor
from trading_agent.portfolio import PortfolioEngine
from trading_agent.risk import HardRiskGateway
from trading_agent.schemas import AccountSnapshot, Mode, MarketSnapshot, utcnow
from trading_agent.settings import Settings
from trading_agent.strategies import default_strategies


class SystemHalt(RuntimeError):
    pass


class TradingSystem:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.settings.assert_not_accidental_live()
        self.sessions = make_session_factory(self.settings)
        self.bus = EventBus(self.sessions)
        self.monitor = Monitor()
        bind_monitor(self.monitor, self.bus)
        self.risk = HardRiskGateway(self.settings)
        self.broker = self._make_broker()
        self.execution = ExecutionService(
            self.broker, self.risk, self.sessions, self.bus, Mode(self.settings.mode)
        )
        self.orch = Orchestrator(default_strategies())
        self.portfolio = PortfolioEngine(self.settings)
        self._load_kill()

    def _make_broker(self):
        mode = self.settings.mode
        if mode == "live":
            # Still construct the adapter, but refuse trading until MCP is wired AND enable_live.
            broker = RobinhoodBroker(self.settings.robinhood_mcp_url, connected=False)
            if not self.settings.enable_live:
                raise SystemHalt("LIVE refused")
            if not broker.health():
                raise SystemHalt("LIVE refused: Robinhood adapter is not connected")
            return broker
        if mode == "paper":
            return PaperBroker(cash=self.settings.starting_cash, account_id=self.settings.account_id)
        if mode in {"shadow", "backtest"}:
            return SimulatedBroker(cash=self.settings.starting_cash, account_id=self.settings.account_id)
        if mode == "historical_replay":
            return ReplayBroker(cash=self.settings.starting_cash, account_id=self.settings.account_id)
        raise SystemHalt(f"unknown mode {mode}")

    def _load_kill(self) -> None:
        path = Path(self.settings.kill_switch_path)
        if path.exists():
            self.risk.engage_kill("kill file present")
            self.monitor.kill = True
        with self.sessions() as session:
            row = session.query(KillSwitchRow).order_by(KillSwitchRow.id.desc()).first()
            if row and row.engaged:
                self.risk.engage_kill(row.reason or "db kill switch")
                self.monitor.kill = True

    def engage_kill(self, reason: str, source: str = "operator") -> None:
        self.risk.engage_kill(reason)
        self.monitor.kill = True
        Path(self.settings.kill_switch_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.settings.kill_switch_path).write_text(reason, encoding="utf-8")
        with self.sessions() as session:
            session.add(KillSwitchRow(engaged=True, reason=reason, updated_at=utcnow()))
            session.commit()
        self.bus.publish("kill_switch", {"engaged": True, "reason": reason, "source": source})

    def status(self) -> dict:
        caps = self.broker.capabilities().model_dump()
        return {
            "mode": self.settings.mode,
            "enable_live": self.settings.enable_live,
            "kill": self.risk.kill,
            "halted": self.risk.halted,
            "halt_reason": self.risk.halt_reason,
            "broker": self.broker.name,
            "broker_caps": caps,
            "monitor": self.monitor.snapshot(),
            "disclaimer": "This system does not guarantee profits.",
        }

    def run_bar(
        self,
        snapshots: list[MarketSnapshot],
        frames: dict[str, object],
        news: list[tuple[str, str, str]] | None = None,
    ) -> dict:
        if self.settings.mode == "live":
            raise SystemHalt("LIVE path is locked until Robinhood MCP is connected")
        account = self.execution.startup_sync() if self.execution.last_account is None else self.broker.account()
        if not self.execution.reconcile() and self.settings.risk.halt_on_reconcile_fail:
            raise SystemHalt("reconciliation failed")

        integrity = self.orch.data.run(snapshots, self.settings.risk.max_data_age_seconds)
        self.risk.data_ok = bool(integrity["ok"])
        if not integrity["ok"]:
            self.risk.halted = True
            self.risk.halt_reason = "data integrity"
            return {"skipped": True, "reason": integrity["reasons"]}

        feats = {}
        prices = {}
        for snap in snapshots:
            frame = frames[snap.symbol]
            feats[snap.symbol] = compute_features(
                snap.symbol, frame["close"], frame.get("volume"), self.settings.lookback_bars
            )
            prices[snap.symbol] = snap.close
            if hasattr(self.broker, "set_price"):
                self.broker.set_price(snap.symbol, snap.close)

        signals = self.orch.technical.run(feats)
        regime = self.orch.regime.run(feats)
        if regime.value == "high_vol":
            critic = self.orch.critic.run(signals, regime)
        else:
            critic = self.orch.critic.run(signals, regime)
        if news:
            self.orch.news.run(news)
        live_signals = [
            s
            for s, c in zip(signals, critic, strict=True)
            if not (c.invalidators and c.signal.value == "flat")
        ]
        target = self.portfolio.build(
            account, live_signals, critic, self.orch.reputations(), prices, self.risk.drawdown(account.equity)
        )
        self.orch.portfolio_supervisor.run(target.notes)
        intents = self.portfolio.intents(target, account, prices, Mode(self.settings.mode))
        shadow = self.settings.mode == "shadow"
        results = []
        for intent in intents:
            snap = next(s for s in snapshots if s.symbol == intent.symbol)
            spread = 0.0 if snap.spread is None else (snap.spread / snap.mid) * 10_000
            decision, order = self.execution.handle_intent(
                intent,
                self.broker.account(),
                last_price=snap.close,
                spread_bps=spread,
                adv_notional=max(snap.volume * snap.close, 1.0),
                data_age_seconds=snap.data_freshness_seconds,
                uncertainty=0.2,
                shadow=shadow,
            )
            if not decision.allowed:
                self.orch.risk_supervisor.run(decision.reasons)
            results.append({"intent": intent.intent_id, "allowed": decision.allowed, "reasons": decision.reasons})
        self.monitor.last_equity = self.broker.account().equity
        self.monitor.peak_equity = max(self.monitor.peak_equity, self.monitor.last_equity)
        return {"intents": results, "status": self.status()}
