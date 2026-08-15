from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent.agents import Orchestrator
from trading_agent.brokers.simulated import SimulatedBroker
from trading_agent.events import EventBus
from trading_agent.execution import ExecutionService
from trading_agent.features import compute_features
from trading_agent.portfolio import PortfolioEngine
from trading_agent.risk import HardRiskGateway
from trading_agent.schemas import Mode, MarketSnapshot, utcnow
from trading_agent.settings import Settings
from trading_agent.strategies import default_strategies
from trading_agent.db import make_session_factory


def generate_synthetic_bars(
    symbols: list[str],
    n: int = 260,
    seed: int = 7,
    start: str = "2024-01-02",
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    out: dict[str, pd.DataFrame] = {}
    for i, symbol in enumerate(symbols):
        rets = rng.normal(0.0003, 0.012, size=n)
        if n > 45:
            rets[min(40 + i, n - 5)] = -0.04
        if n > 130:
            rets[min(120 + i, n - 5)] = -0.035
        price = 100 * np.exp(np.cumsum(rets))
        high = price * (1 + rng.uniform(0.001, 0.01, size=n))
        low = price * (1 - rng.uniform(0.001, 0.01, size=n))
        open_ = np.roll(price, 1)
        open_[0] = price[0]
        vol = rng.integers(1_000_000, 5_000_000, size=n)
        out[symbol] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": price, "volume": vol, "vwap": price},
            index=idx,
        )
    return out


def load_sample_bars(path: Path | None = None) -> dict[str, pd.DataFrame]:
    if path and path.exists():
        frame = pd.read_csv(path, parse_dates=["date"])
        out: dict[str, pd.DataFrame] = {}
        for symbol, part in frame.groupby("symbol"):
            part = part.set_index("date").sort_index()
            out[str(symbol)] = part[["open", "high", "low", "close", "volume"]]
        return out
    return generate_synthetic_bars(["SPY", "QQQ", "IWM", "TLT", "GLD"])


class Backtester:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings(mode="backtest")
        self.settings.mode = "backtest"

    def run(self, bars: dict[str, pd.DataFrame] | None = None) -> dict:
        bars = bars or generate_synthetic_bars(self.settings.universe)
        # Point-in-time: iterate dates, features use data <= t only.
        dates = sorted(set().union(*[set(df.index) for df in bars.values()]))
        n = len(dates)
        train_end = int(n * 0.6)
        val_end = int(n * 0.8)
        splits = {
            "train": dates[:train_end],
            "validation": dates[train_end:val_end],
            "test": dates[val_end:],
        }
        test_stats = self._walk(bars, splits["test"], seed_cash=self.settings.starting_cash)
        walk = self.walk_forward(bars, train=80, test=40)
        return {
            "mode": "backtest",
            "splits": {k: len(v) for k, v in splits.items()},
            "test": test_stats,
            "walk_forward": walk,
            "disclaimer": "Past simulated performance does not guarantee profit.",
        }

    def walk_forward(self, bars: dict[str, pd.DataFrame], train: int = 80, test: int = 40) -> list[dict]:
        dates = sorted(set().union(*[set(df.index) for df in bars.values()]))
        folds = []
        i = 0
        while i + train + test <= len(dates):
            window = dates[i + train : i + train + test]
            folds.append(self._walk(bars, window, seed_cash=self.settings.starting_cash))
            i += test
        return folds

    def _walk(self, bars: dict[str, pd.DataFrame], dates, seed_cash: float) -> dict:
        settings = self.settings
        prices = {s: float(bars[s].iloc[0]["close"]) for s in bars}
        broker = SimulatedBroker(
            cash=seed_cash,
            prices=prices,
            slippage_bps=settings.slippage_bps,
            fee_bps=settings.fee_bps,
        )
        sessions = make_session_factory(Settings(database_url="sqlite:///:memory:", mode="backtest"))
        bus = EventBus()
        risk = HardRiskGateway(settings)
        risk.market_open = True
        # Synthetic daily bars are "fresh" inside the backtest clock.
        settings.risk.max_data_age_seconds = 10**9
        settings.risk.min_adv_notional = 1.0
        execu = ExecutionService(broker, risk, sessions, bus, Mode.BACKTEST)
        account = execu.startup_sync()
        orch = Orchestrator(default_strategies())
        port = PortfolioEngine(settings)
        equity_curve = []

        for i, ts in enumerate(dates):
            if i < settings.lookback_bars:
                continue
            snaps: list[MarketSnapshot] = []
            feats = {}
            px = {}
            for symbol, frame in bars.items():
                pit = frame.loc[frame.index <= ts]
                if len(pit) < settings.lookback_bars:
                    continue
                # latency: act on previous bar's close (no look-ahead fill on same bar)
                usable = pit.iloc[: -settings.latency_bars] if settings.latency_bars else pit
                if len(usable) < settings.lookback_bars:
                    continue
                row = pit.iloc[-1]
                px[symbol] = float(row["close"])
                broker.set_price(symbol, px[symbol])
                snaps.append(
                    MarketSnapshot(
                        symbol=symbol,
                        timestamp=pd.Timestamp(ts).to_pydatetime(),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row["volume"]),
                        bid=float(row["close"]) * 0.9998,
                        ask=float(row["close"]) * 1.0002,
                        source="backtest",
                        data_freshness_seconds=0,
                    )
                )
                feats[symbol] = compute_features(symbol, usable["close"], usable["volume"], settings.lookback_bars)

            integrity = orch.data.run(snaps, settings.risk.max_data_age_seconds)
            risk.data_ok = bool(integrity["ok"])
            if not integrity["ok"]:
                continue
            signals = orch.technical.run(feats)
            regime = orch.regime.run(feats)
            orch.high_vol = regime.value == "high_vol"
            critic = orch.critic.run(signals, regime)
            # Drop signals the critic flattened.
            blocked = {c.symbol for c in critic if c.signal.value == "flat" and c.invalidators}
            live_signals = [s for s in signals if s.symbol not in blocked]
            account = broker.account()
            risk.mark_equity(account.equity)
            target = port.build(
                account,
                live_signals,
                critic,
                orch.reputations(),
                prices=px,
                drawdown=risk.drawdown(account.equity),
            )
            intents = port.intents(target, account, px, Mode.BACKTEST)
            for intent in intents:
                last = px[intent.symbol]
                spread = 4.0
                execu.handle_intent(
                    intent,
                    account,
                    last_price=last,
                    spread_bps=spread,
                    adv_notional=1e12,
                    data_age_seconds=0,
                    uncertainty=0.2,
                    shadow=False,
                )
                account = broker.account()
            equity_curve.append(account.equity)

        rets = pd.Series(equity_curve).pct_change().dropna()
        sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) and rets.std() else 0.0
        max_dd = 0.0
        peak = equity_curve[0] if equity_curve else seed_cash
        for x in equity_curve:
            peak = max(peak, x)
            max_dd = max(max_dd, (peak - x) / peak if peak else 0)
        return {
            "start_cash": seed_cash,
            "end_equity": equity_curve[-1] if equity_curve else seed_cash,
            "n_bars": len(equity_curve),
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "fills": len(broker.fills),
        }


def leakage_check(bars: dict[str, pd.DataFrame], lookback: int = 20) -> list[str]:
    """Fail if features at t would need t+1 data."""
    errors = []
    for symbol, frame in bars.items():
        for i in range(lookback, len(frame)):
            as_of = frame.index[i]
            pit = frame.loc[frame.index <= as_of]
            if pit.index.max() > as_of:
                errors.append(f"{symbol} look-ahead at {as_of}")
            feat = compute_features(symbol, pit["close"], pit["volume"], lookback)
            if feat.timestamp > pd.Timestamp(as_of).to_pydatetime():
                errors.append(f"{symbol} feature timestamp in the future")
    return errors
