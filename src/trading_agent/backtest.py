from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent.agents import Orchestrator
from trading_agent.brokers.simulated import SimulatedBroker
from trading_agent.events import EventBus
from trading_agent.execution import ExecutionService
from trading_agent.features import compute_features
from trading_agent.marketdata import fetch_daily_bars
from trading_agent.portfolio import PortfolioEngine
from trading_agent.risk import HardRiskGateway
from trading_agent.schemas import Mode, MarketSnapshot
from trading_agent.settings import Settings
from trading_agent.strategies import Strategy, default_strategies, named_sleeves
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


def _bar_datetime(ts) -> object:
    dt = pd.Timestamp(ts).to_pydatetime()
    if getattr(dt, "tzinfo", None) is not None:
        dt = dt.replace(tzinfo=None)
    return dt


def _metrics(equity: pd.Series, fills: list[dict], start_cash: float, halt_reason: str) -> dict:
    if equity.empty:
        return {
            "start_cash": start_cash,
            "end_equity": start_cash,
            "n_bars": 0,
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "fills": 0,
            "avg_hold_days": None,
            "monthly_returns": [],
            "halt_reason": halt_reason,
        }
    rets = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    total = float(equity.iloc[-1] / start_cash - 1)
    cagr = float((equity.iloc[-1] / start_cash) ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) and rets.std() else 0.0
    peak = equity.cummax()
    dd = ((peak - equity) / peak).max()
    max_dd = float(dd) if pd.notna(dd) else 0.0
    calmar = float(cagr / max_dd) if max_dd > 1e-12 else 0.0
    monthly = (equity.resample("ME").last().pct_change().dropna() * 100).round(2)
    holds: list[float] = []
    lots: dict[str, list[list[float]]] = {}
    for fill in fills:
        qty = float(fill["quantity"])
        day_num = pd.Timestamp(fill["date"]).to_pydatetime().toordinal()
        if fill["side"] == "buy":
            lots.setdefault(fill["symbol"], []).append([qty, day_num])
        else:
            remaining = qty
            queue = lots.setdefault(fill["symbol"], [])
            while remaining > 1e-9 and queue:
                take = min(queue[0][0], remaining)
                holds.append(day_num - queue[0][1])
                queue[0][0] -= take
                remaining -= take
                if queue[0][0] <= 1e-9:
                    queue.pop(0)
    return {
        "start_cash": start_cash,
        "end_equity": float(equity.iloc[-1]),
        "n_bars": int(len(equity)),
        "total_return": total,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "fills": len(fills),
        "avg_hold_days": float(np.mean(holds)) if holds else None,
        "monthly_returns": [
            {"month": idx.strftime("%Y-%m"), "return_pct": float(val)} for idx, val in monthly.items()
        ],
        "halt_reason": halt_reason,
        "start": equity.index[0].strftime("%Y-%m-%d"),
        "end": equity.index[-1].strftime("%Y-%m-%d"),
    }


def _month_end_equity(equity: pd.Series) -> list[dict]:
    if equity.empty:
        return []
    monthly = equity.resample("ME").last()
    return [{"month": idx.strftime("%Y-%m"), "equity": round(float(val), 2)} for idx, val in monthly.items()]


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

    def _walk(
        self,
        bars: dict[str, pd.DataFrame],
        dates,
        seed_cash: float,
        strategies: list[Strategy] | None = None,
    ) -> dict:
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
        settings.risk.max_data_age_seconds = 10**9
        settings.risk.min_adv_notional = 1.0
        execu = ExecutionService(broker, risk, sessions, bus, Mode.BACKTEST)
        execu.startup_sync()
        orch = Orchestrator(strategies or default_strategies())
        port = PortfolioEngine(settings)
        curve: list[tuple[object, float]] = []
        fill_log: list[dict] = []
        fill_seen = 0

        for ts in dates:
            bar_dt = _bar_datetime(ts)
            snaps: list[MarketSnapshot] = []
            feats = {}
            px = {}
            for symbol, frame in bars.items():
                pit = frame.loc[frame.index <= ts]
                if len(pit) < settings.lookback_bars:
                    continue
                usable = pit.iloc[: -settings.latency_bars] if settings.latency_bars else pit
                if len(usable) < settings.lookback_bars:
                    continue
                row = pit.iloc[-1]
                px[symbol] = float(row["close"])
                broker.set_price(symbol, px[symbol])
                snaps.append(
                    MarketSnapshot(
                        symbol=symbol,
                        timestamp=bar_dt,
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

            if not snaps:
                continue
            integrity = orch.data.run(snaps, settings.risk.max_data_age_seconds)
            risk.data_ok = bool(integrity["ok"])
            if not integrity["ok"]:
                continue
            account = broker.account()
            risk.advance_clock(bar_dt, account.equity)
            risk.mark_equity(account.equity)
            signals = orch.technical.run(feats)
            regime = orch.regime.run(feats)
            orch.high_vol = regime.value == "high_vol"
            critic = orch.critic.run(signals, regime)
            live_signals = [
                s
                for s, c in zip(signals, critic, strict=True)
                if not (c.invalidators and c.signal.value == "flat")
            ]
            target = port.build(
                account,
                live_signals,
                critic,
                orch.reputations(),
                prices=px,
                drawdown=risk.drawdown(account.equity),
            )
            intents = port.intents(target, account, px, Mode.BACKTEST)
            spread = settings.spread_bps
            for intent in intents:
                last = px[intent.symbol]
                execu.handle_intent(
                    intent,
                    account,
                    last_price=last,
                    spread_bps=spread,
                    adv_notional=1e12,
                    data_age_seconds=0,
                    uncertainty=0.2,
                    shadow=False,
                    now=bar_dt,
                )
                account = broker.account()
            while fill_seen < len(broker.fills):
                fill = broker.fills[fill_seen]
                fill_log.append(
                    {
                        "date": pd.Timestamp(ts).strftime("%Y-%m-%d"),
                        "symbol": fill.symbol,
                        "side": fill.side.value,
                        "quantity": fill.quantity,
                        "price": fill.price,
                    }
                )
                fill_seen += 1
            curve.append((pd.Timestamp(ts), broker.account().equity))

        equity = pd.Series({ts: eq for ts, eq in curve}, dtype=float)
        if not equity.empty:
            equity.index = pd.to_datetime(equity.index)
        stats = _metrics(equity, fill_log, seed_cash, risk.halt_reason)
        stats["month_end_equity"] = _month_end_equity(equity)
        return stats

    def buy_and_hold(self, bars: dict[str, pd.DataFrame], symbol: str, dates) -> dict:
        settings = self.settings
        seed = settings.starting_cash
        if symbol not in bars or len(dates) <= settings.lookback_bars:
            return _metrics(pd.Series(dtype=float), [], seed, "no data")
        usable_dates = dates[settings.lookback_bars :]
        first = usable_dates[0]
        px0 = float(bars[symbol].loc[first, "close"])
        cost = (settings.slippage_bps + settings.spread_bps / 2) / 10_000
        qty = seed * (1 - cost) / px0
        equity = pd.Series(
            {pd.Timestamp(ts): qty * float(bars[symbol].loc[ts, "close"]) for ts in usable_dates}
        )
        fills = [
            {
                "date": pd.Timestamp(first).strftime("%Y-%m-%d"),
                "symbol": symbol,
                "side": "buy",
                "quantity": qty,
                "price": px0 * (1 + cost),
            }
        ]
        stats = _metrics(equity, fills, seed, "")
        stats["month_end_equity"] = _month_end_equity(equity)
        return stats

    def run_sleeves(
        self,
        bars: dict[str, pd.DataFrame],
        start: str,
        end: str,
    ) -> dict:
        dates = sorted(set().union(*[set(df.index) for df in bars.values()]))
        n = len(dates)
        oos = dates[int(n * 0.8) :]
        sleeves = []
        for sleeve_id, name, strategies in named_sleeves():
            full = self._walk(bars, dates, self.settings.starting_cash, strategies)
            oos_stats = self._walk(bars, oos, self.settings.starting_cash, strategies)
            sleeves.append(
                {
                    "id": sleeve_id,
                    "name": name,
                    "full": full,
                    "oos": oos_stats,
                }
            )
        spy = self.buy_and_hold(bars, "SPY", dates)
        spy_oos = self.buy_and_hold(bars, "SPY", oos)
        cash = {
            "start_cash": self.settings.starting_cash,
            "end_equity": self.settings.starting_cash,
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "fills": 0,
            "avg_hold_days": None,
            "n_bars": len(dates) - self.settings.lookback_bars,
        }
        return {
            "framework": "in-repo event-driven Backtester (same path as paper/shadow)",
            "why_not_vectorbt": (
                "VectorBT is faster for parameter sweeps but uses vectorized fills. "
                "These results must include HardRiskGateway, critic, fractional Kelly, "
                "and 1-bar latency, so the agent engine is the accurate framework."
            ),
            "universe": list(bars),
            "start": start,
            "end": end,
            "starting_cash": self.settings.starting_cash,
            "costs": {
                "slippage_bps": self.settings.slippage_bps,
                "spread_bps": self.settings.spread_bps,
                "fee_bps": self.settings.fee_bps,
                "latency_bars": self.settings.latency_bars,
            },
            "sleeves": sleeves,
            "spy_buy_and_hold": {"full": spy, "oos": spy_oos},
            "cash": cash,
            "disclaimer": "Past simulated performance does not guarantee profit.",
        }


def run_real_sleeves(
    start: str = "2019-01-02",
    end: str = "2026-08-15",
    settings: Settings | None = None,
) -> dict:
    settings = settings or Settings(mode="backtest")
    settings.mode = "backtest"
    bars = fetch_daily_bars(settings.universe, start=start, end=end)
    return Backtester(settings).run_sleeves(bars, start, end)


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
