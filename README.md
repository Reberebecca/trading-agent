# Trading Agent

Production-style autonomous multi-agent trading system.

This software does **not** guarantee profits. It can lose money. Default mode never sends live broker orders.

## What is implemented

- Typed schemas for snapshots, signals, intents, risk, orders, fills, accounts
- 8 agents with non-overlapping jobs (most are deterministic code, not LLM chat)
- 5 strategies: mean reversion, dual-MA momentum, overnight drift, cross-sectional momentum, long-only relative value
- Shared live/backtest signal code
- Portfolio engine: volatility targeting + **fractional** Kelly (never full Kelly)
- Deterministic hard-risk gateway (position, loss, drawdown, stale data, kill switch, …)
- Execution state machine with idempotency; **no blind resubmit** on unknown broker status
- Brokers: simulated / paper / replay, plus a **capability-accurate Robinhood adapter that is not connected**
- Modes: `backtest`, `historical_replay`, `shadow`, `paper`, `live` (live is locked)
- Walk-forward backtest, leakage check, audit log, monitoring snapshot
- FastAPI process, Docker Compose, tests, CI

Agents never talk to the broker. Only `ExecutionService` can submit, and only after the risk gateway.

## Install

```bash
cd ~/Trading-Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

## Commands

```bash
make test
python -m trading_agent.cli backtest
python -m trading_agent.cli shadow
python -m trading_agent.cli paper
python -m trading_agent.cli replay
uvicorn trading_agent.app:app --port 8000
```

Docker:

```bash
docker compose up --build
```

## Risk defaults

See `config/settings.yaml` and `src/trading_agent/settings.py` (`RiskLimits`).

Kill switch: write any text to `data/KILL`, or `POST /kill`.

## Robinhood / Live

Robinhood MCP is **not wired in this build**. The adapter records real 2026 capabilities (long stocks/options, no short, no crypto, no margin borrow, cancel yes, replace no) and refuses orders.

Live requires **all** of:

1. `TRADING_AGENT_MODE=live`
2. `TRADING_AGENT_ENABLE_LIVE=true`
3. A healthy connected adapter (currently always false)
4. Kill switch off, risk + data healthy, account sync success

`POST /live` returns 403 on purpose.

## Tests

```bash
pytest -q
```

## Real limits

- No live Robinhood connection yet
- LLM news agents are optional and off by default
- Market data in this repo is synthetic / replay (no paid feed)
- Single-host process, SQLite by default
- US-session calendar is an approximation
- Results in backtests are not a promise of future returns
