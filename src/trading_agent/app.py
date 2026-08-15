from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from trading_agent.backtest import Backtester
from trading_agent.settings import Settings
from trading_agent.system import TradingSystem

app = FastAPI(title="Trading Agent", version="0.1.0")
_system: TradingSystem | None = None


def get_system() -> TradingSystem:
    global _system
    if _system is None:
        _system = TradingSystem(Settings())
    return _system


@app.get("/health")
def health() -> dict:
    sys = get_system()
    return {"ok": not sys.risk.kill, "mode": sys.settings.mode, "broker": sys.broker.name}


@app.get("/status")
def status() -> dict:
    return get_system().status()


class KillBody(BaseModel):
    reason: str = "api"


@app.post("/kill")
def kill(body: KillBody) -> dict:
    get_system().engage_kill(body.reason, source="api")
    return {"kill": True, "reason": body.reason}


@app.post("/backtest")
def backtest() -> dict:
    return Backtester().run()


@app.post("/live")
def live() -> dict:
    raise HTTPException(status_code=403, detail="LIVE is locked until Robinhood MCP is connected")
