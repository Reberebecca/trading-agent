from __future__ import annotations

import argparse
import json

from trading_agent.backtest import Backtester, generate_synthetic_bars, leakage_check
from trading_agent.settings import Settings
from trading_agent.system import TradingSystem
from trading_agent.features import bars_to_snapshots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trading Agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest")
    sub.add_parser("shadow")
    sub.add_parser("paper")
    sub.add_parser("replay")
    sub.add_parser("status")
    live = sub.add_parser("live")
    live.add_argument("--i-understand-this-is-disabled", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "backtest":
        result = Backtester().run()
        print(json.dumps(result, indent=2, default=str))
        leaks = leakage_check(generate_synthetic_bars(["SPY"]))
        if leaks:
            raise SystemExit(f"leakage checks failed: {leaks}")
        return 0
    if args.cmd == "live":
        print("LIVE is locked. Robinhood MCP is not connected in this build.")
        return 2

    mode = {"shadow": "shadow", "paper": "paper", "replay": "historical_replay", "status": "paper"}[args.cmd]
    settings = Settings(mode=mode)
    system = TradingSystem(settings)
    if args.cmd == "status":
        print(json.dumps(system.status(), indent=2, default=str))
        return 0
    bars = generate_synthetic_bars(settings.universe, n=80)
    last = {s: df.iloc[-40:] for s, df in bars.items()}
    snaps = []
    for symbol, df in last.items():
        snaps.extend(bars_to_snapshots(symbol, df.iloc[[-1]], source=mode))
    out = system.run_bar(snaps, last)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
