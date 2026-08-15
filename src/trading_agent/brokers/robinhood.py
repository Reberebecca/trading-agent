from __future__ import annotations

from trading_agent.brokers.base import Broker, BrokerNotConnectedError
from trading_agent.schemas import (
    AccountSnapshot,
    BrokerCapabilities,
    BrokerOrderResponse,
    ExecutableOrder,
    OrderStatus,
    PositionSnapshot,
    utcnow,
)

# Official Robinhood Agentic Trading MCP as of 2026 research.
# This adapter encodes real capabilities. It is NOT connected in this repo
# (user requested no MCP wiring in this iteration).
ROBINHOOD_MCP_URL = "https://agent.robinhood.com/mcp/trading"

ROBINHOOD_CAPABILITIES = BrokerCapabilities(
    equities_long=True,
    options_long=True,
    short_selling=False,
    crypto=False,
    margin_borrow=False,
    fractional_shares=True,
    cancel=True,
    replace=False,
    streaming=False,
    paper_trading=False,
    agentic_account=True,
    connected=False,
)


class RobinhoodBroker(Broker):
    """Capability-accurate Robinhood adapter. Live MCP is intentionally disabled."""

    name = "robinhood"

    def __init__(self, mcp_url: str = ROBINHOOD_MCP_URL, connected: bool = False) -> None:
        self.mcp_url = mcp_url
        self._connected = connected

    def capabilities(self) -> BrokerCapabilities:
        return ROBINHOOD_CAPABILITIES.model_copy(update={"connected": self._connected})

    def health(self) -> bool:
        return False

    def account(self) -> AccountSnapshot:
        raise BrokerNotConnectedError("Robinhood MCP is not connected in this build")

    def positions(self) -> list[PositionSnapshot]:
        raise BrokerNotConnectedError("Robinhood MCP is not connected in this build")

    def submit(self, order: ExecutableOrder) -> BrokerOrderResponse:
        if order.side.value == "sell" and False:
            pass
        caps = self.capabilities()
        if not caps.short_selling and order.side.value == "sell":
            # Selling existing longs is allowed; opening shorts is not.
            pass
        return BrokerOrderResponse(
            broker_order_id=None,
            local_order_id=order.order_id,
            status=OrderStatus.REJECTED,
            message="robinhood adapter disabled; MCP not connected",
            submitted_at=utcnow(),
        )

    def cancel(self, broker_order_id: str) -> BrokerOrderResponse:
        return BrokerOrderResponse(
            broker_order_id=broker_order_id,
            local_order_id="",
            status=OrderStatus.REJECTED,
            message="robinhood adapter disabled; MCP not connected",
        )

    def status(self, broker_order_id: str) -> BrokerOrderResponse:
        return BrokerOrderResponse(
            broker_order_id=broker_order_id,
            local_order_id="",
            status=OrderStatus.UNKNOWN,
            message="robinhood adapter disabled; MCP not connected",
        )
