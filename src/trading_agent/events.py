from __future__ import annotations

import json
from collections import defaultdict, deque
from datetime import datetime
from typing import Callable

from sqlalchemy.orm import Session

from trading_agent.db import AuditRow, EventRow
from trading_agent.schemas import utcnow


class EventBus:
    def __init__(self, session_factory=None) -> None:
        self._session_factory = session_factory
        self._subs: dict[str, list[Callable[[dict], None]]] = defaultdict(list)
        self.history: deque[tuple[str, dict]] = deque(maxlen=5000)

    def publish(self, kind: str, payload: dict, ts: datetime | None = None) -> None:
        ts = ts or utcnow()
        self.history.append((kind, payload))
        if self._session_factory is not None:
            with self._session_factory() as session:
                session.add(EventRow(ts=ts, kind=kind, payload=json.dumps(payload, default=str)))
                session.commit()
        for fn in self._subs.get(kind, []) + self._subs.get("*", []):
            fn(payload)

    def subscribe(self, kind: str, fn: Callable[[dict], None]) -> None:
        self._subs[kind].append(fn)

    def audit(self, session: Session, actor: str, action: str, detail: str) -> None:
        session.add(AuditRow(ts=utcnow(), actor=actor, action=action, detail=detail))
        session.commit()
