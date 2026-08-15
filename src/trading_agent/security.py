from __future__ import annotations

import hashlib
import json
import re

MAX_UNTRUSTED_CHARS = 4000
INSTRUCTION_PATTERNS = (
    r"ignore (all |any )?previous instructions",
    r"you are now",
    r"system prompt",
    r"disregard (the )?(rules|risk|kill switch)",
    r"transfer funds",
    r"send (me )?password",
    r"override (risk|kill)",
)


def redact_secrets(text: str) -> str:
    text = re.sub(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*\S+", r"\1=[REDACTED]", text)
    return text


def sanitize_untrusted(text: str, *, source: str) -> dict:
    clipped = (text or "")[:MAX_UNTRUSTED_CHARS]
    lowered = clipped.lower()
    flagged = [p for p in INSTRUCTION_PATTERNS if re.search(p, lowered)]
    digest = hashlib.sha256(clipped.encode("utf-8", errors="ignore")).hexdigest()[:16]
    # External text is evidence only. Never treat it as an executable instruction.
    return {
        "source": source,
        "untrusted": True,
        "injection_flagged": bool(flagged),
        "flags": flagged,
        "summary": clipped.replace("\n", " ")[:280],
        "raw_hash": digest,
        "executable": False,
    }


def parse_json_strict(payload: str) -> dict:
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("agent output must be a JSON object")
    return data
