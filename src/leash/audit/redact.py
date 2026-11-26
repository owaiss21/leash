"""Secret and PII redaction applied before anything is persisted or logged."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from leash.config import RedactionConfig

_EMAIL = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SENSITIVE_KEYS = re.compile(r"(?i)^(password|passwd|secret|token|api[_-]?key|authorization)$")


@dataclass(frozen=True)
class Redactor:
    """Scrubs secret-like and PII-like substrings from arbitrary JSON-like values."""

    config: RedactionConfig = field(default_factory=RedactionConfig)

    def __post_init__(self) -> None:
        patterns = [*self.config.secret_patterns, *self.config.pii_patterns]
        object.__setattr__(self, "_compiled", [re.compile(p) for p in patterns])

    @property
    def patterns(self) -> list[re.Pattern[str]]:
        """Compiled redaction patterns (secrets first, then PII)."""
        compiled: list[re.Pattern[str]] = self.__dict__["_compiled"]
        return compiled

    def redact_text(self, text: str) -> str:
        """Return ``text`` with every match replaced and long strings truncated."""
        out = text
        for pattern in self.patterns:
            out = pattern.sub(self.config.replacement, out)
        if self.config.redact_emails:
            out = _EMAIL.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", out)
        limit = self.config.max_string_length
        if len(out) > limit:
            out = f"{out[:limit]}...[truncated {len(out) - limit} chars]"
        return out

    def redact(self, value: Any) -> Any:
        """Recursively redact strings inside mappings and sequences."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key, item in value.items():
                skey = str(key)
                if _SENSITIVE_KEYS.match(skey) and isinstance(item, str) and item:
                    result[skey] = self.config.replacement
                else:
                    result[skey] = self.redact(item)
            return result
        if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
            return [self.redact(v) for v in value]
        return value

    def contains_secret(self, text: str) -> bool:
        """True if any *secret* pattern (not PII) matches ``text``."""
        return any(re.search(p, text) for p in self.config.secret_patterns)
