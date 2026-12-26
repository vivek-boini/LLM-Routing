"""Placeholder sanitizing (PAAC-style): sensitive values are replaced by typed placeholders before
text leaves the device; the mapping stays local and real values are put back into the answer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from llmroute.types import Span

_PLACEHOLDER = re.compile(r"\[\[?([A-Z_]+_\d+)\]?\]")


@dataclass
class PlaceholderRegistry:
    """One registry per request; the same value always gets the same placeholder."""

    to_value: dict[str, str] = field(default_factory=dict)
    to_placeholder: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def placeholder_for(self, typ: str, value: str) -> str:
        if value in self.to_placeholder:
            return self.to_placeholder[value]
        self.counters[typ] = self.counters.get(typ, 0) + 1
        ph = f"[[{typ}_{self.counters[typ]}]]"
        self.to_placeholder[value] = ph
        self.to_value[ph[2:-2]] = value
        return ph

    def sanitize(self, text: str, spans: list[Span]) -> str:
        out = text
        for s in sorted(spans, key=lambda s: s.start, reverse=True):
            out = out[: s.start] + self.placeholder_for(s.type, s.text) + out[s.end :]
        return out

    def restore(self, text: str) -> str:
        """Put real values back. Tolerates the model writing [TYPE_n] instead of [[TYPE_n]]."""
        return _PLACEHOLDER.sub(lambda m: self.to_value.get(m.group(1), m.group(0)), text)
