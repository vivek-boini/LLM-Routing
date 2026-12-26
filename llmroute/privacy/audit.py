"""Leakage audit: which ground-truth sensitive values appear in a payload that left the device."""

from __future__ import annotations

import re
from typing import Iterable

from llmroute.types import Span


def _norm(s: str) -> str:
    return re.sub(r"[\s\-]", "", s).lower()


def leaked_values(payload: str, true_spans: Iterable[Span]) -> list[Span]:
    """Spans whose value occurs in the payload (ignoring case, spaces and dashes)."""
    p = _norm(payload)
    return [s for s in true_spans if _norm(s.text) and _norm(s.text) in p]


def leaked_after_sanitizing(true_spans: Iterable[Span], detected: Iterable[Span]) -> list[Span]:
    """Without the text: a true span leaks if no detected span covers its value."""
    covered = {_norm(d.text) for d in detected}
    out = []
    for s in true_spans:
        v = _norm(s.text)
        if not any(v == c or v in c for c in covered):
            out.append(s)
    return out
