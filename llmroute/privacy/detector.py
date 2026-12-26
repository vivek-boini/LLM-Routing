"""Sensitive-content detection.

RegexDetector needs nothing installed and catches structured identifiers (emails, phone numbers,
Aadhaar, PAN, card numbers, keys) plus a keyword list of medical conditions. It deliberately
does NOT find most person names or places: that recall gap is what the leakage experiment
(E4) measures. PresidioDetector (optional, installed on the remote machine) adds NER-based
names and locations.
"""

from __future__ import annotations

import re
from typing import Iterable, Protocol

from llmroute.types import Span

# Level 1: may leave the device after placeholder sanitizing. Level 2: must stay local.
DEFAULT_LEVELS: dict[str, int] = {
    "EMAIL": 1,
    "PHONE": 1,
    "PERSON": 1,
    "LOCATION": 1,
    "IP_ADDRESS": 1,
    "IFSC": 1,
    "AADHAAR": 2,
    "PAN": 2,
    "CREDIT_CARD": 2,
    "US_SSN": 2,
    "IBAN": 2,
    "API_KEY": 2,
    "PASSWORD": 2,
    "MEDICAL_CONDITION": 2,
}

MEDICAL_TERMS = [
    "diabetes", "diabetic", "hiv", "aids", "cancer", "tumour", "tumor", "chemotherapy", "depression",
    "anxiety disorder", "bipolar", "schizophrenia", "pregnant", "pregnancy", "miscarriage", "hypertension",
    "asthma", "epilepsy", "tuberculosis", "hepatitis", "dementia", "alzheimer", "autism", "adhd",
    "std", "herpes", "infertility", "thyroid", "kidney failure", "dialysis", "stroke", "heart attack",
    "insulin", "antidepressant", "prescription", "diagnosed with",
]


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_PATTERNS: list[tuple[str, re.Pattern, int]] = [
    # (type, pattern, capture group holding the sensitive value)
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), 0),
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), 0),
    ("AADHAAR", re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"), 0),
    ("US_SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), 0),
    ("PHONE", re.compile(r"(?<![\d+])(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), 0),
    ("PHONE", re.compile(r"\+\d{1,3}[ -]?\(?\d{1,4}\)?(?:[ -]?\d{2,4}){2,4}(?!\d)"), 0),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), 0),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), 0),
    ("IP_ADDRESS", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), 0),
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,})\b"), 0),
    ("PASSWORD", re.compile(r"(?i)\b(?:password|passwd|pwd|pin)\s*(?:is|:|=)\s*(\S+)"), 1),
    ("PERSON", re.compile(r"\b(?:[Mm]y name is|[Nn]ame:)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"), 1),
    (
        "MEDICAL_CONDITION",
        re.compile(r"(?i)\b(?:" + "|".join(re.escape(t) for t in MEDICAL_TERMS) + r")\b"),
        0,
    ),
]


class Detector(Protocol):
    def detect(self, text: str) -> list[Span]: ...


def merge_spans(spans: Iterable[Span]) -> list[Span]:
    """Drop overlaps: longer spans win, then higher level."""
    ordered = sorted(spans, key=lambda s: (-(s.end - s.start), -s.level, s.start))
    kept: list[Span] = []
    for s in ordered:
        if all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s.start)


class RegexDetector:
    def __init__(self, levels: dict[str, int] | None = None):
        self.levels = {**DEFAULT_LEVELS, **(levels or {})}

    def detect(self, text: str) -> list[Span]:
        found: list[Span] = []
        for typ, pat, group in _PATTERNS:
            for m in pat.finditer(text):
                start, end = m.span(group)
                value = text[start:end]
                if typ == "CREDIT_CARD":
                    digits = re.sub(r"\D", "", value)
                    if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                        continue
                found.append(Span(start, end, typ, value, self.levels.get(typ, 1)))
        return merge_spans(found)


class PresidioDetector:
    """NER-based detector (Microsoft Presidio). Install the 'privacy' extra and a spaCy model."""

    _MAP = {
        "PERSON": "PERSON",
        "LOCATION": "LOCATION",
        "EMAIL_ADDRESS": "EMAIL",
        "PHONE_NUMBER": "PHONE",
        "CREDIT_CARD": "CREDIT_CARD",
        "IP_ADDRESS": "IP_ADDRESS",
        "US_SSN": "US_SSN",
        "IBAN_CODE": "IBAN",
        "MEDICAL_LICENSE": "MEDICAL_CONDITION",
    }

    def __init__(self, levels: dict[str, int] | None = None, threshold: float = 0.5):
        from presidio_analyzer import AnalyzerEngine  # lazy: heavy dependency

        self.engine = AnalyzerEngine()
        self.levels = {**DEFAULT_LEVELS, **(levels or {})}
        self.threshold = threshold

    def detect(self, text: str) -> list[Span]:
        out = []
        for r in self.engine.analyze(text=text, language="en"):
            typ = self._MAP.get(r.entity_type)
            if typ is None or r.score < self.threshold:
                continue
            out.append(Span(r.start, r.end, typ, text[r.start : r.end], self.levels.get(typ, 1)))
        return merge_spans(out)


class CompositeDetector:
    def __init__(self, detectors: list[Detector]):
        self.detectors = detectors

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for d in self.detectors:
            spans.extend(d.detect(text))
        return merge_spans(spans)


def make_detector(use_presidio: bool = False) -> Detector:
    regex = RegexDetector()
    if not use_presidio:
        return regex
    try:
        return CompositeDetector([regex, PresidioDetector()])
    except ImportError:
        import warnings

        warnings.warn("presidio-analyzer not installed; falling back to the regex detector only")
        return regex


def sensitivity(spans: Iterable[Span]) -> int:
    return max((s.level for s in spans), default=0)
