"""Privacy eligibility mask.

hard: enforced before the routing policy runs, so no policy can send a masked request to the cloud.
      s=0 -> any model (plain); s=1 -> edge plain, cloud only "sanitized" (if allowed);
      s=2 -> edge only.
soft: every model is eligible; the policy pays a penalty for sending sensitive text to the cloud
      (this is the "learned/soft gate" style the review criticises; kept as a comparison arm).
off:  no privacy handling (lower bound for leakage experiments).
"""

from __future__ import annotations

from llmroute.types import ModelSpec


def eligibility(sensitivity: int, models: list[ModelSpec], mode: str = "hard", sanitize_level1: bool = True) -> dict[str, str]:
    if mode not in {"hard", "soft", "off"}:
        raise ValueError(f"unknown privacy mode {mode!r}")
    out: dict[str, str] = {}
    for m in models:
        if mode != "hard" or sensitivity == 0 or m.tier == "edge":
            out[m.name] = "plain"
        elif sensitivity == 1 and sanitize_level1:
            out[m.name] = "sanitized"
        # sensitivity 2 (or 1 without sanitizing) -> cloud not eligible
    return out
