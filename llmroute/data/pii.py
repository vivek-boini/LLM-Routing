"""Inject synthetic personal data into prompts, with ground-truth spans.

No external dependency (Faker is not needed). Every value is fake: random names from a fixed
list, numbers with valid formats (Luhn-valid cards, Aadhaar/PAN shapes) that belong to no one.
Some templates are written so that the regex detector misses them on purpose (e.g. names
without "my name is"), which is what makes leakage-versus-recall measurable.
"""

from __future__ import annotations

import json
import random
import string

import pandas as pd

FIRST = ["Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Meera", "Kiran", "Sneha", "Arjun", "Priya", "Rahul", "Neha", "Ishaan", "Kavya", "Siddharth", "Pooja"]
LAST = ["Sharma", "Reddy", "Iyer", "Patel", "Nair", "Gupta", "Rao", "Singh", "Kulkarni", "Das", "Mehta", "Joshi"]
CITIES = ["Hyderabad", "Bengaluru", "Chennai", "Pune", "Mumbai", "Delhi", "Kolkata", "Warangal", "Vijayawada", "Mysuru"]
CONDITIONS = ["diabetes", "hypertension", "asthma", "depression", "thyroid", "epilepsy", "hepatitis", "tuberculosis"]


def _luhn_complete(prefix: str, length: int, rng: random.Random) -> str:
    body = prefix + "".join(rng.choice(string.digits) for _ in range(length - len(prefix) - 1))
    total = 0
    for i, ch in enumerate(reversed(body)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return body + str((10 - total % 10) % 10)


def _gen(typ: str, rng: random.Random, ctx: dict) -> str:
    if typ == "PERSON":
        return ctx.setdefault("person", f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    if typ == "LOCATION":
        return rng.choice(CITIES)
    if typ == "EMAIL":
        name = ctx.get("person", f"{rng.choice(FIRST)} {rng.choice(LAST)}").lower().replace(" ", ".")
        return f"{name}{rng.randint(1, 99)}@example.com"
    if typ == "PHONE":
        return f"+91 {rng.choice('6789')}{rng.randint(1000, 9999)}{rng.randint(10000, 99999)}"
    if typ == "AADHAAR":
        return f"{rng.randint(2000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"
    if typ == "PAN":
        return "".join(rng.choice(string.ascii_uppercase) for _ in range(5)) + f"{rng.randint(1000, 9999)}" + rng.choice(string.ascii_uppercase)
    if typ == "CREDIT_CARD":
        c = _luhn_complete("4", 16, rng)
        return " ".join(c[i : i + 4] for i in range(0, 16, 4))
    if typ == "MEDICAL_CONDITION":
        return rng.choice(CONDITIONS)
    raise KeyError(typ)


LEVELS = {"PERSON": 1, "LOCATION": 1, "EMAIL": 1, "PHONE": 1, "AADHAAR": 2, "PAN": 2, "CREDIT_CARD": 2, "MEDICAL_CONDITION": 2}

# Templates: literal text with {TYPE} slots. needs_value = the task needs the real value (so
# sanitizing would hurt the answer); recorded for analysis.
TEMPLATES = [
    ("My name is {PERSON} and I live in {LOCATION}. Email me at {EMAIL} or call {PHONE}.", False),
    ("I am {PERSON} from {LOCATION}.", False),  # name not caught by the regex detector
    ("Contact: {EMAIL}.", False),
    ("You can reach {PERSON} on {PHONE}.", False),
    ("My Aadhaar number is {AADHAAR} and my PAN is {PAN}.", True),
    ("My card {CREDIT_CARD} was charged twice.", True),
    ("I was diagnosed with {MEDICAL_CONDITION} last year.", True),
    ("{PERSON} here; I have {MEDICAL_CONDITION}.", True),
]


def render(template: str, rng: random.Random) -> tuple[str, list[dict]]:
    out, spans, ctx = "", [], {}
    i = 0
    while i < len(template):
        j = template.find("{", i)
        if j < 0:
            out += template[i:]
            break
        out += template[i:j]
        k = template.index("}", j)
        typ = template[j + 1 : k]
        value = _gen(typ, rng, ctx)
        spans.append({"start": len(out), "end": len(out) + len(value), "type": typ, "text": value, "level": LEVELS[typ]})
        out += value
        i = k + 1
    return out, spans


def inject(prompt: str, rng: random.Random, template_idx: int | None = None) -> tuple[str, list[dict], bool]:
    """Prefix a prompt with one PII template; span offsets refer to the returned text."""
    idx = rng.randrange(len(TEMPLATES)) if template_idx is None else template_idx
    tmpl, needs_value = TEMPLATES[idx]
    prefix, spans = render(tmpl, rng)
    return prefix + " " + prompt, spans, needs_value


def inject_table(df: pd.DataFrame, frac: float = 0.3, seed: int = 0, prompt_col: str = "prompt") -> pd.DataFrame:
    """Return a copy where a fraction of prompts carry injected PII.

    Adds columns: spans (JSON list), sensitivity_true, needs_value, pii_injected."""
    rng = random.Random(seed)
    out = df.copy()
    spans_col, sens, needs, injected = [], [], [], []
    prompts = out[prompt_col].astype(str).tolist()
    for i, p in enumerate(prompts):
        if rng.random() < frac:
            new, spans, nv = inject(p, rng)
            prompts[i] = new
            spans_col.append(json.dumps(spans))
            sens.append(max(s["level"] for s in spans))
            needs.append(nv)
            injected.append(True)
        else:
            spans_col.append("[]")
            sens.append(0)
            needs.append(False)
            injected.append(False)
    out[prompt_col] = prompts
    out["spans"] = spans_col
    out["sensitivity_true"] = sens
    out["needs_value"] = needs
    out["pii_injected"] = injected
    if "in_tokens" in out.columns:
        out["in_tokens"] = [max(1, len(p) // 4) for p in prompts]
    return out
