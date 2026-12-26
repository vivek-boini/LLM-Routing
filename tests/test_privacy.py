import random

from llmroute.config import load_profile
from llmroute.data.pii import inject
from llmroute.privacy import PlaceholderRegistry, RegexDetector, eligibility, leaked_after_sanitizing, leaked_values, sensitivity
from llmroute.types import Span

det = RegexDetector()


def types(text):
    return sorted(s.type for s in det.detect(text))


def test_structured_identifiers():
    assert types("mail me at ravi.k@example.com") == ["EMAIL"]
    assert types("call +91 98765 43210 now") == ["PHONE"]
    assert types("aadhaar 2345 6789 0123") == ["AADHAAR"]
    assert types("PAN ABCDE1234F") == ["PAN"]
    assert types("card 4111 1111 1111 1111") == ["CREDIT_CARD"]  # card wins over the Aadhaar-shaped substring
    assert types("password: hunter2") == ["PASSWORD"]


def test_invalid_card_rejected_by_luhn():
    assert "CREDIT_CARD" not in types("order 4111 1111 1111 1112")


def test_medical_and_levels():
    spans = det.detect("I was diagnosed with diabetes")
    assert sensitivity(spans) == 2
    assert sensitivity(det.detect("my email is a@b.co")) == 1
    assert sensitivity(det.detect("what is the capital of France?")) == 0


def test_name_only_with_cue():
    assert types("My name is Ravi Kumar") == ["PERSON"]
    assert types("I am Ravi Kumar from Pune") == []  # known recall gap of the regex detector


def test_hard_mask():
    cfg = load_profile("mock", use_dotenv=False)
    assert set(eligibility(0, cfg.models, "hard")) == set(cfg.names)
    e1 = eligibility(1, cfg.models, "hard", sanitize_level1=True)
    assert e1["edge-small"] == "plain" and e1["cloud-mid"] == "sanitized"
    assert set(eligibility(1, cfg.models, "hard", sanitize_level1=False)) == {"edge-small", "edge-medium"}
    assert set(eligibility(2, cfg.models, "hard")) == {"edge-small", "edge-medium"}
    assert set(eligibility(2, cfg.models, "soft")) == set(cfg.names)


def test_sanitize_restore_roundtrip():
    text = "Email ravi@example.com twice: ravi@example.com, phone +91 98765 43210"
    reg = PlaceholderRegistry()
    clean = reg.sanitize(text, det.detect(text))
    assert "ravi@example.com" not in clean and "98765" not in clean
    assert clean.count("[[EMAIL_1]]") == 2
    assert reg.restore(clean) == text
    assert reg.restore("Sent to [EMAIL_1].") == "Sent to ravi@example.com."


def test_leak_audit():
    true = [Span(0, 5, "PERSON", "Diya Rao", 1), Span(0, 5, "EMAIL", "d@x.com", 1)]
    assert [s.type for s in leaked_values("hello diya rao", true)] == ["PERSON"]
    detected = [Span(0, 5, "EMAIL", "d@x.com", 1)]
    assert [s.type for s in leaked_after_sanitizing(true, detected)] == ["PERSON"]


def test_injected_spans_point_at_values():
    rng = random.Random(1)
    for i in range(8):
        text, spans, _ = inject("What is 2+2?", rng, template_idx=i)
        for s in spans:
            assert text[s["start"] : s["end"]] == s["text"]
