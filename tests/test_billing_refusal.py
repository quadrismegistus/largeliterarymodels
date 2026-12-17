"""A no-credit refusal stops the run at the first one; rate limits and
overloads keep retrying. Fake provider functions only -- no paid calls.

Field case (2026-12-16): an OCR segmentation run on a key whose org had no
credit made 64 refused attempts, every item retried, before giving up.
"""
import pytest
from unittest.mock import patch

import largeliterarymodels.llm as M
from largeliterarymodels.llm import LLM, BillingRefused, BatchAborted
from tests.test_regressions import FakeStash, Out

PHRASE = "Your credit balance is too low to access the Anthropic API"


class FakeAPIError(Exception):
    def __init__(self, status_code, message):
        super().__init__(f"Error code: {status_code} - {message}")
        self.status_code = status_code


def _provider(script):
    """A provider fn that plays `script` (exceptions or JSON strings) in
    order and counts its calls."""
    calls = []

    def fn(**kw):
        calls.append(kw.get("prompt"))
        step = script[min(len(calls) - 1, len(script) - 1)]
        if isinstance(step, Exception):
            raise step
        return step
    return fn, calls


def _llm(model="claude-sonnet-4-6"):
    return LLM(model, temperature=0.0, max_tokens=64, stash=FakeStash())


NO_CREDIT = FakeAPIError(400, "{'type': 'error', 'error': {'type': "
                              f"'invalid_request_error', 'message': '{PHRASE}. "
                              "Please go to Plans & Billing.'}}")


def test_no_credit_stops_at_the_first_refusal(monkeypatch):
    fn, calls = _provider([NO_CREDIT])
    monkeypatch.setattr(M, "route_provider", lambda m: fn)
    with pytest.raises(BillingRefused):
        _llm().extract_map(["a", "b", "c", "d"], Out, retries=2,
                           num_workers=1)
    assert len(calls) == 1          # not 4 items x 3 attempts


def test_completed_items_survive_and_come_back(monkeypatch):
    fn, calls = _provider(['{"x": 1}', NO_CREDIT])
    monkeypatch.setattr(M, "route_provider", lambda m: fn)
    llm = _llm()
    with pytest.raises(BatchAborted) as ei:
        llm.extract_map(["a", "b"], Out, retries=2, num_workers=1)
    assert isinstance(ei.value, BillingRefused)
    assert ei.value.results[0].x == 1 and ei.value.results[1] is None, (ei.value.results, calls)


def test_message_names_the_key_source_never_the_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-SECRET-value")
    fn, _ = _provider([NO_CREDIT])
    monkeypatch.setattr(M, "route_provider", lambda m: fn)
    with pytest.raises(BillingRefused) as ei:
        _llm().extract("a", Out, retries=2)
    msg = str(ei.value)
    assert "SECRET" not in msg and "sk-ant" not in msg
    assert "$ANTHROPIC_API_KEY" in msg and "sha256 prefix" in msg


@pytest.mark.parametrize("err", [
    FakeAPIError(429, "{'type': 'error', 'error': {'type': 'rate_limit_error'}}"),
    FakeAPIError(529, "{'type': 'error', 'error': {'type': 'overloaded_error'}}"),
])
def test_rate_limits_and_overloads_still_retry(monkeypatch, err):
    fn, calls = _provider([err, '{"x": 1}'])
    monkeypatch.setattr(M, "route_provider", lambda m: fn)
    assert _llm().extract("a", Out, retries=1).x == 1
    assert len(calls) == 2


def test_same_words_on_an_unmeasured_provider_are_not_a_refusal(monkeypatch):
    """Only observed (provider, status, phrase) triples stop a run."""
    fn, calls = _provider([NO_CREDIT, '{"x": 1}'])
    monkeypatch.setattr(M, "route_provider", lambda m: fn)
    assert _llm("gpt-4o").extract("a", Out, retries=1).x == 1
    assert len(calls) == 2


def test_wrong_status_with_the_phrase_is_not_a_refusal(monkeypatch):
    fn, calls = _provider([FakeAPIError(500, PHRASE), '{"x": 1}'])
    monkeypatch.setattr(M, "route_provider", lambda m: fn)
    assert _llm().extract("a", Out, retries=1).x == 1
