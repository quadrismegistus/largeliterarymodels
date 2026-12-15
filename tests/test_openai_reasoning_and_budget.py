"""OpenAI reasoning control + temperature table, and the hard spend cap.

Probed 2026-12-15: gpt-5.5 and the gpt-5.6 trio reason by default and
reject temperature; reasoning_effort="none" brings reasoning to zero.
gpt-5.4 reasons 0 by default and accepts temperature, so nothing changes
for it. The cap (llm._Budget) is enforced at the single dispatch point and
refuses a call BEFORE it could cross max_usd.
"""

import time

import pytest
from hashstash import HashStash

import largeliterarymodels.batch as B
import largeliterarymodels.llm as M
import largeliterarymodels.providers as P
from largeliterarymodels.llm import LLM, BatchAborted, BudgetExceeded
from largeliterarymodels.task import Task
from tests.test_regressions import FakeStash, Out


class TestOpenAIReasoning:
    @pytest.mark.parametrize("model,effort,fp,temp", [
        ("gpt-5.5", "none", "effort:none", None),
        ("gpt-5.6-sol", "none", "effort:none", None),
        ("openai/gpt-5.6-luna", "none", "effort:none", None),
        ("openai/chat-latest", None, None, None),
        # Unchanged: keys byte-stable.
        ("gpt-5.4", None, None, 0.0),
        ("gpt-4o", None, None, 0.0),
    ])
    def test_auto(self, model, effort, fp, temp):
        assert P.openai_reasoning_setting(model) == effort
        assert P.thinking_fingerprint(model) == fp
        assert P.effective_temperature(model, 0.0) == temp

    def test_explicit_spellings(self):
        assert P.openai_reasoning_setting("gpt-5.4", False) == "none"
        assert P.openai_reasoning_setting("gpt-5.6-sol", "low") == "low"
        assert P.openai_reasoning_setting("gpt-5.6-sol", None) is None
        with pytest.raises(ValueError):
            P.openai_reasoning_setting("gpt-5.6-sol", "extreme")

    def _client(self, seen):
        usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1,
                               "prompt_tokens_details": None,
                               "completion_tokens_details": None})()
        msg = type("M", (), {"content": "{}", "reasoning_content": None})()
        resp = type("R", (), {"model": "m", "usage": usage,
                              "system_fingerprint": None,
                              "choices": [type("C", (), {"message": msg})()]})()
        return type("Client", (), {"chat": type("Chat", (), {
            "completions": type("Comp", (), {"create": staticmethod(
                lambda **kw: (seen.append(kw), resp)[1])})})})

    @pytest.mark.parametrize("model,sent", [
        ("gpt-5.6-sol", "none"), ("gpt-5.4", None)])
    def test_sync_wire(self, monkeypatch, model, sent):
        seen = []
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setattr(P, "_cached_client", lambda k, f: self._client(seen))
        monkeypatch.setattr(P, "_LOGGED_RESOLUTIONS", set())
        P.call_openai("hi", model=model, temperature=None)
        assert seen[0].get("reasoning_effort") == sent

    def test_batch_request_carries_it(self):
        req, _ = B._build_request("gpt-5.6-terra", "p", "sys", None, 100,
                                  "auto", None, None)
        assert req["reasoning_effort"] == "none"
        req, _ = B._build_request("gpt-5.4", "p", "sys", None, 100,
                                  "auto", None, None)
        assert "reasoning_effort" not in req


MODEL = "claude-haiku-4-5"   # $1 in / $5 out per MTok


def _fake_provider(out_tokens=10, delay=0.0, counter=None):
    def provider(prompt, model, usage_sink=None, **kw):
        if counter is not None:
            counter.append(1)
        if delay:
            time.sleep(delay)
        if usage_sink:
            usage_sink({"input_tokens": 100, "output_tokens": out_tokens})
        return '{"x": 1}'
    return provider


class TestBudget:
    def test_refused_before_the_call(self, monkeypatch):
        calls = []
        monkeypatch.setattr(M, "route_provider",
                            lambda m: _fake_provider(counter=calls))
        # max_tokens 4096 at $5/MTok reserves ~$0.02: a $0.001 cap refuses.
        llm = LLM(MODEL, stash=FakeStash(), max_usd=0.001, max_tokens=4096)
        with pytest.raises(BudgetExceeded):
            llm.extract("t", Out, system_prompt="s")
        assert calls == []

    def test_retry_loop_does_not_swallow_it(self, monkeypatch):
        monkeypatch.setattr(M, "route_provider", lambda m: _fake_provider())
        llm = LLM(MODEL, stash=FakeStash(), max_usd=0.001, max_tokens=4096)
        with pytest.raises(BudgetExceeded):
            llm.extract("t", Out, system_prompt="s", retries=3)

    def test_settles_on_actual_usage(self, monkeypatch):
        monkeypatch.setattr(M, "route_provider", lambda m: _fake_provider())
        llm = LLM(MODEL, stash=FakeStash(), max_usd=1.0, max_tokens=50)
        llm.extract("t", Out, system_prompt="s")
        r = llm.budget.report()
        assert r["calls"] == 1 and r["reserved_usd"] == 0
        assert r["spent_usd"] == pytest.approx(100 / 1e6 * 1 + 10 / 1e6 * 5)

    def test_map_stops_with_partial_results(self, monkeypatch):
        calls = []
        monkeypatch.setattr(M, "route_provider",
                            lambda m: _fake_provider(counter=calls))

        class T(Task):
            schema = Out
            system_prompt = "s"
            retries = 0
            max_tokens = 1000
        t = T()
        t._stash = HashStash(engine="memory").clear()
        # Each call reserves ~$0.005 and settles ~$0.00015.
        with pytest.raises(BatchAborted) as ei:
            t.map([f"item {i}" for i in range(50)], model=MODEL,
                  num_workers=1, max_usd=0.012)
        assert isinstance(ei.value, BudgetExceeded)
        assert 0 < len(calls) < 50
        # The worker runs ahead of the collecting loop, so `.results` can
        # hold fewer than the calls made (timing-dependent: on CI 1 of 46).
        # The guarantee is the stash: every completed call is cached, so a
        # rerun with a larger cap repays none of them.
        done = [r for r in ei.value.results if r is not None]
        assert len(done) <= len(calls)
        assert len(list(t.stash.keys())) == len(calls)

    def test_parallel_never_overshoots(self, monkeypatch):
        monkeypatch.setattr(M, "route_provider",
                            lambda m: _fake_provider(out_tokens=1000,
                                                     delay=0.01))
        llm = LLM(MODEL, stash=FakeStash(), max_usd=0.05, max_tokens=1000)
        peak = []
        orig = M._Budget.reserve

        def spy(self, worst):
            orig(self, worst)
            peak.append(self.spent + self.reserved)
        monkeypatch.setattr(M._Budget, "reserve", spy)
        with pytest.raises(BudgetExceeded):
            llm.extract_map([f"p{i}" for i in range(200)], Out,
                            system_prompt="s", num_workers=8, retries=0,
                            fail_fast=False)
        assert max(peak) <= 0.05
        # In-flight calls finish after the abort (shutdown(wait=False));
        # they hold reservations, so spend stays under the cap once they do.
        deadline = time.time() + 5
        while llm.budget.reserved > 1e-12 and time.time() < deadline:
            time.sleep(0.02)
        assert llm.budget.reserved == pytest.approx(0, abs=1e-12)
        assert llm.budget.spent <= 0.05

    def test_unpriceable_model_refused_at_construction(self):
        with pytest.raises(ValueError, match="unknown model"):
            LLM("claude-imaginary-9", stash=FakeStash(), max_usd=1.0)

    def test_batch_transport_refused(self):
        llm = LLM(MODEL, stash=FakeStash(), max_usd=1.0)
        with pytest.raises(ValueError, match="not enforced on the batch"):
            llm.extract_batch(["a"], Out)

    def test_off_by_default_and_never_forwarded(self, monkeypatch):
        seen = {}

        def provider(prompt, model, **kw):
            seen.update(kw)
            return '{"x": 1}'
        monkeypatch.setattr(M, "route_provider", lambda m: provider)
        llm = LLM(MODEL, stash=FakeStash())
        assert llm.budget is None
        llm.extract("t", Out, system_prompt="s")
        assert "budget" not in seen
        llm2 = LLM(MODEL, stash=FakeStash(), max_usd=1.0)
        llm2.extract("t2", Out, system_prompt="s")
        assert "budget" not in seen, "the provider must never see the budget"

    def test_task_attribute_is_per_run(self, monkeypatch):
        monkeypatch.setattr(M, "route_provider", lambda m: _fake_provider())

        class T(Task):
            schema = Out
            system_prompt = "s"
            max_usd = 0.5
        t = T()
        t._stash = HashStash(engine="memory").clear()
        assert t._get_llm(MODEL).budget.max_usd == 0.5
        assert t._get_llm(MODEL, max_usd=2.0).budget.max_usd == 2.0
        assert t._get_llm(MODEL).budget is not t._get_llm(MODEL).budget
