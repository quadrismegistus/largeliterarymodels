"""Two small fixes requested by the dialectics seat, 2026-12-14/15.

1. system_fingerprint. DeepSeek's response_model is an undated name (and
   deepseek-v4-flash now answers as 'deepseek-flash'), so it cannot show a
   silent model swap. The OpenAI-compatible system_fingerprint was measured
   stable per model across calls and thinking settings, so a change in it
   is the drift signal. It now rides beside response_model at every join
   response_model does: the usage record, the tracker, per-item rows, the
   receipt, de-duplicated twins and the batch path.
2. cache_ttl is Anthropic's prompt-cache lifetime ("5m"/"1h"). A Task with
   cache_ttl="168h" failed every call on claude-fable-5-2, each item
   burning its retries on the same 400. It now fails once, at construction.
"""

import json
from unittest.mock import patch

import pytest
from hashstash import HashStash

import largeliterarymodels.batch as B
import largeliterarymodels.providers as P
from largeliterarymodels.llm import LLM, UsageTracker
from largeliterarymodels.task import Task
from tests.test_regressions import FakeStash, Out

FP = "d400d062347a13495558bb956f2a0a0c"


def _openai_response(fp=FP, model="deepseek-v4-pro"):
    usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 3,
                           "prompt_cache_hit_tokens": 0,
                           "completion_tokens_details": None})()
    msg = type("M", (), {"content": '{"x": 1}', "reasoning_content": None})()
    return type("R", (), {"model": model, "system_fingerprint": fp,
                          "usage": usage,
                          "choices": [type("C", (), {"message": msg})()]})()


class TestFingerprint:
    def test_sync_usage_record_carries_it(self):
        u = P._usage_openai_compat(_openai_response())
        assert u["system_fingerprint"] == FP
        assert u["response_model"] == "deepseek-v4-pro"

    def test_absent_is_none_not_missing(self):
        u = P._usage_openai_compat(_openai_response(fp=None))
        assert "system_fingerprint" in u and u["system_fingerprint"] is None

    def test_reaches_the_wire_path(self, monkeypatch):
        """call_deepseek -> usage_sink: the join with the real provider."""
        seen = []
        client = type("Client", (), {"chat": type("Chat", (), {
            "completions": type("Comp", (), {"create": staticmethod(
                lambda **kw: _openai_response())})})})
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
        monkeypatch.setattr(P, "_cached_client", lambda k, f: client)
        monkeypatch.setattr(P, "_LOGGED_RESOLUTIONS", set())
        P.call_deepseek("hi", model="deepseek/deepseek-v4-pro",
                        usage_sink=seen.append)
        assert seen[0]["system_fingerprint"] == FP

    def test_tracker_flags_a_fingerprint_change_under_one_name(self):
        t = UsageTracker()
        for fp in (FP, FP, "ffff"):
            t.record({"input_tokens": 1, "output_tokens": 1,
                      "response_model": "deepseek-v4-pro",
                      "system_fingerprint": fp})
        assert t.report()["system_fingerprints"] == {FP: 2, "ffff": 1}
        assert "2 BACKEND FINGERPRINTS" in t.summary_line()

    def test_one_fingerprint_per_name_is_quiet(self):
        t = UsageTracker()
        t.record({"response_model": "deepseek-v4-pro",
                  "system_fingerprint": FP})
        assert "FINGERPRINT" not in t.summary_line()

    def test_per_item_rows_and_receipt(self, tmp_path, monkeypatch):
        import largeliterarymodels.administered as adm_mod
        monkeypatch.setattr(adm_mod, "STASH_PATH", str(tmp_path / "stash"))

        class T(Task):
            schema = Out
            system_prompt = "s"
            retries = 0
            usage_log = True
        T.name = "fp_probe"
        t = T()
        t._stash = HashStash(engine="memory").clear()
        fps = iter([FP, "ffff"])

        def provider(**kw):
            kw["usage_sink"]({"input_tokens": 1, "output_tokens": 1,
                              "response_model": "deepseek-v4-pro",
                              "system_fingerprint": next(fps)})
            return '{"x": 1}'
        items = {}
        with patch("largeliterarymodels.llm._call_provider",
                   side_effect=provider):
            t.map(["a", "b"], num_workers=1, per_item_usage=items,
                  model="deepseek/deepseek-v4-pro")
        assert {items[0]["system_fingerprint"],
                items[1]["system_fingerprint"]} == {FP, "ffff"}
        rec = json.loads(
            (tmp_path / "usage_logs" / "fp_probe.jsonl").read_text())
        assert rec["batch"]["system_fingerprints"] == {FP: 1, "ffff": 1}

    def test_duplicate_twin_inherits_it(self):
        llm = LLM("deepseek/deepseek-v4-pro", stash=FakeStash())

        def provider(**kw):
            kw["usage_sink"]({"response_model": "deepseek-v4-pro",
                              "system_fingerprint": FP})
            return '{"x": 1}'
        items = {}
        with patch("largeliterarymodels.llm._call_provider",
                   side_effect=provider):
            llm.extract_map(["same", "same"], Out, system_prompt="s",
                            num_workers=1, per_item_usage=items)
        assert items[1].get("duplicate_of") == 0
        assert items[1]["system_fingerprint"] == FP

    def test_batch_path(self):
        u = B._usage_from_openai_dict({"model": "gpt-5.4", "usage": {},
                                       "system_fingerprint": "fp_abc"})
        assert u["system_fingerprint"] == "fp_abc"
        items = {}
        B._record_item(items, 0, u, "batch")
        assert items[0]["system_fingerprint"] == "fp_abc"


class TestCacheTtl:
    @pytest.mark.parametrize("ttl", [None, "5m", "1h"])
    def test_valid_values_pass(self, ttl):
        LLM("claude-opus-5", cache_ttl=ttl, stash=FakeStash())

    def test_invalid_value_fails_once_before_any_call(self):
        class T(Task):
            schema = Out
            system_prompt = "s"
            cache_ttl = "168h"
        t = T()
        t._stash = HashStash(engine="memory").clear()
        with patch("largeliterarymodels.llm._call_provider") as call:
            with pytest.raises(ValueError, match="PROMPT-cache lifetime"):
                t.map(["a", "b", "c"], model="claude-fable-5-2")
        assert call.call_count == 0

    def test_ignored_off_the_anthropic_route(self):
        LLM("deepseek/deepseek-v4-pro", cache_ttl="168h", stash=FakeStash())

    def test_direct_request_builder_checks_too(self):
        with pytest.raises(ValueError, match="'5m' or"):
            P.anthropic_request_params("hi", model="claude-opus-5",
                                       system_prompt="s", cache_ttl="2h")
