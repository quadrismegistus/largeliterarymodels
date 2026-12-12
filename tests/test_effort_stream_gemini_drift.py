"""Three provider-drift fixes, 2026-12, each pinned at the joins it touches.

1. Anthropic ``output_config.effort`` had no route at all: a caller asking for
   "Opus, high effort" got the API default, and nothing recorded which effort
   governed. It now enters the request, the batch request and the cache key.
2. The Anthropic SDK refuses an unstreamed request whose max_tokens implies
   more than ten minutes (~21,333 tokens) with a message naming neither
   cause nor fix. Those requests are now streamed.
3. Gemini: thinking_level "minimal" became a 400 on 3.7/3.8/4.x, where
   thinking_budget=0 is the measured off; gemini-4-hydrogen/neon accept a
   zero budget and keep thinking, so they cannot be turned off at all.

Plus the Anthropic 5.5 family, whose thinking rules are taken from Anthropic's
docs (not yet probed by us): opus-5-5 cannot disable, sonnet-5-5's off is
"between_tools", haiku-5-5 thinks by default and rejects temperature.
"""

import json
from unittest.mock import patch

import pytest

import largeliterarymodels.batch as B
import largeliterarymodels.providers as P
from largeliterarymodels.llm import LLM, _legacy_key_kwargs, _sampling_fingerprint
from tests.test_regressions import FakeStash, Out


def _anthropic_response(text='{"x": 1}'):
    usage = type("U", (), {"input_tokens": 3, "output_tokens": 7,
                           "cache_read_input_tokens": 0,
                           "cache_creation_input_tokens": 0})()
    block = type("B", (), {"type": "text", "text": text})()
    return type("R", (), {"model": "claude-opus-5", "content": [block],
                          "usage": usage, "stop_reason": "end_turn"})()


def _anthropic_client(seen, refuse_above=None):
    """A fake client. With refuse_above, it carries the SDK's private
    predicate and refuses unstreamed requests above that many tokens."""
    resp = _anthropic_response()

    class _Stream:
        def __init__(self, kw):
            seen.append(("stream", kw))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return resp

    class _Messages:
        @staticmethod
        def create(**kw):
            if refuse_above is not None and kw["max_tokens"] > refuse_above:
                raise ValueError("Streaming is required for operations that "
                                 "may take longer than 10 minutes.")
            seen.append(("create", kw))
            return resp

        @staticmethod
        def stream(**kw):
            return _Stream(kw)

    class _Client:
        messages = _Messages()

        if refuse_above is not None:
            @staticmethod
            def _calculate_nonstreaming_timeout(max_tokens, limit):
                if max_tokens > refuse_above:
                    raise ValueError("Streaming is required ...")
                return 600

    return _Client()


@pytest.fixture
def anthropic_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(P, "_LOGGED_RESOLUTIONS", set())
    return monkeypatch


class TestEffort:
    def test_request_carries_output_config_only_when_set(self):
        api, _ = P.anthropic_request_params("hi", model="claude-opus-5",
                                            temperature=None, effort="high")
        assert api["output_config"] == {"effort": "high"}
        api, _ = P.anthropic_request_params("hi", model="claude-opus-5",
                                            temperature=None)
        assert "output_config" not in api

    def test_sync_wire(self, anthropic_env):
        seen = []
        anthropic_env.setattr(P, "_cached_client",
                              lambda k, f: _anthropic_client(seen))
        P.call_anthropic("hi", model="claude-opus-5", temperature=None,
                         effort="max", thinking={"type": "adaptive"})
        kind, kw = seen[0]
        assert kw["output_config"] == {"effort": "max"}
        assert kw["thinking"] == {"type": "adaptive"}

    def test_batch_request_is_the_sync_request(self):
        """One builder for both transports — the batch path must not drop
        what the sync path sends."""
        req, _ = B._build_request("claude-opus-5", "p", "sys", None, 100,
                                  "auto", None, None, "high")
        sync, _ = P.anthropic_request_params(
            "p", model="claude-opus-5", system_prompt="sys", temperature=None,
            max_tokens=100, effort="high")
        assert req == sync
        assert req["output_config"] == {"effort": "high"}

    def test_key_records_effort_only_when_sent(self):
        _, _, fp = _sampling_fingerprint("claude-opus-5", 0.0,
                                         {"effort": "high"})
        assert fp == {"effort": "high"}
        _, _, fp = _sampling_fingerprint("claude-opus-5", 0.0, {})
        assert "effort" not in fp

    def test_effort_and_default_are_different_cells_end_to_end(self):
        """The join: LLM.extract keys on it AND forwards it. An effort run
        served from an unpinned run's cache is the poisoning to prevent."""
        stash = FakeStash()
        llm = LLM("claude-opus-5", stash=stash)
        with patch("largeliterarymodels.llm._call_provider",
                   return_value='{"x": 1}') as call:
            llm.extract("t", Out, system_prompt="s", effort="high")
            llm.extract("t", Out, system_prompt="s")
            llm.extract("t", Out, system_prompt="s", effort="high")
        assert call.call_count == 2
        assert call.call_args_list[0].kwargs.get("effort") == "high"
        keys = [json.loads(k) if isinstance(k, str) else k
                for k in stash.keys()]
        assert sorted(k.get("effort") or "" for k in keys) == ["", "high"]

    def test_legacy_fallback_is_off_under_an_effort_pin(self):
        """opus-4-7 keys would otherwise fall back to a pre-schema entry —
        none of which was produced under an effort pin."""
        assert _legacy_key_kwargs("claude-opus-4-7", 0.0, None, None) is not None
        assert _legacy_key_kwargs("claude-opus-4-7", 0.0, None, None,
                                  {"effort": "high"}) is None

    def test_non_anthropic_route_raises_before_any_call(self):
        llm = LLM("deepseek/deepseek-v4-pro", stash=FakeStash())
        with patch("largeliterarymodels.llm._call_provider") as call:
            with pytest.raises(ValueError, match="does not route to Anthropic"):
                llm.extract("t", Out, system_prompt="s", effort="high")
        assert call.call_count == 0

    @pytest.mark.parametrize("model,effort", [
        ("claude-haiku-4-5", "low"),
        ("claude-sonnet-4-5", "high"),
        ("claude-opus-5", "extreme"),
        ("claude-opus-5", 3),
    ])
    def test_refused_before_money(self, model, effort):
        with pytest.raises(ValueError):
            P.anthropic_effort(model, effort)


class TestLongRequestsStream:
    def test_above_the_sdk_threshold_streams(self, anthropic_env):
        seen, usage = [], []
        anthropic_env.setattr(P, "_cached_client",
                              lambda k, f: _anthropic_client(seen, 21_333))
        out = P.call_anthropic("hi", model="claude-opus-5", temperature=None,
                               max_tokens=32_000, usage_sink=usage.append)
        assert [k for k, _ in seen] == ["stream"]
        assert out == '{"x": 1}'
        # The receipt is the same Message-shaped object either way.
        assert usage[0]["output_tokens"] == 7

    def test_below_it_is_unchanged(self, anthropic_env):
        seen = []
        anthropic_env.setattr(P, "_cached_client",
                              lambda k, f: _anthropic_client(seen, 21_333))
        P.call_anthropic("hi", model="claude-opus-5", temperature=None,
                         max_tokens=20_000)
        assert [k for k, _ in seen] == ["create"]

    def test_agrees_with_the_installed_sdk(self):
        """Asked of the SDK's own predicate. If an SDK release moves the
        threshold, this is where it shows."""
        from anthropic import Anthropic
        client = Anthropic(api_key="x")
        assert P._anthropic_needs_stream(client, "claude-opus-5", 32_000)
        assert not P._anthropic_needs_stream(client, "claude-opus-5", 20_000)

    def test_fallback_arithmetic_if_the_helper_moves(self):
        assert P._anthropic_needs_stream(object(), "m", 32_000)
        assert not P._anthropic_needs_stream(object(), "m", 20_000)


class TestGeminiDrift:
    @pytest.mark.parametrize("model,setting,fp", [
        # Unchanged — keys byte-stable.
        ("gemini-2.5-flash", ("thinking_budget", 0), "disabled"),
        ("gemini-3.6-flash", ("thinking_level", "minimal"), "level:minimal"),
        ("gemini-3.1-pro", None, None),
        # Measured 2026-12-10: minimal is a 400, budget 0 is off.
        ("gemini-3.7-flash", ("thinking_budget", 0), "disabled"),
        ("gemini-3.8-flash", ("thinking_budget", 0), "disabled"),
        ("gemini-4-carbon", ("thinking_budget", 0), "disabled"),
        # Measured: budget 0 accepted and ignored. No off state to claim.
        ("gemini-4-hydrogen", None, None),
        ("gemini-4-neon", None, None),
    ])
    def test_auto_per_family(self, model, setting, fp):
        assert P.google_thinking_setting(model, _warn=False) == setting
        assert P.thinking_fingerprint(model) == fp

    def test_budgets_and_levels_where_measured(self):
        assert P.google_thinking_setting("gemini-3.8-flash", 256) == (
            "thinking_budget", 256)
        assert P.google_thinking_setting("gemini-4-hydrogen", "low") == (
            "thinking_level", "low")
        with pytest.raises(ValueError, match="thinking_level"):
            P.google_thinking_setting("gemini-3.6-flash", 256)

    def test_explicit_off_maps_to_the_family_off(self):
        assert P.google_thinking_setting("gemini-3.8-flash", False) == (
            "thinking_budget", 0)

    def test_budget_zero_reaches_the_wire_on_3_8(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test")
        monkeypatch.setattr(P, "_LOGGED_RESOLUTIONS", set())
        seen = {}

        class _Meta:
            prompt_token_count = 10
            candidates_token_count = 5
            cached_content_token_count = 0
            thoughts_token_count = None

        class _Resp:
            model_version = "gemini-3.8-flash"
            usage_metadata = _Meta()
            text = "{}"

        class _Models:
            @staticmethod
            def generate_content(**kw):
                seen.update(kw)
                return _Resp()

        client = type("C", (), {"models": _Models()})
        monkeypatch.setattr(P, "_cached_client", lambda key, factory: client)
        P.call_google("hi", model="gemini-3.8-flash")
        tc = seen["config"].thinking_config
        assert tc.thinking_budget == 0
        assert tc.thinking_level is None


class TestAnthropic55Family:
    def test_opus_5_5_sends_nothing(self):
        assert P.thinking_default("claude-opus-5-5", _warn=False) is None
        assert P.thinking_fingerprint("claude-opus-5-5") is None

    def test_sonnet_5_5_off_is_between_tools(self, anthropic_env):
        assert P.thinking_default("claude-sonnet-5-5") == {
            "type": "between_tools"}
        seen = []
        anthropic_env.setattr(P, "_cached_client",
                              lambda k, f: _anthropic_client(seen))
        P.call_anthropic("hi", model="claude-sonnet-5-5", temperature=None,
                         thinking=False)
        assert seen[0][1]["thinking"] == {"type": "between_tools"}
        assert P.thinking_fingerprint("claude-sonnet-5-5", False) == "between_tools"

    def test_haiku_5_5_disables_and_drops_temperature(self):
        assert P.thinking_default("claude-haiku-5-5") == {"type": "disabled"}
        assert P.effective_temperature("claude-haiku-5-5", 0.0) is None

    def test_existing_families_unchanged(self):
        """Keys for sonnet-5/opus-5 must stay byte-stable."""
        assert P.thinking_fingerprint("claude-sonnet-5") == "disabled"
        assert P.thinking_fingerprint("claude-opus-5") == "disabled"
        assert P.thinking_default("claude-haiku-4-5") is None
