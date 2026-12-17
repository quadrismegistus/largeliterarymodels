"""Thinking on the local chat route: what is sent, what is keyed, what the
receipt says. One test per join (wire, key, receipt, audit), per CLAUDE.md's
seam-defect habit."""
import pytest

from largeliterarymodels import providers as P
from largeliterarymodels import llm


def _client(seen, content="ok", reasoning=None):
    class _Msg:
        pass
    _Msg.content = content
    _Msg.reasoning_content = reasoning

    class _R:
        model = "m"
        choices = [type("C", (), {"message": _Msg})]
        usage = None
        system_fingerprint = None

    def create(**kw):
        seen.append(kw)
        return _R()
    return type("Cl", (), {"chat": type("Ch", (), {"completions": type(
        "Co", (), {"create": staticmethod(create)})})})


def _call(monkeypatch, model, content="ok", reasoning=None, **kw):
    seen, usage = [], []
    monkeypatch.setattr(P, "_cached_client",
                        lambda k, f: _client(seen, content, reasoning))
    P.call_local("hi", model=model, usage_sink=usage.append, **kw)
    return (seen[0].get("extra_body") or {}).get("chat_template_kwargs"), usage[0]


@pytest.fixture
def measured(monkeypatch):
    monkeypatch.setitem(P._LOCAL_THINKING_OFF_MEASURED, "vllm",
                        {"date": "test"})


class TestWire:
    def test_qwen_request_unchanged(self, monkeypatch):
        sent, _ = _call(monkeypatch, "ollama/qwen3:14b")
        assert sent == {"enable_thinking": False}

    def test_unmeasured_server_sends_nothing_for_non_qwen(self, monkeypatch):
        sent, _ = _call(monkeypatch, "vllm/SmolLM3-3B")
        assert sent is None

    def test_measured_server_sends_off_for_every_model(self, monkeypatch, measured):
        sent, _ = _call(monkeypatch, "vllm/SmolLM3-3B")
        assert sent == {"enable_thinking": False}

    def test_override_on_and_none(self, monkeypatch, measured):
        assert _call(monkeypatch, "vllm/x", thinking=True)[0] == {"enable_thinking": True}
        assert _call(monkeypatch, "vllm/x", thinking=None)[0] is None
        assert _call(monkeypatch, "vllm/x", thinking=False)[0] == {"enable_thinking": False}

    def test_bad_value_raises(self, monkeypatch):
        with pytest.raises(ValueError, match="local route"):
            _call(monkeypatch, "vllm/x", thinking="high")

    def test_thinking_not_reported_as_dropped(self, monkeypatch, measured):
        _, u = _call(monkeypatch, "vllm/x", thinking=False)
        assert "thinking" not in (u.get("dropped_params") or ())


class TestKey:
    def test_qwen_default_keeps_the_old_key(self):
        assert P.thinking_fingerprint("ollama/qwen3:14b") is None
        assert P.thinking_fingerprint("ollama/qwen3:14b", False) is None

    def test_changed_requests_rekey(self, measured):
        assert P.thinking_fingerprint("vllm/SmolLM3") == "template:enable_thinking=false"
        assert P.thinking_fingerprint("ollama/qwen3", True) == "template:enable_thinking=true"
        assert P.thinking_fingerprint("ollama/qwen3", None) == "template:none"

    def test_unmeasured_non_qwen_keeps_the_old_key(self):
        assert P.thinking_fingerprint("vllm/SmolLM3") is None

    def test_key_dict_carries_it(self, measured):
        fp = llm._sampling_fingerprint("lmstudio/SmolLM3", 0.2, {})
        assert fp[1] == "template:enable_thinking=false"
        fp_q = llm._sampling_fingerprint("vllm/qwen3", 0.2, {})
        assert fp_q[1] is None


class TestReceipt:
    def test_records_what_was_sent_even_when_unkeyed(self, monkeypatch):
        _, u = _call(monkeypatch, "ollama/qwen3:14b")
        assert u["chat_template_kwargs"] == {"enable_thinking": False}
        assert u["thinking_observed"] is False

    def test_flags_a_server_that_ignored_it(self, monkeypatch, measured):
        _, u = _call(monkeypatch, "lmstudio/SmolLM3",
                     content="<think>hmm</think>{}")
        assert u["thinking_observed"] is True
        _, u = _call(monkeypatch, "lmstudio/SmolLM3", reasoning="hmm")
        assert u["thinking_observed"] is True


class TestMlxChatPrefix:
    def test_routes_and_strips(self):
        assert P.route_provider("mlx/SmolLM3-3B") is P.call_local
        assert P._strip_prefix("mlx/SmolLM3-3B") == "SmolLM3-3B"
        assert P._resolve_local_base_url("mlx/x").endswith(":8080/v1")

    def test_measured_by_default(self, monkeypatch):
        sent, _ = _call(monkeypatch, "mlx/SmolLM3-3B")
        assert sent == {"enable_thinking": False}

    def test_local_costs_as_local(self):
        from largeliterarymodels import costs
        assert costs._is_local("mlx/x")
