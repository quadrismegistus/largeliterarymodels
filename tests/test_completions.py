"""The raw completion route, BaseModelTask, and Survey's server address.

One test per JOIN where a new part meets an old one: the pins against the
key, the replicate index against the seed, the address against the key
(transport, not identity), a transport failure against the error row and
the stash write, the receipt against run(), and the probe's verdict against
the tie a threshold filter keeps.
"""
import json

import pytest
from hashstash import HashStash

from largeliterarymodels import completions as C
from largeliterarymodels import providers as P
from largeliterarymodels.basemodel import BaseModelTask
from largeliterarymodels.llm import BatchAborted
from largeliterarymodels.providers import SamplingUnmeasured

PINS = dict(C.NEUTRAL_SAMPLING, temperature=0.8)


def _ollama_body(text="hello", done="stop", model="m"):
    return {"model": model, "response": text, "done": True,
            "done_reason": done, "prompt_eval_count": 5, "eval_count": 3}


def _openai_body(text="hello", finish="stop", model="org/m"):
    return {"model": model, "system_fingerprint": None,
            "choices": [{"text": text, "finish_reason": finish}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


# ---- route and pins -----------------------------------------------------

class TestRoute:
    def test_prefix_is_required(self):
        with pytest.raises(ValueError, match="route prefix"):
            C.route("llama-3.1-8b")

    def test_unknown_prefix_refused(self):
        with pytest.raises(ValueError):
            C.route("anthropic/claude-sonnet-5")

    def test_ollama_strips_the_chat_routes_v1(self, monkeypatch):
        # OLLAMA_BASE_URL is shared with the chat route, which wants /v1;
        # the native raw endpoint lives at the root.
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://h:11434/v1")
        assert C.route("ollama/x")[2] == "http://h:11434"

    def test_featherless_default_and_key_env(self, monkeypatch):
        monkeypatch.delenv("FEATHERLESS_BASE_URL", raising=False)
        prefix, wire, url, name, key_env = C.route(
            "featherless/meta-llama/Llama-3.1-8B")
        assert (wire, url, name, key_env) == (
            "openai", "https://api.featherless.ai/v1",
            "meta-llama/Llama-3.1-8B", "FEATHERLESS_API_KEY")

    def test_explicit_base_url_wins(self, monkeypatch):
        monkeypatch.setenv("VLLM_BASE_URL", "http://env:1/v1")
        assert C.route("vllm/x", "http://arg:2/v1/")[2] == "http://arg:2/v1"


class TestPins:
    @pytest.mark.parametrize("missing", C.REQUIRED_SAMPLING)
    def test_every_required_pin_is_required(self, missing):
        s = {k: v for k, v in PINS.items() if k != missing}
        with pytest.raises(ValueError, match=missing):
            C.check_sampling("ollama/x", s)

    def test_unknown_parameter_refused(self):
        with pytest.raises(ValueError, match="unknown"):
            C.check_sampling("ollama/x", dict(PINS, typical_p=0.9))

    def test_unmeasured_server_refused(self):
        assert "vllm" not in C._MEASURED
        with pytest.raises(SamplingUnmeasured, match="probe-completion"):
            C.check_sampling("vllm/x", PINS)

    def test_probe_may_bypass(self):
        assert C.check_sampling("vllm/x", PINS, allow_unmeasured=True)

    def test_measured_but_ignored_refused(self, monkeypatch):
        monkeypatch.setitem(C._MEASURED, "mlx", {
            "date": "d", "governs": ("temperature", "top_p", "top_k",
                                     "min_p")})
        with pytest.raises(SamplingUnmeasured, match="repetition_penalty"):
            C.check_sampling("mlx/x", PINS)

    def test_measured_servers_cover_every_required_pin(self):
        for prefix, row in C._MEASURED.items():
            assert set(row["governs"]) >= set(C.REQUIRED_SAMPLING), prefix


class TestWire:
    def test_ollama_is_raw_with_its_own_names(self):
        path, body = C._request("ollama", "x", "P", dict(PINS, seed=3), 9,
                                ["\n"], None)
        assert path == "/api/generate"
        assert body["raw"] is True and body["prompt"] == "P"
        o = body["options"]
        assert o["repeat_penalty"] == 1.0 and "repetition_penalty" not in o
        assert o["num_predict"] == 9 and o["stop"] == ["\n"]
        assert o["top_k"] == 0 and o["min_p"] == 0.0

    def test_openai_wire_sends_every_pin(self):
        path, body = C._request("openai", "org/m", "P", PINS, 9, None, 4)
        assert path == "/completions"
        for k, v in PINS.items():
            assert body[k] == v
        assert body["seed"] == 4 and body["max_tokens"] == 9
        assert "messages" not in body


class _Resp:
    def __init__(self, code, body=None, text=""):
        self.status_code, self._body, self.text = code, body, text

    def json(self):
        return self._body


class TestCall:
    def test_transport_retry_then_success(self, monkeypatch):
        seq = [_Resp(503, text="busy"), _Resp(200, _ollama_body())]
        monkeypatch.setattr("httpx.post", lambda *a, **k: seq.pop(0))
        monkeypatch.setattr(C.time, "sleep", lambda s: None)
        got = []
        body = C.call_completion("P", "ollama/x", PINS, usage_sink=got.append)
        assert body["response"] == "hello"
        assert got[0]["response_model"] == "m" and got[0]["output_tokens"] == 3

    def test_client_error_raises_at_once_verbatim(self, monkeypatch):
        calls = []

        def post(*a, **k):
            calls.append(1)
            return _Resp(400, text="top_k must be >= -1, got 'x' " + "z" * 300)
        monkeypatch.setattr("httpx.post", post)
        with pytest.raises(C.CompletionError) as e:
            C.call_completion("P", "ollama/x", PINS)
        assert len(calls) == 1
        assert str(e.value).endswith("z" * 300)   # never truncated

    def test_key_only_where_the_route_wants_one(self, monkeypatch):
        seen = {}

        def post(url, json, headers, timeout):
            seen[url] = headers
            return _Resp(200, _openai_body() if "featherless" in url
                         else _ollama_body())
        monkeypatch.setattr("httpx.post", post)
        monkeypatch.setenv("FEATHERLESS_API_KEY", "k")
        C.call_completion("P", "featherless/a/b", PINS)
        C.call_completion("P", "ollama/x", PINS)
        assert [h for u, h in seen.items() if "featherless" in u] == [
            {"Authorization": "Bearer k"}]
        assert [h for u, h in seen.items() if "11434" in u] == [{}]

    def test_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("FEATHERLESS_API_KEY", raising=False)
        with pytest.raises(C.CompletionError, match="FEATHERLESS_API_KEY"):
            C.call_completion("P", "featherless/a/b", PINS)


class TestParse:
    def test_both_wires(self):
        a = C.parse(_ollama_body("x", "length"))
        b = C.parse(_openai_body("x", "length"))
        assert a.text == b.text == "x"
        assert a.truncated and b.truncated
        assert (a.input_tokens, a.output_tokens) == (5, 3)
        assert (b.input_tokens, b.output_tokens) == (5, 3)

    def test_stop_is_not_truncation(self):
        assert not C.parse(_ollama_body(done="stop")).truncated


# ---- BaseModelTask ------------------------------------------------------

@pytest.fixture
def fake(monkeypatch):
    calls = []

    def call(prompt, model, sampling, max_tokens=256, stop=None, seed=None,
             base_url=None, timeout=None, usage_sink=None, **kw):
        calls.append(dict(prompt=prompt, model=model, sampling=sampling,
                          seed=seed, base_url=base_url,
                          num_ctx=kw.get("num_ctx")))
        if "FAIL" in prompt:
            raise C.CompletionError("503 busy")
        body = _ollama_body(f"{prompt}|{seed}", model="m")
        if usage_sink:
            usage_sink(C._usage_of(body))
        return body

    import largeliterarymodels.basemodel as B
    monkeypatch.setattr(B, "call_completion", call)
    monkeypatch.setattr(B, "checkpoint_identity", lambda *a, **k: None)
    return calls


def _task(**kw):
    class T(BaseModelTask):
        name = "_t"
        model = "ollama/x"
        sampling = PINS
        max_tokens = 20
    t = T(**kw)
    t._stash = HashStash(engine="memory").clear()
    return t


class TestKey:
    def test_every_pin_and_limit_is_in_the_key(self):
        _, _, key = _task(stop=["\n"])._prepare("P", "ollama/x")
        for k, v in PINS.items():
            assert key[k] == v
        assert key["max_tokens"] == 20 and key["stop"] == ["\n"]
        assert key["prompt"] == "P" and key["model"] == "ollama/x"

    def test_address_is_not_identity(self, fake):
        # both built first: a memory HashStash is shared per path, so
        # building b's .clear() after a.run() would empty a's entries too
        a = _task(base_url="http://one:11434")
        b = _task(base_url="http://two:11434")
        b._stash = a._stash
        a.run("P")
        b.run("P")
        assert len(fake) == 1   # served from cache: transport, not identity
        assert fake[0]["base_url"] == "http://one:11434"

    def test_replicate_seed_is_sent_and_keyed(self, fake):
        t = _task(sampling=dict(PINS, seed=7))
        out = t.map(["P"], n=3)
        assert [c.text for c in out[0]] == ["P|7", "P|8", "P|9"]
        keys = sorted((k["sample"], k["seed"]) for k in t.stash.keys())
        assert keys == [(0, 7), (1, 8), (2, 9)]

    def test_unseeded_replicates_are_distinct_cells(self, fake):
        t = _task()
        t.map(["P"], n=3)
        assert len(fake) == 3 and len(list(t.stash.keys())) == 3
        assert all(c["seed"] is None for c in fake)

    def test_unmeasured_route_refuses_before_any_call(self, fake):
        with pytest.raises(SamplingUnmeasured):
            _task(model="vllm/x").run("P")
        assert fake == []


class TestAdministration:
    def test_cache_then_force(self, fake):
        t = _task()
        assert t.run("P").text == "P|None"
        t.run("P")
        assert len(fake) == 1
        t.run("P", force=True)
        assert len(fake) == 2

    def test_transport_failure_is_an_error_row_not_a_stash_entry(self, fake):
        t = _task()
        errors = {}
        out = t.map(["ok", "FAIL"], errors=errors, fail_fast=False)
        assert out[0].text == "ok|None" and out[1] is None
        assert set(errors) == {1} and "503" in errors[1]["error"]
        assert len(list(t.stash.keys())) == 1

    def test_systematic_failure_aborts(self, fake):
        with pytest.raises(BatchAborted):
            _task().map([f"FAIL{i}" for i in range(8)], fail_fast=3,
                        num_workers=1)

    def test_truncation_is_flagged_not_retried(self, monkeypatch):
        import largeliterarymodels.basemodel as B
        n = []

        def call(prompt, model, sampling, usage_sink=None, **kw):
            n.append(1)
            return _ollama_body("cut", "length")
        monkeypatch.setattr(B, "call_completion", call)
        c = _task().run("P")
        assert c.truncated and len(n) == 1

    def test_run_writes_a_receipt(self, fake, tmp_path, monkeypatch):
        import largeliterarymodels.administered as A
        monkeypatch.setattr(A, "STASH_PATH", str(tmp_path / "stash"))
        t = _task(usage_log=True)
        t.run("P")
        logs = list(tmp_path.rglob("*.jsonl"))
        assert logs, "run() under usage_log wrote no receipt"
        rec = json.loads(logs[0].read_text().splitlines()[-1])
        assert rec["model"] == "ollama/x"

    def test_raw_log_refused(self):
        with pytest.raises(ValueError, match="raw_log"):
            _task(raw_log=True)

    def test_non_string_item_needs_build_prompt(self):
        with pytest.raises(TypeError, match="build_prompt"):
            _task()._prepare({"a": 1}, "ollama/x")

    def test_df_carries_finish_and_pins(self, fake):
        t = _task()
        t.map(["a", "b"])
        df = t.df
        assert set(df["text"]) == {"a|None", "b|None"}
        assert {"finish_reason", "truncated", "temperature",
                "top_k"} <= set(df.columns)

    def test_administration_record(self, fake):
        r = _task(provenance={"base_score": 0.4}).administration_record()
        assert r["chat_template"] is None
        assert r["sampling"] == PINS
        assert r["provenance"] == {"base_score": 0.4}
        assert r["wire"].startswith("ollama /api/generate raw")


# ---- context overflow ---------------------------------------------------

class TestOllamaNoRewrite:
    """Ollama cuts an over-long prompt from the front and shifts the context
    mid-generation unless told not to (measured 2026-12-15). A memory prefix
    silently cut is a different administration keyed as the intended one."""

    def test_every_ollama_request_refuses_rewrites(self):
        _, body = C._request("ollama", "x", "P", PINS, 9, None, None)
        assert body["truncate"] is False and body["shift"] is False
        assert "num_ctx" not in body["options"]

    def test_num_ctx_is_an_ollama_option(self):
        _, body = C._request("ollama", "x", "P", PINS, 9, None, None, 8192)
        assert body["options"]["num_ctx"] == 8192

    def test_num_ctx_refused_off_ollama(self):
        with pytest.raises(ValueError, match="num_ctx"):
            C._request("openai", "org/m", "P", PINS, 9, None, None, 8192)

    def test_the_refusal_is_keyed_on_ollama_only(self):
        _, _, k = _task()._prepare("P", "ollama/x")
        assert k["truncate"] is False and k["shift"] is False
        _, _, k2 = _task()._prepare("P", "featherless/org/m")
        assert "truncate" not in k2 and "shift" not in k2

    def test_num_ctx_reaches_the_call_and_not_the_key(self, fake):
        # Not identity: with rewrites refused it decides whether a call
        # succeeds, never what the model saw.
        a, b = _task(num_ctx=2048), _task(num_ctx=8192)
        b._stash = a._stash
        assert a._prepare("P", "ollama/x")[2] == b._prepare("P", "ollama/x")[2]
        a.run("P")
        assert fake[0]["num_ctx"] == 2048
        b.run("P")
        assert len(fake) == 1

    def test_overflow_is_an_error_row_not_a_stash_entry(self, monkeypatch):
        msg = ('{"error":"request (841 tokens) exceeds the available '
               'context size (256 tokens), try increasing it"}')
        monkeypatch.setattr("httpx.post",
                            lambda *a, **k: _Resp(400, text=msg))
        t = _task(num_ctx=256)
        errors = {}
        out = t.map(["P"], errors=errors)
        assert out == [None] and "841 tokens" in str(errors[0])
        assert len(t._stash) == 0

    def test_record_states_the_overflow_rule(self, fake):
        r = _task(num_ctx=4096).administration_record()
        assert r["num_ctx"] == 4096
        assert r["context_overflow"].startswith("refused")


# ---- featherless as a chat route -----------------------------------------

class TestFeatherlessChat:
    M = "featherless/deepseek-ai/DeepSeek-V3-0324"

    def test_routes_local_never_to_a_frontier_provider(self):
        # ids carry deepseek/gpt/gemini inside them; the prefix must win
        for m in (self.M, "featherless/openai/gpt-oss-20b",
                  "featherless/google/gemma-3-27b-it"):
            assert P.route_provider(m) is P.call_local
            assert P.provider_route(m) == "local"
            assert P.thinking_fingerprint(m) is None
            assert P.effective_temperature(m, 0.0) == 0.0

    def test_sampling_pins_unmeasured(self):
        with pytest.raises(SamplingUnmeasured):
            P.effective_sampling(self.M, {"top_p": 0.9, "top_k": 0})

    def test_hosted_address_ignores_local_override(self, monkeypatch):
        monkeypatch.delenv("FEATHERLESS_BASE_URL", raising=False)
        monkeypatch.setenv("LOCAL_BASE_URL", "http://127.0.0.1:9999/v1")
        assert (P._resolve_local_base_url(self.M)
                == "https://api.featherless.ai/v1")
        assert (P._resolve_local_base_url("vllm/x")
                == "http://127.0.0.1:9999/v1")

    def _client(self, seen):
        class _Msg:
            content = "ok"

        class _R:
            model = "deepseek-ai/DeepSeek-V3-0324"
            choices = [type("C", (), {"message": _Msg})]
            usage = None
            system_fingerprint = None

        def create(**kw):
            seen.append(kw)
            return _R()
        return type("Cl", (), {"chat": type("Ch", (), {"completions": type(
            "Co", (), {"create": staticmethod(create)})})})

    def test_sends_the_hosted_key_and_no_llamacpp_options(self, monkeypatch):
        monkeypatch.setenv("FEATHERLESS_API_KEY", "fk")
        seen, built = [], []

        def cached(key, factory):
            built.append(key)
            return self._client(seen)
        monkeypatch.setattr(P, "_cached_client", cached)
        import openai
        monkeypatch.setattr(openai, "OpenAI",
                            lambda **kw: built.append(kw) or None)
        assert P.call_local("hi", model=self.M) == "ok"
        assert seen[0]["model"] == "deepseek-ai/DeepSeek-V3-0324"
        assert "cache_prompt" not in (seen[0].get("extra_body") or {})
        assert built[0][3] == "FEATHERLESS_API_KEY"

    def test_missing_key_raises_before_any_call(self, monkeypatch):
        monkeypatch.delenv("FEATHERLESS_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="FEATHERLESS_API_KEY"):
            P.call_local("hi", model=self.M)

    def test_local_servers_still_get_the_placeholder(self, monkeypatch):
        monkeypatch.setenv("FEATHERLESS_API_KEY", "fk")
        keys = []
        import openai
        monkeypatch.setattr(openai, "OpenAI",
                            lambda **kw: keys.append(kw["api_key"]))
        monkeypatch.setattr(P, "_cached_client", lambda k, f: (f(), self._client([]))[1])
        P.call_local("hi", model="vllm/x")
        P.call_local("hi", model=self.M)
        assert keys == ["local", "fk"]

    def test_no_batch_and_no_invented_price(self):
        from largeliterarymodels import batch, costs
        with pytest.raises(ValueError):
            batch._validate_batchable(self.M)
        r = costs.price(self.M, fresh=1000, output=100)
        assert r["usd"] == 0.0 and "subscription" in r["warnings"][0]


# ---- the probe ----------------------------------------------------------

def _fake_call(ignore=(), tie=()):
    """A server whose extremes collapse support, except those in `ignore`
    (which leave it wide) and those in `tie` (which leave two)."""
    def call(prompt, sampling, seed):
        extreme = {"temperature": sampling["temperature"] == 0.0,
                   "top_k": sampling["top_k"] == 1,
                   "top_p": sampling["top_p"] == 0.01,
                   "min_p": sampling["min_p"] == 0.99}
        active = [p for p, on in extreme.items() if on and p not in ignore]
        if prompt == C.PROBE_REPEAT_PROMPT:
            rp = sampling["repetition_penalty"]
            text = "loop" if rp == 1.0 or "repetition_penalty" in ignore \
                else "escape"
        elif any(p in tie for p in active):
            text = f"tie{seed % 2}"
        elif active:
            text = "greedy"
        else:
            text = f"draw{seed}"
        return C.Completion(text, "stop", "m", 1, 1)
    return call


class TestProbe:
    def test_all_govern(self):
        r = C.probe("ollama/x", call=_fake_call())
        assert r["verdict"] == "ALL_GOVERN" and not r["ignored"]

    def test_ignored_parameter_detected(self):
        r = C.probe("ollama/x", call=_fake_call(ignore=("top_k",
                                                         "repetition_penalty")))
        assert set(r["ignored"]) == {"top_k", "repetition_penalty"}

    def test_a_kept_tie_is_still_governing(self):
        r = C.probe("ollama/x", call=_fake_call(tie=("top_k", "min_p")))
        assert r["arms"]["top_k=1"] == 2
        assert "top_k" in r["governs"] and "min_p" in r["governs"]

    def test_no_spread_measures_nothing(self):
        r = C.probe("ollama/x",
                    call=lambda p, s, seed: C.Completion("same", "", "m", 1, 1))
        assert r["verdict"] == "NO_SPREAD" and "governs" not in r


# ---- Survey base_url ----------------------------------------------------

class TestSurveyAddress:
    def test_kev_routes_to_system_one(self):
        assert P.route_provider("kev-latest") is P.call_typesafe

    def test_default_addresses(self, monkeypatch):
        monkeypatch.delenv("KEV_BASE_URL", raising=False)
        assert P.typesafe_base_url("jev-latest") is None
        assert P.typesafe_base_url("kev-latest") == "http://127.0.0.1:8009"
        monkeypatch.setenv("KEV_BASE_URL", "http://pod:9/")
        assert P.typesafe_base_url("kev-latest") == "http://pod:9"
        assert P.typesafe_base_url("jev-latest", "http://x/") == "http://x"

    def test_hosted_key_never_sent_elsewhere(self, monkeypatch):
        import sys
        import types
        made = []

        class Client:
            def __init__(self, **kw):
                made.append(kw)

            def system_one(self, state, questions):
                class R:
                    raw_http_response = types.SimpleNamespace(
                        json=lambda: {"model": "kev-latest", "answers": {}})
                return R()
        monkeypatch.setitem(sys.modules, "typesafe_sdk",
                            types.SimpleNamespace(TypeSafeClient=Client))
        monkeypatch.setattr(P, "_CLIENT_CACHE", {})
        monkeypatch.setenv("TYPESAFE_API_KEY", "hosted-secret")
        monkeypatch.delenv("TYPESAFE_LOCAL_API_KEY", raising=False)
        P.call_typesafe_survey({}, {}, model="kev-latest")
        P.call_typesafe_survey({}, {}, model="jev-latest")
        P.call_typesafe_survey({}, {}, model="jev-latest",
                               base_url="http://elsewhere")
        assert made[0]["api_key"] == "local"
        assert "api_key" not in made[1] and "base_url" not in made[1]
        assert made[2]["api_key"] == "local"
        assert made[2]["base_url"] == "http://elsewhere"
        assert len(made) == 3   # one client per address

    def test_survey_passes_address_and_keeps_it_out_of_the_key(
            self, monkeypatch, tmp_path):
        from largeliterarymodels.questions import Noul
        from largeliterarymodels.rawlog import RawLog
        from largeliterarymodels.survey import Survey
        seen = []

        def call(state, questions, model, usage_sink=None, raw_sink=None,
                 **kw):
            seen.append(kw.get("base_url"))
            body = {"model": model, "usage": {},
                    "answers": {"q": {"type": "noul", "noul": 0.5}}}
            if raw_sink:
                raw_sink(body)
            return body
        monkeypatch.setattr(P, "call_typesafe_survey", call)

        class S(Survey):
            name = "_s"
            questions = {"q": Noul(instructions="?")}
        s = S(model="kev-latest", base_url="http://pod:9",
              raw_log=RawLog(root=str(tmp_path / "raw")))
        s._stash = HashStash(engine="memory").clear()
        s.run({"a": 1})
        s.map([{"a": 2}])
        s.run({"a": 3}, base_url="http://override")
        assert seen == ["http://pod:9", "http://pod:9", "http://override"]
        assert all("base_url" not in k and "endpoint" not in k
                   for k in s.stash.keys())
        assert s.administration_record()["endpoint"] == "http://pod:9"
        key = next(iter(s.stash.keys()))
        env = s.raw_sidecar.history(key)[-1]
        assert env["endpoint"] in ("http://pod:9", "http://override")
