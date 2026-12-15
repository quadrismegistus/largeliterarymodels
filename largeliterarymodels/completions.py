"""Raw text completion: a prompt's exact bytes in, a continuation out.

The third thing this package can administer, beside a `Task` (schema in,
parsed JSON out) and a `Survey` (typed questions in, probabilities out). Here
nothing is parsed and nothing is templated: the prompt is sent verbatim to a
completion endpoint and the continuation comes back as text. That is how a
BASE model is spoken to, and it is also how an aligned model is spoken to
outside its chat template — the "script frame". So the frame is never a flag
a reader has to interpret: it is the prompt bytes plus the choice of route.
An aligned model on this route, with no template applied, IS the script
frame; the same model on the chat route (`Task`) is the chat frame.

## WIRES

Two request shapes, chosen by the model prefix:

    ollama/<name>         Ollama's NATIVE /api/generate with raw=true.
                          Not its /v1/completions, which applies the model's
                          template to the prompt — a "raw" route that wraps
                          the prompt in a chat template is the exact silent
                          failure this module exists to prevent.
    featherless/<repo>    Featherless, OpenAI-style /v1/completions.
    vllm/<repo>           vLLM, /v1/completions (VLLM_BASE_URL, default :8000).
    mlx/<repo>            mlx_lm.server, /v1/completions (MLX_BASE_URL, :8080).
    local/<name>          any OpenAI-style /v1/completions (LOCAL_BASE_URL).

`base_url=` overrides the address (a pod's tunnel, say) without changing the
wire. The address never enters the cache key — transport is not part of an
administration's identity — but it is recorded in every receipt.

## THE DECODER MUST BE PINNED, ALL OF IT

A base model's speech is governed by its decoder, and every server here
applies decoder settings nobody asked for: Ollama defaults to top_k=40,
top_p=0.9 and repeat_penalty=1.1; vLLM applies the checkpoint's
generation_config.json; llama.cpp has historically applied top_k=40 and
top_p=0.95. A run that pins temperature alone is truncated and penalised
by whatever the server chose, and keyed as though it were not. So this
route REQUIRES every parameter in `REQUIRED_SAMPLING` and sends each one
explicitly, every call. There is no default to fall back on, deliberately.

Sending is not governing, which is the whole lesson of this package's
sampling section: a parameter can be accepted and ignored. So a backend is
usable only once `litmod probe-completion` has shown, on that backend, that
an extreme value of each required parameter changes the output where the
neutral value does not. Until then `SamplingUnmeasured` is raised, as on the
chat path. Measurements live in `_MEASURED`, dated, with the recipe.
"""

import logging
import os
import time
from dataclasses import dataclass

from .providers import SamplingUnmeasured, _usage

log = logging.getLogger(__name__)

#: Every one is sent on every call. A missing one raises; there is no default.
REQUIRED_SAMPLING = ("temperature", "top_p", "top_k", "min_p",
                     "repetition_penalty")
#: Sent and keyed when given; not required.
OPTIONAL_SAMPLING = ("seed", "frequency_penalty", "presence_penalty")

#: The values that switch each required truncation or penalty OFF, for a
#: caller who wants the model's own distribution. Spelled out rather than
#: implied: "off" for top_k is 0 on every backend measured here, but it is a
#: convention a backend could break, and the probe checks it does not
#: collapse support.
NEUTRAL_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                    "min_p": 0.0, "repetition_penalty": 1.0}

_PREFIXES = {
    # prefix: (wire, env var for base_url, default base_url, api-key env)
    "ollama": ("ollama", "OLLAMA_BASE_URL", "http://localhost:11434", None),
    "featherless": ("openai", "FEATHERLESS_BASE_URL",
                    "https://api.featherless.ai/v1", "FEATHERLESS_API_KEY"),
    "vllm": ("openai", "VLLM_BASE_URL", "http://localhost:8000/v1", None),
    "mlx": ("openai", "MLX_BASE_URL", "http://localhost:8080/v1", None),
    "local": ("openai", "LOCAL_BASE_URL", "http://localhost:8000/v1", None),
}

#: Ollama's names for the parameters, where they differ.
_OLLAMA_NAMES = {"repetition_penalty": "repeat_penalty"}

#: Sent on EVERY Ollama call, and keyed, because Ollama's defaults rewrite
#: the prompt without saying so. Measured 2026-12-15, Ollama 0.40.19,
#: llama_w_poetry_8b_q8, an 841-token prompt:
#:   - num_ctx=256, defaults: HTTP 200, prompt_eval_count=131 — the front of the
#:     prompt cut silently. With truncate=false: 400 "request (841 tokens)
#:     exceeds the available context size (256 tokens)".
#:   - num_ctx=856 (prompt fits, 15 tokens spare), num_predict=40,
#:     defaults: 40 tokens generated — the context SHIFTED mid-generation,
#:     discarding early prompt with no signal. With shift=false: 15 tokens,
#:     done_reason "length".
#: A memory prefix that is silently cut is a different administration
#: keyed as the intended one, so the route refuses instead.
OLLAMA_NO_REWRITE = {"truncate": False, "shift": False}

#: prefix -> the measurement that licenses pinning there. Only an instrument
#: may add a row: `litmod probe-completion --model <prefix>/<m>` prints one.
#: A row is a fact about the server software at that version, not about the
#: model — the decoder lives in the server — but it was measured THROUGH one
#: model, named here, and a server upgrade is a reason to re-probe.
_MEASURED = {
    # litmod probe-completion, n=8, max_tokens=12; neutral arm 8/8 distinct,
    # each extreme collapsed to 1/8, repetition_penalty 1.8 changed the
    # greedy continuation, and seed 12345 reproduced its draw. Stated limit:
    # the probe shows an extreme governs, not that the neutral value is
    # truly off — top_k=0 vs Ollama's default 40 is not separable at this n.
    "ollama": {"date": "2026-12-15", "server": "ollama 0.40.19",
               "via": "llama_w_poetry_8b_q8",
               "governs": REQUIRED_SAMPLING, "seed_reproduces": True},
    # Same recipe. Neutral 8/8; temperature=0 and top_p=0.01 -> 1/8;
    # top_k=1 and min_p=0.99 -> 2/8, an exact logit tie kept by both
    # threshold filters (seed-consistent across the two arms), so on this
    # server only temperature=0 is true argmax. repetition_penalty 1.8
    # changed the greedy continuation; seed 12345 reproduced its draw.
    # The server software and version are undisclosed.
    "featherless": {"date": "2026-12-15", "server": "Featherless API",
                    "via": "meta-llama/Llama-3.1-8B",
                    "governs": REQUIRED_SAMPLING, "seed_reproduces": True},
}


class CompletionError(RuntimeError):
    """The server refused or failed the request (after transport retries)."""


def route(model, base_url=None):
    """(prefix, wire, base_url, served_name, api_key_env) for `model`."""
    prefix, _, name = model.partition("/")
    if not name or prefix.lower() not in _PREFIXES:
        raise ValueError(
            f"{model!r}: a completion model needs a route prefix, one of "
            f"{', '.join(p + '/' for p in _PREFIXES)}. The prefix chooses the "
            f"wire and the server, so it is never inferred from the name.")
    prefix = prefix.lower()
    wire, env, default, key_env = _PREFIXES[prefix]
    url = base_url or os.getenv(env) or default
    if wire == "ollama" and url.rstrip("/").endswith("/v1"):
        # OLLAMA_BASE_URL is shared with the chat route, which wants /v1.
        url = url.rstrip("/")[:-3]
    return prefix, wire, url.rstrip("/"), name, key_env


def check_sampling(model, sampling, allow_unmeasured=False):
    """The governing sampling dict for a call, or raise.

    Raises ValueError when a required parameter is missing or an unknown one
    is given, and SamplingUnmeasured when the backend has not been probed.
    `allow_unmeasured` exists for the probe alone, which writes no key.
    """
    sampling = dict(sampling or {})
    missing = [p for p in REQUIRED_SAMPLING if sampling.get(p) is None]
    if missing:
        raise ValueError(
            f"{model!r}: the completion route requires every decoder "
            f"parameter pinned explicitly; missing {missing}. The servers "
            f"behind it apply their own top_k/top_p/repetition penalties "
            f"when a field is absent, so an unpinned field is a pin nobody "
            f"recorded. completions.NEUTRAL_SAMPLING spells out 'off' for "
            f"each.")
    unknown = set(sampling) - set(REQUIRED_SAMPLING) - set(OPTIONAL_SAMPLING)
    if unknown:
        raise ValueError(f"{model!r}: unknown sampling parameters "
                         f"{sorted(unknown)}")
    prefix = route(model)[0]
    measured = _MEASURED.get(prefix)
    if measured and not allow_unmeasured:
        ignored = [p for p in REQUIRED_SAMPLING
                   if p not in measured["governs"]]
        if ignored:
            raise SamplingUnmeasured(
                f"{prefix}/: measured {measured['date']} to IGNORE "
                f"{ignored}; a key pinning them would assert a pin that "
                f"never applied, so this route cannot be keyed until that "
                f"is resolved.")
    if prefix not in _MEASURED and not allow_unmeasured:
        raise SamplingUnmeasured(
            f"{prefix}/: whether this server honours the decoder parameters "
            f"it is sent has not been measured, and a server can accept a "
            f"parameter and ignore it. Run `litmod probe-completion --model "
            f"{model}` and add the constant it prints to "
            f"completions._MEASURED.")
    return {p: sampling[p] for p in REQUIRED_SAMPLING + OPTIONAL_SAMPLING
            if sampling.get(p) is not None}


def _request(wire, name, prompt, sampling, max_tokens, stop, seed,
             num_ctx=None):
    if wire == "ollama":
        options = {_OLLAMA_NAMES.get(k, k): v for k, v in sampling.items()
                   if k != "seed"}
        options["num_predict"] = max_tokens
        if stop:
            options["stop"] = list(stop)
        if seed is not None:
            options["seed"] = seed
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        return "/api/generate", {"model": name, "prompt": prompt, "raw": True,
                                 "stream": False, "options": options,
                                 **OLLAMA_NO_REWRITE}
    if num_ctx is not None:
        raise ValueError(
            "num_ctx is an Ollama option; OpenAI-style servers fix the "
            "context at launch (vLLM --max-model-len) and refuse an "
            "over-long prompt with a 400 rather than cutting it.")
    body = {"model": name, "prompt": prompt, "max_tokens": max_tokens,
            "n": 1, "stream": False}
    body.update({k: v for k, v in sampling.items() if k != "seed"})
    if stop:
        body["stop"] = list(stop)
    if seed is not None:
        body["seed"] = seed
    return "/completions", body


_RETRYABLE = (429, 500, 502, 503, 504)


def call_completion(prompt, model, sampling, max_tokens=256, stop=None,
                    seed=None, base_url=None, timeout=300.0, retries=4,
                    usage_sink=None, allow_unmeasured=False, num_ctx=None):
    """One completion; return the server's RAW response body (a dict).

    Raw for the reason the stash stores raw text everywhere else: a later
    change to how a body is read must not cost another call. `parse()`
    reads it. Transport failures (connection, 429, 5xx) are retried with
    backoff; any other 4xx is a request the server will refuse again and
    raises at once, with the server's text verbatim.
    """
    import httpx

    governing = check_sampling(model, sampling, allow_unmeasured)
    _, wire, url, name, key_env = route(model, base_url)
    path, body = _request(wire, name, prompt, governing, max_tokens, stop,
                          seed, num_ctx)
    headers = {}
    if key_env:
        key = os.getenv(key_env)
        if not key:
            raise CompletionError(f"{key_env} is not set")
        headers["Authorization"] = f"Bearer {key}"

    delay, last = 2.0, None
    for attempt in range(1 + retries):
        try:
            r = httpx.post(url + path, json=body, headers=headers,
                           timeout=timeout)
        except httpx.TransportError as e:
            last = CompletionError(f"{url}: {type(e).__name__}: {e}")
        else:
            if r.status_code == 200:
                out = r.json()
                if usage_sink:
                    usage_sink(_usage_of(out))
                return out
            last = CompletionError(f"{url}{path} -> {r.status_code}: {r.text}")
            if r.status_code not in _RETRYABLE:
                raise last
        if attempt < retries:
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise last


@dataclass(frozen=True)
class Completion:
    """One continuation, read out of a raw body."""
    text: str
    finish_reason: str
    served_model: str
    input_tokens: int
    output_tokens: int
    system_fingerprint: str = None

    @property
    def truncated(self):
        """Cut at max_tokens rather than ending on a stop sequence or EOS.

        Flagged, not rejected: a base model that runs on is data. But a
        truncated speech must not be parsed as though it were complete.
        """
        return self.finish_reason == "length"


def parse(body):
    """Read a raw body from either wire into a `Completion`."""
    if "response" in body and "done" in body:          # ollama
        return Completion(
            text=body["response"],
            finish_reason=body.get("done_reason") or "",
            served_model=body.get("model") or "",
            input_tokens=int(body.get("prompt_eval_count") or 0),
            output_tokens=int(body.get("eval_count") or 0),
        )
    choice = (body.get("choices") or [{}])[0]
    usage = body.get("usage") or {}
    return Completion(
        text=choice.get("text") or "",
        finish_reason=choice.get("finish_reason") or "",
        served_model=body.get("model") or "",
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        system_fingerprint=body.get("system_fingerprint"),
    )


def _usage_of(body):
    c = parse(body)
    return _usage(input_tokens=c.input_tokens, output_tokens=c.output_tokens,
                  response_model=c.served_model or None,
                  system_fingerprint=c.system_fingerprint)


def checkpoint_identity(model, base_url=None, timeout=10.0):
    """What the server says the checkpoint IS, beyond the name; or None.

    Ollama: the manifest digest behind the local tag — a tag can be re-pointed
    at a different blob, and the digest is what changes when it is. The
    OpenAI-style servers expose nothing beyond the repo id (no revision), so
    None there is the honest answer rather than a gap to fill. Recorded in
    administration_record(), never in a key: the name is the identity on
    every route, and a digest in the key would orphan a corpus on re-pull.
    """
    import httpx
    _, wire, url, name, _ = route(model, base_url)
    if wire != "ollama":
        return None
    try:
        tags = httpx.get(url + "/api/tags", timeout=timeout).json()
    except Exception as e:  # noqa: BLE001 — provenance must not fail a run
        return {"error": f"{type(e).__name__}: {e}"}
    want = name if ":" in name else name + ":latest"
    for m in tags.get("models", []):
        if m.get("name") == want:
            d = m.get("details") or {}
            return {"ollama_digest": m.get("digest"),
                    "parameter_size": d.get("parameter_size"),
                    "quantization": d.get("quantization_level"),
                    "family": d.get("family")}
    return {"error": f"{want} not listed by {url}"}


# ---- measurement --------------------------------------------------------

#: A flat continuation: many plausible next words, so support is wide when
#: nothing truncates. Never a schema prompt (low entropy by construction).
PROBE_PROMPT = ("The old fuller set down his basket in the market square, "
                "looked round at the crowd, and said: \"")
#: Invites a loop, so a repetition penalty has something to act on.
PROBE_REPEAT_PROMPT = ("one two three one two three one two three one two "
                       "three one two three one two three")


def probe(model, n=8, max_tokens=12, base_url=None, call=None):
    """Measure whether each decoder parameter GOVERNS on `model`'s server.

    Support size, not acceptance (see cli/sampling_probe.py for why). Each
    truncation arm sets ONE parameter to an extreme with the rest neutral
    and draws n continuations at n different seeds; it governs if support
    collapses to one where the neutral arm stays wide. The neutral arm is
    the positive control: if it does not spread, nothing was measured and
    the verdict says so. Repetition penalty is tested greedily (top_k=1),
    where it is the only thing that can change the output.

    Writes no key and touches no stash, which is what makes
    allow_unmeasured safe here. `call` is injectable for tests.
    """
    call = call or (lambda prompt, sampling, seed: parse(call_completion(
        prompt, model, sampling, max_tokens=max_tokens, seed=seed,
        base_url=base_url, allow_unmeasured=True)))

    def support(prompt, **over):
        sampling = dict(NEUTRAL_SAMPLING, **over)
        outs = [call(prompt, sampling, seed).text for seed in range(n)]
        return len(set(outs)), outs

    rep = {"model": model, "n": n, "max_tokens": max_tokens, "arms": {}}
    neutral, outs = support(PROBE_PROMPT)
    rep["arms"]["neutral"] = neutral
    rep["served_model"] = None
    if neutral < max(3, n // 2):
        rep["verdict"] = "NO_SPREAD"
        rep["note"] = (f"neutral arm gave {neutral}/{n} distinct outputs; "
                       f"the instrument has no sensitivity, nothing measured")
        return rep
    governs, ignored = [], []
    for param, extreme in (("temperature", 0.0), ("top_k", 1),
                           ("top_p", 0.01), ("min_p", 0.99)):
        k, _ = support(PROBE_PROMPT, **{param: extreme})
        rep["arms"][f"{param}={extreme}"] = k
        # <= 2, not == 1: threshold filters (logit >= k-th value, p >=
        # min_p * p_max) keep every token TIED at the threshold, and an exact
        # bf16 tie is common enough to meet. Featherless 2026-12-15: top_k=1
        # and min_p=0.99 each left 2/8, the SAME seeds choosing the same
        # branch in both arms — the seed breaking a two-way tie, against 8/8
        # at neutral. An ignored parameter leaves the neutral spread.
        (governs if k <= 2 else ignored).append(param)
    greedy = dict(NEUTRAL_SAMPLING, top_k=1)
    a = call(PROBE_REPEAT_PROMPT, dict(greedy, repetition_penalty=1.0), 0)
    b = call(PROBE_REPEAT_PROMPT, dict(greedy, repetition_penalty=1.8), 0)
    rep["arms"]["repetition_penalty 1.0 vs 1.8 (greedy)"] = [a.text, b.text]
    (governs if a.text != b.text else ignored).append("repetition_penalty")
    # seed: the same seed twice at temperature 1 must repeat; whether it
    # does decides if a keyed seed is a reproducible draw or a label.
    s1 = call(PROBE_PROMPT, dict(NEUTRAL_SAMPLING), 12345).text
    s2 = call(PROBE_PROMPT, dict(NEUTRAL_SAMPLING), 12345).text
    rep["seed_reproduces"] = s1 == s2
    rep["served_model"] = a.served_model
    rep["governs"], rep["ignored"] = governs, ignored
    rep["verdict"] = "ALL_GOVERN" if not ignored else "SOME_IGNORED"
    return rep
