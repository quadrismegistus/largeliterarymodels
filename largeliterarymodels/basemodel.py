"""BaseModelTask: administer a prompt's exact bytes, keep the continuation.

The third administered thing, beside `Task` and `Survey`, and like Survey a
sibling of Task, not a mode of it. A Task builds a system prompt from a
schema and parses JSON back; nothing here has a schema, a system prompt or a
parser. A prompt goes out verbatim through `completions.call_completion`
(no chat template, ever) and the server's whole response body is stashed.

    class Fuller(BaseModelTask):
        model = "ollama/llama_w_poetry_8b_q8"
        sampling = dict(completions.NEUTRAL_SAMPLING, temperature=0.8)
        max_tokens = 120
        stop = ["\\n\\n"]

        def build_prompt(self, item):
            return SCENE.format(**item)

    t = Fuller()
    speeches = t.map(items, samples=range(5))   # five draws per item
    speeches[0].text, speeches[0].truncated

## IDENTITY

The cache key carries the prompt BYTES, the model string (route prefix
included — `ollama/x` and `vllm/x` are different servers and different
decoders), every governing sampling field flat, `max_tokens`, `stop`, and
`sample`. Not the server address: that is transport, and rides in
`administration_record()` instead. A field in the key governed the call —
every required decoder parameter is sent explicitly on every call, which is
what lets the key say so.

`sample=i` is a replicate index. Under a pinned `seed`, replicate i is sent
`seed + i`, and the key records the seed actually SENT: a key states what
governed, and n replicates at one seed are one draw n times.

## WHAT COUNTS AS FAILURE

A transport failure, after `completions.call_completion`'s own backoff.
Nothing else. An empty continuation, a continuation that runs on to
max_tokens, a model that answers in the wrong voice — those are the data.
Truncation is FLAGGED (`Completion.truncated`, `df["truncated"]`), never
retried: a retry at a fixed seed returns the same truncation, and at an
unfixed one it selects for short speeches.

There is no raw sidecar: the stash value already IS the server's whole body.
"""

import json
import logging
import types

from .administered import _Administered
from .completions import (OLLAMA_NO_REWRITE, REQUIRED_SAMPLING,
                          call_completion, check_sampling,
                          checkpoint_identity, parse, route)
from .llm import BatchAborted, _record_item_usage, _resolve_breaker, _stash_read

log = logging.getLogger(__name__)


def _make_completion_key(prompt, model, sampling, max_tokens, stop,
                         metadata=None, sample=None, wire_pins=None):
    key = {"prompt": prompt, "model": model}
    key.update(sampling)
    key["max_tokens"] = max_tokens
    # Route-level settings that change what the model is shown (Ollama's
    # truncate/shift): flat, and only on the route that sends them.
    key.update(wire_pins or {})
    if stop:
        key["stop"] = list(stop)
    if metadata:
        key["metadata"] = metadata
    if sample is not None:
        key["sample"] = sample
    return key


class BaseModelTask(_Administered):
    """A prompt template administered on the raw completion route."""

    name = None
    #: Route-prefixed: ollama/, featherless/, vllm/, mlx/, local/.
    model = None
    #: Every key in completions.REQUIRED_SAMPLING, explicitly. No defaults.
    sampling = None
    max_tokens = 256
    stop = None
    #: Server address override; None = the route's default or its env var.
    base_url = None
    #: Ollama only: the context window to load the model with. Not keyed:
    #: the route refuses any prompt that would not fit (truncate=false,
    #: shift=false), so num_ctx decides whether a call SUCCEEDS, never what
    #: the model saw. None = the server's default, which may be small.
    num_ctx = None
    num_workers = 4
    timeout = 300.0
    #: Free-form facts about the checkpoint that the server cannot report:
    #: a base-ness score, a contamination probe, where the weights came
    #: from. Recorded in administration_record(); never keyed.
    provenance = None

    _KNOWN_ATTRS_HINT = ("name, model, sampling, max_tokens, stop, base_url, "
                         "num_ctx, num_workers, timeout, provenance, "
                         "usage_log")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.raw_log:
            raise ValueError(
                "BaseModelTask stashes the server's whole response body; a "
                "raw sidecar would be a second copy of it. raw_log is not "
                "supported here.")

    def build_prompt(self, item):
        """The exact prompt string for one item. Default: item is the prompt."""
        if not isinstance(item, str):
            raise TypeError(
                f"{type(self).__name__}: item is {type(item).__name__}; "
                f"override build_prompt() to render it, or pass strings.")
        return item

    # ---- the instrument -------------------------------------------------

    def _governing(self, model, allow_unmeasured=False):
        return check_sampling(model, self.sampling, allow_unmeasured)

    def _prepare(self, item, model, metadata=None, sample=None):
        """(prompt, sent_sampling, key)."""
        if not model:
            raise ValueError(f"{type(self).__name__}: no model set")
        prompt = self.build_prompt(item)
        if not isinstance(prompt, str):
            raise TypeError("build_prompt() must return a str")
        sent = self._governing(model)
        if sample is not None and "seed" in sent:
            sent["seed"] = sent["seed"] + int(sample)
        wire = route(model)[1]
        key = _make_completion_key(
            prompt, model, sent, self.max_tokens, self.stop, metadata,
            sample, OLLAMA_NO_REWRITE if wire == "ollama" else None)
        return prompt, sent, key

    def administration_record(self, model=None):
        """What a methods note needs: route, server, every pin."""
        from .survey import _package_version
        model = model or self.model
        prefix, wire, url, served_name, _ = route(model, self.base_url)
        return {
            "task": self.task_name,
            "class": type(self).__name__,
            "model": model,
            "route": prefix,
            "wire": ("ollama /api/generate raw=true" if wire == "ollama"
                     else "openai-compatible /v1/completions"),
            "endpoint": url,
            "chat_template": None,
            "sampling": self._governing(model, allow_unmeasured=True),
            "required_sampling": list(REQUIRED_SAMPLING),
            "max_tokens": self.max_tokens,
            "stop": list(self.stop) if self.stop else None,
            "num_ctx": self.num_ctx,
            "context_overflow": ("refused (truncate=false, shift=false)"
                                 if wire == "ollama" else
                                 "server's own (OpenAI-style servers 400)"),
            "checkpoint": checkpoint_identity(model, self.base_url),
            "provenance": self.provenance,
            "package_version": _package_version(),
        }

    # ---- administration -------------------------------------------------

    def _call(self, prompt, model, sent, usage_sink):
        seed = sent.get("seed")
        sampling = {k: v for k, v in sent.items() if k != "seed"}
        return call_completion(
            prompt, model, sampling, max_tokens=self.max_tokens,
            stop=self.stop, seed=seed, base_url=self.base_url,
            timeout=self.timeout, usage_sink=usage_sink, num_ctx=self.num_ctx)

    def run(self, item, model=None, metadata=None, sample=None, force=False):
        """One continuation for one item; returns a `Completion`."""
        model = model or self.model
        prompt, sent, key = self._prepare(item, model, metadata, sample)
        # Inside the receipt, so a cache hit writes a zero record, as a fully
        # cached map() batch does.
        with self._run_receipt(model, metadata) as sink:
            if not force:
                hit, body = _stash_read(self.stash, key, None, model)
                if hit:
                    return parse(body)
            body = self._call(prompt, model, sent, sink or self.usage.record)
        self.stash[key] = body
        return parse(body)

    def imap(self, items, model=None, metadata_list=None, samples=None,
             num_workers=None, force=False, errors=None, per_item_usage=None,
             fail_fast=5, verbose=False):
        """Yield (index, Completion) as each completes; cached items first.

        `samples`, if given, is parallel to items: pass
        `items * n` with `samples=[0]*k + [1]*k + ...`, or use `map(...,
        n=)`. Failures yield (index, None) and land in `errors`.
        """
        model = model or self.model
        items = list(items)
        args = (items, model, metadata_list, samples, num_workers, force,
                fail_fast, verbose)
        if not self.usage_log:
            yield from self._imap(*args, errors, per_item_usage)
            return
        shim = types.SimpleNamespace(model=model)

        def _run(log_errors, log_items):
            yield from self._imap(*args, log_errors, log_items)

        yield from self._with_usage_log(shim, metadata_list, errors,
                                        per_item_usage, _run)

    def _imap(self, items, model, metadata_list, samples, num_workers, force,
              fail_fast, verbose, errors, per_item_usage):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        breaker = _resolve_breaker(fail_fast)
        prepared, pending = [], []
        for i, item in enumerate(items):
            meta = metadata_list[i] if metadata_list else None
            sample = samples[i] if samples is not None else None
            prepared.append((i, meta, *self._prepare(item, model, meta,
                                                     sample)))
        for i, meta, prompt, sent, key in prepared:
            if not force:
                hit, body = _stash_read(self.stash, key, None, model)
                if hit:
                    yield i, parse(body)
                    continue
            pending.append((i, meta, prompt, sent, key))
        if not pending:
            return

        def _sink(i):
            def sink(usage):
                self.usage.record(usage)
                if per_item_usage is not None:
                    _record_item_usage(per_item_usage, i, usage)
            return sink

        def _do_one(task):
            i, meta, prompt, sent, key = task
            if breaker.tripped:
                return i, None
            breaker.record_attempt()
            try:
                body = self._call(prompt, model, sent, _sink(i))
            except Exception as e:  # noqa: BLE001 — recorded per item
                breaker.record_failure(e)
                if errors is not None:
                    errors[i] = {"index": i,
                                 "error": f"{type(e).__name__}: {e}",
                                 "exception": e, "metadata": meta}
                return i, None
            self.stash[key] = body
            breaker.record_success()
            return i, parse(body)

        executor = ThreadPoolExecutor(max_workers=num_workers
                                      or self.num_workers)
        try:
            futures = [executor.submit(_do_one, t) for t in pending]
            for fut in as_completed(futures):
                i, result = fut.result()
                if verbose:
                    log.info("[%d] %s", i,
                             "ok" if result is not None else "FAILED")
                yield i, result
            if breaker.tripped:
                raise BatchAborted(breaker.error(model), errors=errors)
        finally:
            executor.shutdown(wait=False)

    def map(self, items, n=None, **kwargs):
        """Every item, in order. `n=k` draws k replicates per item and
        returns a list of k-lists (sample 0..k-1)."""
        items = list(items)
        if n is None:
            out = [None] * len(items)
            for i, c in self.imap(items, **kwargs):
                out[i] = c
            return out
        if "samples" in kwargs:
            raise TypeError("pass n= or samples=, not both")
        meta = kwargs.pop("metadata_list", None)
        flat = [it for it in items for _ in range(n)]
        flat_meta = [m for m in meta for _ in range(n)] if meta else None
        flat_samples = [s for _ in items for s in range(n)]
        out = [[None] * n for _ in items]
        for j, c in self.imap(flat, samples=flat_samples,
                              metadata_list=flat_meta, **kwargs):
            out[j // n][j % n] = c
        return out

    # ---- reading back ---------------------------------------------------

    @property
    def results(self):
        """Iterate (key_dict, Completion), latest per key."""
        try:
            pairs = self.stash.items(all_results=False)
        except TypeError:
            latest = {}
            for key, body in self.stash.items():
                latest[json.dumps(key, sort_keys=True, default=str)] = (key,
                                                                        body)
            pairs = latest.values()
        for key, body in pairs:
            try:
                yield key, parse(body)
            except Exception:  # noqa: BLE001 — a bad row must not stop the walk
                continue

    @property
    def df(self):
        """One row per continuation, with its pins and its finish."""
        import pandas as pd

        rows = []
        for key, c in self.results:
            row = {k: v for k, v in key.items()
                   if k not in ("prompt", "metadata")}
            if isinstance(row.get("stop"), list):
                row["stop"] = json.dumps(row["stop"])
            for k, v in (key.get("metadata") or {}).items():
                row[f"meta_{k}"] = v
            row.update(prompt=key["prompt"], text=c.text,
                       finish_reason=c.finish_reason,
                       truncated=c.truncated, served_model=c.served_model,
                       input_tokens=c.input_tokens,
                       output_tokens=c.output_tokens)
            rows.append(row)
        return pd.DataFrame(rows)

    def __repr__(self):
        return (f"{type(self).__name__}(model={self.model!r}, "
                f"sampling={self.sampling!r}, max_tokens={self.max_tokens})")
