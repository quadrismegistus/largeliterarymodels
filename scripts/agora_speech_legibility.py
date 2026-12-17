"""Legibility beside the Speech coders' exam (agora #agora-dev > "Speech", 933-943).

Separate calls, so the passed mode/choice instrument stays byte-identical. Three outputs per speech:

1. `noise`: deterministic, no model (dialectics-practice 935, the primary measure): share of word tokens out of
   vocabulary against a word list, share mixing digits and letters, share containing long-s, share of non-ASCII
   characters.
2. `legibility` 1-5: how clean the passage is as text, labels not shown. Administered with the levels in both
   orders: prose AND the schema's enum reversed (admin `a` lists 5..1, admin `b` lists 1..5).
3. `clarity` 1-5 per label (Vryan 943, item 2: confidence tested once, not built in). Asked in its own call, so
   it is not the coder's confidence in its own answer (that would need the labels' call, which is frozen) but a
   rating of how clearly the passage settles each question. Same two orders. It stays only if it predicts a
   flip beyond the a/b/a2 flips and Kev's probability.

Usage:
  agora_speech_legibility.py noise BLIND.jsonl OUT.jsonl [--words /usr/share/dict/words]
  agora_speech_legibility.py prompts BLIND.jsonl OUT.jsonl     # system/user/sha rows for an in-process runner
  agora_speech_legibility.py parse RAW.jsonl OUT.jsonl         # validate replies with the same Task
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from typing import Literal

from pydantic import create_model

from largeliterarymodels.task import Task

_spec = importlib.util.spec_from_file_location("exam", os.path.join(os.path.dirname(__file__), "agora_speech_exam.py"))
exam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exam)

LEGIBILITY = {
    5: "Clean text: reads as written prose, no visible transcription errors.",
    4: "Minor noise: a few misread characters or words; every sentence still reads.",
    3: "Noticeable noise: misread words in most sentences, but the sense of each sentence is recoverable.",
    2: "Heavy noise: some sentences cannot be read; the gist survives.",
    1: "Garbled or spliced: much of it cannot be read, or it reads as pieces of different texts run together.",
}
CLARITY = {
    5: "The passage settles the question beyond reasonable doubt.",
    4: "The passage points clearly one way, with a little room for another reading.",
    3: "The passage leans one way, but a careful reader could take the other.",
    2: "The passage barely bears on the question; any answer is mostly a guess.",
    1: "The passage gives no basis for an answer.",
}
LEG_Q = (exam.FRAME + "Judge the speech only as TEXT: how cleanly has it been transcribed? Do not judge its content, "
         "style or argument. Rate legibility on this scale:")
CLAR_Q = (exam.FRAME + "Two questions will be asked about this speech by other coders. Do not answer them. For each, "
          "rate how clearly the passage itself settles it, on this scale:")


def _levels(d, reverse):
    keys = sorted(d, reverse=not reverse)      # admin a: 5..1 ; admin b: 1..5
    return keys, "\n".join(f"- {k}: {d[k]}" for k in keys)


def legibility_task(model, reverse=False):
    keys, spec = _levels(LEGIBILITY, reverse)
    Schema = create_model("Legibility", legibility=(Literal[tuple(keys)], ...))

    class SpeechLegibility(Task):
        name = "agora_speech_legibility" + ("_b" if reverse else "")
        schema = Schema
        system_prompt = f"You assess transcriptions of parliamentary speeches.\n\n{LEG_Q}\n{spec}"
        examples = []
    return SpeechLegibility(model=model, temperature=0.7)


def clarity_task(model, reverse=False):
    keys, spec = _levels(CLARITY, reverse)
    lv = Literal[tuple(keys)]
    fields = [("mode_clarity", exam.MODE_Q), ("choice_clarity", exam.CHOICE_Q)]
    if reverse:
        fields.reverse()
    Schema = create_model("Clarity", **{f: (lv, ...) for f, _ in fields})
    qs = "\n".join(f"- {f}: {q[len(exam.FRAME):]}" for f, q in fields)

    class SpeechClarity(Task):
        name = "agora_speech_clarity" + ("_b" if reverse else "")
        schema = Schema
        system_prompt = f"You assess parliamentary speeches.\n\n{CLAR_Q}\n{spec}\n\nThe questions:\n{qs}"
        examples = []
    return SpeechClarity(model=model, temperature=0.7)


ADMINS = (("a", False, 0), ("b", True, 0), ("a2", False, 1))
TASKS = {"legibility": legibility_task, "clarity": clarity_task}


def _known(w, vocab):
    """In the list, or an inflection of a word in it (the system word list has no plurals or -ed/-ing forms),
    or a hyphenated compound of known parts."""
    if w in vocab:
        return True
    if "-" in w:
        return all(_known(x, vocab) for x in w.split("-") if x)
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"),
                     ("ly", ""), ("'s", ""), ("ied", "y"), ("er", ""), ("est", "")):
        if w.endswith(suf) and w[: -len(suf)] + rep in vocab:
            return True
    return w[-3:-2] == w[-4:-3] and w.endswith(("ed", "ing")) and w.rstrip("ing").rstrip("ed")[:-1] in vocab


def noise(text, vocab):
    toks = re.findall(r"\S+", text)
    words = [re.sub(r"^[^\w]+|[^\w]+$", "", t) for t in toks]
    alpha = [w for w in words if re.fullmatch(r"[^\W\d_]+(?:['-][^\W\d_]+)*", w)]
    oov = [w for w in alpha if not w[0].isupper() and not _known(w.lower(), vocab)]   # capitalised = names, skipped
    n = max(len(toks), 1)
    return {"tokens": len(toks), "alpha_tokens": len(alpha),
            "oov_share": round(len(oov) / max(len(alpha), 1), 4),
            "digit_letter_share": round(sum(bool(re.search(r"\d", w) and re.search(r"[^\W\d_]", w)) for w in words) / n, 4),
            "long_s_share": round(sum("ſ" in t for t in toks) / n, 4),
            "nonascii_char_share": round(sum(ord(c) > 127 for c in text) / max(len(text), 1), 4),
            "oov_sample": oov[:8]}


def run_api(rows, a):
    """API administration. Each admin is its own litmod map with sample=seed, so a2 is a distinct cache cell:
    without sample= it would be a cache hit on a, and the a-vs-a2 agreement in the order check would be 1 by
    construction rather than by measurement. One max_usd budget is shared across the six maps."""
    from largeliterarymodels import costs
    kev = exam.kev_survey(False)
    items = [kev.state_text({"context": r.get("context", ""), "speech": r["text"]}) for r in rows]
    plan = [(m, make, ad, rev, seed) for m, make in TASKS.items() for ad, rev, seed in ADMINS]
    left = a.max_usd
    record = {"model": a.model, "max_usd": a.max_usd, "n_items": len(rows), "admins": {}}
    if a.dry_run:
        chars = sum(map(len, items))
        for m, make, ad, rev, seed in plan:
            t = make(a.model, reverse=rev)
            est = costs.price(a.model, fresh=len(items) * len(t.instrument_text()) / 3.5 + chars / 3.5,
                              output=len(items) * 40)["usd"]
            print(m, ad, "sample", seed, t.instrument_sha256()[:12], f"est ${est:.2f}")
        return
    with open(a.out, "a") as f:
        for m, make, ad, rev, seed in plan:
            t = make(a.model, reverse=rev, )
            t.usage_log = True
            errors = {}
            before = costs.price_report(a.model, t.usage.report())["usd"]
            res = t.map(items, sample=seed, max_usd=left, errors=errors)
            spent = costs.price_report(a.model, t.usage.report())["usd"] - before
            left -= spent
            record["admins"][f"{m}/{ad}"] = {"sample": seed, "reverse": rev, "sha": t.instrument_sha256(),
                                             "administration": t.administration_record(), "usd": round(spent, 4),
                                             "errors": {str(k): str(v) for k, v in errors.items()}}
            for r, v in zip(rows, res):
                if v is None:
                    continue
                v = v if isinstance(v, dict) else v.model_dump()
                f.write(json.dumps({"speech_id": r["speech_id"], "measure": m, "admin": ad, "model": a.model} | v) + "\n")
            print(m, ad, t.usage.summary_line(), f"${spent:.3f}, ${left:.2f} left", flush=True)
    json.dump(record, open(re.sub(r"\.jsonl$", "", a.out) + ".administration.json", "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["noise", "prompts", "parse", "run"])
    ap.add_argument("--model", default="claude-sonnet-5-5", help="run: API model")
    ap.add_argument("--max-usd", type=float, default=3.0, help="run: hard cap over the whole run")
    ap.add_argument("--dry-run", action="store_true", help="run: print shas and estimate, call nothing")
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--words", default="/usr/share/dict/words")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    for r in rows:   # lltk's blind files key items as item_id
        r.setdefault("speech_id", r.get("item_id"))
    if a.cmd == "run":
        return run_api(rows, a)
    with open(a.out, "w") as f:
        if a.cmd == "noise":
            vocab = {w.strip().lower() for w in open(a.words)}
            vsha = hashlib.sha256(open(a.words, "rb").read()).hexdigest()[:12]
            for r in rows:
                f.write(json.dumps({"speech_id": r["speech_id"], "wordlist": a.words, "wordlist_sha": vsha,
                                    **noise(r["text"], vocab)}) + "\n")
        elif a.cmd == "prompts":
            kev = exam.kev_survey(False)
            for r in rows:
                user = kev.state_text({"context": r["context"], "speech": r["text"]})
                for measure, make in TASKS.items():
                    for admin, rev, seed in ADMINS:
                        t = make("local/gemma3-12b", reverse=rev)
                        f.write(json.dumps({"speech_id": r["speech_id"], "measure": measure, "admin": admin,
                                            "seed": seed, "system": t.instrument_text(), "user": user,
                                            "sha": t.instrument_sha256()}) + "\n")
        else:
            tasks = {(m, ad): make("local/gemma3-12b", reverse=rev) for m, make in TASKS.items() for ad, rev, _ in ADMINS}
            bad = 0
            for r in rows:
                try:
                    v = tasks[(r["measure"], r["admin"])].parse_and_validate(r["text"])
                except Exception as e:
                    bad += 1
                    print("FAIL", r["speech_id"], r["measure"], r["admin"], repr(r["text"][:80]), e)
                    continue
                v = v if isinstance(v, dict) else v.model_dump()
                f.write(json.dumps({k: r[k] for k in ("file", "speech_id", "measure", "admin") if k in r} | v) + "\n")
            print("parse failures:", bad)
            if bad == len(rows):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
