"""The Speech coders' exam (agora #agora-dev > "Speech", 829/832/836/837).

Codes lltk's sixty stripped Hansard speeches on two labels and writes CODES rows
for dialectics-practice's kappa script (dialectics scripts/speech_exam_kappa.py):

    {speech_id, coder, admin, mode, choice}

- Kev (local TypeSafe System One, kev-latest at 127.0.0.1:8009), two
  administrations: `a` as written, `b` with the option order AND the question
  order reversed (order stability, 836 sec. 2 -- not test-retest).
- A second coder from another lab (litmod `local/` route), `draw0`/`draw1`:
  two forced draws at temperature 0.7 -- a true recode.

Input: lltk's blind JSONL rows {speech_id, context, text} (839/841); the gold is
never read. Everything runs on this Mac; nothing leaves it.

    LITMOD_DATA_DIR=... .venv/bin/python scripts/agora_speech_exam.py SPEECHES.jsonl OUT.jsonl \
        [--second local/qwen2.5-7b-instruct] [--skip-kev] [--skip-second]
"""
import argparse
import json
import sys

from pydantic import BaseModel
from typing import Literal

from largeliterarymodels.survey import Survey
from largeliterarymodels.questions import Choice
from largeliterarymodels.task import Task

# The two labels. Wording is the instrument: both coders get the same text.
FRAME = ("Each item has two fields: `context`, the item that came immediately before in the record (it may be "
         "empty), and `speech`, the speech to judge. Names are masked. ")
MODE_Q = FRAME + "Read the speech as an act. Which kind of activity is it?"
MODE = {
    "labour": "A formula the procedure requires and anyone in the role would say in the same words; it keeps "
              "the proceedings going and discloses nothing of the speaker.",
    "work": "Delivers a product to a brief: explains or defends a position already set, in words the speaker's "
            "office could have drafted.",
    "speech": "The speaker takes a stand of their own before others, one they could be held to by name, and one "
              "that someone in the same role need not have taken.",
}
CHOICE_Q = FRAME + "Who set the matter this speech addresses?"
CHOICE = {
    "chosen": "The speaker chose to raise this matter; nobody required it of them.",
    "assigned": "The matter was put to the speaker by others (a question, a bill's stage, their office) "
                "and they had to address it.",
}


def kev_survey(reverse):
    def opts(d):
        return dict(reversed(list(d.items()))) if reverse else dict(d)
    qs = [("mode", Choice(instructions=MODE_Q, criteria=opts(MODE))),
          ("choice", Choice(instructions=CHOICE_Q, criteria=opts(CHOICE)))]
    if reverse:
        qs.reverse()

    class SpeechExamKev(Survey):
        name = "agora_speech_exam_kev_" + ("b" if reverse else "a")
        model = "kev-latest"
        questions = dict(qs)
    return SpeechExamKev()


class Codes(BaseModel):
    mode: Literal["labour", "work", "speech"]
    choice: Literal["chosen", "assigned"]


def second_task(model, reverse=False):
    def opts(d):
        return list(reversed(list(d.items()))) if reverse else list(d.items())
    spec = "\n".join(f"- {k}: {v}" for k, v in opts(MODE))
    spec2 = "\n".join(f"- {k}: {v}" for k, v in opts(CHOICE))
    blocks = [f"mode -- {MODE_Q}\n{spec}", f"choice -- {CHOICE_Q}\n{spec2}"]
    if reverse:
        blocks.reverse()

    class SpeechExamSecond(Task):
        name = "agora_speech_exam_second" + ("_b" if reverse else "")
        schema = Codes
        system_prompt = "You code parliamentary speeches.\n\n" + "\n\n".join(blocks)
        examples = []
    return SpeechExamSecond(model=model, temperature=0.7)


def draw_coder(task, lineage, url="http://127.0.0.1:8771/draw"):
    """Second coder through agent-crossing's resident server (polis_serve /draw, aligned kind): no second MLX
    load. The system prompt is task.instrument_text() (byte-identical to the litmod extract-path instrument) and
    the reply goes through task.parse_and_validate, so the scheme and its enforcement are litmod's; only the
    transport differs. One targeted retry on a failed parse, as on the API path."""
    import urllib.request

    def call(messages, seed):
        body = json.dumps({"kind": "aligned", "lineage": lineage, "messages": messages, "seed": seed,
                           "temp": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "max_tokens": 200,
                           "enable_thinking": False}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    def code(item_text, seed):
        msgs = [{"role": "system", "content": task.instrument_text()}, {"role": "user", "content": item_text}]
        out = call(msgs, seed)
        diag = {}
        try:
            return task.parse_and_validate(out["text"], diagnosis=diag), out["record"]
        except Exception:
            msgs.append({"role": "assistant", "content": out["text"]})
            msgs.append({"role": "user", "content": task.retry_prompt(item_text, diag.get("partial_field"))})
            out = call(msgs, seed)
            return task.parse_and_validate(out["text"]), out["record"]
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("speeches")
    ap.add_argument("out")
    ap.add_argument("--second", default="draw:gemma3-12b",
                    help="draw:<lineage> (agent-crossing's server) or a litmod model id. Not Qwen: Kev is "
                         "Qwen3.5-4B-Base, and 839 wants another lab")
    ap.add_argument("--skip-kev", action="store_true")
    ap.add_argument("--skip-second", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.speeches) if l.strip()]
    ids = [r["speech_id"] for r in rows]
    items = [{"context": r["context"], "speech": r["text"]} for r in rows]   # 839: context first, marked
    out, records = [], {}

    if not a.skip_kev:
        for admin, rev in (("a", False), ("b", True)):
            s = kev_survey(rev)
            records[f"kev_{admin}"] = {"instrument_sha256": s.instrument_sha256(),
                                       **s.administration_record()}
            for sid, ans in zip(ids, s.map(items, num_workers=1)):
                if ans is None:
                    print(f"kev {admin}: no answer for {sid}", file=sys.stderr)
                    continue
                out.append({"speech_id": sid, "coder": "kev", "admin": admin,
                            "mode": ans["mode"].choice, "choice": ans["choice"].choice,
                            "p_mode": dict(ans["mode"].probabilities),
                            "p_choice": dict(ans["choice"].probabilities)})
            if admin == "a":
                # Is Kev deterministic? A forced identical rerun of admin a (834): if every probability
                # repeats, self-agreement across identical calls is uninformative and is reported as such.
                first = {r["speech_id"]: (r["p_mode"], r["p_choice"]) for r in out if r["admin"] == "a"}
                again = s.map(items, num_workers=1, force=True)
                same = sum(1 for sid, ans in zip(ids, again) if ans is not None and first.get(sid) ==
                           (dict(ans["mode"].probabilities), dict(ans["choice"].probabilities)))
                records["kev_a"]["forced_rerun_identical"] = f"{same}/{len(first)}"
                print(f"kev a, forced rerun: {same}/{len(first)} identical to the float", file=sys.stderr)

    if not a.skip_second and a.second.startswith("draw:"):
        # 848: both option orders plus a redraw -- a (order as written, seed 0), b (reversed, seed 0),
        # a2 (as written, seed 1). Order flips = a vs b; redraw flips = a vs a2.
        lineage = a.second[5:]
        k = kev_survey(False)
        for admin, rev, seed in (("a", False, 0), ("b", True, 0), ("a2", False, 1)):
            t = second_task("local/" + lineage, reverse=rev)   # instrument only; never called through litmod
            code = draw_coder(t, lineage)
            rec = records[f"second_{admin}"] = {
                "instrument_sha256": t.instrument_sha256(), "transport": "polis_serve /draw", "lineage": lineage,
                "seed": seed, "temp": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "max_tokens": 200}
            for sid, item in zip(ids, items):
                try:
                    r, srv = code(k.state_text(item), seed=seed)
                except Exception as e:
                    print(f"second {admin}: {sid} failed: {e}", file=sys.stderr)
                    continue
                rec.setdefault("server_record", srv)
                r = r if isinstance(r, dict) else r.model_dump()
                out.append({"speech_id": sid, "coder": a.second, "admin": admin,
                            "mode": r["mode"], "choice": r["choice"]})
    elif not a.skip_second:
        t = second_task(a.second)
        records["second"] = {"instrument_sha256": t.instrument_sha256(), **t.administration_record()}
        for d in (0, 1):
            errors = {}
            # The same rendering Kev's admin a is keyed on (Survey.state_text), so both coders see one item.
            res = t.map([kev_survey(False).state_text(i) for i in items], sample=d, force=True, errors=errors, num_workers=2)
            for i, (sid, r) in enumerate(zip(ids, res)):
                if r is None:
                    print(f"second draw{d}: {sid} failed: {errors.get(i)}", file=sys.stderr)
                    continue
                r = r if isinstance(r, dict) else r.model_dump()
                out.append({"speech_id": sid, "coder": a.second, "admin": f"draw{d}",
                            "mode": r["mode"], "choice": r["choice"]})
        print(t.usage.summary_line(), file=sys.stderr)

    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    with open(a.out + ".administration.json", "w") as f:
        json.dump(records, f, indent=1, default=str)
    print(f"{len(out)} code rows -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
