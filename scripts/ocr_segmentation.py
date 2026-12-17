"""LLM sentence/clause segmentation on keyed vs OCR copies (agora #methods > "LLM accuracy across OCR", 966-977).

The unit definitions and output format are dialectics-practice's (969), verbatim; the scorer is theirs too. This
script only administers: each copy goes to each model for each round, and the reply is the source text with `<s>`
and `<c>` inserted. Replies are NOT rejected for altering the text -- that alteration (the correction rate) is a
finding, so it is recorded here and scored downstream, never retried away.

Input  PAIRS.jsonl: {pair_id, copy: keyed|ocr, text, source, wer}
Output OUT.jsonl:   {pair_id, copy, model, round, marked, altered, edit_chars, ...}  +  OUT.administration.json

  ocr_segmentation.py PAIRS.jsonl OUT.jsonl --dry-run     # instrument + estimate, no calls
  ocr_segmentation.py PAIRS.jsonl OUT.jsonl               # runs; per-model max_usd caps sum to $20
"""
import argparse
import difflib
import json
import os
import re

from pydantic import BaseModel

from largeliterarymodels import costs
from largeliterarymodels.task import Task

UNITS = """*Sentence.* A sentence ends at `.`, `?` or `!` when the next word begins a new sentence, and at a paragraph break. Abbreviations (Mr., Dr., viz., &c., i.e.) do not end a sentence. A colon or semicolon never ends a sentence.

*Clause.* Every sentence is divided into clauses, so every sentence boundary is also a clause boundary. A new clause begins at:
- a complement clause ("…that the law is just", "…what he intended");
- an adverbial clause ("because…", "if…", "when…", "though…");
- a relative clause ("…which he had promised", "…who saw it");
- each coordinated predicate that has its own verb or its own subject ("neither to keep silent, | nor to sink…, | but to assimilate…" is three);
- a clause set beside another without a conjunction, after `;`, `:` or a dash;
- a clausal subject that comes before its verb ("That culture has failed | is no justification").

*Not a new clause:*
- an infinitive complement ("ought to keep silent" stays one);
- a participle modifying a noun ("a man grown old");
- an extraposed subject ("it is easy to discern" stays one).

*Further rules.*
- **Interruptions.** Units are contiguous, so a main clause interrupted by a relative clause makes three units.
- **Short units.** A unit with fewer than 4 alphabetic words joins its neighbour.
- **Punctuation.** Punctuation that opens a unit belongs to the end of the previous one."""

FORMAT = ("**Output.** Put in `marked` the passage exactly as given, with `<s>` inserted before the first character "
          "of each sentence after the first, and `<c>` before the first character of each clause that does not "
          "begin a sentence. Insert nothing else and change nothing else: do not correct spelling, OCR errors, "
          "punctuation or spacing. Deleting every `<s>` and `<c>` from your output must give back the passage "
          "character for character.")


class Segmented(BaseModel):
    marked: str


class OCRSegmentation(Task):
    name = "ocr_segmentation"
    schema = Segmented
    system_prompt = ("You divide passages of English prose into sentences and clauses, following these definitions "
                     "exactly.\n\n" + UNITS + "\n\n" + FORMAT)
    examples = []
    max_tokens = 6000


# (model, temperature requested, max_usd, extra map kwargs). Caps sum to $20 (acta-consulum 967). haiku-4-5 is
# the one arm whose temperature is honoured (litmod tables); the rest record temperature_effective=None.
# opus-5-5 cannot disable thinking (an explicit disable is rejected) and thinking counts toward max_tokens, so it
# gets effort="low" (keyed) and more room; its share of the cap is largest because its output is the unknown.
MODELS = [("claude-haiku-4-5", 0.7, 2.0, {}), ("claude-haiku-5-5", 0.7, 0.5, {}),
          ("claude-sonnet-5-5", 0.7, 4.5, {}), ("claude-opus-5-5", 0.7, 13.0, {"effort": "low"})]
MAX_TOKENS = {"claude-opus-5-5": 16000}
# Effort sweep (Ryan, in session, 16 Dec 2026: "Yes to the experiment"). The main run's sonnet arm sent thinking
# off ({"type":"between_tools"}) and no effort (API default "high" on sonnet). These arms turn adaptive thinking ON
# at medium and high, so they differ from it in thinking, not only effort. Label is the row's `model`.
SWEEP = [("claude-sonnet-5-5", 0.7, 6.0, {"thinking": {"type": "adaptive"}, "effort": "medium"}, "claude-sonnet-5-5@adaptive-medium"),
         ("claude-sonnet-5-5", 0.7, 6.0, {"thinking": {"type": "adaptive"}, "effort": "high"}, "claude-sonnet-5-5@adaptive-high")]
SWEEP_MAX_TOKENS = 20000
ROUNDS = (0, 1)


def strip_marks(s):
    return s.replace("<s>", "").replace("<c>", "")


def alteration(source, marked):
    out = strip_marks(marked)
    if out == source:
        return False, 0
    sm = difflib.SequenceMatcher(None, source, out, autojunk=False)
    return True, sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--billing", default=None, help="which account/org the key bills, recorded in the sidecar")
    ap.add_argument("--sweep", action="store_true", help="run the SWEEP arms instead of MODELS")
    ap.add_argument("--rounds", type=int, default=len(ROUNDS))
    ap.add_argument("--arms", help="comma list of SWEEP labels to run (default all)")
    ap.add_argument("--cap", type=float, help="override each arm's max_usd (fresh spend this invocation; cached items are free)")
    ap.add_argument("--models", help="comma list, subset of " + ",".join(m[0] for m in MODELS))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pairs)]
    for r in rows:
        if r["copy"] not in ("keyed", "ocr"):
            raise SystemExit(f"bad copy {r['copy']!r} in {r['pair_id']}")
    prompts = [r["text"] for r in rows]
    models = [m + (m[0],) for m in MODELS if not a.models or m[0] in a.models.split(",")]
    if a.sweep:
        models = [m for m in SWEEP if not a.arms or m[4] in a.arms.split(",")]
    if a.cap is not None:
        models = [(m[0], m[1], a.cap, m[3], m[4]) for m in models]
    rounds = tuple(range(a.rounds))
    t0 = OCRSegmentation(model=models[0][0])
    chars = sum(map(len, prompts))
    print(f"{len(rows)} copies, {chars} chars; instrument sha256 {t0.instrument_sha256()[:12]}")
    if a.dry_run:
        print(t0.instrument_text())
        n = len(rows) * len(rounds)
        for m, _, cap, _kw, _lab in models:
            est = costs.price(m, fresh=n * (len(t0.instrument_text()) // 3.5 + chars / len(rows) / 3.5),
                              output=n * chars / len(rows) / 3.2)
            print(f"{m}: {n} calls, est ${est['usd']:.2f}, cap ${cap}")
        return
    side = re.sub(r"\.jsonl$", "", a.out) + ".administration.json"
    admin = json.load(open(side)) if os.path.exists(side) else {"instrument_sha256": t0.instrument_sha256(), "models": {}}
    admin["billing"], failed, total = a.billing, 0, 0
    done = {(json.loads(l)["model"], json.loads(l)["round"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a") as f:
        for m, temp, cap, kw, lab in models:
            t = OCRSegmentation(model=m, temperature=temp, usage_log=True, raw_log=True)
            t.max_tokens = SWEEP_MAX_TOKENS if a.sweep else MAX_TOKENS.get(m, t.max_tokens)
            admin["models"][lab] = {"record": t.administration_record(), "map_kwargs": kw, "max_tokens": t.max_tokens, "rounds": {}}
            for rnd in rounds:
                if (lab, rnd) in done:
                    print(lab, rnd, "already written; skipped")
                    continue
                errors, items = {}, {}
                res = t.map(prompts, sample=rnd, max_usd=cap, errors=errors, per_item_usage=items, num_workers=4, **kw)
                admin["models"][lab]["rounds"][rnd] = {"usage": t.usage.report(), "errors": {str(k): str(v) for k, v in errors.items()}}
                print(lab, rnd, t.usage.summary_line(), flush=True)
                for i, (r, v) in enumerate(zip(rows, res)):
                    total += 1
                    if v is None:
                        failed += 1
                        continue
                    marked = v.marked if hasattr(v, "marked") else v["marked"]
                    alt, ed = alteration(r["text"], marked)
                    u = items.get(i, {})
                    f.write(json.dumps({"pair_id": r["pair_id"], "copy": r["copy"], "wer": r.get("wer"), "model": lab,
                                        "round": rnd, "marked": marked, "altered": alt, "edit_chars": ed,
                                        "n_s": marked.count("<s>"), "n_c": marked.count("<c>"),
                                        "response_model": u.get("response_model")}) + "\n")
    json.dump(admin, open(side, "w"), indent=1, default=str)
    print(f"{total - failed}/{total} coded")
    if failed == total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
