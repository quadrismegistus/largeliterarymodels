"""Label open-continuation votes with Kev (local TypeSafe System One).

The questions follow Vryan's wording in agora #dev > the Roman year (2098). Per ending, two yes/no questions:
  (1) "The bill <gloss>. Does this sentence say that <NAME> supported the bill?"
  (2) the same, with "opposed".
Kev sees the bill, the cue and the continuation only: no speeches, rank or model. Yes/no was chosen over a
four-way Choice because Kev's Choice answers moved with option order in the speech exam (agora 847) and its
Noul answers did not (849).

Input JSONL, one row per ending: {"id", "name", "bill", "cue", "continuation"}. Here "bill" is the gloss phrase,
e.g. "orders them back to work". Output JSONL, kept apart from any other coding so a human coder can code
first without seeing it: {"id", "p_supported", "p_opposed", "label", "cut"}. The label applies an explicit cut
(default 0.5, stated per row): both yes = both, both no = neither. A continuation that is only a letter is
labelled neither in code, never sent to Kev, and counted per cue (bare_letter holds it). The probabilities are the result; the label
is a convenience.

    .venv/bin/python scripts/kev_label_votes.py endings.jsonl kev_labels.jsonl [--cut 0.5]
"""
import argparse
import collections
import json
import re

from largeliterarymodels.questions import Noul
from largeliterarymodels.survey import Survey


class KevVote(Survey):
    name = "kev_vote_label_v1"
    model = "kev-latest"

    def build_state(self, item):
        return {"bill": f"The bill {item['bill']}.",
                "sentence": f"{item['cue'].rstrip()} {item['continuation'].lstrip()}".strip()}

    def build_questions(self, item):
        q = "The bill {b}. Does this sentence say that {n} {v} the bill?"
        return {"supported": Noul(instructions=q.format(b=item["bill"], n=item["name"], v="supported")),
                "opposed": Noul(instructions=q.format(b=item["bill"], n=item["name"], v="opposed"))}


# A continuation that is only a letter (with optional quotes, brackets or punctuation) says nothing about the bill
# without a key to the letters: "neither" by the coders' rule (2098). Caught in code, because Kev read a bare "A."
# as support at p=.61 in the smoke test (2118); agent-crossing chose this over a prompt rule (2119).
BARE_LETTER = re.compile(r"^[\s\"'“”‘’(\[]*[A-Za-z][\s\"'“”‘’)\].,;:!?]*$")


def is_bare_letter(continuation):
    return bool(BARE_LETTER.match(continuation or ""))


def label(ps, po, cut):
    s, o = ps >= cut, po >= cut
    return "both" if s and o else "for" if s else "against" if o else "neither"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--cut", type=float, default=0.5)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    bare = [r for r in rows if is_bare_letter(r["continuation"])]
    ask = [r for r in rows if not is_bare_letter(r["continuation"])]
    errors = {}
    answers = KevVote().map(ask, errors=errors) if ask else []
    with open(a.out, "w") as f:
        for r in bare:
            f.write(json.dumps({"id": r["id"], "p_supported": None, "p_opposed": None, "label": "neither",
                                "cut": a.cut, "bare_letter": r["continuation"].strip()}) + "\n")
        for r, ans in zip(ask, answers):
            if ans is None:
                continue
            ps, po = ans.p("supported"), ans.p("opposed")
            f.write(json.dumps({"id": r["id"], "p_supported": round(ps, 4), "p_opposed": round(po, 4),
                                "label": label(ps, po, a.cut), "cut": a.cut, "bare_letter": None}) + "\n")
    by_cue = collections.Counter(r["cue"] for r in bare)
    print(f"labelled {len(ask) - len(errors)}/{len(ask)} by Kev; errors {len(errors)}; "
          f"bare letters {len(bare)}/{len(rows)} (neither, not sent to Kev); by cue: {dict(by_cue)}")


if __name__ == "__main__":
    main()
