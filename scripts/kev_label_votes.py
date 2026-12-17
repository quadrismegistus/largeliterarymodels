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
(default 0.5, stated per row): both yes = both, both no = neither. The probabilities are the result; the label
is a convenience.

    .venv/bin/python scripts/kev_label_votes.py endings.jsonl kev_labels.jsonl [--cut 0.5]
"""
import argparse
import json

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
    errors = {}
    answers = KevVote().map(rows, errors=errors)
    with open(a.out, "w") as f:
        for r, ans in zip(rows, answers):
            if ans is None:
                continue
            ps, po = ans.p("supported"), ans.p("opposed")
            f.write(json.dumps({"id": r["id"], "p_supported": round(ps, 4), "p_opposed": round(po, 4),
                                "label": label(ps, po, a.cut), "cut": a.cut}) + "\n")
    print(f"labelled {len(rows) - len(errors)}/{len(rows)}; errors {len(errors)}")


if __name__ == "__main__":
    main()
