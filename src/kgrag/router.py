"""Per-question choice between the graph walk and IRCoT.

Why this exists: the two arms won on different questions, and they cost three
orders of magnitude apart. `ppr_dual` is a matrix walk (~40 ms, no tokens);
`ircot` asks the LLM for the next sub-question every round (~1.4 s, ~1.7 calls).
Paying 1.4 s for a question the walk can already answer is waste; paying 40 ms
for a question the walk cannot reach is a wrong answer.

What the three-dataset measurement says the split is:

    2Wiki bridge_comparison   graph 0.592  ircot 0.576   -> graph
    (and it must be the *unfilled* walk: ppr_dual_fill dilutes that
     0.592 to 0.552 by backfilling flat-retrieval chunks)
    2Wiki inference           graph 0.212  ircot 0.340   -> ircot
    2Wiki comparison          graph 0.884  ircot 0.888   -> tie
    MuSiQue 2/3/4 hop         graph <= ircot everywhere   -> ircot
    HotpotQA                  no relation named           -> ircot

So the graph arm earns its turn only when *both* of these hold:

1. the question names the relation it asks about ("director", "born", ...) —
   that is what lets a relation-constrained hop be more than a generic walk;
2. the walk could actually anchor on both sides of a two-sided question, i.e.
   `_dual_anchor` produced a list. A comparison question whose two names the
   entity linker cannot resolve is not a graph question, whatever it looks
   like; the same wording with resolvable names is.

Condition 2 is a fact about the index, not about the wording, which is why it
is read off the walk instead of predicted from the text. Measured trigger rate
of the graph arm: 2Wiki 321/1000, HotpotQA 117/1000, MuSiQue 20/1000 — i.e. the
expensive arm is skipped on 68-98% of questions.

Measured end-to-end (joint, 1000 questions each): route 0.549 / 0.591 / 0.185
against ircot 0.544 / 0.600 / 0.186 and graph 0.510 / 0.590 / 0.112. So the win
is cost and latency, not accuracy: this is a cast-iron reason *not* to grow the
rule into a trained router on question text. A per-question oracle over the two
arms scores 0.641 on 2Wiki, but within a question type the graph-won and
IRCoT-won questions are indistinguishable by wording (relation-word count,
two-sidedness, relation family) — the signal has to come from retrieval, not
from the question.

Deliberately *not* a learned router: three datasets and four question types do
not support one, and a mis-route here costs a few tenths of a point, not the
table. The rule is one line and can be argued with.
"""

from __future__ import annotations

GRAPH_ARM = "ppr_dual"
IRCOT_ARM = "ircot"


def choose(dual_fired: bool, families: list[str]) -> str:
    """Which arm to run for one question.

    `dual_fired` = the walk found anchors for both sides; `families` = the
    relation families the question names (empty when it names none).
    """
    if dual_fired and families:
        return GRAPH_ARM
    return IRCOT_ARM
