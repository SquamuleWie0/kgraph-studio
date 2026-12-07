"""The route rule: which arm, and never a crash when the graph is missing.

The quality claim (route >= max of its two arms) is measured by `kgr answer`;
what is pinned here is the decision logic itself, because a silent inversion
would look like "IRCoT got worse" in the table rather than like a bug.
"""

from __future__ import annotations

import types

from kgrag.pipeline import KNOWN_CONFIGS, ROUTE_CONFIGS, Pipeline
from kgrag.router import choose


def test_route_is_registered_but_in_neither_arm_set():
    # sitting in GRAPH_CONFIGS or IRCoT_CONFIGS would make one arm run for
    # every question, which is exactly the behaviour route exists to avoid
    assert "route" in KNOWN_CONFIGS
    assert ROUTE_CONFIGS == {"route"}


def test_graph_only_when_relation_named_and_both_anchors_landed():
    assert choose(dual_fired=True, families=["direct"]) == "ppr_dual"
    assert choose(dual_fired=False, families=["direct"]) == "ircot"
    assert choose(dual_fired=True, families=[]) == "ircot"
    assert choose(dual_fired=False, families=[]) == "ircot"


def _stub(dual_fired: bool, families: list[str], graph: bool = True) -> Pipeline:
    p = Pipeline.__new__(Pipeline)
    p._dual_fired = dual_fired
    p.ppr_idx = object() if graph else None
    p.rel = object() if graph else None
    p._rel_mod = types.SimpleNamespace(asked_families=lambda q: list(families))
    return p


def test_route_arm_falls_back_to_ircot_without_a_graph():
    # `route` on a graph-less checkout must degrade to ircot, not raise
    assert _stub(True, ["direct"], graph=False)._route_arm("q") == "ircot"
    assert _stub(True, ["direct"], graph=True)._route_arm("q") == "ppr_dual"
    assert _stub(True, [], graph=True)._route_arm("q") == "ircot"


def test_route_note_is_empty_until_something_was_routed():
    p = Pipeline.__new__(Pipeline)
    p.route_counts = {}
    assert p.route_note() == ""
    p.route_counts = {"ircot": 3, "ppr_dual": 1}
    assert "4 题" in p.route_note() and "ircot=3" in p.route_note()


def test_stop_k_rule():
    from kgrag.ircot import stop_k

    # evid-neutral on both 2Wiki and MuSiQue (simulated 0.872 / 0.346, same as
    # fixed k=10) while still cutting passages; the aggressive 3+2r variant lost
    # evid on MuSiQue (-0.009) and was rejected — see stop_k's docstring
    assert stop_k(1) == 7 and stop_k(2) == 10 and stop_k(3) == 10
    assert stop_k(9) == 10                         # never exceeds the cap
    assert stop_k(0) == 7                          # degraded/unknown -> minimum


def test_reader_prompt_versions_do_not_share_cache():
    from kgrag.reader import Reader

    k1 = Reader._key("q", "ctx", "m", "v1")
    k3 = Reader._key("q", "ctx", "m", "v3")
    # a prompt change must miss the cache: otherwise a v3 run is served v1
    # answers and the comparison silently measures nothing (this exact class of
    # bug already bit the ircot+ppr arm once)
    assert k1 != k3
    assert Reader._key("q", "ctx", "m", "v1") == k1


def test_two_stage_keys_are_disjoint_from_single_stage():
    from kgrag.reader import Reader

    single = {Reader._key("q", "ctx", "m", s) for s in ("v1", "v2", "v3")}
    stages = {Reader._key("q", "ctx", "m", "ts1"), Reader._key("q", "ctx", "m", "ts2")}
    # stage 1 is keyed on the full context, stage 2 on the quotes; neither may
    # land on a single-stage key, or a ts run would be served a v1 answer
    assert not (single & stages)
    assert len(stages) == 2


def test_clean_quotes_keeps_only_quotes():
    from kgrag.reader import _clean_quotes

    raw = ("Here are the relevant sentences:\n"
           "1. [2] The film was directed by Jane Doe in 1998.\n"
           "- [5] It premiered in Paris.\n"
           "\n"
           "[7] " + "word " * 80)
    out = _clean_quotes(raw).splitlines()
    # the preamble is not evidence; the bullet/number formatting is stripped;
    # the over-long quote is cut to 60 words so stage 2 is not handed a paragraph
    assert len(out) == 3
    assert out[0].startswith("[2] The film")
    assert out[1].startswith("[5] It premiered")
    assert len(out[2].split()) == 60
    # "none" survives as a refusal signal instead of being filtered as empty
    assert _clean_quotes("none") == "none"
    assert _clean_quotes("   ") == ""
