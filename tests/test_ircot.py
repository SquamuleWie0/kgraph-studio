"""IRCoT loop: cache key, DONE handling, round cap — all without a real LLM.

The retrieval quality is measured elsewhere; here the only thing worth pinning
is that a failed or chatty model can never turn into an infinite loop or a
silent extra bill.
"""

from __future__ import annotations

from kgrag.ircot import IRCoT
from kgrag.pipeline import GRAPH_CONFIGS, IRCoT_CONFIGS, KNOWN_CONFIGS


def test_reasoning_planner_budget_guard_rejects_null_content_budget():
    from types import SimpleNamespace
    import pytest
    from kgrag.cli import _check_planner_budget

    with pytest.raises(SystemExit, match="planner-max-tokens >= 800"):
        _check_planner_budget(SimpleNamespace(
            planner_model="openai/gpt-6-luna:batch", planner_max_tokens=256))
    _check_planner_budget(SimpleNamespace(
        planner_model="openai/gpt-6-luna-pro", planner_max_tokens=800))


def test_graph_arms_are_registered_where_the_pipeline_can_see_them():
    # ircot+ppr silently ran as plain ircot once because _make_pipeline only
    # enables the graph for GRAPH_CONFIGS, and the arm was registered only in
    # IRCoT_CONFIGS. Identical numbers under two names is the symptom.
    assert "ircot+ppr" in GRAPH_CONFIGS
    assert "ircot_path" in GRAPH_CONFIGS
    assert "ircot_graph" in GRAPH_CONFIGS
    assert "ircot_path" in IRCoT_CONFIGS
    assert IRCoT_CONFIGS <= KNOWN_CONFIGS
    assert GRAPH_CONFIGS <= KNOWN_CONFIGS


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "DONE"


class FakeBatchLLM:
    model = "fake:batch"

    def __init__(self, waves):
        self.waves = [list(wave) for wave in waves]
        self.requests: list[list[dict]] = []
        self.batch_ids: list[str] = []
        self.in_tokens = 0
        self.out_tokens = 0
        self.cost = 0.0
        self.failed = 0

    def complete_many(self, requests):
        self.requests.append(requests)
        self.batch_ids.append(f"batch-{len(self.requests)}")
        return self.waves.pop(0)


def _retrieve(_q, k):
    return [f"c{i}" for i in range(k)]


def _describe(cid):
    return (cid, f"text of {cid}")


def test_llm_subquestion_drives_a_second_round():
    llm = FakeLLM(["who wrote it", "DONE"])

    def ret(q, k):
        return ["c0", "c1"] if q == "q" else ["c2", "c3"]

    ircot = IRCoT(llm=llm, max_rounds=3)
    rounds = ircot.expand("q", ret, _describe, k_per_round=2)
    assert rounds == [["c0", "c1"], ["c2", "c3"]]
    assert len(llm.prompts) == 2          # asked once per follow-up decision


def test_done_stops_early():
    llm = FakeLLM(["DONE"])
    ircot = IRCoT(llm=llm, max_rounds=3)
    rounds = ircot.expand("q", _retrieve, _describe, k_per_round=2)
    assert len(rounds) == 1
    assert len(llm.prompts) == 1


def test_round_cap_is_respected_even_if_model_never_says_done():
    llm = FakeLLM(["a", "b", "c", "d", "e"])
    ircot = IRCoT(llm=llm, max_rounds=2)
    calls = {"n": 0}

    def fresh_retrieve(_q, k):
        calls["n"] += 1
        base = calls["n"] * 10
        return [f"c{base + i}" for i in range(k)]

    rounds = ircot.expand("q", fresh_retrieve, _describe, k_per_round=2)
    assert len(rounds) == 3          # 1 initial + 2 follow-ups
    assert len(llm.prompts) == 2     # never asked after the last round


def test_repeated_chunks_are_not_returned_twice():
    llm = FakeLLM(["more"])
    ircot = IRCoT(llm=llm, max_rounds=1)
    rounds = ircot.expand("q", _retrieve, _describe, k_per_round=2)
    flat = [c for r in rounds for c in r]
    assert flat == ["c0", "c1"]


def test_llm_failure_degrades_to_single_round():
    class Boom(FakeLLM):
        def complete(self, *a, **kw):
            raise RuntimeError("quota")

    ircot = IRCoT(llm=Boom([]), max_rounds=3)
    rounds = ircot.expand("q", _retrieve, _describe, k_per_round=2)
    assert len(rounds) == 1
    assert ircot.failed == 1
    assert "RuntimeError" in ircot.errors


def test_long_reply_is_rejected_as_a_subquestion():
    llm = FakeLLM([" ".join(["word"] * 30)])
    ircot = IRCoT(llm=llm, max_rounds=3)
    rounds = ircot.expand("q", _retrieve, _describe, k_per_round=2)
    assert len(rounds) == 1


def test_v2_round_prompt_asks_for_titles_and_does_not_share_cache():
    k1 = IRCoT._key("q", 1, ["A"], "m", "v1")
    k2 = IRCoT._key("q", 1, ["A"], "m", "v2")
    # v1's key must survive unchanged: its rounds are already paid for and a
    # changed key would re-bill every published v1 number
    assert k1 == IRCoT._key("q", 1, ["A"], "m")
    assert k1 != k2
    # the history is part of a v2 key ("do not repeat" depends on it)
    assert k2 != IRCoT._key("q", 1, ["A"], "m", "v2", history=["x"])


def test_nondefault_planner_budget_has_an_isolated_cache_key():
    default = IRCoT._key("q", 1, ["A"], "m", "v3", history=["x"])
    assert default == IRCoT._key(
        "q", 1, ["A"], "m", "v3", history=["x"], max_tokens=40)
    assert default != IRCoT._key(
        "q", 1, ["A"], "m", "v3", history=["x"], max_tokens=800)


def test_parse_titles_keeps_at_most_two_clean_titles():
    from kgrag.ircot import _parse_titles

    body = ('Here are the missing articles:\n'
            '1. "Wittenberg (district)"\n'
            '- Charles Mingus\n'
            '3. this one is a whole sentence that should not pass as a title at all\n'
            'Wittenberg (district)')
    # numbering/quotes stripped, the prose line rejected by the word cap,
    # duplicates dropped, capped at 2
    assert _parse_titles(body) == ["Wittenberg (district)", "Charles Mingus"]


def test_expand_unions_two_queries_into_one_round():
    class TwoTitles(FakeLLM):
        def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
            self.prompts.append(prompt)
            return "Entity One\nEntity Two"

    seen: list[str] = []

    def ret(q, k):
        seen.append(q)
        return ["c_" + q.replace(" ", "_")][:k]

    ircot = IRCoT(llm=TwoTitles([]), max_rounds=1, style="v2")
    rounds = ircot.expand("q", ret, _describe, k_per_round=5)
    # round 0 = the question, round 1 = the union of both named titles, so a
    # wrong guess costs one slot rather than the whole round
    assert len(rounds) == 2
    assert rounds[1] == ["c_Entity_One", "c_Entity_Two"]
    assert "Entity One" in seen and "Entity Two" in seen


def test_v3_keeps_query_form_and_takes_the_last_line():
    class Rambler(FakeLLM):
        def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
            self.prompts.append(prompt)
            return ("The passages mention Markus Zusak but not his nationality.\n"
                    "Query: Markus Zusak citizenship")

    ircot = IRCoT(llm=Rambler([]), style="v3")
    out = ircot.next_queries("q", [("Markus Zusak", "novelist")], 0, history=["q"])
    # v2's title parse would have kept two lines; v3 must return ONE query, so
    # the round is a normal BM25/dense lookup and the history stays meaningful
    assert out == ["Markus Zusak citizenship"]


def test_v3_stops_on_done_anywhere_and_shares_no_cache_with_v1():
    class SaysDone(FakeLLM):
        def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
            self.prompts.append(prompt)
            return "Already covered.\nDONE"

    assert IRCoT(llm=SaysDone([]), style="v3").next_queries("q", [("A", "b")], 0) == []
    # v3's prompt is different, so its keys must not collide with v1's paid cache
    assert IRCoT._key("q", 0, ["A"], "m", "v1") != IRCoT._key("q", 0, ["A"], "m", "v3")


def test_v3_never_repeats_a_hop_it_was_told_about():
    class Echo(FakeLLM):
        def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
            self.prompts.append(prompt)
            return "Markus Zusak nationality"

    ircot = IRCoT(llm=Echo([]), style="v3")
    ircot.next_queries("q", [("Markus Zusak", "novelist")], 1,
                       history=["q", "Markus Zusak nationality"])
    # the history has to reach the prompt: the P8 diagnosis was 3 of 4 rounds
    # re-phrasing the same hop, and the model cannot avoid that unless it is
    # shown what it already asked
    assert "Markus Zusak nationality" in ircot.llm.prompts[-1]
    assert "Searches already run" in ircot.llm.prompts[-1]


def test_expand_honours_a_per_question_round_override():
    class Ask(FakeLLM):
        def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
            self.prompts.append(prompt)
            return "next entity"

    n = {"i": 0}

    def ret(q, k):
        n["i"] += 1
        return [f"c{n['i']}"][:k]      # every round finds something new

    ircot = IRCoT(llm=Ask([]), max_rounds=3, style="v3")
    # a flat config says 4 rounds; the caller can cap one question at 2 without
    # mutating the shared object (the thread pool would race otherwise)
    assert len(ircot.expand("q", ret, _describe, max_rounds=1)) == 2
    assert ircot.max_rounds == 3
    assert len(ircot.expand("q", ret, _describe)) == 4


def test_plain_expand_keeps_auditable_planner_trace():
    llm = FakeLLM(["next entity"])
    calls = {"n": 0}

    def ret(_query, _k):
        calls["n"] += 1
        return [f"c{calls['n']}"]

    engine = IRCoT(llm=llm, max_rounds=1, style="v3")
    engine.expand("q", ret, _describe)

    assert engine.last_plan_trace == [{
        "round": 0,
        "guidance": [],
        "queries": ["next entity"],
        "planner_status": "SELECTED",
        "planner_error": None,
        "planner_request": {},
        "selected_path": None,
        "selected_target": None,
        "used_fallback": False,
        "parallel_queries": [],
    }]


def test_plain_expand_marks_planner_api_failure_instead_of_done():
    class BrokenLLM(FakeLLM):
        def complete(self, *args, **kwargs):
            raise RuntimeError("transport down")

    engine = IRCoT(llm=BrokenLLM([]), max_rounds=1, style="v3")
    rounds = engine.expand("q", lambda _query, _k: ["c1"], _describe)

    assert rounds == [["c1"]]
    assert engine.failed == 1
    assert engine.last_plan_trace[0]["planner_status"] == "API_ERROR"
    assert engine.last_plan_trace[0]["planner_error"] == "RuntimeError"


def test_wavefront_batch_groups_questions_by_round_and_preserves_v3_prompt(tmp_path):
    batch = FakeBatchLLM([
        ["q1 next entity", "DONE"],
        ["DONE"],
    ])

    def ret(query, _k):
        return {
            "q1": ["q1-a"],
            "q2": ["q2-a"],
            "q1 next entity": ["q1-b"],
        }[query]

    engine = IRCoT(
        llm=batch, cache_path=tmp_path / "planner.jsonl",
        max_rounds=3, style="v3")
    out = engine.expand_many(["q1", "q2"], ret, _describe)

    assert [len(wave) for wave in batch.requests] == [2, 1]
    assert out[0]["rounds"] == [["q1-a"], ["q1-b"]]
    assert out[1]["rounds"] == [["q2-a"]]
    assert out[0]["planner_trace"][0]["queries"] == ["q1 next entity"]
    assert out[1]["planner_trace"][0]["planner_status"] == "DONE"

    sync = FakeLLM(["q1 next entity"])
    IRCoT(llm=sync, max_rounds=1, style="v3").expand("q1", ret, _describe)
    assert batch.requests[0][0]["prompt"] == sync.prompts[0]


def test_wavefront_batch_resumes_from_planner_cache_without_resubmission(tmp_path):
    cache = tmp_path / "planner.jsonl"
    first = FakeBatchLLM([["DONE"]])
    IRCoT(llm=first, cache_path=cache, max_rounds=1, style="v3").expand_many(
        ["q"], lambda *_: ["c1"], _describe)

    resumed = FakeBatchLLM([])
    out = IRCoT(llm=resumed, cache_path=cache, max_rounds=1,
                style="v3").expand_many(
                    ["q"], lambda *_: ["c1"], _describe)

    assert resumed.requests == []
    assert out[0]["planner_trace"][0]["planner_request"]["status"] == "cache"


def test_wavefront_batch_failure_is_audited_as_api_error():
    batch = FakeBatchLLM([[""]])
    engine = IRCoT(llm=batch, max_rounds=1, style="v3")
    out = engine.expand_many(["q"], lambda *_: ["c1"], _describe)

    assert engine.failed == 1
    assert engine.errors == {"EMPTY_BATCH_RESPONSE": 1}
    assert out[0]["planner_trace"][0]["planner_status"] == "API_ERROR"


def test_wavefront_batch_timeout_propagates_for_resumable_retry():
    class TimedOut(FakeBatchLLM):
        def complete_many(self, _requests):
            from kgrag.llm import LLMError
            raise LLMError("batch still in_progress after timeout; rerun to resume")

    import pytest
    engine = IRCoT(llm=TimedOut([]), max_rounds=1, style="v3")
    with pytest.raises(Exception, match="rerun to resume"):
        engine.expand_many(["q"], lambda *_: ["c1"], _describe)
    assert engine.failed == 0


# ---- dual thought (P12) -----------------------------------------------------

def test_merge_rounds_unions_round_by_round_and_dedupes():
    from kgrag.ircot import merge_rounds

    a = [["c0", "c1"], ["c2"], ["c3"]]
    b = [["c0", "c9"], ["c4"], ["c5", "c3"]]
    merged = merge_rounds(a, b)
    # the shared first hop must not be listed twice, and chain B's fresh item
    # has to land in round 0 — not behind every round-1 hit of chain A
    assert merged == [["c0", "c1", "c9"], ["c2", "c4"], ["c3", "c5"]]


def test_merge_rounds_stops_when_both_chains_found_nothing_new():
    from kgrag.ircot import merge_rounds

    # B said DONE in round 2 and A had nothing fresh left: nothing past this
    # point can exist, so the merged pool must not keep placeholder rounds
    assert merge_rounds([["a"], ["b"]], [["a"], []]) == [["a"], ["b"]]


def test_merge_rounds_of_a_single_chain_is_that_chain():
    from kgrag.ircot import merge_rounds

    assert merge_rounds([["a", "b"], ["c"]], []) == [["a", "b"], ["c"]]


def _bare_pipeline(engines):
    """A Pipeline stripped to what _ircot_candidates touches, with fake chains.

    The bug this pins: `ircot_dual` was first gated on a `--ircot-dual` boolean
    instead of on the config name, so `--configs ircot_dual` without the flag
    ran the plain v1 chain and wrote it into the table under the dual name —
    with numbers bit-identical to `ircot`, which is exactly how it was caught.
    """
    import numpy as np
    from kgrag.config import Config
    from kgrag.pipeline import Pipeline

    p = Pipeline.__new__(Pipeline)
    p.cfg = Config()
    p.ids = [f"c{i}" for i in range(20)]
    p.chunk_text = {f"c{i}": f"text {i}" for i in range(20)}
    p.chunk_to_pid = {f"c{i}": f"p{i % 5}" for i in range(20)}
    p.titles = {f"p{i}": f"T{i}" for i in range(5)}
    p.mat = np.eye(len(p.ids))

    class Dense:
        def encode_query(self, _q):
            return np.ones(len(p.ids))

    class Bm25:
        def scores(self, _q):
            return np.arange(len(p.ids), dtype=float)

    p.dense = Dense()
    p.bm25 = Bm25()
    p._get_ircot = lambda style: engines.setdefault(style, FakeChain(style))
    return p


class FakeChain:
    def __init__(self, style):
        self.style = style
        self.expansions = 0

    def expand(self, _q, retrieve, describe, k_per_round=5, max_rounds=None,
               guide=None, fallback=None):
        self.expansions += 1
        retrieve("sub", k_per_round)
        describe("c0")
        return [[f"{self.style}a"], [f"{self.style}b"]]


def test_ircot_dual_config_runs_two_chains_without_any_flag():
    from kgrag.config import Config

    engines: dict = {}
    p = _bare_pipeline(engines)
    assert not hasattr(Config().retrieval, "ircot_dual")   # no flag to forget
    out = p._ircot_candidates("q", [], {"ircot_dual"})
    assert set(engines) == {"v1", "v3"}          # both prompts were asked
    assert all(e.expansions == 1 for e in engines.values())
    # round-wise union before interleaving: both chains' round-0 hits are one
    # round, so the pool holds v3's hop-0 answer rather than burying it
    assert set(out["ircot_dual"]) == {"v1a", "v3a", "v1b", "v3b"}
    assert out["ircot_dual"][0] == "v1a"          # primary chain breaks ties
    assert "ircot" not in out                    # dual alone must not bill a v1 arm


def test_plain_ircot_never_pays_for_a_second_chain():
    engines: dict = {}
    p = _bare_pipeline(engines)
    out = p._ircot_candidates("q", [], {"ircot"})
    assert set(engines) == {"v1"}
    assert out["ircot"] == ["v1a", "v1b"]


def test_candidates_runs_plain_and_graph_ircot_as_separate_controls():
    p = _bare_pipeline({})
    calls = []

    def run(_q, _fused, want, **_kwargs):
        calls.append(set(want))
        return {name: [name] for name in want}

    p._ircot_candidates = run
    p.cfg.retrieval.recall_pool = 5
    p.reranker = None
    p.ppr_idx = object()
    p._graph_candidates = lambda *_args, **_kwargs: {}
    out = p.candidates("q", {"ircot", "ircot_graph", "ircot_path"})
    assert calls == [{"ircot"}, {"ircot_graph"}, {"ircot_path"}]
    assert out["ircot"] == ["ircot"]
    assert out["ircot_graph"] == ["ircot_graph"]
    assert out["ircot_path"] == ["ircot_path"]


def test_candidates_registers_softgraph_as_separate_graph_arm():
    p = _bare_pipeline({})
    calls = []

    def run(_q, _fused, want, **_kwargs):
        calls.append(set(want))
        return {name: [name] for name in want}

    p._ircot_candidates = run
    p.cfg.retrieval.recall_pool = 5
    p.reranker = None
    p.ppr_idx = object()
    p._graph_candidates = lambda *_args, **_kwargs: {}
    out = p.candidates("q", {"ircot", "ircot_softgraph"})
    assert calls == [{"ircot"}, {"ircot_softgraph"}]
    assert out["ircot"] == ["ircot"]
    assert out["ircot_softgraph"] == ["ircot_softgraph"]


# ---- v4: goal-directed query generation + self-judged stopping ----

def test_v4_parse_structured_output():
    from kgrag.ircot import _parse_v4
    body = ("NEEDED: the country where Markus Zusak was born\n"
            "QUERY: Markus Zusak place of birth")
    assert _parse_v4(body) == ["Markus Zusak place of birth"]


def test_v4_parse_stops_when_nothing_missing():
    from kgrag.ircot import _parse_v4
    body = ("NEEDED: nothing\nQUERY: NONE\n"
            "extra explanation line that must be ignored")
    assert _parse_v4(body) == []


def test_v4_parse_tolerates_order_casing_and_noise():
    from kgrag.ircot import _parse_v4
    body = ("query:  Wittenberg\n"
            "Needed: the German state Wittenberg lies in\n"
            "I looked at the passages carefully.")
    assert _parse_v4(body) == ["Wittenberg"]


def test_v4_parse_falls_back_to_last_line_when_unstructured():
    from kgrag.ircot import _parse_v4
    assert _parse_v4("Markus Zusak nationality") == ["Markus Zusak nationality"]
    assert _parse_v4("") == []


def test_v4_rejects_overlong_or_empty_queries():
    from kgrag.ircot import _parse_v4
    long = "NEEDED: x\nQUERY: " + " ".join(["w"] * 25)
    assert _parse_v4(long) == []
    assert _parse_v4("NEEDED: x\nQUERY: NONE") == []


def test_v4_style_is_part_of_the_cache_key():
    from kgrag.ircot import IRCoT
    k_v3 = IRCoT._key("Q", 1, ["t"], "m", "v3", ["h1"])
    k_v4 = IRCoT._key("Q", 1, ["t"], "m", "v4", ["h1"])
    k_v4_nohist = IRCoT._key("Q", 1, ["t"], "m", "v4", ["h2"])
    assert k_v3 != k_v4 != k_v4_nohist


# ---- v5: chain-constrained goal-directed queries (v4's NEEDED + v3's walk) ----

def test_v5_uses_the_v4_parser():
    from kgrag.ircot import IRCoT
    ic = IRCoT(style="v5")
    # chain-constrained output parses with the same two-line format
    assert ic.next_queries.__self__ is ic  # sanity
    from kgrag.ircot import _parse_v4
    body = ("NEEDED: the film both actors appeared in\n"
            "QUERY: Wittenberg")
    assert _parse_v4(body) == ["Wittenberg"]
    assert _parse_v4("NEEDED: nothing\nQUERY: NONE") == []


def test_v5_style_is_part_of_the_cache_key_and_differs_from_v4():
    from kgrag.ircot import IRCoT
    k5 = IRCoT._key("Q", 1, ["t"], "m", "v5", ["h1"])
    k4 = IRCoT._key("Q", 1, ["t"], "m", "v4", ["h1"])
    assert k5 != k4


def test_v5_prompt_contains_the_hard_chain_rule():
    from kgrag.ircot import PROMPT_V5
    assert "already appears in the passages above" in PROMPT_V5
    assert "NEEDED" in PROMPT_V5 and "QUERY" in PROMPT_V5


def test_longer_planner_view_isolated_and_keys_body_and_order(tmp_path):
    path = tmp_path / "planner.jsonl"
    llm = FakeLLM(["old", "long", "changed", "reordered"])
    v3 = IRCoT(llm=llm, cache_path=path, style="v3")
    passages = [("A", "a"), ("B", "b")]
    assert v3.next_queries("q", passages, 0) == ["old"]
    long = IRCoT(llm=llm, cache_path=path, style="v3", snippet_chars=480)
    assert long.next_queries("q", passages, 0) == ["long"]
    assert long.next_queries("q", passages, 0) == ["long"]
    assert long.next_queries("q", [("A", "a2"), ("B", "b")], 0) == ["changed"]
    assert long.next_queries("q", passages[::-1], 0) == ["reordered"]
    assert len(llm.prompts) == 4


# ---- v7: graph-constrained next-query planning ------------------------------

def test_v7_accepts_only_a_target_named_by_graph_guidance():
    guidance = ["P1: Texas --[contains; forward]--> Houston"]
    ok = IRCoT(llm=FakeLLM([
        "PATH: P1\nQUERY: Houston place of birth"
    ]), style="v7")
    assert ok.next_queries("q", [("Texas", "text")], 0,
                           guidance=guidance) == ["Houston place of birth"]

    bad = IRCoT(llm=FakeLLM([
        "PATH: P2\nQUERY: Austin place of birth"
    ]), style="v7")
    assert bad.next_queries("q", [("Texas", "text")], 0,
                            guidance=guidance) == []


def test_v7_done_response_is_a_valid_stop_decision():
    decision = IRCoT(llm=FakeLLM(["DONE"]), style="v7").next_queries_detailed(
        "q", [("Texas", "text")], 0,
        guidance=["P1: Texas --[contains; forward]--> Houston"])
    assert decision.status == "DONE"


def test_v7_guidance_is_part_of_the_cache_key():
    base = dict(question="q", rnd=1, seen=["A"], model="m", style="v7",
                history=["q"])
    a = IRCoT._key(**base, guidance=["P1: A --[r; forward]--> B"])
    b = IRCoT._key(**base, guidance=["P1: A --[r; forward]--> C"])
    assert a != b


def test_expand_calls_graph_guide_after_each_fresh_round():
    llm = FakeLLM(["PATH: P1\nQUERY: B facts", "DONE"])
    calls = []

    def ret(q, _k):
        return ["c0"] if q == "q" else ["c1"]

    def guide(seen, fresh, rnd, preferred_source):
        calls.append((list(seen), list(fresh), rnd, preferred_source))
        return ["P1: A --[r; forward]--> B"]

    rounds = IRCoT(llm=llm, style="v7", max_rounds=2).expand(
        "q", ret, _describe, guide=guide)
    assert rounds == [["c0"], ["c1"]]
    assert calls == [(["c0"], ["c0"], 0, None),
                     (["c0", "c1"], ["c1"], 1, "B")]
    assert llm.prompts


def test_v8_runs_graph_and_fallback_queries_in_the_same_round():
    llm = FakeLLM(["PATH: P1\nQUERY: Houston place of birth"])
    retrieved = []

    def ret(q, _k):
        retrieved.append(q)
        return ["c0"] if q == "q" else [f"c{len(retrieved)}"]

    ircot = IRCoT(llm=llm, style="v8", max_rounds=1)
    rounds = ircot.expand(
        "q", ret, _describe,
        guide=lambda *_: ["P1: Texas --[birth; forward]--> Houston"],
        fallback=lambda *_: ["v3 independent bridge query"])
    assert retrieved == ["q", "Houston place of birth", "v3 independent bridge query"]
    assert rounds == [["c0"], ["c2", "c3"]]
    assert ircot.last_plan_trace[0]["parallel_queries"] == [
        "v3 independent bridge query"]


def test_v7_falls_back_instead_of_stopping_when_graph_paths_are_unhelpful():
    ircot = IRCoT(llm=FakeLLM(["DONE"]), style="v7", max_rounds=1)

    def ret(q, _k):
        return ["c0"] if q == "q" else ["c1"]

    rounds = ircot.expand(
        "q", ret, _describe,
        guide=lambda *_: ["P1: A --[noise; forward]--> B"],
        fallback=lambda *_: ["use the unconstrained planner"],
    )
    assert rounds == [["c0"], ["c1"]]
    assert ircot.last_plan_trace[0]["used_fallback"] is True


def test_v7_api_error_is_audited_and_not_reported_as_done():
    class Boom(FakeLLM):
        last_request = {"status": "error", "attempts": 2, "retries": 1,
                        "duration_ms": 1234, "error_categories": ["TimeoutError", "HTTP_503"],
                        "final_error": "HTTP_503"}

        def complete(self, *args, **kwargs):
            raise RuntimeError("secret provider message")

    ircot = IRCoT(llm=Boom([]), style="v7", max_rounds=1)
    ircot.expand(
        "q", lambda *_: ["c0"], _describe,
        guide=lambda *_: ["P1: A --[r; forward]--> B"],
        fallback=lambda *_: ["fallback query"],
    )
    step = ircot.last_plan_trace[0]
    assert step["planner_status"] == "API_ERROR"
    assert step["planner_error"] == "RuntimeError"
    assert "secret" not in step["planner_error"]
    assert step["planner_request"]["attempts"] == 2
    assert step["planner_request"]["retries"] == 1
    assert step["planner_request"]["duration_ms"] == 1234
    assert step["planner_request"]["error_categories"] == ["TimeoutError", "HTTP_503"]
    assert step["used_fallback"] is True


def test_v7_invalid_output_is_distinct_from_no_path():
    ircot = IRCoT(llm=FakeLLM(["PATH: P9\nQUERY: made up"]), style="v7")
    invalid = ircot.next_queries_detailed(
        "q", [("A", "text")], 0,
        guidance=["P1: A --[r; forward]--> B"])
    no_path = ircot.next_queries_detailed("q", [("A", "text")], 0, guidance=[])
    assert invalid.status == "INVALID"
    assert no_path.status == "NO_PATH"
