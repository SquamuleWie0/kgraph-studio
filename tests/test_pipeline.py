

from types import SimpleNamespace


def test_ircot_round_retrieval_uses_bm25_when_dense_index_is_absent(monkeypatch):
    import copy
    from kgrag.config import DEFAULT
    from kgrag.pipeline import Pipeline

    def unexpected_dense_load(*args, **kwargs):
        raise AssertionError("sparse IRCoT must not initialize a vector model")

    monkeypatch.setattr("kgrag.pipeline.DenseIndex", unexpected_dense_load)
    cfg = copy.deepcopy(DEFAULT)
    chunks = [{"chunk_id": "c1", "pid": "p1", "text": "Ada worked in London."},
              {"chunk_id": "c2", "pid": "p2", "text": "Grace designed a compiler."}]
    text = {row["chunk_id"]: row["text"] for row in chunks}
    pid = {row["chunk_id"]: row["pid"] for row in chunks}
    pipe = Pipeline(cfg, chunks, ["c1", "c2"], None, text, pid)

    class Planner:
        last_plan_trace = []

        @staticmethod
        def expand(question, retrieve, describe, **kwargs):
            return [retrieve(question, 1)]

    pipe._get_ircot = lambda _style: Planner()
    result = pipe._ircot_candidates("Where did Ada work?", [], {"ircot"})

    assert result["ircot"] == ["c1"]


def test_ircot_candidates_many_uses_shared_fusion_interleave():
    from kgrag.pipeline import Pipeline

    class Engine:
        class llm:
            @staticmethod
            def complete_many(_requests):
                return []

        @staticmethod
        def expand_many(_questions, _retrieve, _describe, **_kwargs):
            return [{
                "rounds": [["a", "b"], ["c"]],
                "planner_trace": [{"planner_status": "SELECTED"}],
                "retrieval_ms": 12.5,
            }]

    pipe = Pipeline.__new__(Pipeline)
    pipe.cfg = SimpleNamespace(retrieval=SimpleNamespace(
        ircot_prompt="v3", recall_pool=10, rrf_k=60,
        rrf_weights=(2.0, 1.0), ircot_snippet_chars=240))
    pipe._get_ircot = lambda _style: Engine()
    pipe.mat = None
    pipe.dense = None
    pipe.bm25 = None
    pipe.chunk_to_pid = {}
    pipe.chunk_text = {}
    pipe.titles = {}

    out = pipe.ircot_candidates_many(["q"])
    assert out == [{
        "ranking": ["a", "c", "b"],
        "rounds": [["a", "b"], ["c"]],
        "planner_trace": [{"planner_status": "SELECTED"}],
        "retrieval_ms": 12.5,
    }]


# ---- in-round graph assist (ircot_graph) ----

class _GraphStub:
    """Just enough of Pipeline for the unbound method under test."""
    pid_phrases = {"p1": ["wes anderson", "grand budapest hotel"], "p2": ["texas"]}
    phrase_pids = {"houston": ["p9", "p10"], "texas": ["p11"]}

    class rel:
        @staticmethod
        def expand(ents, families, cap=4):
            assert families, "expand must not be called without an asked family"
            return {"q:houston": 0.8} if "wes anderson" in ents else {}


def test_round_graph_expand_returns_only_relation_matched_paragraphs():
    from kgrag.pipeline import Pipeline
    out = Pipeline._round_graph_expand(_GraphStub(), ["p1"], ["birth"], set(), budget=1)
    assert out == ["p9"]


def test_round_graph_expand_is_a_noop_without_an_asked_family():
    from kgrag.pipeline import Pipeline
    assert Pipeline._round_graph_expand(_GraphStub(), ["p1"], [], set()) == []


def test_round_graph_expand_skips_paragraphs_already_seen():
    from kgrag.pipeline import Pipeline
    out = Pipeline._round_graph_expand(_GraphStub(), ["p1"], ["birth"], {"p9"})
    assert out == ["p10"]


def test_round_graph_expand_respects_the_budget():
    from kgrag.pipeline import Pipeline
    out = Pipeline._round_graph_expand(_GraphStub(), ["p1"], ["birth"], set(), budget=1)
    assert len(out) == 1


def test_round_graph_expand_noop_when_no_entity_matches():
    from kgrag.pipeline import Pipeline
    assert Pipeline._round_graph_expand(_GraphStub(), ["p2"], ["birth"], set()) == []


class _PlanGraphStub:
    pid_phrases = {"p1": ["texas"]}
    _title_pids = {"houston": "p9", "austin": "p10", "seen city": "p2"}
    phrase_display = {
        "texas": "Texas", "houston": "Houston", "austin": "Austin",
        "seen city": "Seen City",
    }
    _pid_title_keys = {"p1": "texas"}
    _display_phrase = {
        "texas": "texas", "houston": "houston", "austin": "austin",
        "seen city": "seen city",
    }

    class rel:
        fwd = {"texas": [("place of birth", "houston"),
                          ("mentions", "seen city"),
                          ("capital", "austin"),
                          ("noise", "no article")]}
        bwd = {}

        @staticmethod
        def expand(_ents, _families, cap=100):
            return {"q:houston": 0.8}

    class _rel_mod:
        @staticmethod
        def asked_families(_question):
            return ["birth"]


def test_graph_plan_hints_filter_seen_and_articleless_targets_and_obey_budget():
    from kgrag.pipeline import Pipeline

    hints = Pipeline._graph_plan_hints(
        _PlanGraphStub(), ["p1"], "Where was the person born?", {"p1", "p2"}, budget=2)
    assert hints == [
        "P1: Texas --[place of birth; forward]--> Houston",
        "P2: Texas --[capital; forward]--> Austin",
    ]
    assert all("Seen City" not in h and "no article" not in h for h in hints)


class _ContinuityGraphStub(_PlanGraphStub):
    pid_phrases = {"p1": ["texas", "noise source"]}
    _title_pids = {**_PlanGraphStub._title_pids, "next city": "p11"}
    phrase_display = {**_PlanGraphStub.phrase_display,
                      "noise source": "Noise Source", "next city": "Next City"}

    class rel(_PlanGraphStub.rel):
        fwd = {
            **_PlanGraphStub.rel.fwd,
            "noise source": [("place of birth", "houston")],
            "houston": [("next hop", "next city")],
        }


def test_graph_plan_hints_continue_from_the_selected_target_first():
    from kgrag.pipeline import Pipeline

    class Stub(_ContinuityGraphStub):
        pid_phrases = {**_ContinuityGraphStub.pid_phrases, "p9": []}
        _pid_title_keys = {**_ContinuityGraphStub._pid_title_keys, "p9": "houston"}

    hints = Pipeline._graph_plan_hints(
        Stub(), ["p9"], "Where was the person born?", {"p9"},
        budget=3, preferred_source="Houston")
    assert hints[0] == "P1: Houston --[next hop; forward]--> Next City"


def test_graph_plan_hints_do_not_immediately_reselect_the_same_target():
    from kgrag.pipeline import Pipeline

    class Stub(_ContinuityGraphStub):
        _title_pids = {**_ContinuityGraphStub._title_pids, "houston": "p12"}

        class rel(_ContinuityGraphStub.rel):
            fwd = {
                **_ContinuityGraphStub.rel.fwd,
                "noise source": [("loops to", "houston")],
            }

    hints = Pipeline._graph_plan_hints(
        Stub(), ["p1"], "Where was the person born?", {"p1"},
        budget=6, preferred_source="Houston")
    assert all(not hint.endswith("--> Houston") for hint in hints)


def test_graph_plan_hints_only_inject_preferred_source_into_its_own_article():
    from kgrag.pipeline import Pipeline

    class Stub(_ContinuityGraphStub):
        pid_phrases = {"p1": ["noise source"], "p9": []}
        _pid_title_keys = {"p1": "noise source", "p9": "houston"}

    hints = Pipeline._graph_plan_hints(
        Stub(), ["p1", "p9"], "Where was the person born?", {"p1", "p9"},
        budget=6, preferred_source="Houston")
    assert hints[0] == "P1: Houston --[next hop; forward]--> Next City"
