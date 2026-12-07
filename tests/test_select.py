"""BGEC-lite selector: parsing, pool capping, and the fail-open contract.

The only thing that must never happen here is a silent change of behaviour: a
failed selection has to look exactly like no selection, and a pick outside the
candidate range has to be dropped instead of crashing a 400-question run.
"""

from __future__ import annotations

from kgrag.select import Selector, apply, parse_picks


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=40):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "1"


def test_parse_picks_is_tolerant_but_bounded():
    # real replies: "2, 5, 7" / "Passages 2, 5, 7." / "[2] [5] [7]"
    assert parse_picks("2, 5, 7", 10, 5) == [1, 4, 6]
    assert parse_picks("Passages 2. and 5.", 10, 5) == [1, 4]
    assert parse_picks("[3] [3] [11]", 10, 5) == [2]      # dedupe + drop 11 > n
    assert parse_picks("2,5,7,1,9,4", 10, 3) == [1, 4, 6]  # cap at k
    assert parse_picks("", 10, 5) == []
    assert parse_picks("I cannot help with that.", 10, 5) == []


def test_selector_asks_once_and_caches_on_the_candidate_pool(tmp_path):
    llm = FakeLLM(["1, 3"])
    sel = Selector(llm=llm, cache_path=tmp_path / "sel.jsonl")
    cands = [("p1", "A", "s"), ("p2", "B", "s"), ("p3", "C", "s"), ("p4", "D", "s")]
    assert sel.select("q", cands, 2) == [0, 2]
    # same question + same pool + same k -> cached, no second bill
    assert sel.select("q", cands, 2) == [0, 2]
    assert len(llm.prompts) == 1
    # a different pool is a different measurement and must not be answered
    # from the first call's cache
    sel.select("q", cands[:3], 2)
    assert len(llm.prompts) == 2


def test_selector_failure_returns_empty_instead_of_raising(tmp_path):
    class Boom(FakeLLM):
        def complete(self, *a, **kw):
            raise RuntimeError("402")

    sel = Selector(llm=Boom([]), cache_path=tmp_path / "sel.jsonl")
    assert sel.select("q", [("p1", "A", "s"), ("p2", "B", "s")], 1) == []
    assert sel.failed == 1


def test_apply_keeps_the_selector_order_and_all_chunks_of_a_picked_paragraph(tmp_path):
    llm = FakeLLM(["3, 1"])
    sel = Selector(llm=llm, cache_path=tmp_path / "sel.jsonl")
    ranked = ["c1", "c1b", "c2", "c3", "c4"]
    pid = {"c1": "p1", "c1b": "p1", "c2": "p2", "c3": "p3", "c4": "p4"}
    text = {c: f"text {c}" for c in ranked}
    titles = {"p1": "A", "p2": "B", "p3": "C", "p4": "D"}
    out = apply(sel, "q", ranked, text, pid, titles, pool=25, k=2)
    # selector said "3 then 1" -> p3 first, then every chunk of p1 in rank order
    assert out == ["c3", "c1", "c1b"]


def test_apply_is_a_noop_when_the_pool_is_already_small_enough(tmp_path):
    class NeverCalled(FakeLLM):
        def complete(self, *a, **kw):
            raise AssertionError("must not be called")

    sel = Selector(llm=NeverCalled([]), cache_path=tmp_path / "sel.jsonl")
    ranked = ["c1", "c1b", "c2"]
    pid = {"c1": "p1", "c1b": "p1", "c2": "p2"}
    # 2 distinct paragraphs <= k=10: selection cannot improve anything and the
    # call would be pure cost
    assert apply(sel, "q", ranked, {c: "t" for c in ranked}, pid, {}, k=10) == ranked


def test_apply_falls_back_to_retrieval_order_when_the_selector_fails(tmp_path):
    class Boom(FakeLLM):
        def complete(self, *a, **kw):
            raise RuntimeError("quota")

    sel = Selector(llm=Boom([]), cache_path=tmp_path / "sel.jsonl")
    ranked = [f"c{i}" for i in range(15)]
    pid = {c: f"p{i}" for i, c in enumerate(ranked)}
    out = apply(sel, "q", ranked, {c: "t" for c in ranked}, pid, {}, pool=25, k=10)
    assert out == ranked
