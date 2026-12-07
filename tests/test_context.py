"""L4 assembly: what the reader actually sees."""

from __future__ import annotations

from kgrag.context import build

TEXT = {
    "a#0": "Rashomon is a 1950 Japanese film directed by Akira Kurosawa.",
    "a#1": "It won the Golden Lion.",
    "b#0": "Akira Kurosawa was born in Tokyo.",
    "c#0": "Tokyo is the capital of Japan.",
}
PID = {"a#0": "p_a", "a#1": "p_a", "b#0": "p_b", "c#0": "p_c"}
TITLES = {"p_a": "Rashomon", "p_b": "Akira Kurosawa", "p_c": "Tokyo"}
OFF = {"a#0": 0, "a#1": 90, "b#0": 0, "c#0": 0}


def test_one_passage_per_paragraph_and_offset_order():
    # rank says a#1 first, but a#0 must be read before it
    ctx, ps = build(["a#1", "b#0", "a#0"], TEXT, PID, TITLES, OFF, top_k=5)
    assert [p.pid for p in ps] == ["p_a", "p_b"]
    assert ps[0].chunk_ids == ["a#0", "a#1"]
    assert ps[0].text.startswith("Rashomon is a 1950")
    assert "[1] Rashomon" in ctx and "[2] Akira Kurosawa" in ctx


def test_top_k_caps_paragraphs_not_chunks():
    _, ps = build(["a#0", "a#1", "b#0", "c#0"], TEXT, PID, TITLES, OFF, top_k=2)
    assert [p.pid for p in ps] == ["p_a", "p_b"]


def test_word_budget_stops_before_overflow_but_keeps_first():
    _, ps = build(["b#0", "a#0"], TEXT, PID, TITLES, OFF, top_k=5, max_words=6)
    assert len(ps) == 1 and ps[0].pid == "p_b"


def test_context_header_formats_differ_only_in_the_prefix():
    # L4 format ablation: the same passages under three headers. bare must still
    # carry every sentence (only the citation markup goes), otherwise the arm
    # measures "we dropped evidence" instead of "we dropped the header".
    from kgrag.context import build

    text = {"p1#0": "Alpha was born in 1921.", "p2#0": "Beta died in 1999."}
    pid = {"p1#0": "p1", "p2#0": "p2"}
    titles = {"p1": "Article One", "p2": "Article Two"}
    ranked = ["p1#0", "p2#0"]

    titled, _ = build(ranked, text, pid, titles, top_k=2, max_words=999, header="titled")
    numbered, _ = build(ranked, text, pid, titles, top_k=2, max_words=999, header="number_only")
    bare, _ = build(ranked, text, pid, titles, top_k=2, max_words=999, header="bare")

    assert titled.startswith("[1] Article One\n")
    assert numbered.startswith("[1]\n")
    assert "Article One" not in numbered.split("\n")[0]
    assert "Article One" not in bare and "Article Two" not in bare
    for body in (titled, numbered, bare):
        assert "Alpha was born in 1921." in body and "Beta died in 1999." in body
