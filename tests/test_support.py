from kgrag.context import Passage
from kgrag.support import map_quotes_to_support


def test_maps_cited_quote_fragment_to_original_sentence():
    passages = [Passage(1, "p1", "Alpha", text="First fact. Second fact here.")]
    result = map_quotes_to_support(
        "[1] Second fact",
        passages,
        {"p1": ["First fact.", "Second fact here."]},
    )

    assert result.facts == [["Alpha", 1]]
    assert result.unmatched_quotes == []


def test_keeps_unmatched_or_invalid_citations_visible():
    passages = [Passage(1, "p1", "Alpha", text="Known fact.")]
    result = map_quotes_to_support(
        "Known fact\n[2] Missing passage\n[1] Different sentence",
        passages,
        {"p1": ["Known fact."]},
    )

    assert result.facts == []
    assert result.unmatched_quotes == [
        "Known fact",
        "[2] Missing passage",
        "[1] Different sentence",
    ]
