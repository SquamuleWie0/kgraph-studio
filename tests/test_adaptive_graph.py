import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kgrag.graph.adaptive import adaptive_merge, bridge_scores, evidence_confirmed


def test_high_degree_entity_is_penalized_and_ties_are_stable():
    ranked = bridge_scores(["generic", "specific", "specific"],
                           {"generic": 100, "specific": 1})
    assert ranked[0][0] == "specific"
    assert bridge_scores(["b", "a"], {"a": 1, "b": 1})[0][0] == "a"


def test_evidence_confirmation_requires_phrase_tokens():
    assert evidence_confirmed("New York", "New York was founded in 1624.", "Where?")
    assert not evidence_confirmed("New York", "The city was founded in 1624.", "Where?")


def test_adaptive_merge_deduplicates_and_honors_top_k():
    text = {"a": "alpha beta", "b": "alpha gamma", "c": "delta"}
    out, trace = adaptive_merge(["a", "b"], ["b", "c"], text,
                                {"c": ["delta"]}, "alpha", top_k=2)
    assert len(out) == 2 and len(out) == len(set(out))
    assert trace["candidate_count"] == 3


def test_redundancy_penalty_prefers_non_duplicate_text():
    text = {"a": "alpha beta", "b": "alpha beta", "c": "alpha delta"}
    out, _ = adaptive_merge(["a"], ["c", "b"], text, {}, "alpha",
                            top_k=3, redundancy_penalty=1.0)
    assert out.index("c") < out.index("b")
