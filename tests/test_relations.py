"""Relation-constrained seeding.

The failure this guards against: a comparison question says "which film has the
director born earlier, X or Y". The film node reaches ~10 neighbours, so PPR
alone puts the actors' paragraphs ahead of the director's and the second hop is
lost. Following the asked predicate explicitly is what recovers it.
"""

from __future__ import annotations


def test_asked_families_reads_the_question():
    from kgrag.graph.relations import asked_families

    assert asked_families("Which film has the director born earlier, A or B?") == ["direct", "birth"]
    assert asked_families("Which film has the director who died first, A or B?") == ["direct", "death"]
    assert asked_families("Who is the paternal grandmother of the director?") == ["direct"]
    # no relation word -> no expansion, caller behaves as before
    assert asked_families("What is the capital of France?") == []


def test_expand_follows_predicate_both_directions():
    from kgrag.graph.relations import RelationIndex

    rel = RelationIndex([
        ("auto driver", "directed by", "suresh krissna"),
        ("suresh krissna", "director of", "auto driver"),
        ("suresh krissna", "birth date", "1966"),
        ("auto driver", "starring", "akkineni nagarjuna"),
    ])
    # forward: film -[directed by]-> director
    assert rel.expand(["Auto Driver"], ["direct"]) == {"q:suresh krissna": 0.8}
    # the same triple read backwards must give the same answer
    assert rel.expand(["Suresh Krissna"], ["direct"]) == {"q:auto driver": 0.8}
    # a family the question did not ask about must not leak in
    assert rel.expand(["Auto Driver"], ["birth"]) == {}


def test_seeds_include_expanded_relation():
    """Seed construction must actually use the expansion, not only compute it."""
    from kgrag.graph.relations import RelationIndex
    from kgrag.graph.seed import make_seeds

    rel = RelationIndex([("auto driver", "directed by", "suresh krissna")])
    vocab = {"auto driver": "q:auto driver", "suresh krissna": "q:suresh krissna"}
    seeds = make_seeds("Which film has the director born earlier, Auto Driver or X?",
                       vocab, [], rel=rel)
    assert seeds["q:auto driver"] == 1.0          # named entity
    assert seeds["q:suresh krissna"] == 0.8       # one labelled hop
