"""Relation-constrained one-hop expansion.

Why this exists: PPR from a film node spreads energy over ~10 neighbours — cast,
studio, composer, release year. The director is one of them, so the director's
paragraph ends up ranked behind the actors'. The question, however, says which
relation it cares about: "which film has *the director* born earlier". The
triples carry that predicate; the walk never used it.

So before walking, take one labelled hop: from the entities the question names,
follow only triples whose predicate belongs to a family the question asks about,
and seed the tail. This is the Query-to-Triple seed in COMBO.md, restricted to
one hop so a wrong predicate match can only add a weak seed, not derail the walk.

Both directions are indexed, because both surface in questions:
    "Auto Driver" -[directed by]-> "Suresh Krissna"   forward   (film -> director)
    "Suresh Krissna" -[director of]-> "Auto Driver"   backward  (film <- director)

Offline measurement, 120 bridge_comparison questions, 10-passage context:
gold coverage (both hops present) 45/120 -> 101/120. At-least-one stays 120/120.
"""

from __future__ import annotations

import re
from collections import defaultdict

# Question word -> predicate stems. Stems are matched by substring against the
# normalized predicate, so "direct" covers "directed by", "directed", "director
# of". Ten families is enough for natural-language questions about people,
# works and places; unknown relations simply expand to nothing.
FAMILIES: dict[str, tuple[str, ...]] = {
    "direct": ("director", "directed", "directing", "filmmaker"),
    "birth": ("born", "birth"),
    "death": ("died", "death", "dead", "decease"),
    "country": ("country", "nationality", "nation"),
    "spouse": ("spouse", "married", "marriage", "wife", "husband"),
    "parent": ("father", "mother", "parent"),
    "child": ("child", "son", "daughter"),
    "sibling": ("sibling", "brother", "sister"),
    "place": ("located", "place of", "residence", "hometown"),
    "author": ("author", "written by", "writer"),
}

# predicate stems each family is allowed to follow
_PRED_STEMS: dict[str, tuple[str, ...]] = {
    "direct": ("direct",),
    "birth": ("birth", "born"),
    "death": ("death", "died", "dead"),
    "country": ("country", "nationality", "citizenship"),
    "spouse": ("spouse", "marri", "wife", "husband"),
    "parent": ("father", "mother", "parent"),
    "child": ("child", "son", "daughter"),
    "sibling": ("sibling", "brother", "sister"),
    "place": ("located", "place", "residence"),
    "author": ("author", "written", "writer"),
}


def asked_families(question: str) -> list[str]:
    """Which relation families the question asks about, in FAMILIES order."""
    ql = question.lower()
    out: list[str] = []
    for fam, words in FAMILIES.items():
        if any(re.search(r"\b" + re.escape(w), ql) for w in words):
            out.append(fam)
    return out


class RelationIndex:
    """(subject norm, predicate norm, object norm) triples, indexed both ways."""

    def __init__(self, triples):
        self.fwd: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.bwd: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for s, p, o in triples:
            if not s or not p or not o or s == o:
                continue
            self.fwd[s].append((p, o))
            self.bwd[o].append((p, s))

    @classmethod
    def from_graph(cls, graph: dict) -> "RelationIndex":
        return cls(graph.get("relations", []))

    def expand(self, entities: list[str], families: list[str], weight: float = 0.8,
               cap: int = 4) -> dict[str, float]:
        """Node ids to seed on top of the entity seeds. Empty when nothing matches,
        which keeps the caller's behaviour identical to the pre-expansion path."""
        if not families:
            return {}
        stems = tuple(s for f in families for s in _PRED_STEMS.get(f, ()))
        if not stems:
            return {}
        from .build import norm_phrase

        out: dict[str, float] = {}
        for ent in entities:
            n = norm_phrase(ent)
            if not n:
                continue
            # both directions: the entity may be either end of the asked relation
            for table in (self.fwd, self.bwd):
                for pred, other in table.get(n, ()):
                    if not any(s in pred for s in stems):
                        continue
                    out[f"q:{other}"] = max(out.get(f"q:{other}", 0.0), weight)
        if len(out) > cap:
            # deterministic: highest weight first, then stable by name
            keep = sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
            out = dict(keep)
        return out
