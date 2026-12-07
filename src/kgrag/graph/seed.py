"""L3 seeds: map a question onto graph nodes.

Two seed sources, following COMBO.md's Query-to-Triple design:
1. phrase seeds   — the entities the question names, matched against the phrase
                    vocabulary (exact on normalized form, then prefix). Weight 1.0.
2. paragraph seeds — the hybrid retriever's top paragraphs, small fixed weight.
                    This is the safety net: when the question names nothing that
                    survived normalization, the walk still starts somewhere useful.

Phrase seeds dominate: a question entity is a precise anchor, and PPR spreads
energy from it along directed-by/starring edges to the second hop.
"""

from __future__ import annotations

from .build import norm_phrase
from ..decompose import entities


def phrase_vocab(nodes) -> dict[str, str]:
    """norm phrase -> node id. Built once per process: rebuilding it per query
    costs 44k dict insertions and, worse, keeps the adjacency dict alive."""
    return {n[2:]: n for n in nodes if n.startswith("q:")}


def make_seeds(question: str, vocab: dict[str, str] | dict,
               para_fallback: list[str], para_weight: float = 0.05,
               max_entities: int = 5,
               rel: "RelationIndex | None" = None,
               stems: list[str] | None = None) -> dict[str, float]:
    # adjacency dicts map node->dict; vocab dicts map norm->node (a str)
    if vocab and isinstance(next(iter(vocab.values())), dict):
        vocab = phrase_vocab(vocab)
    seeds: dict[str, float] = {}
    ents = entities(question, max_n=max_entities)

    for ent in ents:
        n = norm_phrase(ent)
        if not n:
            continue
        node = vocab.get(n)
        if node is None:
            # prefix match: question says "Rashomon", graph has "rashomon 1950"
            cands = [v for k, v in vocab.items() if k.startswith(n + " ") or k.startswith(n)]
            node = cands[0] if len(cands) == 1 else None
        if node:
            seeds[node] = max(seeds.get(node, 0.0), 1.0)

    # One labelled hop on top of the entity seeds: if the question asks about
    # "the director", seed the director too instead of hoping PPR's unweighted
    # spread over ~10 neighbours happens to rank him first.
    if rel is not None:
        from .relations import asked_families

        fams = stems if stems is not None else asked_families(question)
        for node, w in rel.expand(ents, fams).items():
            if node[2:] in vocab:
                seeds[node] = max(seeds.get(node, 0.0), w)

    for pid in para_fallback[:5]:
        seeds[f"p:{pid}"] = max(seeds.get(f"p:{pid}", 0.0), para_weight)

    return seeds
