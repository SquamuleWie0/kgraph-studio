"""Reciprocal Rank Fusion: score = sum 1/(k + rank).

Deliberately rank-only: dense cosine and BM25 scores live on incomparable scales,
and RRF sidesteps normalisation entirely. One line of maths, no tuning.
"""

from __future__ import annotations


def rrf(ranked_lists: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[tuple[str, float]]:
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    for lst, w in zip(ranked_lists, weights):
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def interleave(base: list[str], per_sub: list[list[str]], per_round: int = 1) -> list[str]:
    """Round-robin merge: base[0], sub1[0], sub2[0], base[1], sub1[1], ...

    RRF sums evidence, so a candidate that only one hop's query can see stays
    behind candidates both lists rank mediocrely. That is wrong for all@k: each
    hop's own top result has to survive the merge. Round-robin guarantees the
    second hop lands at position 2-3 rather than wherever the sum puts it.
    """
    out: list[str] = []
    seen: set[str] = set()
    longest = max([len(base)] + [len(s) for s in per_sub])
    i = 0
    while i <= longest:
        progressed = False
        for cid in base[i : i + per_round]:
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
                progressed = True
        for lst in per_sub:
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                out.append(lst[i])
                progressed = True
        i += per_round
        if not progressed:
            break
    return out
