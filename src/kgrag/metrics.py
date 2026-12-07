"""Retrieval metrics.

Headline metric is **soft Recall@k**, matching HippoRAG's official
`RetrievalRecall` implementation (src/hipporag/evaluation/retrieval_eval.py):
    recall@k = |top_k ∩ gold| / |gold|
i.e. the average fraction of gold paragraphs retrieved — a question that finds
1 of its 2 hops scores 0.5, not 0. This is the number that is comparable with
the published 2Wiki table.

Two stricter views are reported alongside, because soft recall hides failure:
- recall_all@k : every gold paragraph inside top-k (strict, "the question is
  actually answerable from what we returned")
- recall_any@k : at least one hop found (isolates "found one hop, missed the other",
  which is the multi-hop failure mode worth watching)
"""

from __future__ import annotations

import re
import string
from collections import Counter


def _first_rank_per_pid(ranked_chunk_ids: list[str], chunk_to_pid: dict[str, str]) -> dict[str, int]:
    """Collapse chunks to the paragraph order the reader actually receives."""
    best: dict[str, int] = {}
    for cid in ranked_chunk_ids:
        pid = chunk_to_pid.get(cid)
        if pid is None or pid in best:
            continue
        best[pid] = len(best) + 1
    return best


def recall_at_k(ranked_chunk_ids: list[str], chunk_to_pid: dict[str, str], gold_pids: list[str], k: int) -> tuple[float, float]:
    """Return (strict_all_hit, soft_fraction)."""
    if not gold_pids:
        return 0.0, 0.0
    ranks = _first_rank_per_pid(ranked_chunk_ids, chunk_to_pid)
    hit = sum(1 for p in gold_pids if ranks.get(p, k + 1) <= k)
    return (1.0 if hit == len(gold_pids) else 0.0), hit / len(gold_pids)


def recall_soft(ranked_chunk_ids: list[str], chunk_to_pid: dict[str, str], gold_pids: list[str], k: int) -> float:
    """HippoRAG-compatible Recall@k = |top_k ∩ gold| / |gold|."""
    return recall_at_k(ranked_chunk_ids, chunk_to_pid, gold_pids, k)[1]


def mrr(ranked_chunk_ids: list[str], chunk_to_pid: dict[str, str], gold_pids: list[str]) -> float:
    ranks = _first_rank_per_pid(ranked_chunk_ids, chunk_to_pid)
    hits = [ranks[p] for p in gold_pids if p in ranks]
    return 1.0 / min(hits) if hits else 0.0


# ---- answer metrics (used once a reader is wired in) ----

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def exact_match_relaxed(pred: str, gold: str) -> float:
    """EM after normalisation, allowing one side to be a word-boundary substring
    of the other: "New York, New York" vs "New York", "Grammy Award" vs "Grammy".

    2Wiki's gold answers are inconsistent about this ("Lakshadweep" vs
    "Lakshadweep islands"), and strict EM scores them as wrong answers when they
    are really answers with a different level of detail. Reported *alongside*
    strict EM, never instead of it — the published table is strict.
    """
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p == g:
        return 1.0
    if not p or not g:
        return 0.0
    return float(f" {p} " in f" {g} " or f" {g} " in f" {p} ")


def f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(p_toks)
    recall = same / len(g_toks)
    return 2 * precision * recall / (precision + recall)
