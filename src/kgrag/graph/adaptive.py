"""Deterministic, model-free adaptive graph retrieval helpers.

The functions here deliberately operate on already-built graph scores and
passage text. They provide an auditable G6 candidate without using answer
labels or an LLM during ranking.
"""

from __future__ import annotations

import math
import re
from collections import Counter


_WORD = re.compile(r"[\w]+", re.UNICODE)


def tokens(text: str) -> set[str]:
    return {m.group(0).casefold() for m in _WORD.finditer(text or "")}


def bridge_scores(
    phrases: list[str],
    phrase_degree: dict[str, int],
    ppr_energy: dict[str, float] | None = None,
    max_bridges: int = 3,
) -> list[tuple[str, float]]:
    """Rank bridge phrases with frequency, inverse graph degree and PPR energy.

    ``phrases`` may contain duplicates from multiple top passages. High-degree
    entities are downweighted so generic countries/regions do not dominate.
    """
    counts = Counter(phrases)
    ppr_energy = ppr_energy or {}
    scored = []
    for phrase, count in counts.items():
        degree = max(1, int(phrase_degree.get(phrase, 1)))
        score = (1.0 + math.log(count)) / math.sqrt(degree)
        score += 0.25 * float(ppr_energy.get(phrase, 0.0))
        scored.append((phrase, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:max_bridges]


def evidence_confirmed(
    phrase: str,
    paragraph_text: str,
    question: str = "",
    min_overlap: int = 1,
) -> bool:
    """Require bridge/entity lexical evidence in the candidate passage.

    This is intentionally conservative and deterministic. It is not a fact
    checker; the trace must label it as lexical passage confirmation.
    """
    pt = tokens(paragraph_text)
    phrase_tokens = tokens(phrase)
    if not phrase_tokens or not phrase_tokens.issubset(pt):
        return False
    q_tokens = tokens(question)
    return len((phrase_tokens | q_tokens) & pt) >= max(min_overlap, len(phrase_tokens))


def adaptive_merge(
    base: list[str],
    graph_rank: list[str],
    chunk_text: dict[str, str],
    bridge_phrases_by_pid: dict[str, list[str]],
    question: str,
    top_k: int | None = None,
    graph_weight: float = 1.0,
    redundancy_penalty: float = 0.15,
) -> tuple[list[str], dict[str, object]]:
    """Merge graph and text candidates with lexical confirmation and MMR-like diversity."""
    top_k = top_k or max(len(base), len(graph_rank))
    base_pos = {cid: i for i, cid in enumerate(base)}
    graph_pos = {cid: i for i, cid in enumerate(graph_rank)}
    all_ids = list(dict.fromkeys(base + graph_rank))
    qtok = tokens(question)
    selected: list[str] = []
    confirmed_ids: list[str] = []
    remaining = set(all_ids)
    confirmed = 0
    while remaining and len(selected) < top_k:
        best = None
        best_score = float("-inf")
        for cid in remaining:
            text = chunk_text.get(cid, "")
            text_tokens = tokens(text)
            lexical = len(qtok & text_tokens) / max(1, len(qtok))
            bscore = 1.0 / (1 + base_pos.get(cid, len(base) + 10))
            gscore = 1.0 / (1 + graph_pos.get(cid, len(graph_rank) + 10))
            pids = bridge_phrases_by_pid.get(cid, [])
            is_confirmed = any(evidence_confirmed(p, text, question) for p in pids)
            confirmation = 0.35 if is_confirmed else 0.0
            redundancy = 0.0
            for chosen in selected:
                overlap = len(text_tokens & tokens(chunk_text.get(chosen, "")))
                redundancy = max(redundancy, overlap / max(1, len(text_tokens)))
            score = bscore + graph_weight * gscore + lexical + confirmation - redundancy_penalty * redundancy
            if score > best_score or (score == best_score and cid < (best or cid)):
                best, best_score = cid, score
                best_confirmed = is_confirmed
        selected.append(best)
        remaining.remove(best)
        confirmed += int(best_confirmed)
        if best_confirmed:
            confirmed_ids.append(best)
    return selected, {"confirmed_count": confirmed, "candidate_count": len(all_ids),
                       "selected_count": len(selected), "selected_ids": selected,
                       "confirmed_ids": confirmed_ids}
