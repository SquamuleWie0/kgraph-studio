"""Map the two-stage reader's verbatim citations back to benchmark sentences."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .context import Passage


_CITATION = re.compile(r"^\s*\[(\d+)]\s*(.*)$")


def _norm(text: str) -> str:
    return " ".join(text.lower().split()).strip(' "\'')


@dataclass(frozen=True)
class SupportMapping:
    facts: list[list[object]]
    unmatched_quotes: list[str]


def map_quotes_to_support(
    quotes: str,
    passages: Iterable[Passage],
    sentences_by_pid: dict[str, list[str]],
) -> SupportMapping:
    """Return ``[title, sentence_index]`` pairs for exact cited quotes.

    The locate prompt requires verbatim lines prefixed by the passage number.
    A quote may be a fragment of one sentence or may contain a full sentence;
    both directions are accepted. Ambiguous matches stay within the cited
    passage and all matching sentence indices are retained in source order.
    """
    by_number = {passage.n: passage for passage in passages}
    facts: list[list[object]] = []
    unmatched: list[str] = []
    seen: set[tuple[str, int]] = set()

    for raw in quotes.splitlines():
        line = raw.strip()
        if not line or line.lower() == "none":
            continue
        match = _CITATION.match(line)
        if not match:
            unmatched.append(line)
            continue
        passage = by_number.get(int(match.group(1)))
        quote = _norm(match.group(2))
        if passage is None or not quote:
            unmatched.append(line)
            continue

        matched = False
        for index, sentence in enumerate(sentences_by_pid.get(passage.pid, [])):
            source = _norm(sentence)
            if quote in source or source in quote:
                key = (passage.title, index)
                if key not in seen:
                    facts.append([passage.title, index])
                    seen.add(key)
                matched = True
        if not matched:
            unmatched.append(line)

    return SupportMapping(facts=facts, unmatched_quotes=unmatched)
