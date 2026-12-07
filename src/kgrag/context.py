"""L4: context assembly. Zero generation by design.

Why not summarise: the answers in this benchmark are exact strings — dates,
names, yes/no. A summary rewrites "born 3 March 1921" into "born in the early
1920s" and the reader can no longer produce an exact match. So we hand over the
original sentences plus a citation header, and let the reader be the only place
in the pipeline that generates.

Two ordering rules, both measurable:
  * paragraphs by best rank — readers degrade on the middle of long contexts,
    so the strongest evidence has to sit at the top, not in the middle;
  * chunks inside a paragraph by character offset — a paragraph that was split
    at 400 words still has to read continuously, otherwise a sentence boundary
    is lost exactly where the second hop usually lives.

Every passage keeps (pid, title, chunk_ids) so an answer can be traced back to
a document and a character range — that is what makes the citation honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Passage:
    n: int                      # citation number shown to the reader
    pid: str
    title: str
    chunk_ids: list[str] = field(default_factory=list)
    text: str = ""


def build(
    ranked_chunk_ids: list[str],
    chunk_text: dict[str, str],
    chunk_to_pid: dict[str, str],
    titles: dict[str, str],
    chunk_offset: dict[str, int] | None = None,
    top_k: int = 5,
    max_words: int = 1600,
    header: str = "titled",
) -> tuple[str, list[Passage]]:
    """Collapse a chunk ranking into deduplicated passages, ordered for reading.

    Returns (context_string, passages). `passages[i].n` is 1-based and appears
    in the string as "[n] Title", so an answer can cite it.

    `header` is the L4 format ablation (it was the last unmeasured choice in
    the assembly layer): "titled" is the shipped format, "number_only" keeps the
    citation anchor but drops the article title, "bare" drops both — pure text,
    the format every "just concatenate the passages" baseline uses. The title is
    a strong hint (MuSiQue titles name the entity the hop is about), so dropping
    it should hurt; if it does not, the header was decoration and the tokens
    can go.
    """
    order: list[str] = []                 # pids, by best rank
    per_para: dict[str, list[str]] = {}
    for cid in ranked_chunk_ids:
        pid = chunk_to_pid.get(cid)
        if pid is None:
            continue
        if pid not in per_para:
            if len(order) >= top_k:
                continue
            order.append(pid)
            per_para[pid] = []
        per_para[pid].append(cid)

    passages: list[Passage] = []
    used = 0
    for i, pid in enumerate(order, start=1):
        cids = per_para[pid]
        if chunk_offset:
            # a paragraph split into chunks must read in document order, not in
            # retrieval order (the tail chunk often ranks above the head)
            cids = sorted(cids, key=lambda c: chunk_offset.get(c, 0))
        text = " ".join(chunk_text[c].strip() for c in cids)
        words = len(text.split())
        if used + words > max_words and passages:
            break
        used += words
        passages.append(Passage(n=i, pid=pid, title=titles.get(pid, pid), chunk_ids=cids, text=text))

    if header == "number_only":
        blocks = [f"[{p.n}]\n{p.text}" for p in passages]
    elif header == "bare":
        blocks = [p.text for p in passages]
    elif header == "titled":
        blocks = [f"[{p.n}] {p.title}\n{p.text}" for p in passages]
    else:
        raise ValueError(f"unknown context header format: {header}")
    return "\n\n".join(blocks), passages


BODY_V1 = (
    "Answer with the shortest exact span from the passages — a name, a date, "
    "a number, yes or no. Do not explain. If the passages do not contain the "
    'answer, reply exactly "unanswerable".'
)

# v2 targets the measured failure mode on MuSiQue: 47% of answers were
# "unanswerable" and 185 of those had the gold answer *inside* the context.
# When the gold is absent the reader scores 0/364, i.e. it is not guessing from
# world knowledge — so the refusal instruction was costing pure recall, not
# buying honesty. v2 asks for composition across passages and narrows the
# refusal condition to "nothing in the passages is related".
BODY_V2 = (
    "The answer may require combining facts from two or more passages: follow "
    "the chain (A -> B -> C) before deciding. Answer with the shortest exact span "
    "from the passages — a name, a date, a number, yes or no. Do not explain. "
    'Reply exactly "unanswerable" only if none of the passages is about the '
    "entities in the question."
)

# v3 = v2's composition nudge + one extra clause, aimed at the measured 2Wiki
# regression: with v2, bridge_comparison fell 0.676 -> 0.544 while the
# reasoning types rose (inference 0.340 -> 0.432). The pattern is "the model
# stops at an intermediate entity of the chain", so v3 says out loud which end
# of the chain is the answer.
BODY_V3 = (
    "Answer the question using the passages. If it needs several passages linked "
    "(A's B, and that B's C), follow the chain all the way to its end: the answer "
    "is the entity or value at the END of the chain, never an intermediate step. "
    "Answer with the shortest exact span — a name, a date, a number, yes or no. "
    "Do not explain. Reply exactly \"unanswerable\" only if none of the passages "
    "is about the entities in the question."
)

BODIES = {"v1": BODY_V1, "v2": BODY_V2, "v3": BODY_V3}

# --- two-stage reader ("ts") -------------------------------------------------
# Rationale (P7): with 1000 questions on MuSiQue, the gold answer was inside the
# context 636 times and the v1 reader converted 276 of them (43.4%), while it
# answered "unanswerable" 474 times — 185 of those with the answer in front of
# it. One call has to do locating and extraction at once, and on a 3-4 hop
# question it spends its budget deciding *where* the chain goes, then answers
# with whatever entity it last read. Splitting the job removes that conflict:
# stage 1 only quotes, stage 2 only extracts from quotes.
LOCATE_BODY = (
    "Find the passages that state the facts needed to answer the question. "
    "The question may need facts from two or more passages, chained (A -> B -> C), "
    "so quote every link, not just the last one.\n"
    "Output only verbatim quotes: one per line, each line starting with the "
    "passage number in brackets, at most 40 words each, at most 4 lines. "
    "Do not paraphrase, do not explain, do not answer the question.\n"
    "A quote must actually name the entity it is meant to establish — a passage "
    "about a different person or place that held the same kind of role is not "
    "evidence.\n"
    'If no passage mentions the entities in the question, reply exactly "none".'
)

# stage 2 sees only the quotes, so the "chain end" warning from v3 is repeated
# here — that clause is what fixed 2Wiki bridge_comparison (0.544 -> 0.640)
EXTRACT_BODY = (
    "Answer the question using only the evidence above. When the facts have to be "
    "linked (A's B, and that B's C), follow the chain all the way to its end: the "
    "answer is the entity or value at the END of the chain, never an intermediate "
    "step.\n"
    "Answer with the shortest exact span — a name, a date, a number, yes or no. "
    "Do not explain. Reply exactly \"unanswerable\" only if the evidence does not "
    "mention the entities in the question."
)


def render(context: str, question: str, style: str = "v1") -> str:
    """The exact prompt body handed to the reader (kept here so the cache key
    and the prompt can never drift apart)."""
    return (
        f"Passages:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        + BODIES.get(style, BODY_V1)
    )


def render_locate(context: str, question: str) -> str:
    return f"Passages:\n\n{context}\n\nQuestion: {question}\n\n" + LOCATE_BODY


def render_extract(quotes: str, question: str) -> str:
    return f"Evidence:\n\n{quotes}\n\nQuestion: {question}\n\n" + EXTRACT_BODY
