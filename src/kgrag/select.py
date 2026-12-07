"""Context selection: choose which retrieved paragraphs the reader is allowed to see.

Why this exists
---------------
P8 measured that MuSiQue's missing evidence is not a ranking problem: 85.7% of
the gold paragraphs absent from the context are never named by any IRCoT round
query, so no amount of truncation tuning reaches them. P12 attacked that from
the other side — run a second query chain with a different prompt and union the
two pools — and the union *does* contain them (evid 0.391 -> 0.466 at k=20).

But ten slots is ten slots: fed the raw union at k=10, evid falls to 0.371,
because two chains that agree on nothing still compete for the same slots. The
0.095 gap between union@10 and union@20 is precisely "we picked the wrong ten",
and that is the entire job of this module: one call per question, pick ten.

This is BGEC from BDTR (arXiv:2509.25530) reduced to what we can measure — no
reasoning-chain generation, no reranker training, just "which of these support
the chain". What it is NOT is a free win: it is one more LLM call per question,
it can only choose from what retrieval already found, and on 2-hop questions it
has to at least not be worse than the plain top-10 it replaces.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from .llm import LLM

SYSTEM = (
    "You are the evidence-selection component of a retrieval system. "
    "You never answer the question and never use outside knowledge. "
    "You choose which retrieved passages are worth reading."
)

PROMPT = """Question: {question}

Candidate passages:
{candidates}

Pick the passages that together contain the facts needed to answer the question.
A question that needs several links (A's B, and that B's C) needs the
intermediate links too, not only the final one — keep a passage that establishes
an intermediate entity even if it does not answer the question by itself.
A passage about a different person, place or work that merely shares a role with
the question is a distractor: do not keep it.

Rules:
- At most {k} passages, most useful first.
- Reply with the numbers only, comma-separated (e.g. 2, 5, 7). No words, no
  explanation, no brackets."""


class Selector:
    def __init__(self, llm: LLM | None = None,
                 cache_path: Path | str = "data/cache/select.jsonl",
                 max_tokens: int = 40):
        self.llm = llm or LLM()
        self.max_tokens = max_tokens
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        self.calls = 0
        self.failed = 0
        self.errors: dict[str, int] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.cache[r["k"]] = r["a"]

    @staticmethod
    def _key(question: str, cand_ids: list[str], k: int, model: str) -> str:
        raw = f"{model}|{k}|{question.strip().lower()}|{'|'.join(cand_ids)}"
        return hashlib.sha1(raw.encode()).hexdigest()[:20]

    def select(self, question: str, candidates: list[tuple[str, str, str]], k: int) -> list[int]:
        """candidates = [(pid, title, snippet)] in retrieval order -> 0-based picks.

        Returns [] when the model failed or said something unparseable; the
        caller treats that as "keep the retrieval order", because a selector
        outage must look like the arm without a selector, never like a collapse.
        """
        if len(candidates) <= k:
            return list(range(len(candidates)))
        key = self._key(question, [c[0] for c in candidates], k, self.llm.model)
        with self._lock:
            body = self.cache.get(key)
        if body is None:
            listing = "\n".join(f"[{i+1}] {t}\n    {s}" for i, (_, t, s) in enumerate(candidates))
            try:
                body = self.llm.complete(
                    PROMPT.format(question=question, candidates=listing, k=k),
                    system=SYSTEM, temperature=0.0, max_tokens=self.max_tokens)
            except Exception as exc:
                with self._lock:
                    self.failed += 1
                    msg = f"{type(exc).__name__}: {str(exc)[:120]}"
                    self.errors[msg] = self.errors.get(msg, 0) + 1
                return []
            body = body.strip()
            with self._lock:
                self.calls += 1
                self.cache[key] = body
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": key, "a": body}, ensure_ascii=False) + "\n")
        return parse_picks(body, len(candidates), k)

    @property
    def cost_note(self) -> str:
        return f"{self.llm.cost_note} failed={self.failed} cached={len(self.cache)}"

    @property
    def failure_note(self) -> str:
        return "; ".join(f"{n}x {e}" for e, n in list(self.errors.items())[:3])


def parse_picks(body: str, n: int, k: int) -> list[int]:
    """Model output -> unique 0-based indices, bounded by n and k.

    Tolerant on shape and strict on range: the model answers "2, 5, 7" most of
    the time but sometimes "Passages 2, 5, 7." or "[2] [5] [7]", and a
    hallucinated index 40 must not crash the run.
    """
    out: list[int] = []
    for tok in re.findall(r"\d+", body or ""):
        i = int(tok) - 1
        if 0 <= i < n and i not in out:
            out.append(i)
        if len(out) == k:
            break
    return out


def apply(selector: Selector, question: str, ranked_chunk_ids: list[str],
          chunk_text: dict[str, str], chunk_to_pid: dict[str, str],
          titles: dict[str, str], pool: int = 25, k: int = 10) -> list[str]:
    """Filter a chunk ranking down to the passages the selector kept.

    The pool is capped at `pool` paragraphs *before* the call: on MuSiQue the
    dual chain produces ~25, and showing the model 60 candidates both costs
    tokens and pushes the real ones past its attention.
    """
    pids: list[str] = []
    snippet: dict[str, str] = {}
    for cid in ranked_chunk_ids:
        pid = chunk_to_pid.get(cid)
        if pid is None:
            continue
        if pid not in snippet:
            if len(pids) >= pool:
                continue
            pids.append(pid)
            snippet[pid] = " ".join(chunk_text.get(cid, "").split())[:240]
    if len(pids) <= k:
        return ranked_chunk_ids
    cands = [(pid, titles.get(pid, pid), snippet[pid]) for pid in pids]
    picks = selector.select(question, cands, k)
    if not picks:
        return ranked_chunk_ids
    keep = [pids[i] for i in picks]
    out: list[str] = []
    for pid in keep:
        out.extend(cid for cid in ranked_chunk_ids if chunk_to_pid.get(cid) == pid)
    return out or ranked_chunk_ids
