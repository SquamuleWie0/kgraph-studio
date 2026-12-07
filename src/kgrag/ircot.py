"""IRCoT-style iterative retrieval: let the LLM write the next sub-question.

Why this exists
---------------
STATUS.md §优化尝试 P0 measured the ceiling of every purely-graph fix for
MuSiQue 3-4 hop: the bridge entity of hop *n+1* is the *answer* to hop *n*, so
it is neither a paragraph title in the pool nor reliably captured by triple
extraction (adjacent-gold connectivity: 2hop 1.000, 3hop 0.083, 4hop 0.089).
No amount of re-ranking, edge threshold tuning or beam expansion can invent a
node that is not in the graph.

That leaves one option: put generation *inside* the retrieval loop. Each round
hands the reader what has been found so far and asks for the single question
that would surface the missing entity. This is IRCoT (Trivedi et al., 2023)
minus the chain-of-thought rationale — we only take the sub-question, because
the retrieval signal is what we are measuring.

Cost control: one short call per round (max 15 output tokens of actual content),
cached on (question, round, what has already been read) so a re-run is free.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .llm import LLM

SYSTEM = (
    "You help a multi-hop retrieval system. You never answer the question. "
    "You only say what to look up next."
)

PROMPT = """Question: {question}

Passages already retrieved:
{passages}

If these passages already contain everything needed to answer the question, reply exactly: DONE
Otherwise reply with ONE short search query (max 12 words) for the single missing \
entity or fact that the passages above do not establish. Do not restate the question. \
Reply with the query only, no explanation."""

DONE = re.compile(r"^\s*done\s*\.?\s*$", re.I)

# v2: the round output changes from "a search query" to "the title of the missing
# article". Measured reason (P8): of the gold paragraphs absent from the IRCoT
# context, 85.7% are never named by any round query, and the queries that do get
# produced are re-phrasings of the same hop ("Markus Zusak country of citizenship"
# / "Markus Zusak nationality" / "Markus Zusak nationality citizenship") — three
# of four rounds spent re-finding the paragraph we already had. The retrieval unit
# is a titled paragraph, so asking for the paragraph's title is the one form of
# the question that can actually land on a new document.
PROMPT_V2 = """Question: {question}

Articles already read:
{passages}

Queries already tried (do not repeat, do not rephrase):
{history}

You are NOT answering the question. You are naming the article that is missing.

Reply with the title of 1-2 Wikipedia articles that would contain the missing link.
Rules:
- A title only: 2-8 words naming a thing, person or place. No question words, no verbs,
  no restatement of the question.
  Good: "Wittenberg (district)", "Charles Mingus", "1952 Winter Olympics".
  Bad: "which German state did Luther preach in", "Markus Zusak nationality".
- Use what the articles above already establish to name the NEXT entity. If they tell you
  the person, ask for that person's article; do not ask for the same fact again.
- One title per line, no numbering, no bullets, no explanation.
- If the articles above already contain what is needed, reply exactly: DONE"""


# v3: keep v1's *form* (a natural-language search query) and change only the
# instruction. v2 (name the missing article title) was measured on MuSiQue 399q
# and lost evid 0.356 -> 0.331: free-form titles land in the corpus vocabulary
# only 26.8% of the time and name the actually-missing paragraph in 69/267 of the
# still-failing questions, so the model is guessing at a closed word list it
# cannot see. What the P8 replay *did* establish is narrower and still true: with
# v1, 3 of 4 rounds are spent re-phrasing the same hop ("Markus Zusak country of
# citizenship" / "... nationality" / "... nationality citizenship"). So keep the
# query form — BM25/dense match natural language better than bare titles — and
# attack only the repetition, plus state the one structural fact about multi-hop
# chains the model was missing: the entity to look up next is the answer to the
# previous lookup, i.e. it is *named inside* the passages already read.
PROMPT_V3 = """Question: {question}

Passages already retrieved:
{passages}

Searches already run:
{history}

If these passages already contain everything needed to answer the question, reply exactly: DONE

Otherwise the passages establish some links but not all. Work out which entity the
passages have just named but not explained, and search for THAT entity. The subject of
the next search is normally the answer to the previous one, so it is a name that already
appears in the passages above — not a new phrasing of a question you have already asked.

Reply with ONE short search query (max 12 words). Never repeat or paraphrase a query
listed under "Searches already run". Reply with the query only, no explanation."""


# v4: goal-directed query generation + explicit self-judged stopping, aimed at the
# bottleneck the ablation located (P13/P14): 85.7% of missing gold evidence is never
# named by ANY round query, because v3 still *derives* the next query from what the
# passages happen to mention — the model walks forward blind, never asking "what does
# the ANSWER need?". v4 forces, every round, an explicit two-step: state what fact is
# still missing for the answer, THEN write the query for that fact. The NEEDED line is
# also the self-stop signal: "nothing" means the model believes it can answer, which
# replaces the fixed round cap as the real stopping rule (run it with --ircot-rounds 6
# so deep questions can go past 3; simple ones still stop early via NEEDED=nothing).
PROMPT_V4 = """Question: {question}

Passages already retrieved:
{passages}

Searches already run:
{history}

You are NOT answering. Every round, work out what the ANSWER still needs.

Reply in exactly two lines:
NEEDED: <one short sentence naming the fact(s) the passages above do NOT yet establish, that are required to answer the question. If nothing is missing, write: nothing>
QUERY: <one short search query (max 12 words) that would surface exactly that missing fact. If NEEDED is nothing, write: NONE>

Rules for QUERY:
- The subject is normally the answer to the previous search — a name that already appears in the passages above.
- Never repeat or paraphrase a query listed under "Searches already run".
- No explanation on either line."""


# v5: the compromise v4 pointed at (2026-11-16 measurement). v3 walks the chain
# faithfully (evid 0.438) but asks blind — it never checks what the ANSWER needs;
# v4 asks goal-directed (EM +0.018) but chases answer facts past the bridges it
# has not walked, so 3/4-hop joint drops ~0.04 — evidence chains break when the
# model queries entities the passages have not named yet. v5 keeps v4's explicit
# NEEDED/QUERY structure (so the answer-need check happens every round and the
# self-stop stays) but makes the chain constraint HARD: the query subject must be
# an entity already named in the passages, never a fact about something the
# passages have not reached. Bridge is walked first, answer need only steers
# *which* named entity to expand next.
PROMPT_V5 = """Question: {question}

Passages already retrieved:
{passages}

Searches already run:
{history}

You are NOT answering. Reply in exactly two lines:

NEEDED: <one short sentence naming the fact(s) the passages above do NOT yet establish, that are required to answer the question. If nothing is missing, write: nothing>
QUERY: <one short search query (max 12 words). If NEEDED is nothing, write: NONE>

Rules for QUERY:
- The subject MUST be an entity that already appears in the passages above —
  normally the answer to the previous search, named but not yet explained there.
- If the fact NEEDED is about something the passages have NOT named, do not query
  that fact directly; instead query the already-named entity that brings the chain
  one step closer to it.
- Never repeat or paraphrase a query listed under "Searches already run".
- No explanation on either line."""

# v6: preserve v3's chain constraint, but request two genuinely different
# lexicalizations of the same next hop. Dense and BM25 often disagree on names
# versus relations; a small per-round beam is cheaper and safer than running a
# second independent chain. The parser caps this at two queries so the context
# budget remains bounded.
PROMPT_V6 = """Question: {question}

Passages already retrieved:
{passages}

Searches already run:
{history}

If the passages already contain everything needed, reply exactly: DONE
Otherwise identify the next entity named in the passages that has not yet been
explained. Reply with exactly two short search queries for that SAME entity:
one using its name and the missing relation, and one using a natural paraphrase.
Each query must be at most 12 words, one per line, with no numbering or explanation.
Never repeat or paraphrase a query already listed above. Do not introduce an entity
that is not named in the passages."""


# v7: the graph guides the next query but never contributes passages directly.
# Every option is a labelled edge out of an entity in the passages just read,
# ending at an entity that owns an unread article.  This separates the useful
# structural signal (which bridge can legally follow) from ircot_graph's failed
# strategy of putting noisy graph neighbours straight into the reader context.
PROMPT_V7 = """Question: {question}

Passages already retrieved:
{passages}

Searches already run:
{history}

Candidate graph paths:
{guidance}

You are planning the NEXT retrieval step, not answering the question. Choose the
single graph path that best advances the original question. The next query MUST
be about that path's target entity; do not introduce any other entity.

Reply in exactly two lines:
PATH: <copy one path id, for example P2>
QUERY: <a short search query, max 12 words, using that entity and the needed fact>

If none of the paths can advance the question, reply exactly: DONE"""


@dataclass(frozen=True)
class PlannerDecision:
    """One planner step with enough detail to audit degraded evaluations."""

    queries: list[str]
    status: str
    error: str | None = None
    selected_path: str | None = None
    selected_target: str | None = None


def _parse_v4(body: str) -> list[str]:
    """v4 output -> one query, or [] when the model judges it has enough.

    Tolerant to ordering, casing and a trailing explanation line; if the model
    ignored the format entirely, fall back to the v3 rule (last non-empty line).
    """
    needed: str | None = None
    query: str | None = None
    for line in body.splitlines():
        s = line.strip()
        m = re.match(r"^needed\s*:\s*(.+)$", s, re.I)
        if m:
            needed = m.group(1).strip()
            continue
        m = re.match(r"^query\s*:\s*(.+)$", s, re.I)
        if m:
            query = m.group(1).strip()
    if query is None:                       # unstructured reply: same rule as v3
        lines = [ln for ln in body.splitlines() if ln.strip()]
        if not lines:
            return []
        query = lines[-1].strip()
    if re.fullmatch(r"none|done|n/a", query.strip("."), re.I):
        return []
    if needed and needed.strip(".").lower().startswith("nothing"):
        return []
    q = re.sub(r"^[\"'`]|[\"'`]$", "", query).strip()
    q = re.sub(r"^(?:query|search)\s*:\s*", "", q, flags=re.I).strip()
    if not q or len(q.split()) > 20:
        return []
    return [q]


def _parse_titles(body: str) -> list[str]:
    """v2 output -> at most 2 article titles, dropping whatever formatting the
    model added (numbering, bullets, quotes, a trailing explanation line)."""
    out: list[str] = []
    for line in body.splitlines():
        s = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('"').strip("'")
        if not s or s.lower().startswith(("here are", "these are", "the title")):
            continue
        if len(s.split()) > 12:          # a sentence, not a title
            continue
        if s.lower() in {t.lower() for t in out}:
            continue
        out.append(s)
        if len(out) == 2:
            break
    return out


def _parse_queries(body: str) -> list[str]:
    """Parse the bounded two-query beam used by v6."""
    out: list[str] = []
    for line in body.splitlines():
        s = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        s = re.sub(r"^(?:query|search)\s*\d*\s*:\s*", "", s, flags=re.I).strip()
        if not s or DONE.match(s) or len(s.split()) > 20:
            continue
        if s.lower() not in {q.lower() for q in out}:
            out.append(s)
        if len(out) == 2:
            break
    return out


def stop_k(rounds: int, cap: int = 10) -> int:
    """How many passages to hand the reader for an IRCoT run of `rounds` rounds.

    Measured on 2Wiki (1000 questions, gold-need vs the model's own DONE count):
    median need is 3, P90 6 — a fixed k=10 averages 5.8 distractor passages per
    question, and `ircot+ppr` showed what that does (evid 0.872 -> 0.939 but EM
    0.570 -> 0.559). The round count is the only "this is enough" signal we
    already pay for.

    Two rules were simulated against the gold-need distribution on 2Wiki AND
    MuSiQue (they disagree: MuSiQue's gold sits deeper, an aggressive cut costs
    evid there):
        k = 3 + 2r          2Wiki -22% passages, evid -0.006; MuSiQue evid -0.009
        k = max(6, 4 + 3r)  evid-neutral on both (0.872 / 0.346), 2Wiki -9%,
                            MuSiQue -2% passages
    The shipped rule is the second: never trade evid for brevity on a dataset
    we cannot identify at inference time; take the smaller, safe saving.
    """
    if rounds < 1:
        rounds = 1
    return min(cap, max(6, 4 + 3 * rounds))


def merge_rounds(primary: list[list], secondary: list[list]) -> list[list]:
    """Round-wise union of two IRCoT chains (the "dual thought" pool).

    Why round-wise and not one flat concatenation: round *i* of both chains is
    answering the same question — "what is the i-th thing to look up" — so the
    two answers to it belong side by side. Concatenating the whole chains would
    push every round-3 hit of chain B behind every round-1 hit of chain A, and
    then `interleave` could not tell a second hop from a third.

    Measured before implementing (P12, MuSiQue 399q, replay of the cached v1 and
    v3 chains): the union at k=20 reaches evid 0.466 vs 0.391 for the best single
    chain, but at k=10 it *loses* (0.371) because two chains compete for ten
    slots. Hence this function is only useful with a selector after it.

    A round that is empty in both chains ends the merge: both chains said DONE,
    and a longer chain cannot exist past the point where both stopped.
    """
    out: list[list] = []
    seen: set[str] = set()
    for i in range(max(len(primary), len(secondary))):
        fresh: list[str] = []
        for chain in (primary[i] if i < len(primary) else [],
                      secondary[i] if i < len(secondary) else []):
            for cid in chain:
                if cid not in seen:
                    seen.add(cid)
                    fresh.append(cid)
        if not fresh:
            break
        out.append(fresh)
    return out


# two IRCoT objects append to the same cache file; each has its own lock, so the
# lock has to live at module level or two threads can interleave half a line
_WRITE_LOCK = threading.Lock()


class IRCoT:
    def __init__(self, llm: LLM | None = None, cache_path: Path | str | None = None,
                 max_rounds: int = 3, max_tokens: int = 40, style: str = "v1",
                 snippet_chars: int = 240):
        self.llm = llm or LLM()
        self.max_rounds = max_rounds
        self.max_tokens = max_tokens
        self.style = style
        self.snippet_chars = snippet_chars
        self.path = Path(cache_path) if cache_path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        self.cache_metadata: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self.failed = 0
        self.errors: dict[str, int] = {}
        if self.path and self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.cache[r["k"]] = r["q"]
                if r.get("m"):
                    self.cache_metadata[r["k"]] = dict(r["m"])

    @staticmethod
    def _key(question: str, rnd: int, seen: list[str], model: str,
             style: str = "v1", history: list[str] | None = None,
             guidance: list[str] | None = None, max_tokens: int = 40) -> str:
        raw = f"{model}|{rnd}|{question.strip().lower()}|{'|'.join(sorted(seen))}"
        # v1 must keep the exact key it had before this option existed, otherwise
        # every cached v1 round is re-paid just to reproduce a published number
        if style != "v1":
            raw += f"|{style}|{'/'.join(history or [])}"
        if guidance:
            raw += "|" + "/".join(guidance)
        # Preserve every historical default-budget cache key. A non-default
        # budget is a different planner experiment: reasoning models can return
        # null content when the smaller budget is consumed by hidden tokens.
        if max_tokens != 40:
            raw += f"|mt{max_tokens}"
        return hashlib.sha1(raw.encode()).hexdigest()[:20]

    def next_queries_detailed(self, question: str, passages: list[tuple[str, str]], rnd: int,
                              history: list[str] | None = None,
                              guidance: list[str] | None = None) -> PlannerDecision:
        """Produce one planner decision without conflating stop and failure states."""
        call_started = time.monotonic()
        self.last_request_trace = {"status": "cache", "attempts": 0, "retries": 0,
                                   "duration_ms": 0, "error_categories": []}
        if not passages:
            return PlannerDecision([], "NO_PATH")
        key = self._key(question, rnd, [t for t, _ in passages], self.llm.model,
                        self.style, history, guidance, self.max_tokens)
        if self.snippet_chars != 240:
            # Historical keys only hashed titles. Isolate changed views and include
            # their actual *ordered* contents to prevent serving stale planner replies.
            view = json.dumps([key, self.snippet_chars, passages], ensure_ascii=False)
            key = hashlib.sha256(view.encode()).hexdigest()
        with self._lock:
            cached = self.cache.get(key)
        if cached is not None:
            body = cached
            self.last_request_trace = dict(self.cache_metadata.get(
                key, {"measurement_status": "missing_historical_usage"}))
            self.last_request_trace.setdefault("status", "cache")
            self.last_request_trace.setdefault("attempts", 0)
            self.last_request_trace.setdefault("retries", 0)
            self.last_request_trace.setdefault("duration_ms", 0)
        else:
            body_lines = "\n".join(f"[{i+1}] {t}: {s}" for i, (t, s) in enumerate(passages))
            if self.style == "v2":
                prompt = PROMPT_V2.format(question=question, passages=body_lines,
                                          history="\n".join(history or []) or "(none)")
                budget = max(80, self.max_tokens)
            elif self.style == "v3":
                prompt = PROMPT_V3.format(question=question, passages=body_lines,
                                          history="\n".join(history or []) or "(none)")
                # self.max_tokens, not 60: a reasoning planner burns the whole
                # budget on hidden tokens and returns '' -- same trap as the reader
                budget = max(60, self.max_tokens)
            elif self.style in ("v4", "v5", "v6"):
                prompt = {"v4": PROMPT_V4, "v5": PROMPT_V5,
                          "v6": PROMPT_V6}[self.style]
                prompt = prompt.format(question=question, passages=body_lines,
                                       history="\n".join(history or []) or "(none)")
                budget = max(80, self.max_tokens)
            elif self.style in ("v7", "v8"):
                if not guidance:
                    return PlannerDecision([], "NO_PATH")
                prompt = PROMPT_V7.format(
                    question=question,
                    passages=body_lines,
                    history="\n".join(history or []) or "(none)",
                    guidance="\n".join(guidance),
                )
                budget = max(100, self.max_tokens)
            else:
                prompt = PROMPT.format(question=question, passages=body_lines)
                budget = self.max_tokens
            try:
                body = self.llm.complete(prompt, system=SYSTEM, temperature=0.0,
                                         max_tokens=budget).strip()
                self.last_request_trace = dict(getattr(self.llm, "last_request", {}) or {})
            except Exception as exc:  # network / quota: degrade, never abort the eval
                self.failed += 1
                name = type(exc).__name__
                # Preserve a safe, actionable HTTP class without persisting the
                # provider response, which may contain account details.
                match = re.search(r"\bHTTP\s+(\d{3})\b", str(exc))
                category = f"HTTP_{match.group(1)}" if match else name
                self.errors[category] = self.errors.get(category, 0) + 1
                self.last_request_trace = dict(getattr(self.llm, "last_request", {}) or {})
                self.last_request_trace.setdefault("status", "error")
                self.last_request_trace.setdefault(
                    "duration_ms", round((time.monotonic() - call_started) * 1000))
                return PlannerDecision([], "API_ERROR", error=category)
            with self._lock:
                self.calls += 1
                self.cache[key] = body
                metadata = dict(self.last_request_trace)
                self.cache_metadata[key] = metadata
                if self.path:
                    with _WRITE_LOCK, self.path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"k": key, "q": body, "m": metadata},
                                           ensure_ascii=False) + "\n")
        if not body:
            return PlannerDecision([], "INVALID")
        if self.style in ("v7", "v8") and DONE.match(body.strip()):
            return PlannerDecision([], "DONE")
        if self.style not in ("v7", "v8") and DONE.match(body.split("\n")[0].strip()):
            return PlannerDecision([], "DONE")
        if self.style == "v2":
            queries = _parse_titles(body)
            return PlannerDecision(queries, "SELECTED" if queries else "INVALID")
        if self.style in ("v4", "v5"):
            queries = _parse_v4(body)
            return PlannerDecision(queries, "SELECTED" if queries else "DONE")
        if self.style == "v6":
            queries = _parse_queries(body)
            return PlannerDecision(queries, "SELECTED" if queries else "INVALID")
        if self.style in ("v7", "v8"):
            path_id = query = None
            for line in body.splitlines():
                m = re.match(r"^path\s*:\s*(P\d+)\s*$", line.strip(), re.I)
                if m:
                    path_id = m.group(1).upper()
                m = re.match(r"^query\s*:\s*(.+)$", line.strip(), re.I)
                if m:
                    query = m.group(1).strip().strip('"\'`')
            paths: dict[str, tuple[str, str]] = {}
            for path in guidance or []:
                match = re.match(r"^(P\d+)\s*:\s*.+?-->\s*(.+?)\s*$", path, re.I)
                if match:
                    canonical_id = match.group(1).upper()
                    paths[canonical_id] = (path, match.group(2).strip())
            if not path_id or path_id not in paths or not query:
                return PlannerDecision([], "INVALID")
            selected_path, target = paths[path_id]
            if target.casefold() not in query.casefold() or len(query.split()) > 20:
                return PlannerDecision([], "INVALID")
            return PlannerDecision([query], "SELECTED", selected_path=selected_path,
                                   selected_target=target)
        raw = body
        if self.style == "v3":
            # v3's prompt asks it to reason for a sentence before naming the
            # entity; the answer is the last non-empty line either way
            lines = [ln for ln in body.splitlines() if ln.strip()]
            if not lines:
                return PlannerDecision([], "INVALID")
            if DONE.match(lines[-1].strip()):
                return PlannerDecision([], "DONE")
            raw = lines[-1]
        q = re.sub(r"^[\"'`]|[\"'`]$", "", raw).strip()
        q = re.sub(r"^(?:query|search)\s*:\s*", "", q, flags=re.I).strip()
        if not q or len(q.split()) > 20:
            return PlannerDecision([], "INVALID")
        return PlannerDecision([q], "SELECTED")

    def next_queries(self, question: str, passages: list[tuple[str, str]], rnd: int,
                     history: list[str] | None = None,
                     guidance: list[str] | None = None) -> list[str]:
        """Compatibility wrapper for callers that only need query strings."""
        return self.next_queries_detailed(question, passages, rnd, history, guidance).queries

    def next_query(self, question: str, passages: list[tuple[str, str]], rnd: int) -> str | None:
        """v1 single-query compatibility wrapper."""
        out = self.next_queries(question, passages, rnd)
        return out[0] if out else None

    def _batch_request(self, question: str, passages: list[tuple[str, str]], rnd: int,
                       history: list[str]) -> tuple[str, dict, str | None]:
        """Build the exact v3 planner request used by the synchronous path."""
        key = self._key(question, rnd, [t for t, _ in passages], self.llm.model,
                        self.style, history, None, self.max_tokens)
        if self.snippet_chars != 240:
            view = json.dumps([key, self.snippet_chars, passages], ensure_ascii=False)
            key = hashlib.sha256(view.encode()).hexdigest()
        with self._lock:
            cached = self.cache.get(key)
        body_lines = "\n".join(
            f"[{i+1}] {title}: {snippet}"
            for i, (title, snippet) in enumerate(passages)
        )
        prompt = PROMPT_V3.format(
            question=question,
            passages=body_lines,
            history="\n".join(history) or "(none)",
        )
        return key, {
            "prompt": prompt,
            "system": SYSTEM,
            "temperature": 0.0,
            "max_tokens": max(60, self.max_tokens),
        }, cached

    def _parse_v3_body(self, body: str) -> PlannerDecision:
        if not body:
            return PlannerDecision([], "INVALID")
        lines = [line for line in body.splitlines() if line.strip()]
        if not lines:
            return PlannerDecision([], "INVALID")
        if DONE.match(lines[-1].strip()):
            return PlannerDecision([], "DONE")
        raw = lines[-1]
        query = re.sub(r"^[\"'`]|[\"'`]$", "", raw).strip()
        query = re.sub(r"^(?:query|search)\s*:\s*", "", query,
                       flags=re.I).strip()
        if not query or len(query.split()) > 20:
            return PlannerDecision([], "INVALID")
        return PlannerDecision([query], "SELECTED")

    def _store_batch_body(self, key: str, body: str, metadata: dict | None = None) -> None:
        with self._lock:
            self.cache[key] = body
            if metadata:
                self.cache_metadata[key] = metadata
            if self.path:
                with _WRITE_LOCK, self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"k": key, "q": body,
                                             **({"m": metadata} if metadata else {})},
                                            ensure_ascii=False) + "\n")

    def expand_many(self, questions: list[str], retrieve, describe,
                    k_per_round: int = 5, max_rounds: int | None = None,
                    progress=None) -> list[dict]:
        """Wavefront IRCoT: batch planner calls across questions per round.

        A question's next round still waits for its previous retrieval results;
        only independent questions at the same depth share a paid Batch job.
        Every completed response is persisted before the next wave, so reruns
        resume without resubmitting already-paid planner work.
        """
        if self.style != "v3":
            raise ValueError("wavefront planner Batch currently supports only v3")
        if not hasattr(self.llm, "complete_many"):
            raise ValueError("wavefront planner Batch needs complete_many")
        cap = self.max_rounds if max_rounds is None else max_rounds
        states = [{
            "question": question,
            "rounds": [],
            "seen_ids": [],
            "seen_set": set(),
            "queries": [question],
            "history": [],
            "planner_trace": [],
            "done": False,
            "retrieval_ms": 0.0,
        } for question in questions]

        for rnd in range(cap + 1):
            active: list[int] = []
            for index, state in enumerate(states):
                if state["done"]:
                    continue
                started = time.perf_counter()
                hits: list[str] = []
                for query in state["queries"]:
                    for cid in retrieve(query, k_per_round):
                        if cid not in hits:
                            hits.append(cid)
                state["retrieval_ms"] += (time.perf_counter() - started) * 1000
                fresh = [cid for cid in hits if cid not in state["seen_set"]]
                for cid in fresh:
                    state["seen_set"].add(cid)
                    state["seen_ids"].append(cid)
                state["rounds"].append(fresh)
                state["history"].extend(state["queries"])
                if rnd == cap or not fresh:
                    state["done"] = True
                else:
                    active.append(index)

            if not active:
                break
            if progress:
                progress({"event": "planner_wave_started", "round": rnd,
                          "active_questions": len(active)})

            pending: list[tuple[int, str, dict]] = []
            decisions: dict[int, tuple[PlannerDecision, dict]] = {}
            for index in active:
                state = states[index]
                passages = [describe(cid) for cid in state["seen_ids"][:12]]
                key, spec, cached = self._batch_request(
                    state["question"], passages, rnd, state["history"])
                if cached is not None:
                    decisions[index] = (
                        self._parse_v3_body(cached),
                        {**self.cache_metadata.get(
                            key, {"measurement_status": "missing_historical_usage"}),
                         "status": "cache", "attempts": 0, "retries": 0,
                         "duration_ms": 0, "batch_id": None},
                    )
                else:
                    pending.append((index, key, spec))

            if pending:
                before_ids = len(getattr(self.llm, "batch_ids", []))
                started = time.monotonic()
                batch_error: str | None = None
                try:
                    outputs = self.llm.complete_many([item[2] for item in pending])
                except Exception as exc:
                    # A resumable Batch timeout is not a per-question planner
                    # decision. Propagate it so the run stops without scoring;
                    # rerunning will poll the same persisted Batch ID.
                    if hasattr(self.llm, "batch_ids"):
                        raise
                    category = type(exc).__name__
                    match = re.search(r"\bHTTP\s+(\d{3})\b", str(exc))
                    if match:
                        category = f"HTTP_{match.group(1)}"
                    batch_error = category
                    outputs = [""] * len(pending)
                if len(outputs) != len(pending):
                    batch_error = "BATCH_RESPONSE_COUNT_MISMATCH"
                    outputs = [""] * len(pending)
                elapsed_ms = round((time.monotonic() - started) * 1000)
                new_ids = getattr(self.llm, "batch_ids", [])[before_ids:]
                batch_id = new_ids[-1] if new_ids else None
                for (index, key, spec), body in zip(pending, outputs, strict=True):
                    if body:
                        body = body.strip()
                        metadata = (self.llm.metadata_for(spec)
                                    if hasattr(self.llm, "metadata_for") else {
                                        "measurement_status": "missing_provider_usage"})
                        metadata = {**metadata, "status": "batch",
                                    "attempts": metadata.get("attempts") or 1,
                                    "retries": 0, "batch_id": batch_id}
                        self._store_batch_body(key, body, metadata)
                        self.calls += 1
                        decisions[index] = (
                            self._parse_v3_body(body),
                            metadata,
                        )
                    else:
                        category = batch_error or "EMPTY_BATCH_RESPONSE"
                        self.failed += 1
                        self.errors[category] = self.errors.get(category, 0) + 1
                        decisions[index] = (
                            PlannerDecision([], "API_ERROR",
                                            error=category),
                            {"status": "error", "attempts": 1, "retries": 0,
                             "duration_ms": elapsed_ms, "batch_id": batch_id},
                        )

            status_counts: dict[str, int] = {}
            for index in active:
                decision, request_trace = decisions[index]
                state = states[index]
                state["queries"] = decision.queries
                state["planner_trace"].append({
                    "round": rnd,
                    "guidance": [],
                    "queries": list(decision.queries),
                    "planner_status": decision.status,
                    "planner_error": decision.error,
                    "planner_request": request_trace,
                    "selected_path": None,
                    "selected_target": None,
                    "used_fallback": False,
                    "parallel_queries": [],
                })
                status_counts[decision.status] = status_counts.get(decision.status, 0) + 1
                if not decision.queries:
                    state["done"] = True
            if progress:
                progress({"event": "planner_wave_complete", "round": rnd,
                          "active_questions": len(active),
                          "uncached_requests": len(pending),
                          "status_counts": status_counts,
                          "batch_ids": list(getattr(self.llm, "batch_ids", []))})

        return [{
            "rounds": state["rounds"],
            "planner_trace": state["planner_trace"],
            "retrieval_ms": state["retrieval_ms"],
        } for state in states]

    def expand(self, question: str, retrieve, describe, k_per_round: int = 5,
               max_rounds: int | None = None, guide=None, fallback=None) -> list[list]:
        """Returns one ranked list per round (chunk ids), first hop first.

        Keeping the rounds separate (instead of one flat list) lets the caller
        interleave: a round-3 hit should not outrank a round-1 hit, otherwise a
        wrong sub-question from round 1 poisons the whole context.

        describe: chunk_id -> (title, snippet) for the prompt.
        max_rounds: per-question override. Passed in rather than assigned to
        self, because `answer` fans questions out over a thread pool and a
        shared attribute would be a race.
        """
        cap = self.max_rounds if max_rounds is None else max_rounds
        rounds: list[list] = []
        seen_ids: list[str] = []
        seen_set: set[str] = set()
        queries = [question]
        history: list[str] = []
        self.last_plan_trace: list[dict] = []
        self.last_request_trace: dict = {}
        selected_target: str | None = None
        for rnd in range(cap + 1):
            # v2 may name two titles in one round; the round is their union, so
            # a wrong guess costs one slot rather than the whole round
            hits: list[str] = []
            for qq in queries:
                for cid in retrieve(qq, k_per_round):
                    if cid not in hits:
                        hits.append(cid)
            fresh = [cid for cid in hits if cid not in seen_set]
            for cid in fresh:
                seen_set.add(cid)
                seen_ids.append(cid)
            rounds.append(fresh)
            history.extend(queries)
            if rnd == cap or not fresh:
                break
            passages = [describe(cid) for cid in seen_ids[:12]]
            guidance = guide(seen_ids, fresh, rnd, selected_target) if guide is not None else None
            decision = self.next_queries_detailed(question, passages, rnd, history, guidance)
            queries = decision.queries
            used_fallback = False
            parallel_queries: list[str] = []
            if fallback is not None and (not queries or self.style == "v8"):
                fallback_queries = fallback(question, passages, rnd, history)
                if self.style == "v8" and queries:
                    parallel_queries = fallback_queries
                    queries = list(dict.fromkeys(queries + parallel_queries))
                elif not queries:
                    queries = fallback_queries
                used_fallback = bool(fallback_queries)
            if decision.status == "SELECTED":
                selected_target = decision.selected_target
            elif used_fallback:
                # The graph branch declined or failed this step. Let the v3
                # query establish a fresh anchor instead of forcing the stale
                # target onto every remaining round.
                selected_target = None
            self.last_plan_trace.append({
                "round": rnd,
                "guidance": list(guidance or []),
                "queries": list(queries),
                "planner_status": decision.status,
                "planner_error": decision.error,
                "planner_request": dict(self.last_request_trace),
                "selected_path": decision.selected_path,
                "selected_target": decision.selected_target,
                "used_fallback": used_fallback,
                "parallel_queries": parallel_queries,
            })
            if not queries:
                break
        return rounds
