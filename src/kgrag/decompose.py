"""Query decomposition: one multi-hop question -> 1-3 self-contained sub-queries,
so each hop gets its own vector instead of an average of two.

Why this exists (measured on 2Wiki dev / 200q / 1477 paragraphs):
    all@5 = 0.450, any@5 = 1.000, MRR = 0.976
The first hop is almost always rank 1; the second hop sits at p90 rank 137 and
13% of second hops fall outside the top 100. The cause is structural, not a
ranking bug: one embedding of "Were A and B both P?" is the mean of two unrelated
entity directions, so a paragraph covering only half the sentence scores mid-pack.

Two modes:
    rule  - regex over the question's surface form. Free, deterministic, no key.
            Weaker on relative clauses, solid on the comparison half of 2Wiki.
    llm   - the same job with a model + cached JSON. Costs ~300 output tokens
            per question, one-time per question thanks to the cache.

Both write to the same jsonl cache (keyed by question text + mode), so an eval
rerun never re-pays for anything.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .llm import LLM, LLMError

SYSTEM = (
    "You rewrite multi-hop questions into retrieval queries. "
    "You never answer the question. You never invent entities. "
    "Output JSON only."
)

PROMPT = """Break the question into the minimum set of independent search queries
needed to find every paragraph that contains the answer.

Rules:
- 1 query if a single paragraph suffices, 2-3 only when separate facts live in
  separate articles.
- Keep entity names exactly as written in the question.
- Each query must stand alone: no "he", "it", "this person", no "the first one".
- Never answer, never guess, never add entities that are not in the question.
- Prefer <entity> + <relation> + <target attribute> wording over full sentences.

Examples:
Q: Were Pavel and The Great Artiste both flown by the same unit?
{{"sub_queries": ["Pavel aircraft operated by which unit", "The Great Artiste aircraft operated by which unit"], "hops": 2}}

Q: Which film has the director born earlier, Chungking Express or Rashomon?
{{"sub_queries": ["Chungking Express director birth date", "Rashomon director birth date"], "hops": 2}}

Q: Who is the paternal grandmother of the director of the film that stars the actor born in Graz?
{{"sub_queries": ["actor born in Graz film starring", "director of that film", "paternal grandmother of the director"], "hops": 3}}

Q: What is the capital of the country where the director of Rashomon was born?
{{"sub_queries": ["Rashomon director birthplace", "capital of that country"], "hops": 2}}

Q: {question}
"""


VERSION = "v4"  # bump to invalidate the cache after changing extraction rules


def _norm(q: str, mode: str) -> str:
    raw = re.sub(r"\s+", " ", q.strip().lower())
    return hashlib.sha1(f"{VERSION}|{mode}|{raw}".encode()).hexdigest()[:16]


class Decomposer:
    def __init__(self, mode: str = "rule", llm: LLM | None = None,
                 cache_path: Path | str = "data/cache/decompose.jsonl", max_hops: int = 3,
                 rule_mode: str = "entity"):
        self.mode = mode
        self.rule_mode = rule_mode
        self.llm = llm if llm is not None else (self._try_llm() if mode == "llm" else None)
        if mode == "llm" and self.llm is None:
            # silent downgrade is worse than a loud one: keep rule mode, but say so
            print("[decompose] no usable LLM key -> falling back to rule mode")
            self.mode = "rule"
        self.max_hops = max_hops
        self.cache_path = Path(cache_path)
        self.cache: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["k"]] = row["sub_queries"]
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _try_llm() -> LLM | None:
        try:
            return LLM()
        except Exception:
            return None

    # ---------------- single ----------------
    def get(self, question: str) -> list[str]:
        k = _norm(question, f"{self.mode}:{self.rule_mode}")
        with self._lock:
            hit = self.cache.get(k)
        if hit:
            return hit

        subs = self._ask(question) if self.mode == "llm" else rule_decompose(question, self.max_hops, self.rule_mode)
        with self._lock:
            if k not in self.cache:
                self.cache[k] = subs
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "mode": self.mode, "q": question,
                                        "sub_queries": subs}, ensure_ascii=False) + "\n")
        return subs

    def _ask(self, question: str) -> list[str]:
        if self.llm is None:
            return rule_decompose(question, self.max_hops, self.rule_mode)
        try:
            data = self.llm.complete_json(PROMPT.format(question=question), system=SYSTEM, max_tokens=300)
        except (LLMError, json.JSONDecodeError, KeyError):
            return rule_decompose(question, self.max_hops, self.rule_mode)

        subs = data.get("sub_queries") or data.get("queries") or []
        if isinstance(subs, str):
            subs = [subs]
        subs = [str(s).strip() for s in subs if str(s).strip()]
        seen: set[str] = set()
        out: list[str] = []
        for s in subs:
            key = s.lower()
            if key not in seen and key != question.lower():
                seen.add(key)
                out.append(s)
        return out[: self.max_hops] or [question]

    # ---------------- batch ----------------
    def prefill(self, questions: list[str], workers: int = 8) -> int:
        todo = [q for q in questions if _norm(q, f"{self.mode}:{self.rule_mode}") not in self.cache]
        if not todo:
            return 0
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self.get, q) for q in todo]
            for fut in as_completed(futs):
                try:
                    fut.result()
                    done += 1
                except Exception:
                    pass
        return done


# ---------------------------------------------------------------- rule mode

# Capitalised spans = candidate named entities. Wikipedia article titles are
# proper nouns, so a bare title is the single most precise query we can issue
# for "find the article of X that the question already names".
# Connectors are the *lowercase* glue inside proper names only ("Femmes De Sade").
# "and"/"or"/"the" are deliberately NOT connectors: in a question they join two
# distinct entities ("King Uncle and Kanyaka"), and splitting there is the point.
_ENTITY = re.compile(r"\b[A-Z][\w'’.\-]*(?:\s*(?:,|–|—|-|&|\bde\b|\bdel\b|\bvan\b|\bvon\b|\bda\b|\bdi\b|\bla\b|\ble\b|\bdu\b)?\s*"
                     r"[A-Z0-9][\w'’.\-]*)*")
_LEAD = {"which", "what", "who", "whom", "whose", "where", "when", "why", "how",
         "were", "was", "is", "are", "do", "does", "did"}
# bare genre words that survive as "entities" only because they were capitalised
# inside a parenthetical like "(Film)" — never a real anchor
_GENERIC = {"film", "movie", "album", "song", "book", "novel", "band", "series",
            "county", "city", "country", "state", "river", "tower", "station",
            "disambiguation", "soundtrack", "single", "ep"}
_PAREN = re.compile(r"\s*\((?:film|movie|song|album|novel|book|disambiguation)\)\s*$", re.I)
_QUOTE = re.compile(r"[\"“”]([^\"“”]{2,60})[\"“”]")
# words that look capitalised only because they start the sentence or are the
# interrogative — never entities
_STOP = {
    "which", "what", "who", "whom", "whose", "where", "when", "why", "how",
    "were", "was", "is", "are", "do", "does", "did", "both", "the", "a", "an",
    "in", "on", "at", "of", "and", "or", "for", "to", "from", "by", "with",
    "name", "are", "also", "same", "first", "list", "according", "there",
}


def entities(question: str, max_n: int = 3) -> list[str]:
    """Named-entity spans in surface order, longest-first dedupe by containment."""
    cands = [m.group(0).strip(" ,.'") for m in _ENTITY.finditer(question)]
    cands += [m.group(1).strip() for m in _QUOTE.finditer(question)]

    out: list[str] = []
    for c in cands:
        c = _PAREN.sub("", c).strip(" ,.'–—-")
        words = c.split()
        # a span made only of interrogatives/stopwords is not an entity
        if not words or all(w.lower() in _STOP for w in words):
            continue
        # leading interrogative glued in ("Which country the director...")
        while words and words[0].lower() in _LEAD:
            words.pop(0)
        c = _PAREN.sub("", " ".join(words).strip(" ,.'–—-"))
        if len(c) < 2 or c.lower() in _STOP or c.lower() in _GENERIC:
            continue
        out.append(c)

    # drop spans contained in a longer span ("Pavel" inside "Pavel aircraft")
    keep: list[str] = []
    for c in sorted(set(out), key=len, reverse=True):
        if not any(c.lower() in k.lower() for k in keep):
            keep.append(c)
    # restore surface order for determinism
    order = {c.lower(): i for i, c in enumerate(out)}
    keep.sort(key=lambda c: order.get(c.lower(), 99))
    return keep[:max_n]


def rule_decompose(question: str, max_hops: int = 3, mode: str = "entity") -> list[str]:
    """mode=entity -> one query per named entity (the two-hop case: each gold
    paragraph is the article of one named entity).
    mode=conj   -> split 'A and B both P' into 'A P' / 'B P'."""
    if mode == "conj":
        return _conj(question, max_hops)

    ents = entities(question, max_n=max_hops)
    if len(ents) >= 2:
        return ents
    # single entity: nothing to split, the original already points at it
    return [question]


def _conj(question: str, max_hops: int) -> list[str]:
    core = question.strip().rstrip("?").strip()
    m = _YESNO.match(core)
    if m:
        a, b, rest = m.group("a").strip(), m.group("b").strip(), m.group("rest").strip()
        if rest:
            return _dedupe([f"{a} {rest}", f"{b} {rest}"])[:max_hops]
    m = _EITHER.match(core)
    if m:
        head, a, b = m.group("head").strip(" ,"), m.group("a").strip(" ,"), m.group("b").strip(" ,")
        if head and a and b and len(a) < 60 and len(b) < 60:
            attr = re.sub(r"^(?:which|what)\s+", "", head, flags=re.I)
            attr = re.sub(r"\b(?:has|have|had|does|do)\s+the\s+", "", attr, flags=re.I)
            return _dedupe([f"{a} {attr}".strip(), f"{b} {attr}".strip()])[:max_hops]
    return [question]


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for s in items:
        s = re.sub(r"\s+", " ", s).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


# ---------------------------------------------------------- two-sided queries
# "Which film has the director born earlier, X or Y?" names two entities that
# each need their own evidence. A single PPR run from both names splits the
# teleport mass between them, so the second one reliably loses the ranking.
_SEPS = (" or ", " and ")


def alternatives(question: str) -> list[str]:
    """The two entities a comparison question puts against each other.

    Returns [] when the question is not two-sided, so callers can fall back to
    the normal single-walk path. Only the trailing clause is considered: earlier
    commas in these questions introduce the attribute being compared, not names.
    """
    core = question.strip().rstrip("?")
    tail = core.split(",")[-1] if "," in core else core
    for sep in _SEPS:
        if sep not in tail:
            continue
        parts = [p.strip() for p in tail.split(sep)]
        if len(parts) != 2:
            continue
        out = []
        for p in parts:
            ents = entities(p, max_n=3)
            # longest entity is the name; "Were Pavel" -> "Pavel"
            pick = max(ents, key=len) if ents else ""
            if 1 < len(pick) < 60:
                out.append(pick)
        if len(out) == 2 and out[0].lower() != out[1].lower():
            return out
    return []
