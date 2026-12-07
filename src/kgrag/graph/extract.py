"""L2 entity/phrase extraction -> triple store (jsonl), with per-chunk cache.

Schema decision (from COMBO.md, phrase-graph option D):
    node "phrase"     : short noun phrase exactly as written in the chunk
    node "paragraph"  : pid, added at graph-build time, not by the LLM
    edge contains     : paragraph -> phrase (derived, not LLM output)
    edge triple       : phrase -[relation]-> phrase, same-chunk pairing
    edge synonym      : phrase <-> phrase, added later by embedding >= 0.90

The LLM sees one chunk and returns triples only. Weight of an edge = number of
independent chunks that produced it, computed at build time.

Everything is cached by (chunk text hash, prompt version) so an interrupted run
resumes for free and re-extraction after a prompt change is explicit.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from ..llm import LLM, LLMError

VERSION = "e1"  # bump to invalidate the cache after changing the prompt

SYSTEM = ("You extract knowledge-graph triples from text. "
          "You never answer questions. You output JSON only.")

# e1: precision-oriented, capped at 10 triples. Kept as the baseline arm.
PROMPT_E1 = """Extract the factual triples from this passage.

Rules:
- subject/object: SHORT noun phrases copied verbatim from the text (titles,
  names, dates, places). No pronouns, no verbs, no full clauses.
- relation: 1-3 lowercase words ("directed by", "birth date", "located in").
- Only facts explicitly stated. No inference, no outside knowledge.
- 0 to 10 triples. Prefer fewer, high-confidence ones.

Passage:
{title}: {text}

Output JSON: {{"triples": [["subject", "relation", "object"], ...]}}
"""

# e2: recall-oriented. Same schema, no cap, every named entity gets an edge.
# The audit showed 83% of 4-hop bridge entities are literally present in the
# passages the reader already holds, but only 10% of them exist as graph
# phrases -- the cap in e1 is what drops them.
PROMPT_E2 = """Extract every entity and relation stated in this passage. High recall matters; do not summarise.

Rules:
- Enumerate ALL named entities as subject or object: people, organisations, places
  (city, state, country, region, river, mountain), dates and years, works (film, song,
  album, book, series, game), events and wars, job titles, and numbers with units.
- HARD FILTER: every subject and object must contain at least one proper noun -- a
  capitalised name, place, work title, or a date/year/number. Never output category or
  definition statements ("X is a type of Y", "X includes Y") unless X and Y are both
  proper nouns. Such rows are useless for retrieval and must be dropped.
- subject/object: SHORT noun phrases copied verbatim from the text. No pronouns, no
  full clauses. Keep a leading article when the text uses it as part of the name
  ("the Hunter"). If the text names an entity in full and later refers to it by a
  short form, extract the short form in its own triple as well.
- relation: 1-3 lowercase words. Prefer these when they fit: located in, located in the
  administrative territorial entity, part of, country, birth date, death date,
  occupation, member of, owned by, written by, directed by, produced by, publisher,
  award received, followed by, capital of, has part, main subject.
- Cover every sentence, including background sentences that look incidental. A passage
  typically yields 8-30 triples; do not stop early when you already have a few.
- Only facts explicitly stated. No inference, no outside knowledge.

Passage:
{title}: {text}

Output JSON: {{"triples": [["subject", "relation", "object"], ...]}}
"""

PROMPT_E3 = """从下面的资料中抽取明确陈述的实体关系，构建知识图谱三元组。

规则：
- 必须保留原文语言和文字，不翻译实体；中文资料使用中文主体、关系和客体。
- 主体/客体应是原文中的简短实体名称，例如“青海湖”“青海省”“长江”。
- 不得因为实体没有英文大写字母而过滤中文实体；不要把普通类别词或整句当作实体。
- 关系使用简短、明确的原文关系，例如“位于”“发源于”“注入”“保护”。
- 仅抽取原文明确表达的关系，不推断，不使用外部知识。覆盖 passage 中所有句子。
- 无明确关系时返回空 triples。只输出 JSON。

Passage:
{title}: {text}

输出格式：{{"triples": [["主体", "关系", "客体"], ...]}}
"""

PROMPT_E4_BATCH = """从多条中文资料中分别抽取明确陈述的实体关系。
每条资料用 id 标识，必须只使用该条资料中的原文，不跨资料拼接事实。
每条最多抽取 6 个最重要且明确的三元组；短资料或没有明确关系时可返回空数组。
主体和客体必须是原文中的具体实体，保留中文原文；关系简短明确，不得推断。
只输出 JSON：{{"items":[{{"id":"原样复制的id","triples":[["主体","关系","客体"]]}}]}}

资料 JSON:
{passages}
"""

PROMPTS = {"e1": PROMPT_E1, "e2": PROMPT_E2, "e3": PROMPT_E3,
           "e4": PROMPT_E3}
# Back-compat alias: older code imports PROMPT directly.
PROMPT = PROMPT_E1
# e2 emits far more triples per passage, so it needs a larger budget.
MAX_TOKENS = {"e1": 600, "e2": 1600, "e3": 1600, "e4": 4096}

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _is_proper(phrase: str, text: str, multilingual: bool = False) -> bool:
    """True when the phrase behaves like a name rather than a category noun.

    "Geographical features" only looks capitalised because it opens a sentence;
    "Natural Dam" and "Crawford County" stay capitalised mid-sentence. Dates and
    quantities count as proper here -- MuSiQue answers hinge on them.
    """
    # Chinese and other CJK scripts do not encode proper nouns with uppercase
    # letters. Let the multilingual prompt constrain categories instead of
    # accidentally rejecting every Chinese place/person name here.
    if multilingual and _CJK_RE.search(phrase):
        return True
    if re.search(r"\d", phrase):
        return True
    for m in re.finditer(re.escape(phrase), text, re.I):
        if not text[m.start()].isupper():
            continue
        before = text[:m.start()].rstrip()
        if before and before[-1] in ".!?\":;":
            continue  # sentence-initial capital proves nothing
        return True
    return False


class Extractor:
    def __init__(self, llm: LLM | None = None, cache_path: Path | str | None = None,
                 version: str = VERSION,
                 usage_callback: Callable[[str, dict], None] | None = None,
                 cancel_check: Callable[[], None] | None = None):
        if version not in PROMPTS:
            raise ValueError(f"unknown extraction version {version!r}; have {sorted(PROMPTS)}")
        self.version = version
        self.llm = llm or LLM()
        self.usage_callback = usage_callback
        self.cancel_check = cancel_check
        if cache_path is None:
            # Per-version file so an e2 run can never append into the e1 cache.
            cache_path = f"data/cache/extract.{version}.jsonl"
        self.cache_path = Path(cache_path)
        self.cache: dict[str, list] = {}
        self._lock = threading.Lock()
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["k"]] = row["triples"]
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.failed = 0
        self.empties = 0
        self.error_categories: dict[str, int] = {}

    def error_summary(self) -> dict[str, int]:
        with self._lock:
            return dict(self.error_categories)

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.version}|{text}".encode()).hexdigest()[:16]

    def get(self, chunk: dict) -> list[tuple[str, str, str]]:
        """chunk = {"text": ..., "title": ...}; cache key is the text only."""
        k = self._key(chunk["text"])
        with self._lock:
            if k in self.cache:
                return [tuple(t) for t in self.cache[k]]
        if self.cancel_check is not None:
            self.cancel_check()
        triples = self._ask(chunk["title"], chunk["text"])
        if self.usage_callback is not None:
            self.usage_callback(k, dict(getattr(self.llm, "last_request", {}) or {}))
        if triples is None:
            # A provider failure must remain retryable.  Persisting [] here
            # would make a transient 429 indistinguishable from a valid empty
            # extraction on the next run.
            return []
        with self._lock:
            self.cache[k] = triples
            if not triples:
                self.empties += 1
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "triples": triples}, ensure_ascii=False) + "\n")
        return triples

    def get_many(self, chunks: list[dict]) -> dict[str, list[tuple[str, str, str]]]:
        """Extract up to eight passages in one request, caching each passage separately."""
        if self.version != "e4":
            raise ValueError("batched extraction requires cache version e4")
        if len(chunks) > 8:
            raise ValueError("an extraction batch must contain at most eight passages")
        pending: list[tuple[str, dict]] = []
        output: dict[str, list[tuple[str, str, str]]] = {}
        with self._lock:
            for chunk in chunks:
                key = self._key(chunk["text"])
                if key in self.cache:
                    output[key] = [tuple(t) for t in self.cache[key]]
                else:
                    pending.append((key, chunk))
        if not pending:
            return output
        if self.cancel_check is not None:
            self.cancel_check()
        passages = [{"id": key, "title": str(chunk.get("title", "")),
                     "text": str(chunk["text"])} for key, chunk in pending]
        request = PROMPT_E4_BATCH.format(passages=json.dumps(passages, ensure_ascii=False))
        try:
            data = self.llm.complete_json(request, system=SYSTEM, max_tokens=MAX_TOKENS["e4"])
        except (LLMError, json.JSONDecodeError, KeyError) as exc:
            request_info = getattr(self.llm, "last_request", {})
            categories = request_info.get("error_categories") or [request_info.get("final_error")]
            if not categories or categories == [None]:
                categories = ["batch_response_error" if "json" not in str(exc).lower()
                              else "invalid_json"]
            with self._lock:
                self.failed += len(pending)
                for category in categories:
                    name = str(category)
                    self.error_categories[name] = self.error_categories.get(name, 0) + len(pending)
            if self.usage_callback is not None:
                self.usage_callback(",".join(key for key, _ in pending),
                                    dict(getattr(self.llm, "last_request", {}) or {}))
            return output
        if self.usage_callback is not None:
            self.usage_callback(",".join(key for key, _ in pending),
                                dict(getattr(self.llm, "last_request", {}) or {}))
        items = data.get("items", []) if isinstance(data, dict) else []
        if not isinstance(items, list):
            items = []
        by_id = {str(row.get("id")): row for row in items
                 if isinstance(row, dict) and row.get("id") is not None}
        for key, chunk in pending:
            row = by_id.get(key)
            if row is None or not isinstance(row.get("triples"), list):
                with self._lock:
                    self.failed += 1
                    self.error_categories["missing_batch_item"] = (
                        self.error_categories.get("missing_batch_item", 0) + 1)
                continue
            triples = self._clean_triples(row["triples"], str(chunk["text"]))
            with self._lock:
                self.cache[key] = triples
                if not triples:
                    self.empties += 1
                with self.cache_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"k": key, "triples": triples},
                                            ensure_ascii=False) + "\n")
            output[key] = [tuple(t) for t in triples]
        return output

    def _ask(self, title: str, text: str) -> list | None:
        try:
            data = self.llm.complete_json(PROMPTS[self.version].format(title=title, text=text),
                                          system=SYSTEM, max_tokens=MAX_TOKENS[self.version])
        except (LLMError, json.JSONDecodeError, KeyError) as exc:
            request = getattr(self.llm, "last_request", {})
            categories = request.get("error_categories") or [request.get("final_error")]
            if not categories or categories == [None]:
                message = str(exc).lower()
                if "empty response" in message:
                    category = "empty_response"
                elif "json" in message:
                    category = "invalid_json"
                else:
                    category = "response_error"
                categories = [category]
            with self._lock:
                self.failed += 1
                for category in categories:
                    name = str(category)
                    self.error_categories[name] = self.error_categories.get(name, 0) + 1
            return None

        return self._clean_triples(data.get("triples", []) or [], text)

    def _clean_triples(self, raw: list, text: str) -> list:
        out: list = []
        for t in raw or []:
            if not isinstance(t, (list, tuple)) or len(t) != 3:
                continue
            s, r, o = (str(x).strip() for x in t)
            if not s or not o or len(s) > 80 or len(o) > 80:
                continue
            r = re.sub(r"\s+", " ", r.lower())[:40] or "related to"
            if s.lower() == o.lower():
                continue
            # e2 trades precision for coverage; without this it also harvests the
            # definitional "X is a type of Y" rows that pollute every chunk.
            if self.version in {"e2", "e3", "e4"} and not (
                    _is_proper(s, text, multilingual=self.version in {"e3", "e4"}) or
                    _is_proper(o, text, multilingual=self.version in {"e3", "e4"})):
                continue
            out.append([s, r, o])
        return out

    def run(self, chunks: list[dict], workers: int = 8, limit: int = 0) -> dict:
        todo = [c for c in chunks if self._key(c["text"]) not in self.cache]
        if limit:
            todo = todo[:limit]
        t0 = __import__("time").time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self.get, c) for c in todo]
            for i, fut in enumerate(as_completed(futs)):
                fut.result()
                if (i + 1) % 50 == 0:
                    print(f"  extracted {i + 1}/{len(todo)}")
        n_triples = sum(len(v) for v in self.cache.values())
        return {"version": self.version, "chunks_done": len(todo),
                "total_cached": len(self.cache), "total_triples": n_triples,
                "empty_extractions": self.empties, "failed": self.failed,
                "cache": str(self.cache_path),
                "seconds": round(__import__("time").time() - t0, 1),
                "llm": self.llm.cost_note}
